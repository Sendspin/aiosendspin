"""Feature extraction for the visualizer role."""

from __future__ import annotations

import functools
import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from aiosendspin.models.visualizer import StreamStartVisualizer

# Default FFT window at 48 kHz: 2048 samples ≈ 42 ms → ~23 Hz bin
# resolution, stable on constant tones. Decoupled from chunk cadence by
# the rolling buffer. At other rates the window scales so the time span
# (and therefore the achievable pitch F_MIN) stays roughly constant —
# see `_window_samples_for_rate`.
_DEFAULT_WINDOW_SAMPLES = 2048
_REFERENCE_SAMPLE_RATE = 48_000
# ITU-R BS.1770 K-weighting at 48 kHz as (b, a) biquads: high shelf, then high pass.
_K_WEIGHT_BIQUADS_48K = (
    (
        (1.53512485958697, -2.69169618940638, 1.19839281085285),
        (1.0, -1.69065929318241, 0.73248077421585),
    ),
    (
        (1.0, -2.0, 1.0),
        (1.0, -1.99004745483398, 0.99007225036621),
    ),
)
_K_WEIGHT_OFFSET_DB = -0.691
_K_WEIGHT_GAIN = 10.0 ** (_K_WEIGHT_OFFSET_DB / 10.0)
# Earlier audio run through the K-weighting filter so it settles before a loudness window.
_K_WEIGHT_SETTLE_SAMPLES = 2048
# Divides the 25 ms chunk the role asks for, so each chunk filters in whole blocks.
_K_WEIGHT_BLOCK_SAMPLES = 150
_K_WEIGHT_STATE_DIM = 4
_K_WEIGHT_GROUP_BLOCKS = 8
# Rows per block product call, few enough that BLAS libraries keep each call on one thread.
_K_WEIGHT_BLAS_ROWS = 4
# A Hann window reads a sine between two bins at most 1.42 dB low.
_HANN_MAX_SCALLOPING_GAIN = 10.0 ** (1.42 / 10.0)
# DEPRECATED(spec-pr-86): remove in aiosendspin <version>
# Pitch (YINFFT) search bounds and gating. The floor is set to the melody
# register (not the bass) so octave-down errors fall below it and are rejected.
_PITCH_F_MIN = 130.0
_PITCH_F_MAX = 1200.0
# Pitch ACF is computed via `rfft → |X|² → irfft`, which is the *circular*
# autocorrelation of the windowed signal — not the linear one YIN
# assumes. For `tau_max / n ≈ 0.36` (130 Hz at 48 kHz with a 2048-sample
# window) wrap-around contamination is bounded by the Hanning taper.
# Dropping F_MIN below ~100 Hz requires zero-padding the time-domain
# signal to `2n` before the rfft to recover a proper linear ACF.
# Below this windowed RMS (dBFS) the frame is treated as unvoiced.
_PITCH_RMS_FLOOR_DB = -45.0
# YIN absolute threshold: first CMNDF dip below this is taken as the period.
_PITCH_YIN_THRESHOLD = 0.12
# Voicing gate: above this normalized-difference at the chosen period the frame
# is aperiodic (percussion, noise, unpitched) and no pitch is emitted.
_PITCH_UNVOICED_DPRIME = 0.35
# Octave stabilization: EMA weight of the running pitch register, max semitone
# distance at which a raw note is snapped to the register's octave, and the gap
# after which the register is considered stale.
_PITCH_REGISTER_ALPHA = 0.25
_PITCH_SNAP_MAX_SEMITONES = 7.0
_PITCH_REGISTER_GAP_US = 400_000
# Fixed onset hop, independent of `rate_max`. Changing it changes `peak` sensitivity.
# Rounded up like the periodic hop, so it equals the hop of a `rate_max` 60 client.
_ONSET_HOP_US = -(-1_000_000 // 60)
_ONSET_BASELINE_US = 300_000
_ONSET_MIN_GAP_US = 80_000
_ONSET_THRESHOLD_RATIO = 1.6
_BUFFER_SLACK = 16_384
_PCM16_SCALE = np.float32(1.0 / 32768.0)
_PERIODIC_TYPES = ("loudness", "f_peak", "spectrum", "pitch")
_POWER_TYPES = ("f_peak", "spectrum")


@dataclass(frozen=True)
class ExtractedFrame:
    """Computed visualizer features for one emit timestamp."""

    timestamp_us: int
    loudness: int | None = None
    # f_peak fields are paired — both populated together.
    f_peak_freq: int | None = None
    f_peak_amp: int | None = None
    spectrum: np.ndarray | None = None
    # Onset detector output; None when no transient fired this frame.
    peak: int | None = None
    # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
    # Pitch fields are paired — both None when no confident pitch was detected.
    pitch_midi_q88: int | None = None
    pitch_confidence: int | None = None


@dataclass(frozen=True)
class _FftTables:
    """Constants for turning a Hann-windowed FFT into power."""

    hann: np.ndarray
    hann_energy: float
    # Multiplies |X|² so the bins sum to the window's weighted mean square.
    bin_scale: np.ndarray
    # Equivalent noise bandwidth in bins, turns a sine's peak-bin power into its power.
    enbw: float
    freqs: np.ndarray
    # FFT bin edges, half a bin spacing either side of each bin, kept between 0 Hz and Nyquist.
    bin_edges: np.ndarray
    a_gain: np.ndarray

    @classmethod
    def build(cls, n: int, sample_rate: int) -> _FftTables:
        hann = np.hanning(n)
        hann_energy = float(np.sum(np.square(hann)))
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        bin_scale = np.full(freqs.size, 2.0 / (n * hann_energy))
        bin_scale[0] /= 2.0
        if n % 2 == 0:
            bin_scale[-1] /= 2.0
        spacing = sample_rate / n
        bin_edges = np.clip(
            np.append(freqs - spacing / 2.0, freqs[-1] + spacing / 2.0),
            0.0,
            sample_rate / 2.0,
        )
        return cls(
            hann=hann.astype(np.float32),
            hann_energy=hann_energy,
            bin_scale=bin_scale,
            enbw=n * hann_energy / float(np.sum(hann)) ** 2,
            freqs=freqs,
            bin_edges=bin_edges,
            a_gain=_a_weight_power_gain(freqs),
        )


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _power_to_uint16(power: np.ndarray) -> np.ndarray:
    """Map power relative to a full-scale square wave to the spec's dB scale in `[0, 65535]`."""
    db = 10.0 * np.log10(np.clip(power, 1e-6, 1.0))
    scaled: np.ndarray = ((db + 60.0) / 60.0) * 65535.0
    return scaled.astype(np.uint16)


def _power_to_uint16_scalar(power: float) -> int:
    if power <= 1e-6:
        return 0
    if power >= 1.0:
        return 65535
    return int(((10.0 * math.log10(power) + 60.0) / 60.0) * 65535.0)


def _k_weight_response(freqs: np.ndarray) -> np.ndarray:
    z1 = np.exp(-2j * np.pi * freqs / 48_000.0)
    response = np.ones(freqs.size, dtype=np.complex128)
    for b, a in _K_WEIGHT_BIQUADS_48K:
        response *= (b[0] + b[1] * z1 + b[2] * z1 * z1) / (a[0] + a[1] * z1 + a[2] * z1 * z1)
    return response


def _biquad_state_space(
    b: tuple[float, float, float], a: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return the `(A, B, C, D)` state-space form of one biquad."""
    b_n = np.array(b) / a[0]
    a_n = np.array(a) / a[0]
    mat_a = np.array([[-a_n[1], 1.0], [-a_n[2], 0.0]])
    return mat_a, b_n[1:] - a_n[1:] * b_n[0], np.array([1.0, 0.0]), float(b_n[0])


@functools.cache
def _k_weight_block_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return float32 tables that run the 48 kHz K-weighting filter on blocks of samples."""
    m = _K_WEIGHT_BLOCK_SAMPLES
    d = _K_WEIGHT_STATE_DIM
    g = _K_WEIGHT_GROUP_BLOCKS
    (a1, b1, c1, d1), (a2, b2, c2, d2) = (
        _biquad_state_space(b, a) for b, a in _K_WEIGHT_BIQUADS_48K
    )
    mat_a = np.block([[a1, np.zeros((2, 2))], [np.outer(b2, c1), a2]])
    vec_b = np.concatenate((b1, b2 * d1))
    vec_c = np.concatenate((d2 * c1, c2))
    a_pows = np.empty((m + 1, d, d))
    a_pows[0] = np.eye(d)
    for i in range(m):
        a_pows[i + 1] = mat_a @ a_pows[i]
    phi = vec_c @ a_pows[:m]
    psi = (a_pows[m - 1 :: -1] @ vec_b).T
    impulse = np.concatenate(([d1 * d2], phi[: m - 1] @ vec_b))
    lags = np.arange(m)[:, np.newaxis] - np.arange(m)
    mat_h = np.where(lags >= 0, impulse[np.maximum(lags, 0)], 0.0)
    # A block `x` of `n` samples from state `s` filters to `x @ H.T[:n, :n] + s @ Phi.T[:, :n]`
    # and ends in state `s @ A^n.T + x @ Psi.T[-n:]`, with the state in an orthonormal basis
    # that keeps it well conditioned in float32.
    _, sv, vt = np.linalg.svd(phi, full_matrices=False)
    basis = vt.T / sv
    basis_inv = sv[:, np.newaxis] * vt
    a_t = (basis_inv @ a_pows @ basis).transpose(0, 2, 1)
    prop_dim = (g + 1) * d
    s_prop = np.zeros((prop_dim, prop_dim))
    a_m_pows = [np.eye(d)]
    for _ in range(g):
        a_m_pows.append(a_m_pows[-1] @ a_t[m])
    for r in range(g + 1):
        for c in range(r, g + 1):
            s_prop[r * d : (r + 1) * d, c * d : (c + 1) * d] = a_m_pows[c - r]
    return (
        np.ascontiguousarray(np.hstack((mat_h.T, (basis_inv @ psi).T)), dtype=np.float32),
        np.ascontiguousarray((phi @ basis).T, dtype=np.float32),
        np.ascontiguousarray(a_t, dtype=np.float32),
        np.ascontiguousarray(s_prop, dtype=np.float32),
    )


def _a_weight_power_gain[T: (float, np.ndarray)](freqs: T) -> T:
    f2 = freqs * freqs
    r_a = (12194.0**2 * f2 * f2) / (
        (f2 + 20.6**2) * ((f2 + 107.7**2) * (f2 + 737.9**2)) ** 0.5 * (f2 + 12194.0**2)
    )
    gain: T = r_a * r_a * 10.0 ** (2.0 / 10.0)
    return gain


class VisualizerFeatureExtractor:
    """Compute visualizer features from PCM chunks at a configurable hop rate."""

    def __init__(
        self,
        *,
        sample_rate: int,
        channels: int,
        config: StreamStartVisualizer,
        last_emit_ts_us: int | None = None,
    ) -> None:
        """Create a feature extractor, keeping its first frame one hop after `last_emit_ts_us`."""
        self._sample_rate = sample_rate
        self._channels = channels
        self._config = config

        self._hop_us: int = -(-1_000_000 // config.rate_max)
        self._has_periodic_types = any(t in config.types for t in _PERIODIC_TYPES)
        self._has_power_types = any(t in config.types for t in _POWER_TYPES)
        self._window_samples: int = min(self._window_samples_for_rate(sample_rate), sample_rate)
        self._loudness_samples = max(
            self._window_samples, -(-self._hop_us * sample_rate // 1_000_000)
        )
        longest = self._loudness_samples if "loudness" in config.types else self._window_samples
        # Windows are centered on their frame's timestamp.
        self._lead_samples = longest // 2
        self._lookahead_samples = longest - self._lead_samples
        self._max_window_samples = longest
        # At 48 kHz each sample is K-weighted once as it arrives. Other rates filter each window.
        self._stream_k_weight = "loudness" in config.types and sample_rate == _REFERENCE_SAMPLE_RATE
        if "loudness" in config.types and not self._stream_k_weight:
            self._max_window_samples += _K_WEIGHT_SETTLE_SAMPLES

        # Valid frames live in [:, :_buf_len], starting at `_dropped_frames` from `_origin_ts_us`.
        capacity = self._max_window_samples + _BUFFER_SLACK
        self._buffer: np.ndarray = np.empty((channels, capacity), dtype=np.float32)
        self._buf_len = 0
        self._origin_ts_us: int | None = None
        self._dropped_frames = 0
        # Cursor: ts of the NEXT frame to emit. Set on first chunk.
        self._next_emit_ts_us: int | None = None
        self._last_emit_ts_us = last_emit_ts_us
        self._next_onset_ts_us: int | None = None
        self._k_state = np.zeros((channels, _K_WEIGHT_STATE_DIM), dtype=np.float32)
        self._k_prefix = (
            np.zeros(capacity + 1, dtype=np.float64)
            if self._stream_k_weight
            else np.empty(0, dtype=np.float64)
        )

        self._fft_tables = _FftTables.build(self._window_samples, sample_rate)
        self._channel_bin_scale = self._fft_tables.bin_scale / channels
        self._onset_weights = (
            np.square(self._fft_tables.hann, dtype=np.float64)
            / (channels * self._fft_tables.hann_energy)
        ).astype(np.float32)
        self._fft_win_buf = np.empty((channels, self._window_samples), dtype=np.float32)
        self._k_responses: dict[int, np.ndarray] = {}
        self._spec_cum = np.zeros(self._fft_tables.freqs.size + 1, dtype=np.float64)
        self._spectrum_edges: np.ndarray | None = None
        if config.spectrum is not None:
            self._spectrum_edges = self._frequency_bin_edges(
                n_bins=config.spectrum.n_disp_bins,
                f_min=config.spectrum.f_min,
                f_max=config.spectrum.f_max,
                scale=config.spectrum.scale,
            )

        # (timestamp_us, energy) of the onset checks within the baseline span.
        self._onset_history: deque[tuple[int, float]] = deque()
        # Onset energy of this chunk's frames, which equals the sum of their power spectrum.
        self._frame_energies: dict[int, float] = {}
        self._last_peak_ts_us: int | None = None
        # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
        # Pitch octave-stabilization state: EMA of recent raw MIDI and the ts of
        # the last voiced frame. Reset by any unvoiced frame.
        self._pitch_register: float | None = None
        self._pitch_last_ts_us: int | None = None

    @property
    def config(self) -> StreamStartVisualizer:
        """Stream configuration the frames are computed for."""
        return self._config

    @property
    def last_emit_ts_us(self) -> int | None:
        """Timestamp of the last periodic frame, None before the first."""
        return self._last_emit_ts_us

    @property
    def lookahead_us(self) -> int:
        """How far a chunk's end runs ahead of the latest frame it can produce."""
        return -(-self._lookahead_samples * 1_000_000 // self._sample_rate)

    @staticmethod
    def _window_samples_for_rate(sample_rate: int) -> int:
        """Scale the FFT window with sample rate, rounded to the next power of two.

        Keeps the time-domain span (and therefore the pitch F_MIN) roughly
        constant across input rates. At the reference rate the default
        2048 samples are used unchanged.
        """
        target = _DEFAULT_WINDOW_SAMPLES * sample_rate / _REFERENCE_SAMPLE_RATE
        size = 1
        while size < target:
            size <<= 1
        return size

    def reset(self) -> None:
        """Reset extractor state at stream boundaries."""
        self._restart_buffer()
        self._last_emit_ts_us = None
        self._last_peak_ts_us = None
        self._pitch_register = None
        self._pitch_last_ts_us = None

    def _restart_buffer(self) -> None:
        self._buf_len = 0
        self._origin_ts_us = None
        self._dropped_frames = 0
        self._next_emit_ts_us = None
        self._next_onset_ts_us = None
        self._onset_history.clear()
        if self._stream_k_weight:
            self._k_state.fill(0.0)
            self._k_prefix[0] = 0.0

    def process_chunk(self, pcm: bytes, timestamp_us: int) -> list[ExtractedFrame]:
        """Append PCM and emit one frame per hop boundary that fits, plus detected onsets.

        Frames are stamped at the middle of their window, so each chunk yields
        frames up to `lookahead_us` before its end. Returns frames in
        non-decreasing timestamp order. May be empty if the chunk is too short
        to advance past the next hop boundary.
        """
        raw = np.frombuffer(pcm, dtype="<i2")
        frame_count = raw.size // self._channels
        if frame_count == 0:
            return []

        # Discontinuity in chunk timestamps (seek, codec restart, sparse
        # feeding) invalidates the rolling buffer's contiguous-sample
        # assumption. Reset and treat this chunk as a fresh start.
        if (
            self._origin_ts_us is not None
            and abs(timestamp_us - self._frame_ts_us(self._buf_len)) > 1_000
        ):
            self._restart_buffer()

        if self._origin_ts_us is None:
            self._origin_ts_us = timestamp_us
            # The first full window, but at least one hop after the last frame.
            first_ts_us = timestamp_us + -(-self._lead_samples * 1_000_000 // self._sample_rate)
            self._next_emit_ts_us = first_ts_us
            if self._last_emit_ts_us is not None:
                self._next_emit_ts_us = max(first_ts_us, self._last_emit_ts_us + self._hop_us)
            self._next_onset_ts_us = timestamp_us + -(
                -(self._window_samples // 2) * 1_000_000 // self._sample_rate
            )

        self._append_pcm(raw, frame_count)

        # Periodic frames and onsets share one horizon so their timestamps
        # never interleave across calls.
        horizon_ts_us = self._frame_ts_us(self._buf_len - self._lookahead_samples)
        frames: list[ExtractedFrame] = []
        assert self._next_emit_ts_us is not None
        while self._has_periodic_types and self._next_emit_ts_us <= horizon_ts_us:
            frames.append(self._compute_frame(self._next_emit_ts_us))
            self._last_emit_ts_us = self._next_emit_ts_us
            self._next_emit_ts_us += self._hop_us

        if "peak" in self._config.types:
            assert self._next_onset_ts_us is not None
            while self._next_onset_ts_us <= horizon_ts_us:
                onset_ts = self._next_onset_ts_us
                self._next_onset_ts_us += _ONSET_HOP_US
                peak = self._detect_onset(onset_ts)
                if peak is not None:
                    frames.append(ExtractedFrame(timestamp_us=onset_ts, peak=peak))
            frames.sort(key=lambda frame: frame.timestamp_us)
            self._frame_energies.clear()

        return frames

    def _append_pcm(self, raw: np.ndarray, frame_count: int) -> None:
        end = self._buf_len + frame_count
        if end > self._buffer.shape[1] and self._buf_len > self._max_window_samples:
            self._shift_buffer(self._buf_len - self._max_window_samples)
            end = self._buf_len + frame_count
        base_capacity = self._max_window_samples + _BUFFER_SLACK
        if end > self._buffer.shape[1]:
            self._resize_buffer(max(self._buffer.shape[1] * 2, end))
        elif self._buffer.shape[1] > 2 * max(end, base_capacity):
            # Give back the room a long chunk needed, so a copy of the extractor stays small.
            self._resize_buffer(max(end, base_capacity))
        start = self._buf_len
        frames = raw[: frame_count * self._channels].reshape(frame_count, self._channels)
        np.multiply(frames.T, _PCM16_SCALE, out=self._buffer[:, start:end])
        self._buf_len = end
        if self._stream_k_weight:
            energy = self._k_weight_energy(self._buffer[:, start:end])
            prefix = self._k_prefix[start + 1 : end + 1]
            energy.cumsum(dtype=np.float64, out=prefix)
            prefix += self._k_prefix[start]

    def _resize_buffer(self, capacity: int) -> None:
        resized = np.empty((self._channels, capacity), dtype=np.float32)
        resized[:, : self._buf_len] = self._buffer[:, : self._buf_len]
        self._buffer = resized
        if self._stream_k_weight:
            resized_prefix = np.empty(capacity + 1, dtype=np.float64)
            resized_prefix[: self._buf_len + 1] = self._k_prefix[: self._buf_len + 1]
            self._k_prefix = resized_prefix

    def _shift_buffer(self, drop: int) -> None:
        keep = self._buf_len - drop
        self._buffer[:, :keep] = self._buffer[:, drop : self._buf_len]
        if self._stream_k_weight:
            self._k_prefix[: keep + 1] = (
                self._k_prefix[drop : self._buf_len + 1] - self._k_prefix[drop]
            )
        self._dropped_frames += drop
        self._buf_len = keep

    def _frame_ts_us(self, buffer_index: int) -> int:
        """Return the timestamp of the buffer frame at `buffer_index`, rounded down."""
        assert self._origin_ts_us is not None
        offset = (self._dropped_frames + buffer_index) * 1_000_000
        return self._origin_ts_us + offset // self._sample_rate

    def _window_bounds(self, center_ts_us: int, n: int) -> tuple[int, int]:
        """Return the buffer index range of `n` frames centered on `center_ts_us`."""
        assert self._origin_ts_us is not None
        elapsed = (center_ts_us - self._origin_ts_us) * self._sample_rate
        center = (elapsed + 500_000) // 1_000_000 - self._dropped_frames
        start = center - n // 2
        return start, start + n

    def _window(self, center_ts_us: int, n: int, *, history: int = 0) -> np.ndarray:
        """Return `n` buffered frames centered on `center_ts_us`, after `history` earlier frames.

        Frames before the start of the buffered audio read as silence.
        """
        start, end = self._window_bounds(center_ts_us, n)
        start -= history
        window = self._buffer[:, max(start, 0) : min(end, self._buf_len)]
        if start < 0:
            silence = np.zeros((self._channels, -start), dtype=np.float32)
            window = np.concatenate((silence, window), axis=1)
        return window

    def _compute_frame(self, emit_ts: int) -> ExtractedFrame:
        """Compute a single frame from the windows centered on `emit_ts`."""
        loudness: int | None = None
        f_peak_freq: int | None = None
        f_peak_amp: int | None = None
        spectrum: np.ndarray | None = None
        pitch_midi_q88: int | None = None
        pitch_confidence: int | None = None
        types = self._config.types

        window = self._window(emit_ts, self._window_samples)
        tables = self._fft_tables
        power = self._power_spectrum(window) if self._has_power_types else None
        if power is not None and "peak" in types:
            self._frame_energies[emit_ts] = float(np.sum(power))

        if "loudness" in types:
            loudness = self._compute_loudness(emit_ts)

        if "f_peak" in types:
            assert power is not None
            f_peak_freq, f_peak_amp = self._compute_f_peak(power, tables)

        if "spectrum" in types:
            assert power is not None
            spectrum = self._compute_spectrum(power, tables)

        # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
        if "pitch" in types:
            mono = np.mean(window, axis=0, dtype=np.float32)
            magnitude = np.abs(np.fft.rfft(mono * tables.hann)).astype(np.float32)
            magnitude[0] = 0.0
            pitch_midi_q88, pitch_confidence = self._compute_pitch_yinfft(mono, magnitude)
            if pitch_midi_q88 is None:
                self._pitch_register = None
                self._pitch_last_ts_us = None
            else:
                pitch_midi_q88 = self._stabilize_pitch_octave(pitch_midi_q88, emit_ts)

        return ExtractedFrame(
            timestamp_us=emit_ts,
            loudness=loudness,
            f_peak_freq=f_peak_freq,
            f_peak_amp=f_peak_amp,
            spectrum=spectrum,
            pitch_midi_q88=pitch_midi_q88,
            pitch_confidence=pitch_confidence,
        )

    def _compute_loudness(self, emit_ts: int) -> int:
        """Return the mean square of the K-weighted window centered on `emit_ts` as uint16 dB."""
        n = self._loudness_samples
        if self._stream_k_weight:
            start, end = self._window_bounds(emit_ts, n)
            energy_sum = float(
                self._k_prefix[min(end, self._buf_len)] - self._k_prefix[max(start, 0)]
            )
            return _power_to_uint16_scalar((energy_sum / (n * self._channels)) * _K_WEIGHT_GAIN)
        segment = self._window(emit_ts, n, history=_K_WEIGHT_SETTLE_SAMPLES)
        size = 1 << (segment.shape[1] - 1).bit_length()
        response = self._k_responses.get(size)
        if response is None:
            freqs = np.fft.rfftfreq(size, d=1.0 / self._sample_rate)
            response = _k_weight_response(freqs)
            self._k_responses[size] = response
        # Filtering by FFT wraps around, which only mixes in the filter's decayed tail.
        filtered = np.fft.irfft(np.fft.rfft(segment, n=size, axis=1) * response, n=size, axis=1)
        window = filtered[:, _K_WEIGHT_SETTLE_SAMPLES : _K_WEIGHT_SETTLE_SAMPLES + n]
        mean_square = float(np.mean(np.square(window, dtype=np.float64)))
        return _power_to_uint16_scalar(mean_square * _K_WEIGHT_GAIN)

    def _k_weight_energy(self, samples: np.ndarray) -> np.ndarray:
        """K-weight new 48 kHz samples and return their energy per frame, summed over channels."""
        h_psi_t, phi_t, a_t, s_prop = _k_weight_block_tables()
        m = _K_WEIGHT_BLOCK_SAMPLES
        d = _K_WEIGHT_STATE_DIM
        g = _K_WEIGHT_GROUP_BLOCKS
        ch = self._channels
        state = self._k_state
        n_blocks, rest = divmod(samples.shape[1], m)
        full = n_blocks * m
        energy = np.empty(samples.shape[1], dtype=np.float32)
        if n_blocks:
            # Zero-state outputs and end-state inputs of every full block.
            rows = samples[:, :full].reshape(ch * n_blocks, m)
            blocks = np.empty((ch * n_blocks, m + d), dtype=np.float32)
            for start in range(0, ch * n_blocks, _K_WEIGHT_BLAS_ROWS):
                stop = start + _K_WEIGHT_BLAS_ROWS
                np.matmul(rows[start:stop], h_psi_t, out=blocks[start:stop])
            states = np.empty((ch, n_blocks + 1, d), dtype=np.float32)
            states[:, 0] = state
            states[:, 1:] = blocks[:, m:].reshape(ch, n_blocks, d)
            for offset in range(0, n_blocks, g):
                count = min(g, n_blocks - offset)
                width = (count + 1) * d
                group = states[:, offset : offset + count + 1]
                group[...] = (group.reshape(ch, width) @ s_prop[:width, :width]).reshape(
                    ch, count + 1, d
                )
            state = states[:, -1].copy()
            y = states[:, :-1].reshape(ch * n_blocks, d) @ phi_t
            y += blocks[:, :m]
            np.square(y, out=y)
            y.reshape(ch, full).sum(axis=0, out=energy[:full])
        if rest:
            tail = samples[:, full:]
            y_tail = tail @ h_psi_t[:rest, :rest] + state @ phi_t[:, :rest]
            state = state @ a_t[rest] + tail @ h_psi_t[m - rest : m, m:]
            np.square(y_tail, out=y_tail)
            y_tail.sum(axis=0, out=energy[full:])
        self._k_state = state
        return energy

    def _compute_f_peak(self, power: np.ndarray, tables: _FftTables) -> tuple[int, int]:
        """Return (freq_hz, amp_db_q16) for the dominant A-weighted FFT bin."""
        weighted = power * tables.a_gain
        idx = int(weighted.argmax())
        if weighted[idx] <= 0.0:
            return 0, 0
        # The A-weighting slope can pick the bin next to a bass peak, so step onto the peak.
        peak_power = float(power[idx])
        left = float(power[idx - 1]) if idx > 0 else 0.0
        right = float(power[idx + 1]) if idx < power.size - 1 else 0.0
        if left > peak_power or right > peak_power:
            if left > right:
                idx -= 1
                peak_power = left
            else:
                idx += 1
                peak_power = right
        peak_hz = float(tables.freqs[idx])
        if 0 < idx < power.size - 1:
            # Parabolic interpolation on log power for the sub-bin frequency and level.
            a = math.log(max(float(power[idx - 1]), 1e-30))
            b = math.log(max(peak_power, 1e-30))
            c = math.log(max(float(power[idx + 1]), 1e-30))
            denom = a - 2.0 * b + c
            if denom < 0.0:
                delta = min(max(0.5 * (a - c) / denom, -0.5), 0.5)
                peak_hz += delta * float(tables.freqs[1])
                peak_power = min(
                    math.exp(b - 0.25 * (a - c) * delta),
                    peak_power * _HANN_MAX_SCALLOPING_GAIN,
                )
        freq = round(peak_hz)
        if freq <= 0:
            return 0, 0
        weighted_power = peak_power * _a_weight_power_gain(peak_hz)
        return min(freq, 65535), _power_to_uint16_scalar(weighted_power * tables.enbw)

    # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
    def _compute_pitch_yinfft(
        self, mono: np.ndarray, magnitude: np.ndarray
    ) -> tuple[int | None, int | None]:
        """Return (midi_q88, confidence_uint8) via FFT-accelerated YIN.

        Derives the YIN difference function from the autocorrelation of
        the (Hanning-windowed, unweighted) magnitude spectrum via
        `irfft`. The first cumulative-mean-normalized-difference dip
        below `_PITCH_YIN_THRESHOLD` is the period, refined sub-sample
        by parabolic interpolation.

        Uses the unweighted magnitude (NOT A-weighted) on purpose: A-
        weighting attenuates the fundamental of any note below ~500 Hz
        by 3-10 dB while boosting the 1-4 kHz band, which biases the
        ACF toward harmonics and produces octave-up errors on
        mid-vocal-range pitches.

        Returns `(None, None)` below the voicing floor or when no
        confident period is found. `midi_q88` is a uint16 8.8 fixed-
        point MIDI note; `confidence_uint8` is 0-255.
        """
        n = mono.size
        # `irfft` requires `magnitude.size == n // 2 + 1` for a length-`n`
        # result; otherwise its zero-pad/truncate behaviour gives nonsense.
        if n < 64 or magnitude.size != n // 2 + 1:
            return None, None

        # DC-remove before the RMS voicing check: a small DC bias (e.g.
        # 0.01 amplitude → -40 dBFS) would otherwise pass the floor and,
        # combined with the zeroed magnitude bin 0, produce a
        # confident ghost pitch from a constant signal.
        mono_dc_removed = mono - np.mean(mono, dtype=np.float64)
        rms = float(np.sqrt(np.mean(np.square(mono_dc_removed, dtype=np.float64))))
        if rms <= 0.0 or 20.0 * np.log10(rms) < _PITCH_RMS_FLOOR_DB:
            return None, None

        sr = float(self._sample_rate)
        tau_min = max(2, int(sr / _PITCH_F_MAX))
        tau_max = min(n // 2, int(sr / _PITCH_F_MIN))
        if tau_max <= tau_min + 1:
            return None, None

        # YIN difference via the windowed signal's autocorrelation
        # (Wiener-Khinchin on |X|²).
        power = np.square(magnitude.astype(np.float64))
        acf = np.fft.irfft(power, n=n)
        # Second silence gate: if the windowed signal has near-zero
        # energy (`acf[0]` ≈ 0), every `d_prime` collapses and the
        # search would otherwise pick `tau_min` with confidence 1.
        if acf[0] <= 1e-12:
            return None, None
        diff = 2.0 * (acf[0] - acf[: tau_max + 1])
        np.maximum(diff, 0.0, out=diff)

        d_prime = np.ones(tau_max + 1, dtype=np.float64)
        csum = np.cumsum(diff[1:])
        d_prime[1:] = diff[1:] * np.arange(1, tau_max + 1) / np.maximum(csum, 1e-12)

        selected = -1
        for tau in range(tau_min, tau_max):
            if d_prime[tau] < _PITCH_YIN_THRESHOLD and d_prime[tau] <= d_prime[tau + 1]:
                selected = tau
                break
        if selected == -1:
            selected = tau_min + int(np.argmin(d_prime[tau_min : tau_max + 1]))
        if d_prime[selected] > _PITCH_UNVOICED_DPRIME:
            return None, None

        # Parabolic interpolation around the chosen tau for sub-sample
        # precision. Clip the vertex offset to ±0.5 — a near-zero denom
        # can otherwise fling tau outside `[selected-1, selected+1]`.
        tau_refined = float(selected)
        if 0 < selected < tau_max:
            a = d_prime[selected - 1]
            b = d_prime[selected]
            c = d_prime[selected + 1]
            denom = 2.0 * (a - 2.0 * b + c)
            if abs(denom) > 1e-12:
                offset = float(np.clip((a - c) / denom, -0.5, 0.5))
                tau_refined = selected + offset
        if tau_refined <= 0.0:
            return None, None

        freq = sr / tau_refined
        midi = 69.0 + 12.0 * float(np.log2(freq / 440.0))
        if midi < 0.0 or midi >= 128.0:
            return None, None
        midi_q88 = int(np.clip(midi * 256.0, 0, 65535))
        # Spread `d_prime ∈ [0, _PITCH_UNVOICED_DPRIME]` across the full
        # 0-255 confidence range — the gate caps `d_prime[selected]`, so
        # `(1 - d_prime)` alone would crowd output into a narrow upper
        # band (~166-255 with the default 0.35 gate).
        confidence_value = 1.0 - d_prime[selected] / _PITCH_UNVOICED_DPRIME
        confidence_uint8 = int(np.clip(confidence_value * 255.0, 0, 255))
        return midi_q88, confidence_uint8

    # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
    def _stabilize_pitch_octave(self, midi_q88: int, emit_ts: int) -> int:
        """Snap a raw pitch to the octave nearest the running register.

        Tracks an EMA of recent *raw* (pre-snap) notes. When a raw note sits
        closer to the register an octave (or two) away, it is shifted there —
        suppressing the octave flips that frame-independent estimation produces
        on steady notes. Following the raw note (not the snapped one) lets the
        register climb to a sustained octave leap within a few frames, so real
        melodic leaps survive while one-frame flips are absorbed. The register
        is reset by any unvoiced frame (handled by the caller) or a long gap.
        """
        midi = midi_q88 / 256.0
        register = self._pitch_register
        last_ts = self._pitch_last_ts_us
        stale = last_ts is not None and emit_ts - last_ts > _PITCH_REGISTER_GAP_US
        if register is None or stale:
            emit = midi
        else:
            emit = midi
            best_distance = abs(midi - register)
            for shift in (-24.0, -12.0, 12.0, 24.0):
                candidate = midi + shift
                if 0.0 <= candidate < 128.0 and abs(candidate - register) < best_distance:
                    emit, best_distance = candidate, abs(candidate - register)
            if best_distance > _PITCH_SNAP_MAX_SEMITONES:
                emit = midi

        if register is None or stale:
            self._pitch_register = midi
        else:
            a = _PITCH_REGISTER_ALPHA
            self._pitch_register = a * midi + (1.0 - a) * register
        self._pitch_last_ts_us = emit_ts
        return int(np.clip(emit * 256.0, 0, 65535))

    def _detect_onset(self, timestamp_us: int) -> int | None:
        """Return a peak strength when the energy rises past its recent average, else None."""
        energy = self._frame_energies.get(timestamp_us)
        if energy is None:
            window = self._window(timestamp_us, self._window_samples)
            np.multiply(window, window, out=self._fft_win_buf)
            energy = float((self._fft_win_buf @ self._onset_weights).sum())
        history = self._onset_history
        while history and history[0][0] < timestamp_us - _ONSET_BASELINE_US:
            history.popleft()
        baseline = sum(e for _, e in history) / len(history) if history else None
        history.append((timestamp_us, energy))
        if baseline is None:
            return None
        if (
            self._last_peak_ts_us is not None
            and timestamp_us - self._last_peak_ts_us < _ONSET_MIN_GAP_US
        ):
            return None
        ratio = energy / max(baseline, 1e-12)
        if ratio <= _ONSET_THRESHOLD_RATIO:
            return None
        self._last_peak_ts_us = timestamp_us
        excess = ratio - _ONSET_THRESHOLD_RATIO
        if excess >= 6.0:
            return 255
        return max(1, int((excess / 6.0) * 255.0))

    def _power_spectrum(self, window: np.ndarray) -> np.ndarray:
        """Return the power per FFT bin of a Hann-windowed frame, averaged over channels."""
        np.multiply(window, self._fft_tables.hann, out=self._fft_win_buf)
        spectrum = np.fft.rfft(self._fft_win_buf, axis=1)
        power = np.square(spectrum.real) + np.square(spectrum.imag)
        result: np.ndarray = power.sum(axis=0) * self._channel_bin_scale
        return result

    def _compute_spectrum(self, power: np.ndarray, tables: _FftTables) -> np.ndarray:
        """Sum the power in each display bin, splitting FFT bins by overlap in Hz."""
        assert self._spectrum_edges is not None
        np.add.accumulate(power, out=self._spec_cum[1:])
        at_edges = np.interp(self._spectrum_edges, tables.bin_edges, self._spec_cum)
        return _power_to_uint16(at_edges[1:] - at_edges[:-1])

    def _frequency_bin_edges(
        self, *, n_bins: int, f_min: int, f_max: int, scale: Literal["lin", "log", "mel"]
    ) -> np.ndarray:
        if scale == "lin":
            return np.linspace(float(f_min), float(f_max), n_bins + 1, dtype=np.float32)
        if scale == "log":
            safe_min = max(f_min, 1)
            return np.logspace(
                np.log10(float(safe_min)),
                np.log10(float(f_max)),
                n_bins + 1,
                dtype=np.float32,
            )

        mel_edges = np.linspace(
            _hz_to_mel(np.array([float(f_min)], dtype=np.float32))[0],
            _hz_to_mel(np.array([float(f_max)], dtype=np.float32))[0],
            n_bins + 1,
            dtype=np.float32,
        )
        return _mel_to_hz(mel_edges).astype(np.float32)
