"""Tests for visualizer feature extraction and packing."""

from __future__ import annotations

import itertools
import math
import struct

import numpy as np
import pytest

from aiosendspin.models.types import BinaryMessageType
from aiosendspin.models.visualizer import (
    StreamStartVisualizer,
    VisualizerSpectrum,
)
from aiosendspin.server.roles.visualizer.features import (
    VisualizerFeatureExtractor,
    _power_to_uint16,
)
from aiosendspin.server.roles.visualizer.packing import pack_visualizer_frame
from tests.server.roles.visualizer.conftest import sine_pcm_16bit

_SAMPLE_RATE = 48_000
# Middle of the first 2048-sample window at 48 kHz, rounded up.
_FIRST_FRAME_OFFSET_US = 21_334


def _to_db(value: int) -> float:
    return value * 60.0 / 65535.0 - 60.0


def _tone(hz: float, duration_s: float, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(_SAMPLE_RATE * duration_s)) / _SAMPLE_RATE
    return amplitude * np.sin(2.0 * np.pi * hz * t)


def _feed(
    extractor: VisualizerFeatureExtractor,
    samples: np.ndarray,
    start_ts_us: int = 0,
    chunk_frames: int = 1_200,
) -> list:
    """Feed mono or (frames, channels) float samples in chunks and return all frames."""
    if samples.ndim == 1:
        samples = np.stack([samples, samples], axis=1)
    pcm = (np.clip(samples, -1.0, 32767 / 32768) * 32768).astype("<i2")
    frames: list = []
    for start in range(0, pcm.shape[0], chunk_frames):
        ts = start_ts_us + start * 1_000_000 // _SAMPLE_RATE
        frames.extend(extractor.process_chunk(pcm[start : start + chunk_frames].tobytes(), ts))
    return frames


def _extractor(
    types: tuple[str, ...], rate_max: int = 60, spectrum: VisualizerSpectrum | None = None
) -> VisualizerFeatureExtractor:
    config = StreamStartVisualizer(types=types, rate_max=rate_max, spectrum=spectrum)
    return VisualizerFeatureExtractor(sample_rate=_SAMPLE_RATE, channels=2, config=config)


def _dual_sine_pcm_16bit(
    *,
    sample_rate: int,
    channels: int,
    hz_a: float,
    hz_b: float,
    duration_s: float,
) -> bytes:
    sample_count = int(sample_rate * duration_s)
    frame_bytes = bytearray()
    for i in range(sample_count):
        v_a = math.sin((2.0 * math.pi * hz_a * i) / sample_rate)
        v_b = math.sin((2.0 * math.pi * hz_b * i) / sample_rate)
        value = int(32767 * np.clip(0.5 * (v_a + v_b), -1.0, 1.0))
        packed = struct.pack("<h", value)
        for _ in range(channels):
            frame_bytes.extend(packed)
    return bytes(frame_bytes)


def _spectrum_config(rate_max: int = 60, n_bins: int = 12) -> StreamStartVisualizer:
    return StreamStartVisualizer(
        types=("loudness", "f_peak", "spectrum"),
        rate_max=rate_max,
        spectrum=VisualizerSpectrum(
            n_disp_bins=n_bins,
            scale="lin",
            f_min=20,
            f_max=16_000,
        ),
    )


def test_extractor_produces_loudness_peak_and_spectrum() -> None:
    """Extractor returns non-empty features for a sine wave."""
    config = _spectrum_config()
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)
    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.05)

    frames = extractor.process_chunk(pcm, 1_000_000)

    assert frames, "first chunk should produce at least one frame"
    frame = frames[0]
    # The first frame is the first full window, stamped at its middle.
    assert frame.timestamp_us == 1_000_000 + _FIRST_FRAME_OFFSET_US
    assert frame.loudness is not None
    assert frame.loudness > 0
    assert frame.f_peak_freq is not None
    assert abs(frame.f_peak_freq - 1000) < 300
    assert frame.f_peak_amp is not None
    assert frame.f_peak_amp > 0
    assert frame.spectrum is not None
    assert frame.spectrum.shape == (12,)
    assert frame.spectrum.dtype == np.uint16


def test_pack_visualizer_frame_layout_loudness() -> None:
    """[16][ts:8][uint16] = 11 bytes."""
    payload = struct.pack(">H", 0x7FFF)
    packed = pack_visualizer_frame(BinaryMessageType.VISUALIZATION_LOUDNESS, 1_234_000, payload)
    assert packed[0] == 16
    assert struct.unpack(">q", packed[1:9])[0] == 1_234_000
    assert struct.unpack(">H", packed[9:11])[0] == 0x7FFF
    assert len(packed) == 11


def test_pack_visualizer_frame_layout_spectrum() -> None:
    """[19][ts:8][uint16 * n_bins]."""
    bins = np.arange(8, dtype=np.uint16) * 100
    payload = bins.astype(">u2", copy=False).tobytes()
    packed = pack_visualizer_frame(BinaryMessageType.VISUALIZATION_SPECTRUM, 42, payload)
    assert packed[0] == 19
    assert struct.unpack(">q", packed[1:9])[0] == 42
    assert len(packed) == 1 + 8 + 16


def test_peak_frequency_uses_compensated_magnitude() -> None:
    """A-weighting should prefer perceptually louder mids over deep bass."""
    config = StreamStartVisualizer(
        types=("f_peak",),
        rate_max=30,
        spectrum=None,
    )
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)
    pcm = _dual_sine_pcm_16bit(
        sample_rate=48_000,
        channels=2,
        hz_a=80.0,
        hz_b=2_000.0,
        duration_s=0.05,
    )

    frames = extractor.process_chunk(pcm, 2_000_000)

    assert frames
    frame = frames[0]
    assert frame.f_peak_freq is not None
    assert abs(frame.f_peak_freq - 2_000) < 400


def test_db_mapping_is_linear_near_floor() -> None:
    """A power at -57 dB encodes at 5% of full scale."""
    encoded = _power_to_uint16(np.array([10.0 ** (-57.0 / 10.0)]))

    assert abs(int(encoded[0]) - round(0.05 * 65535)) <= 1


def test_spectrum_bins_span_requested_range_above_nyquist() -> None:
    """With f_max above Nyquist, bins keep the requested spacing and the top bins stay empty."""
    extractor = _extractor(
        ("spectrum",),
        spectrum=VisualizerSpectrum(n_disp_bins=2, scale="lin", f_min=0, f_max=48_000),
    )
    tables = extractor._fft_tables  # noqa: SLF001
    power = np.zeros(tables.freqs.size)
    power[int(np.argmin(np.abs(tables.freqs - 16_000.0)))] = 0.5

    binned = extractor._compute_spectrum(power, tables)  # noqa: SLF001

    assert binned[0] > 0
    assert binned[1] == 0


def test_spectrum_collects_the_whole_dc_and_nyquist_bins() -> None:
    """A display bin from 0 Hz to Nyquist holds all the power of the first and last FFT bins."""
    extractor = _extractor(
        ("spectrum",),
        spectrum=VisualizerSpectrum(n_disp_bins=1, scale="lin", f_min=0, f_max=24_000),
    )
    tables = extractor._fft_tables  # noqa: SLF001

    for edge in (0, -1):
        power = np.zeros(tables.freqs.size)
        power[edge] = 1.0
        assert extractor._compute_spectrum(power, tables)[0] == 65535  # noqa: SLF001


def test_full_scale_sine_reads_minus_3_db() -> None:
    """A full-scale 1 kHz sine reads about -3 dB as loudness and as f_peak amplitude."""
    extractor = _extractor(("loudness", "f_peak"))

    frame = _feed(extractor, _tone(1000.0, 0.2))[-1]

    assert frame.loudness is not None
    assert frame.f_peak_amp is not None
    assert abs(_to_db(frame.loudness) + 3.01) < 0.1
    assert abs(_to_db(frame.f_peak_amp) + 3.01) < 0.2


@pytest.mark.parametrize(("hz", "a_weighting_db"), [(35.15625, -37.18), (50.0, -30.27)])
def test_f_peak_reads_a_bass_tone_at_its_frequency_and_a_weighted_level(
    hz: float, a_weighting_db: float
) -> None:
    """Every frame of a full-scale bass sine reads its frequency at -3 dB plus its A-weighting."""
    frames = _feed(_extractor(("f_peak",)), _tone(hz, 0.3))[2:]

    for frame in frames:
        assert abs(frame.f_peak_freq - hz) <= 1
        assert abs(_to_db(frame.f_peak_amp) - (a_weighting_db - 3.01)) < 0.6


def test_f_peak_stays_at_the_a_weighted_peak_of_a_falling_spectrum() -> None:
    """With power falling as 1/f, f_peak reads the A-weighted peak bin, not the lowest bin."""
    extractor = _extractor(("f_peak",))
    tables = extractor._fft_tables  # noqa: SLF001
    power = np.zeros(tables.freqs.size)
    power[1:] = 1e-2 * tables.freqs[1] / tables.freqs[1:]
    power[0] = 2.0 * power[1]
    a_weighted_peak_hz = tables.freqs[int(np.argmax(power * tables.a_gain))]

    freq, _ = extractor._compute_f_peak(power, tables)  # noqa: SLF001

    assert abs(freq - a_weighted_peak_hz) <= tables.freqs[1]


def test_loudness_is_k_weighted() -> None:
    """K-weighting and its -0.691 dB offset lower a full-scale 100 Hz sine to about -4.8 dB."""
    extractor = _extractor(("loudness",))

    frames = _feed(extractor, _tone(100.0, 0.3))[-6:]

    # A 40 ms window holds a partial cycle of 100 Hz, so single frames ripple around the level.
    assert abs(np.mean([_to_db(f.loudness) for f in frames]) + 4.83) < 0.1


def test_loudness_is_k_weighted_at_other_sample_rates() -> None:
    """At 44.1 kHz loudness also lowers a full-scale 100 Hz sine to about -4.8 dB."""
    config = StreamStartVisualizer(types=("loudness",), rate_max=60)
    extractor = VisualizerFeatureExtractor(sample_rate=44_100, channels=2, config=config)
    pcm = sine_pcm_16bit(sample_rate=44_100, channels=2, hz=100.0, duration_s=0.3)

    frames = extractor.process_chunk(pcm, 0)[-6:]

    assert abs(np.mean([_to_db(f.loudness) for f in frames]) + 4.83) < 0.1


def test_values_do_not_depend_on_chunk_length() -> None:
    """Chunks of any length read the same loudness and peak as 25 ms chunks."""
    rng = np.random.default_rng(0)
    samples = np.concatenate([rng.normal(0.0, 0.3, (100_000, 2)), np.zeros((4_800, 2))])
    types = ("loudness", "f_peak")

    whole = {f.timestamp_us: f for f in _feed(_extractor(types), samples)}
    for chunk_frames in (37, 4_800, 50_000):
        frames = _feed(_extractor(types), samples, chunk_frames=chunk_frames)
        assert len(frames) == len(whole)
        for f in frames:
            ref = whole[f.timestamp_us]
            assert abs(f.loudness - ref.loudness) <= 1
            assert (f.f_peak_freq, f.f_peak_amp) == (ref.f_peak_freq, ref.f_peak_amp)


def test_block_product_calls_stay_small(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 500 ms chunk filters in block product calls of at most 4 rows."""
    calls: list[int] = []
    matmul = np.matmul

    def spy(a: np.ndarray, b: np.ndarray, **kwargs: np.ndarray) -> np.ndarray:
        calls.append(a.shape[0])
        return matmul(a, b, **kwargs)

    monkeypatch.setattr(np, "matmul", spy)
    _feed(_extractor(("loudness",)), _tone(1_000.0, 0.5), chunk_frames=24_000)
    assert calls
    assert max(calls) <= 4


def test_spectrum_bin_sums_unweighted_power() -> None:
    """A display bin around a full-scale 100 Hz sine holds all of its power, about -3 dB."""
    extractor = _extractor(
        ("spectrum",),
        spectrum=VisualizerSpectrum(n_disp_bins=1, scale="lin", f_min=50, f_max=150),
    )

    frame = _feed(extractor, _tone(100.0, 0.2))[-1]

    assert frame.spectrum is not None
    assert abs(_to_db(int(frame.spectrum[0])) + 3.01) < 0.1


def test_display_bins_narrower_than_fft_bins_share_its_power() -> None:
    """1 Hz display bins next to a tone split the power of the FFT bins they overlap."""
    extractor = _extractor(
        ("spectrum",),
        spectrum=VisualizerSpectrum(n_disp_bins=10, scale="lin", f_min=990, f_max=1000),
    )

    whole = _extractor(
        ("spectrum",),
        spectrum=VisualizerSpectrum(n_disp_bins=1, scale="lin", f_min=990, f_max=1000),
    )

    frame = _feed(extractor, _tone(1000.0, 0.2))[-1]
    whole_frame = _feed(whole, _tone(1000.0, 0.2))[-1]

    assert frame.spectrum is not None
    assert whole_frame.spectrum is not None
    shares = 10.0 ** (np.array([_to_db(int(v)) for v in frame.spectrum]) / 10.0)
    assert abs(10.0 * np.log10(shares.sum()) - _to_db(int(whole_frame.spectrum[0]))) < 0.1
    # 990 to 996 Hz lies inside one FFT bin, so those display bins get equal shares.
    assert frame.spectrum[0] > 0
    assert len(set(frame.spectrum[:6])) == 1


def test_channels_are_averaged_by_power() -> None:
    """Stereo channels in antiphase read as loud as one channel in every value, not as silence."""
    extractor = _extractor(
        ("loudness", "f_peak", "spectrum", "peak"),
        spectrum=VisualizerSpectrum(n_disp_bins=1, scale="lin", f_min=500, f_max=1500),
    )
    # Half scale avoids clipping, so the channels cancel exactly when their samples are averaged.
    tone = np.concatenate([np.zeros(_SAMPLE_RATE // 2), _tone(1000.0, 0.2, amplitude=0.5)])

    frames = _feed(extractor, np.stack([tone, -tone], axis=1))
    frame = next(f for f in reversed(frames) if f.loudness is not None)

    assert frame.loudness is not None
    assert frame.f_peak_amp is not None
    assert frame.spectrum is not None
    assert abs(_to_db(frame.loudness) + 9.03) < 0.1
    assert abs(_to_db(frame.f_peak_amp) + 9.03) < 0.2
    assert abs(_to_db(int(frame.spectrum[0])) + 9.03) < 0.1
    assert any(f.peak for f in frames)


def test_loudness_counts_a_burst_equally_wherever_it_falls() -> None:
    """A 5 ms burst reads the same peak loudness at any position between two frames."""
    levels = []
    for offset_us in range(0, 34_000, 3_000):
        extractor = _extractor(("loudness",), rate_max=30)
        samples = np.zeros(_SAMPLE_RATE // 2)
        start = (200_000 + offset_us) * _SAMPLE_RATE // 1_000_000
        samples[start : start + 240] = _tone(1000.0, 0.005)
        levels.append(max(_to_db(f.loudness) for f in _feed(extractor, samples)))

    assert max(levels) - min(levels) < 0.3, levels


def test_frame_is_stamped_at_its_window_middle() -> None:
    """The frames that read a 10 ms burst at its full level are centered on the burst."""
    extractor = _extractor(("loudness",))
    samples = np.zeros(_SAMPLE_RATE)
    samples[24_000:24_480] = _tone(1000.0, 0.01)

    frames = _feed(extractor, samples)

    top = max(frame.loudness for frame in frames)
    loudest = [frame.timestamp_us for frame in frames if frame.loudness == top]
    assert abs((loudest[0] + loudest[-1]) / 2 - 505_000) <= 16_667 // 2


def test_loudness_window_spans_one_hop_at_low_rate_max() -> None:
    """At rate_max 5 loudness covers 200 ms, so a 20 ms full-scale burst reads 10 dB under -3 dB."""
    samples = np.zeros(2 * _SAMPLE_RATE)
    samples[24_000:24_960] = _tone(1000.0, 0.02)

    frames = _feed(_extractor(("loudness",), 5), samples)

    assert abs(_to_db(max(f.loudness for f in frames)) + 13.0) < 0.5


# ---------------------------------------------------------------------------
# Hop scheduling: rate_max drives multi-frame emission
# ---------------------------------------------------------------------------


def _feed_steady_chunks(
    extractor: VisualizerFeatureExtractor,
    *,
    sample_rate: int,
    channels: int,
    hz: float,
    chunks: int,
    chunk_duration_s: float = 0.025,
    start_ts_us: int = 0,
) -> list:
    """Feed `chunks` back-to-back 25 ms chunks; return concatenated frames."""
    frames: list = []
    chunk_duration_us = int(chunk_duration_s * 1_000_000)
    for i in range(chunks):
        pcm = sine_pcm_16bit(
            sample_rate=sample_rate, channels=channels, hz=hz, duration_s=chunk_duration_s
        )
        ts = start_ts_us + i * chunk_duration_us
        frames.extend(extractor.process_chunk(pcm, ts))
    return frames


def test_hop_matches_rate_max_60_over_one_second() -> None:
    """rate_max=60 should yield ~60 frames over 1 s of audio."""
    config = _spectrum_config(rate_max=60)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)
    # 40 chunks x 25 ms = 1 s. Expect 60 ± a few frames (quantization slack).
    assert 55 <= len(frames) <= 62
    # Steady-state timestamps spaced ~16_666 µs apart.
    diffs = [frames[i + 1].timestamp_us - frames[i].timestamp_us for i in range(1, len(frames) - 1)]
    assert all(15_000 <= d <= 18_000 for d in diffs), diffs


def test_hop_matches_rate_max_30_over_one_second() -> None:
    """rate_max=30 yields ~30 frames over 1 s."""
    config = _spectrum_config(rate_max=30)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)
    assert 28 <= len(frames) <= 32


def test_hop_never_exceeds_rate_max() -> None:
    """Consecutive frames are at least 1/rate_max apart when the hop does not divide 1 s."""
    config = _spectrum_config(rate_max=30)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)

    gaps = [b.timestamp_us - a.timestamp_us for a, b in itertools.pairwise(frames)]
    assert min(gaps) * 30 >= 1_000_000, gaps


def test_one_frame_per_chunk_with_rate_max_equal_chunk_rate() -> None:
    """At rate_max=40 (chunk cadence) every chunk after the first yields exactly one frame."""
    config = _spectrum_config(rate_max=40)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)
    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.025)

    counts = [len(extractor.process_chunk(pcm, i * 25_000)) for i in range(10)]

    # The first 25 ms chunk is shorter than one window.
    assert counts == [0] + [1] * 9


def test_high_rate_max_caps_at_window_resolution() -> None:
    """rate_max much higher than chunk rate still emits each hop, bounded by buffer."""
    config = _spectrum_config(rate_max=120)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)
    # 120 fps x 1 s = 120 expected.
    assert 110 <= len(frames) <= 125


def test_reset_clears_emit_cursor_and_buffer() -> None:
    """reset() returns extractor to a pristine state."""
    config = _spectrum_config(rate_max=60)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=5)
    extractor.reset()

    # After reset, the first frame is the first full window of the next chunk again.
    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.05)
    frames = extractor.process_chunk(pcm, 9_000_000)
    assert frames[0].timestamp_us == 9_000_000 + _FIRST_FRAME_OFFSET_US


@pytest.mark.parametrize("next_ts_us", [10_000_000, 30_000_000])
def test_buffers_shrink_after_a_long_chunk(next_ts_us: int) -> None:
    """The room a 10 s chunk needed is given back with the next chunk, also after a jump."""
    extractor = _extractor(("loudness", "f_peak"))
    capacity = extractor._buffer.shape[1]  # noqa: SLF001

    _feed(extractor, np.zeros((480_000, 2)), chunk_frames=480_000)
    _feed(extractor, np.zeros((1_200, 2)), start_ts_us=next_ts_us)

    assert extractor._buffer.shape[1] == capacity  # noqa: SLF001
    assert extractor._k_prefix.size == capacity + 1  # noqa: SLF001


def test_reset_lets_frames_restart_at_earlier_timestamps() -> None:
    """After reset() the first frame follows the new chunk, even before earlier frames."""
    config = _spectrum_config(rate_max=30)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    _feed_steady_chunks(
        extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=5, start_ts_us=9_000_000
    )
    extractor.reset()

    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.05)
    frames = extractor.process_chunk(pcm, 1_000_000)
    assert frames[0].timestamp_us == 1_000_000 + _FIRST_FRAME_OFFSET_US


# ---------------------------------------------------------------------------
# Steady-state stability (Problem 2: spectrum flicker)
# ---------------------------------------------------------------------------


def test_spectrum_stable_on_constant_tone() -> None:
    """A pure sine over 1 s should produce a low-variance spectrum bin."""
    config = _spectrum_config(rate_max=60)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)
    spectra = np.stack([f.spectrum for f in frames if f.spectrum is not None])
    loudest_idx = int(np.argmax(spectra.mean(axis=0)))
    column = spectra[:, loudest_idx].astype(np.float64)
    mean = column.mean()
    std = column.std()
    assert mean > 1000, f"loudest bin should be well above floor (mean={mean})"
    # Coefficient of variation below 5% — far tighter than per-chunk FFT yields.
    assert std / mean < 0.05, f"loudest bin too jittery: mean={mean}, std={std}"


def test_f_peak_stable_on_constant_tone() -> None:
    """Reported f_peak frequency stays within ±5 Hz across steady-state frames."""
    config = StreamStartVisualizer(
        types=("f_peak",),
        rate_max=60,
        spectrum=None,
    )
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)

    frames = _feed_steady_chunks(extractor, sample_rate=48_000, channels=2, hz=1000.0, chunks=40)
    freqs = np.array([f.f_peak_freq for f in frames if f.f_peak_freq is not None])
    assert freqs.size > 5
    # All frames should sit within a ±5 Hz envelope of the median peak.
    median = float(np.median(freqs))
    assert (np.abs(freqs - median) <= 5).all(), f"f_peak jitter: {freqs.tolist()}"
    # And the median itself should be near the true 1 kHz tone.
    assert abs(median - 1000.0) < 30.0


def test_frames_are_not_smoothed_across_windows() -> None:
    """After silence, the first frame whose window is all tone already reads the steady level."""
    extractor = _extractor(
        ("loudness", "spectrum"),
        spectrum=VisualizerSpectrum(n_disp_bins=8, scale="lin", f_min=20, f_max=16_000),
    )
    tone_start_us = 500_000

    frames = _feed(extractor, np.concatenate([np.zeros(_SAMPLE_RATE // 2), _tone(1000.0, 0.5)]))

    in_tone = [f for f in frames if f.timestamp_us - _FIRST_FRAME_OFFSET_US >= tone_start_us]
    in_silence = [f for f in frames if f.timestamp_us + _FIRST_FRAME_OFFSET_US <= tone_start_us]
    assert len(in_tone) > 5
    # The K-weighting filter still rings briefly from the tone's start, so allow 0.1 dB.
    assert all(abs(_to_db(f.loudness) - _to_db(in_tone[-1].loudness)) < 0.1 for f in in_tone)
    assert all(np.array_equal(f.spectrum, in_tone[-1].spectrum) for f in in_tone)
    assert all(f.loudness == 0 for f in in_silence)


def test_peak_detected_promptly_with_low_rate_max() -> None:
    """A transient between two periodic frames still yields a timely `peak`."""
    config = StreamStartVisualizer(types=("peak",), rate_max=1)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)
    silence = bytes(1_200 * 2 * 2)
    burst = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.025)

    frames = []
    for i in range(44):
        pcm = burst if i == 20 else silence
        frames.extend(extractor.process_chunk(pcm, i * 25_000))

    peak_ts = [f.timestamp_us for f in frames if f.peak is not None]
    assert peak_ts, "no peak detected"
    # Onsets are stamped at the middle of their window, which can start up to half a window early.
    assert 500_000 - _FIRST_FRAME_OFFSET_US < peak_ts[0] <= 525_000


def test_peak_checks_start_before_a_long_loudness_window_fills() -> None:
    """A 1 s loudness window at rate_max 1 does not hide a burst 300 ms into the stream."""
    extractor = _extractor(("loudness", "peak"), rate_max=1)
    samples = np.zeros(_SAMPLE_RATE * 2)
    samples[14_400:15_600] = _tone(1000.0, 0.025)

    peak_ts = [f.timestamp_us for f in _feed(extractor, samples) if f.peak is not None]

    assert peak_ts, "no peak detected"
    assert 300_000 - _FIRST_FRAME_OFFSET_US < peak_ts[0] <= 325_000


def test_peak_fires_only_when_energy_rises_past_the_threshold() -> None:
    """A 1.5x power step fires no peak, a 2.5x step fires peaks with a low strength."""
    quiet = _tone(1000.0, 0.5, amplitude=0.1)
    strengths = {}
    for ratio in (1.5, 2.5):
        extractor = _extractor(("peak",))
        loud = _tone(1000.0, 0.5, amplitude=0.1 * math.sqrt(ratio))
        frames = _feed(extractor, np.concatenate([quiet, loud]))
        strengths[ratio] = [f.peak for f in frames if f.peak is not None]

    assert strengths[1.5] == []
    assert strengths[2.5]
    # Strength grows from 1 at a ratio of 1.6 to 255 at 7.6.
    assert min(strengths[2.5]) >= 1
    assert max(strengths[2.5]) <= 255 * (2.5 - 1.6) / 6.0


def test_peaks_keep_80_ms_apart() -> None:
    """A large step keeps the energy above its average for a while, firing peaks 80 ms apart."""
    extractor = _extractor(("peak",))
    samples = np.concatenate([_tone(1000.0, 0.5, amplitude=0.01), _tone(1000.0, 0.5)])

    peak_ts = [f.timestamp_us for f in _feed(extractor, samples) if f.peak is not None]

    gaps = np.diff(peak_ts)
    assert len(gaps) > 0
    assert gaps.min() >= 80_000
    assert gaps.min() < 80_000 + 17_000


def test_peak_and_periodic_frames_merge_in_timestamp_order() -> None:
    """Onset frames interleave with periodic frames without going backwards."""
    # A 25 ms periodic hop lands on chunk ends, after the onset inside the burst chunk.
    config = StreamStartVisualizer(types=("loudness", "peak"), rate_max=40)
    extractor = VisualizerFeatureExtractor(sample_rate=48_000, channels=2, config=config)
    silence = bytes(1_200 * 2 * 2)
    burst = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=1000.0, duration_s=0.025)

    frames = []
    for i in range(44):
        pcm = burst if i == 20 else silence
        frames.extend(extractor.process_chunk(pcm, i * 25_000))

    timestamps = [f.timestamp_us for f in frames]
    assert any(f.peak is not None for f in frames)
    assert timestamps == sorted(timestamps)


# ---------------------------------------------------------------------------
# Pitch detection
# ---------------------------------------------------------------------------

# DEPRECATED(spec-pr-86): remove in aiosendspin <version>
# Every test in this section covers the deprecated `pitch` type.


def _pitch_only_config(rate_max: int = 30) -> StreamStartVisualizer:
    return StreamStartVisualizer(
        types=("pitch",),
        rate_max=rate_max,
        spectrum=None,
    )


def _dc_pcm_16bit(*, sample_rate: int, channels: int, level: int, duration_s: float) -> bytes:
    """Pure-DC PCM at a given level — used to verify the silence/DC gate."""
    sample_count = int(sample_rate * duration_s)
    packed = struct.pack("<h", level)
    return packed * (sample_count * channels)


def test_pitch_a4_detected_with_high_confidence() -> None:
    """440 Hz sine resolves to MIDI 69 with confidence > 128."""
    extractor = VisualizerFeatureExtractor(
        sample_rate=48_000, channels=2, config=_pitch_only_config()
    )
    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=440.0, duration_s=0.05)
    frames = extractor.process_chunk(pcm, 1_000_000)
    assert frames
    frame = frames[0]
    assert frame.pitch_midi_q88 is not None
    assert frame.pitch_confidence is not None
    midi = frame.pitch_midi_q88 / 256.0
    assert abs(midi - 69.0) < 0.5
    assert frame.pitch_confidence > 128


def test_pitch_a3_vocal_range_not_octave_up() -> None:
    """220 Hz sine (A3) resolves correctly — no octave-up bias from A-weighting.

    Regression: A-weighting attenuates ~220 Hz by ~13 dB while boosting
    the 2nd-3rd harmonics by 0-1.2 dB. Feeding A-weighted magnitude to
    the ACF would shift the YIN dip to a harmonic period (MIDI ≈ 81
    instead of 69). The extractor now uses the unweighted magnitude for
    pitch.
    """
    extractor = VisualizerFeatureExtractor(
        sample_rate=48_000, channels=2, config=_pitch_only_config()
    )
    pcm = sine_pcm_16bit(sample_rate=48_000, channels=2, hz=220.0, duration_s=0.05)
    frames = extractor.process_chunk(pcm, 1_000_000)
    assert frames
    frame = frames[0]
    assert frame.pitch_midi_q88 is not None
    midi = frame.pitch_midi_q88 / 256.0
    # A3 is MIDI 57; an octave-up bias would land us near 69.
    assert abs(midi - 57.0) < 1.0, f"expected ~57, got {midi}"


def test_pitch_returns_none_for_dc_input() -> None:
    """Pure DC must not produce a confident ghost pitch."""
    extractor = VisualizerFeatureExtractor(
        sample_rate=48_000, channels=2, config=_pitch_only_config()
    )
    # 1% full-scale DC bias — well above the -45 dBFS RMS floor, so
    # the older code path emitted a spurious confident pitch.
    pcm = _dc_pcm_16bit(sample_rate=48_000, channels=2, level=327, duration_s=0.05)
    frames = extractor.process_chunk(pcm, 1_000_000)
    for frame in frames:
        assert frame.pitch_midi_q88 is None
        assert frame.pitch_confidence is None


def test_pitch_returns_none_for_silence() -> None:
    """Silence is unvoiced."""
    extractor = VisualizerFeatureExtractor(
        sample_rate=48_000, channels=2, config=_pitch_only_config()
    )
    pcm = b"\x00" * (48_000 * 2 * 2 // 20)  # 50 ms stereo silence
    frames = extractor.process_chunk(pcm, 1_000_000)
    for frame in frames:
        assert frame.pitch_midi_q88 is None


def test_window_samples_scales_with_sample_rate() -> None:
    """At 96 kHz the FFT window doubles to keep the time span constant."""
    extractor_48k = VisualizerFeatureExtractor(
        sample_rate=48_000, channels=2, config=_pitch_only_config()
    )
    extractor_96k = VisualizerFeatureExtractor(
        sample_rate=96_000, channels=2, config=_pitch_only_config()
    )
    assert extractor_48k._window_samples == 2048  # noqa: SLF001
    assert extractor_96k._window_samples == 4096  # noqa: SLF001
