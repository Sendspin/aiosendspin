"""Audio codec encoders and decoders."""

from __future__ import annotations

import functools
import logging
import re
import struct
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

from aiosendspin.audio.format import (
    AudioFormat,
    _convert_s32_to_s24,
    _get_av,
    _validate_pcm_buffer_length,
)

if TYPE_CHECKING:
    import av

logger = logging.getLogger(__name__)


def _require_av() -> types.ModuleType:
    """Return the av module or raise a friendly error if the extra is missing."""
    try:
        return _get_av()
    except ImportError as err:
        raise ImportError(
            "PyAV is required for Opus/FLAC encoding and decoding. "
            "Install the 'source' extra: pip install aiosendspin[source]"
        ) from err


@functools.cache
def opus_available() -> bool:
    """Whether Opus can be encoded and decoded, which needs PyAV built with libopus."""
    try:
        av = _get_av()
        av.codec.Codec("libopus", "w")
        av.codec.Codec("libopus", "r")
    except (ImportError, ValueError):
        # PyAV reports a missing codec as UnknownCodecError, a ValueError.
        return False
    return True


@functools.cache
def flac_encoder_available() -> bool:
    """Whether FLAC can be encoded, which needs PyAV with FFmpeg's FLAC encoder."""
    try:
        _get_av().codec.Codec("flac", "w")
    except (ImportError, ValueError):
        # PyAV reports a missing codec as UnknownCodecError, a ValueError.
        return False
    return True


class PcmPassthrough:
    """Chunk PCM into fixed-size frames."""

    def __init__(
        self,
        *,
        sample_rate: int,
        bit_depth: int,
        channels: int,
        chunk_duration_us: int = 25_000,
        options: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize with audio format parameters."""
        self._sample_rate = sample_rate
        self._frame_stride = (bit_depth // 8) * channels
        self._options = options
        self._chunk_samples = int(sample_rate * chunk_duration_us / 1_000_000)
        # Derive duration from the integer sample count.
        self._chunk_duration_us = self._chunk_samples * 1_000_000 // sample_rate
        self._frame_size = self._chunk_samples * self._frame_stride
        self._buffer = bytearray()
        self._pending_timestamp_us: int | None = None
        # Carry fractional sample time to prevent timestamp drift.
        self._ts_residue: int = 0
        self._last_input_timestamp_us: int | None = None

    @property
    def frame_duration_us(self) -> int:
        """Static frame duration used for `TransformKey` identity."""
        return self._chunk_duration_us

    @property
    def frame_samples(self) -> int:
        """Number of PCM samples represented by each output frame."""
        return self._chunk_samples

    @property
    def lookahead_us(self) -> int:
        """Encoder delay ahead of the first input sample (none for this codec)."""
        return 0

    @property
    def pending_timestamp_us(self) -> int | None:
        """Timestamp of the first buffered sample, or None if buffer is empty."""
        return self._pending_timestamp_us

    def process(self, pcm: bytes, timestamp_us: int, duration_us: int) -> list[tuple[bytes, int]]:  # noqa: ARG002
        """Chunk PCM into fixed-size frames."""
        # Reset the timeline after a large input gap.
        if self._last_input_timestamp_us is not None:
            input_gap = timestamp_us - self._last_input_timestamp_us
            if input_gap > 1_500_000:
                self._pending_timestamp_us = timestamp_us
                self._ts_residue = 0
        self._last_input_timestamp_us = timestamp_us

        if self._pending_timestamp_us is None:
            self._pending_timestamp_us = timestamp_us

        self._buffer.extend(pcm)
        frames: list[tuple[bytes, int]] = []

        while len(self._buffer) >= self._frame_size:
            frame = bytes(memoryview(self._buffer)[: self._frame_size])
            del self._buffer[: self._frame_size]
            self._ts_residue += self._chunk_samples * 1_000_000
            delta_us, self._ts_residue = divmod(self._ts_residue, self._sample_rate)
            if self._pending_timestamp_us is not None:
                self._pending_timestamp_us += delta_us
            frames.append((frame, delta_us))

        return frames

    def flush(self) -> list[tuple[bytes, int]]:
        """Flush remaining buffered audio, padded with silence."""
        if not self._buffer:
            return []

        padding_needed = self._frame_size - len(self._buffer)
        self._buffer.extend(bytes(padding_needed))
        frame = bytes(self._buffer)
        self._buffer.clear()
        self._ts_residue += self._chunk_samples * 1_000_000
        delta_us, self._ts_residue = divmod(self._ts_residue, self._sample_rate)
        self._pending_timestamp_us = None
        self._ts_residue = 0
        return [(frame, delta_us)]

    def get_header(self) -> bytes | None:
        """No codec header for raw PCM."""
        return None

    def get_codec_header(self) -> bytes | None:
        """No codec header for raw PCM (source wire)."""
        return None

    def reset(self) -> None:
        """Reset internal buffer."""
        self._buffer.clear()
        self._pending_timestamp_us = None
        self._ts_residue = 0
        self._last_input_timestamp_us = None


def _open_flac_encoder(
    sample_rate: int, av_format: str, av_layout: str, compression_level: str
) -> av.AudioCodecContext:
    av_module = _require_av()
    encoder: av.AudioCodecContext = av_module.AudioCodecContext.create("flac", "w")
    encoder.sample_rate = sample_rate
    encoder.layout = av_layout
    encoder.format = av_format
    encoder.options = {"compression_level": compression_level}

    with av_module.logging.Capture():
        encoder.open()
    return encoder


@functools.lru_cache
def _flac_block_samples(
    sample_rate: int, av_format: str, av_layout: str, compression_level: str
) -> int:
    """Return the block size FFmpeg picks, read from an encoder opened only for that."""
    return _open_flac_encoder(sample_rate, av_format, av_layout, compression_level).frame_size


class FlacEncoder:
    """FLAC audio encoder transformer."""

    # ffmpeg encodes wider than 24 bits only under `-strict experimental`, and decoders
    # older than libFLAC 1.4 cannot read 32-bit FLAC.
    VALID_BIT_DEPTHS = frozenset({16, 24})

    def __init__(
        self,
        *,
        sample_rate: int,
        bit_depth: int,
        channels: int,
        chunk_duration_us: int = 25_000,
        options: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize FLAC encoder with audio format parameters."""
        if bit_depth not in self.VALID_BIT_DEPTHS:
            valid = sorted(self.VALID_BIT_DEPTHS)
            msg = f"FLAC only supports bit depths {valid}, got {bit_depth}"
            raise ValueError(msg)

        self._sample_rate = sample_rate
        self._bit_depth = bit_depth
        self._channels = channels
        self._chunk_duration_us = chunk_duration_us
        self._options = options or {}
        self._encoder: av.AudioCodecContext | None = None
        self._codec_header: bytes | None = None
        _, self._av_format, self._av_layout, av_bytes_per_sample = AudioFormat(
            sample_rate=sample_rate, bit_depth=bit_depth, channels=channels
        ).resolve_av_format()
        self._frame_stride: int = av_bytes_per_sample * channels
        self._chunk_samples = int(sample_rate * chunk_duration_us / 1_000_000)
        self._buffer = bytearray()
        self._initialized = False
        # FLAC has internal buffering, so output is tracked separately from input.
        self._stream_start_timestamp_us: int | None = None
        self._output_frame_count: int = 0
        self._first_input_timestamp_us: int | None = None
        self._chunks_encoded_total: int = 0
        self._last_input_timestamp_us: int | None = None
        self._dur_residue: int = 0
        # FLAC selects its own block size.
        # The encoder opens on first use, so an idle one holds no FFmpeg state.
        if block_samples := _flac_block_samples(
            sample_rate,
            self._av_format,
            self._av_layout,
            self._options.get("compression_level", "5"),
        ):
            self._chunk_samples = block_samples
            self._chunk_duration_us = block_samples * 1_000_000 // sample_rate

    @property
    def frame_duration_us(self) -> int:
        """Static frame duration used for `TransformKey` identity."""
        return self._chunk_duration_us

    @property
    def frame_samples(self) -> int:
        """Number of PCM samples represented by each output frame."""
        return self._chunk_samples

    @property
    def lookahead_us(self) -> int:
        """Encoder delay ahead of the first input sample (none for this codec)."""
        return 0

    @property
    def pending_timestamp_us(self) -> int | None:
        """Timestamp of the next output frame, or None before any input."""
        if self._stream_start_timestamp_us is None:
            return self._first_input_timestamp_us
        cumulative_samples = self._output_frame_count * self._chunk_samples
        return self._stream_start_timestamp_us + (
            cumulative_samples * 1_000_000 // self._sample_rate
        )

    def _ensure_initialized(self) -> None:
        """Open the encoder if it is not open yet."""
        if self._initialized:
            return

        self._encoder = _open_flac_encoder(
            self._sample_rate,
            self._av_format,
            self._av_layout,
            self._options.get("compression_level", "5"),
        )

        # FLAC selects its own block size.
        if self._encoder.frame_size:
            self._chunk_samples = self._encoder.frame_size
            self._chunk_duration_us = self._chunk_samples * 1_000_000 // self._sample_rate

        header = bytes(self._encoder.extradata) if self._encoder.extradata else b""
        if header:
            self._codec_header = b"fLaC\x80" + len(header).to_bytes(3, "big") + header
        else:
            self._codec_header = None

        self._initialized = True

    def _encode_chunk(self, chunk_pcm: bytes) -> bytes:
        """Encode a single chunk of PCM to FLAC."""
        assert self._encoder is not None
        av = _require_av()
        _validate_pcm_buffer_length(
            chunk_pcm,
            expected=self._chunk_samples * self._frame_stride,
            context="FLAC encoder input",
        )

        frame = av.AudioFrame(
            format=self._av_format,
            layout=self._av_layout,
            samples=self._chunk_samples,
        )
        frame.sample_rate = self._sample_rate
        frame.planes[0].update(chunk_pcm)

        output = bytearray()
        packets = self._encoder.encode(frame)
        for packet in packets:
            output.extend(bytes(packet))
        return bytes(output)

    def process(self, pcm: bytes, timestamp_us: int, duration_us: int) -> list[tuple[bytes, int]]:  # noqa: ARG002
        """Encode PCM to FLAC frames."""
        self._ensure_initialized()

        if self._last_input_timestamp_us is not None:
            input_gap = timestamp_us - self._last_input_timestamp_us
            if input_gap > 1_500_000:
                self._stream_start_timestamp_us = None
                self._output_frame_count = 0
                self._first_input_timestamp_us = timestamp_us
                self._chunks_encoded_total = 0
                self._dur_residue = 0
        self._last_input_timestamp_us = timestamp_us

        if self._first_input_timestamp_us is None:
            self._first_input_timestamp_us = timestamp_us

        self._buffer.extend(pcm)
        frames: list[tuple[bytes, int]] = []
        chunk_size = self._chunk_samples * self._frame_stride

        while len(self._buffer) >= chunk_size:
            chunk_pcm = bytes(memoryview(self._buffer)[:chunk_size])
            del self._buffer[:chunk_size]
            encoded = self._encode_chunk(chunk_pcm)
            self._chunks_encoded_total += 1
            if encoded:
                if self._stream_start_timestamp_us is None:
                    assert self._first_input_timestamp_us is not None
                    encoder_delay_chunks = max(self._chunks_encoded_total - 1, 0)
                    # Derive delay from samples consumed before the first packet.
                    delay_samples = encoder_delay_chunks * self._chunk_samples
                    self._stream_start_timestamp_us = self._first_input_timestamp_us + (
                        delay_samples * 1_000_000 // self._sample_rate
                    )
                self._dur_residue += self._chunk_samples * 1_000_000
                delta_us, self._dur_residue = divmod(self._dur_residue, self._sample_rate)
                frames.append((encoded, delta_us))
                self._output_frame_count += 1

        return frames

    def _only_buffers(self, pcm_bytes: int) -> bool:
        """Return True when process() would store this much PCM without encoding a block."""
        return (
            self._initialized
            and len(self._buffer) + pcm_bytes < self._chunk_samples * self._frame_stride
        )

    def flush(self) -> list[tuple[bytes, int]]:
        """Flush remaining buffered audio, padded with silence."""
        if not self._buffer:
            return []

        self._ensure_initialized()
        chunk_size = self._chunk_samples * self._frame_stride

        padding_needed = chunk_size - len(self._buffer)
        self._buffer.extend(bytes(padding_needed))
        chunk_pcm = bytes(self._buffer)
        self._buffer.clear()

        encoded = self._encode_chunk(chunk_pcm)
        if encoded:
            self._output_frame_count += 1
            self._dur_residue += self._chunk_samples * 1_000_000
            delta_us, self._dur_residue = divmod(self._dur_residue, self._sample_rate)
            return [(encoded, delta_us)]
        return []

    def get_header(self) -> bytes | None:
        """Return FLAC streaminfo header."""
        self._ensure_initialized()
        return self._codec_header

    def get_codec_header(self) -> bytes | None:
        """Return the FLAC codec header for the source wire."""
        return self.get_header()

    def reset(self) -> None:
        """Reset encoder state."""
        self._encoder = None
        self._codec_header = None
        self._buffer.clear()
        self._initialized = False
        self._stream_start_timestamp_us = None
        self._output_frame_count = 0
        self._first_input_timestamp_us = None
        self._chunks_encoded_total = 0
        self._last_input_timestamp_us = None
        self._dur_residue = 0


class OpusEncoder:
    """Opus audio encoder transformer."""

    VALID_SAMPLE_RATES = frozenset({8000, 12000, 16000, 24000, 48000})

    def __init__(
        self,
        *,
        sample_rate: int,
        bit_depth: int,  # noqa: ARG002 - Opus uses s16 internally
        channels: int,
        chunk_duration_us: int = 25_000,
        options: Mapping[str, str] | None = None,  # noqa: ARG002 - uses libopus defaults
    ) -> None:
        """Initialize Opus encoder with audio format parameters."""
        if sample_rate not in self.VALID_SAMPLE_RATES:
            valid = sorted(self.VALID_SAMPLE_RATES)
            msg = f"Opus only supports sample rates {valid}, got {sample_rate}"
            raise ValueError(msg)

        self._sample_rate = sample_rate
        self._channels = channels
        self._chunk_duration_us = chunk_duration_us
        self._encoder: av.AudioCodecContext | None = None
        self._frame_stride: int = 2 * channels
        self._chunk_samples = int(sample_rate * chunk_duration_us / 1_000_000)
        self._buffer = bytearray()
        self._initialized = False
        self._stream_start_timestamp_us: int | None = None
        self._output_frame_count: int = 0
        self._first_input_timestamp_us: int | None = None
        self._chunks_encoded_total: int = 0
        self._last_input_timestamp_us: int | None = None
        # Read encoder lookahead from OpusHead after opening.
        self._lookahead_us: int = 0
        self._dur_residue: int = 0
        # Open now so frame_duration_us reports the frame size libopus picks.
        self._ensure_initialized()

    @property
    def frame_duration_us(self) -> int:
        """Static frame duration used for `TransformKey` identity."""
        return self._chunk_duration_us

    @property
    def frame_samples(self) -> int:
        """Number of PCM samples represented by each output frame."""
        return self._chunk_samples

    @property
    def lookahead_us(self) -> int:
        """Encoder pre-skip."""
        return self._lookahead_us

    @property
    def pending_timestamp_us(self) -> int | None:
        """Timestamp of the next output frame, or None before any input."""
        if self._stream_start_timestamp_us is None:
            if self._first_input_timestamp_us is None:
                return None
            return self._first_input_timestamp_us - self._lookahead_us
        cumulative_samples = self._output_frame_count * self._chunk_samples
        return self._stream_start_timestamp_us + (
            cumulative_samples * 1_000_000 // self._sample_rate
        )

    def _ensure_initialized(self) -> None:
        """Open the encoder if it is not open yet."""
        if self._initialized:
            return

        av = _require_av()

        self._encoder = av.AudioCodecContext.create("libopus", "w")
        self._encoder.sample_rate = self._sample_rate
        self._encoder.layout = "stereo" if self._channels == 2 else "mono"
        self._encoder.format = "s16"

        with av.logging.Capture():
            self._encoder.open()

        if self._encoder.frame_size:
            self._chunk_samples = self._encoder.frame_size
            self._chunk_duration_us = self._chunk_samples * 1_000_000 // self._sample_rate

        # Shift the stream anchor by the OpusHead pre-skip.
        extradata = self._encoder.extradata
        if extradata and len(extradata) >= 12 and extradata[:8] == b"OpusHead":
            pre_skip_samples = struct.unpack_from("<H", extradata, 10)[0]
            self._lookahead_us = pre_skip_samples * 1_000_000 // 48_000
        else:
            logger.debug(
                "Opus extradata missing or unrecognized; skipping lookahead "
                "compensation (extradata=%r)",
                extradata,
            )

        self._initialized = True

    def _encode_chunk(self, chunk_pcm: bytes) -> bytes:
        """Encode a single chunk of PCM to Opus."""
        assert self._encoder is not None
        av = _require_av()
        _validate_pcm_buffer_length(
            chunk_pcm,
            expected=self._chunk_samples * self._frame_stride,
            context="Opus encoder input",
        )

        frame = av.AudioFrame(
            format="s16",
            layout="stereo" if self._channels == 2 else "mono",
            samples=self._chunk_samples,
        )
        frame.sample_rate = self._sample_rate
        frame.planes[0].update(chunk_pcm)

        output = bytearray()
        packets = self._encoder.encode(frame)
        for packet in packets:
            output.extend(bytes(packet))
        return bytes(output)

    def process(self, pcm: bytes, timestamp_us: int, duration_us: int) -> list[tuple[bytes, int]]:  # noqa: ARG002
        """Encode PCM to Opus frames."""
        self._ensure_initialized()

        if self._last_input_timestamp_us is not None:
            input_gap = timestamp_us - self._last_input_timestamp_us
            if input_gap > 1_500_000:
                self._stream_start_timestamp_us = None
                self._output_frame_count = 0
                self._first_input_timestamp_us = timestamp_us
                self._chunks_encoded_total = 0
                self._dur_residue = 0
        self._last_input_timestamp_us = timestamp_us

        if self._first_input_timestamp_us is None:
            self._first_input_timestamp_us = timestamp_us

        self._buffer.extend(pcm)
        frames: list[tuple[bytes, int]] = []
        chunk_size = self._chunk_samples * self._frame_stride

        while len(self._buffer) >= chunk_size:
            chunk_pcm = bytes(memoryview(self._buffer)[:chunk_size])
            del self._buffer[:chunk_size]
            encoded = self._encode_chunk(chunk_pcm)
            self._chunks_encoded_total += 1
            if encoded:
                if self._stream_start_timestamp_us is None:
                    assert self._first_input_timestamp_us is not None
                    encoder_delay_chunks = max(self._chunks_encoded_total - 1, 0)
                    delay_samples = encoder_delay_chunks * self._chunk_samples
                    self._stream_start_timestamp_us = (
                        self._first_input_timestamp_us
                        + (delay_samples * 1_000_000 // self._sample_rate)
                        - self._lookahead_us
                    )
                self._dur_residue += self._chunk_samples * 1_000_000
                delta_us, self._dur_residue = divmod(self._dur_residue, self._sample_rate)
                frames.append((encoded, delta_us))
                self._output_frame_count += 1

        return frames

    def _only_buffers(self, pcm_bytes: int) -> bool:
        """Return True when process() would store this much PCM without encoding a block."""
        return (
            self._initialized
            and len(self._buffer) + pcm_bytes < self._chunk_samples * self._frame_stride
        )

    def flush(self) -> list[tuple[bytes, int]]:
        """Flush remaining buffered audio and the encoder lookahead, padded with silence."""
        if not self._buffer and self._output_frame_count == 0:
            return []

        self._ensure_initialized()
        chunk_size = self._chunk_samples * self._frame_stride

        # The encoder holds back its internal delay, which can exceed the pre-skip,
        # so follow the audio with a whole silent frame.
        self._buffer.extend(bytes(-len(self._buffer) % chunk_size + chunk_size))

        frames: list[tuple[bytes, int]] = []
        while self._buffer:
            chunk_pcm = bytes(memoryview(self._buffer)[:chunk_size])
            del self._buffer[:chunk_size]
            encoded = self._encode_chunk(chunk_pcm)
            if encoded:
                self._output_frame_count += 1
                self._dur_residue += self._chunk_samples * 1_000_000
                delta_us, self._dur_residue = divmod(self._dur_residue, self._sample_rate)
                frames.append((encoded, delta_us))
        return frames

    def get_header(self) -> bytes | None:
        """Opus doesn't need a header for raw packets (player stream/start)."""
        return None

    def get_codec_header(self) -> bytes | None:
        """Return no source-wire header for raw Opus packets."""
        return None

    def reset(self) -> None:
        """Reset encoder state."""
        self._encoder = None
        self._buffer.clear()
        self._initialized = False
        self._stream_start_timestamp_us = None
        self._output_frame_count = 0
        self._first_input_timestamp_us = None
        self._chunks_encoded_total = 0
        self._last_input_timestamp_us = None
        self._dur_residue = 0


def decoded_bit_depth(codec: str, bit_depth: int) -> int:
    """
    Return the PCM bit depth a source decoder emits for an announced ``bit_depth``.

    Opus ignores the announced depth and decodes to 16 bits.
    """
    if codec == "opus" or bit_depth <= 16:
        return 16
    return 24 if bit_depth <= 24 else 32


class PcmDecoder:
    """Decoder for raw PCM source frames, widening 8-bit samples to 16 bits."""

    def __init__(
        self, *, sample_rate: int, bit_depth: int, channels: int, codec_header: bytes | None = None
    ) -> None:
        """Accept the declared format; only an 8-bit depth changes the output."""
        del sample_rate, channels, codec_header
        self._widen = bit_depth == 8

    def decode(self, data: bytes) -> bytes:
        """Return the PCM frame at ``decoded_bit_depth()``."""
        if not self._widen:
            return data
        widened = bytearray(len(data) * 2)
        # A signed 8-bit sample is the high byte of the little-endian 16-bit sample.
        widened[1::2] = data
        return bytes(widened)

    def flush(self) -> bytes:
        """No buffered audio for raw PCM."""
        return b""


def _crc8_table() -> bytes:
    table = bytearray(256)
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table[i] = crc
    return bytes(table)


_FLAC_CRC8 = _crc8_table()


def _byte_class(accept: Callable[[int], bool]) -> bytes:
    return b"[" + b"".join(re.escape(bytes([b])) for b in range(256) if accept(b)) + b"]"


# A sync code followed by block size, rate, channel, sample size and number fields the
# decoder accepts. Most sync codes in audio data fail this, which keeps them below the cap.
_FLAC_SYNC = re.compile(
    rb"\xff[\xf8\xf9](?="
    + _byte_class(lambda b: b >> 4 != 0 and b & 0x0F != 15)
    + _byte_class(lambda b: b >> 4 <= 10 and b >> 1 & 0x07 != 3 and not b & 0x01)
    + _byte_class(lambda b: b & 0xC0 != 0x80 and b < 0xFE)
    + rb")"
)
# Bits per sample for each frame header sample size code. Code 3 is reserved.
_FLAC_SAMPLE_SIZES = (0, 8, 12, None, 16, 20, 24, 32)


def _flac_chunk_samples(
    data: bytes, *, max_blocksize: int, bits_per_sample: int, limit: int
) -> int:
    """
    Sum the block sizes of the FLAC frame headers in ``data``, stopping once past ``limit``.

    Every offset holding a header the decoder would accept counts, so the sum is never
    below what decoding ``data`` produces. More than ``limit // 8`` sync codes also count as
    past ``limit``: that is twice what frames of at least 16 samples need, which leaves room
    for sync codes that occur by chance in audio data.
    """
    total = 0
    end = len(data)
    for candidates, match in enumerate(_FLAC_SYNC.finditer(data), 1):
        pos = match.start()
        if pos + 5 >= end:
            break
        if candidates > limit // 8:
            return limit + 1
        total += _flac_header_blocksize(data, pos, max_blocksize, bits_per_sample)
        if total > limit:
            return total
    return total


def _flac_header_blocksize(data: bytes, pos: int, max_blocksize: int, bits_per_sample: int) -> int:
    """Return the block size of the FLAC frame header at a ``_FLAC_SYNC`` match, or 0 if not one."""
    blocksize_code = data[pos + 2] >> 4
    rate_code = data[pos + 2] & 0x0F
    if _FLAC_SAMPLE_SIZES[data[pos + 3] >> 1 & 0x07] not in (0, bits_per_sample):
        return 0
    first = data[pos + 4]
    # The frame or sample number is UTF-8 coded: its leading one bits give the byte count.
    i = pos + 4 + max(1, 8 - (first ^ 0xFF).bit_length())
    if any(byte & 0xC0 != 0x80 for byte in data[pos + 5 : i]):
        return 0
    if blocksize_code == 1:
        blocksize = 192
    elif blocksize_code <= 5:
        blocksize = 576 << (blocksize_code - 2)
    elif blocksize_code == 6:
        blocksize = int.from_bytes(data[i : i + 1], "big") + 1
        i += 1
    elif blocksize_code == 7:
        blocksize = int.from_bytes(data[i : i + 2], "big") + 1
        i += 2
    else:
        blocksize = 256 << (blocksize_code - 8)
    if rate_code == 12:
        i += 1
    elif rate_code in (13, 14):
        i += 2
    if i >= len(data) or blocksize > max_blocksize:
        return 0
    crc = 0
    for byte in data[pos:i]:
        crc = _FLAC_CRC8[crc ^ byte]
    return blocksize if crc == data[i] else 0


class _AvDecoder:
    """Decode audio to packed PCM at the declared format."""

    def __init__(
        self,
        codec_name: str,
        *,
        sample_rate: int,
        bit_depth: int,
        channels: int,
        codec_header: bytes | None = None,
    ) -> None:
        """Create a decoder context for ``codec_name`` at the declared format."""
        av = _require_av()
        fmt = AudioFormat(sample_rate=sample_rate, bit_depth=bit_depth, channels=channels)
        _, self._av_format, self._av_layout, _ = fmt.resolve_av_format()
        self._bit_depth = bit_depth
        self._sample_rate = sample_rate
        self._channels = channels

        # libopus always decodes at 48 kHz.
        self._input_rate = 48000 if codec_name == "libopus" else sample_rate

        self._ctx = av.CodecContext.create(codec_name, "r")
        self._ctx.sample_rate = sample_rate
        self._ctx.layout = self._av_layout
        if codec_header:
            self._ctx.extradata = self._normalize_header(codec_name, codec_header)

        # Normalize format and layout without changing sample rate.
        self._resampler = av.AudioResampler(
            format="s32" if bit_depth == 24 else self._av_format,
            layout=self._av_layout,
            rate=sample_rate,
        )

    @staticmethod
    def _normalize_header(codec_name: str, header: bytes) -> bytes:
        """Strip the ``fLaC``-block wrapper so ffmpeg gets the bare STREAMINFO."""
        if codec_name == "flac" and header[:4] == b"fLaC" and len(header) >= 8:
            block_len = int.from_bytes(header[5:8], "big")
            return header[8 : 8 + block_len]
        return header

    def _frames_to_pcm(self, frames: list[av.AudioFrame]) -> bytes:
        # Reject frames the resampler would pass through without converting.
        for frame in frames:
            if frame.sample_rate != self._input_rate or frame.layout.nb_channels != self._channels:
                raise ValueError(
                    f"Decoded {frame.sample_rate} Hz with {frame.layout.nb_channels} channels, "
                    f"expected {self._input_rate} Hz with {self._channels} channels"
                )
        out = bytearray()
        for frame in frames:
            for resampled in self._resampler.resample(frame):
                pcm = bytes(resampled.planes[0])[: resampled.samples * self._stride()]
                out += _convert_s32_to_s24(pcm) if self._bit_depth == 24 else pcm
        return bytes(out)

    def _stride(self) -> int:
        bytes_per_sample = 4 if self._bit_depth in (24, 32) else 2
        return bytes_per_sample * self._channels

    def decode(self, data: bytes) -> bytes:
        """Decode one encoded frame to native packed PCM (may be empty while buffering)."""
        av = _require_av()
        packet = av.Packet(data)
        return self._frames_to_pcm(self._ctx.decode(packet))

    def flush(self) -> bytes:
        """Flush the decoder, returning any trailing PCM."""
        av = _require_av()
        return self._frames_to_pcm(self._ctx.decode(av.Packet(None)))


def create_decoder(
    codec: str, *, sample_rate: int, bit_depth: int, channels: int, codec_header: bytes | None
) -> PcmDecoder | _AvDecoder:
    """Build a decoder for ``codec`` ('pcm' | 'flac' | 'opus') at the announced format."""
    if codec == "pcm":
        return PcmDecoder(
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            channels=channels,
            codec_header=codec_header,
        )
    if codec in ("flac", "opus"):
        codec_name = "flac" if codec == "flac" else "libopus"
        return _AvDecoder(
            codec_name,
            sample_rate=sample_rate,
            bit_depth=decoded_bit_depth(codec, bit_depth),
            channels=channels,
            codec_header=codec_header,
        )
    raise ValueError(f"Unsupported source codec: {codec!r}")


def create_encoder(
    codec: str, *, sample_rate: int, bit_depth: int, channels: int, chunk_duration_us: int = 25_000
) -> PcmPassthrough | FlacEncoder | OpusEncoder:
    """Build an encoder for ``codec`` ('pcm' | 'flac' | 'opus')."""
    cls: type[PcmPassthrough | FlacEncoder | OpusEncoder]
    if codec == "pcm":
        cls = PcmPassthrough
    elif codec == "flac":
        cls = FlacEncoder
    elif codec == "opus":
        cls = OpusEncoder
    else:
        raise ValueError(f"Unsupported source codec: {codec!r}")
    return cls(
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=channels,
        chunk_duration_us=chunk_duration_us,
    )


__all__ = [
    "FlacEncoder",
    "OpusEncoder",
    "PcmDecoder",
    "PcmPassthrough",
    "create_decoder",
    "create_encoder",
    "decoded_bit_depth",
    "flac_encoder_available",
    "opus_available",
]
