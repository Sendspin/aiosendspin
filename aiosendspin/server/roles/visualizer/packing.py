"""Binary packing helpers for the visualizer@v1 wire.

Each visualizer binary message carries exactly one frame of data and
follows the shared layout `[type:1][ts:8][data]`. `pack_visualizer_frame`
emits the `[type][ts]` header plus the caller-supplied data bytes.
`pack_extracted_frame` applies the per-type value clipping and invariants.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from aiosendspin.models.types import BinaryMessageType

if TYPE_CHECKING:
    from collections.abc import Container

    from aiosendspin.server.roles.visualizer.features import ExtractedFrame

# Bit 0 of a beat frame's flags byte indicates a downbeat.
FLAG_DOWNBEAT = 0b0000_0001
_HEADER = struct.Struct(">Bq")
_U16 = struct.Struct(">H")
_U16_PAIR = struct.Struct(">HH")
_U16_U8 = struct.Struct(">HB")


def pack_visualizer_frame(msg_type: BinaryMessageType, timestamp_us: int, payload: bytes) -> bytes:
    """Pack one visualizer binary: `[type:1][ts:8][payload]`."""
    return _HEADER.pack(msg_type.value, timestamp_us) + payload


def pack_extracted_frame(
    frame: ExtractedFrame, types: Container[str]
) -> list[tuple[BinaryMessageType, bytes]]:
    """Pack one binary per type in `types` that the extractor frame carries."""
    ts = frame.timestamp_us
    messages: list[tuple[BinaryMessageType, bytes]] = []
    if "loudness" in types and frame.loudness is not None:
        payload = _U16.pack(min(max(frame.loudness, 0), 65535))
        msg_type = BinaryMessageType.VISUALIZATION_LOUDNESS
        messages.append((msg_type, pack_visualizer_frame(msg_type, ts, payload)))
    if "f_peak" in types and frame.f_peak_freq is not None and frame.f_peak_amp is not None:
        # Wire invariant: `freq == 0 implies amp == 0` so a misbehaving
        # extractor cannot emit "no peak with non-zero amp".
        freq = min(max(frame.f_peak_freq, 0), 65535)
        amp = min(max(frame.f_peak_amp, 0), 65535) if freq != 0 else 0
        payload = _U16_PAIR.pack(freq, amp)
        msg_type = BinaryMessageType.VISUALIZATION_F_PEAK
        messages.append((msg_type, pack_visualizer_frame(msg_type, ts, payload)))
    if "spectrum" in types and frame.spectrum is not None:
        payload = frame.spectrum.astype(">u2", copy=False).tobytes()
        msg_type = BinaryMessageType.VISUALIZATION_SPECTRUM
        messages.append((msg_type, pack_visualizer_frame(msg_type, ts, payload)))
    if "peak" in types and frame.peak is not None:
        payload = bytes((min(max(frame.peak, 0), 255),))
        msg_type = BinaryMessageType.VISUALIZATION_PEAK
        messages.append((msg_type, pack_visualizer_frame(msg_type, ts, payload)))
    # DEPRECATED(spec-pr-86): remove in aiosendspin <version>
    if "pitch" in types and frame.pitch_midi_q88 is not None and frame.pitch_confidence is not None:
        midi = min(max(frame.pitch_midi_q88, 0), 65535)
        confidence = min(max(frame.pitch_confidence, 0), 255)
        payload = _U16_U8.pack(midi, confidence)
        msg_type = BinaryMessageType.VISUALIZATION_PITCH
        messages.append((msg_type, pack_visualizer_frame(msg_type, ts, payload)))
    return messages
