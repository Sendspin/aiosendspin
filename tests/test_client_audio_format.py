"""Tests for client-side codec-aware audio format handling."""

from __future__ import annotations

import base64

import pytest

from aiosendspin.client.client import AudioFormat
from aiosendspin.client.connection import SendspinConnection
from aiosendspin.client.models import PCMFormat
from aiosendspin.models.core import StreamStartMessage, StreamStartPayload
from aiosendspin.models.player import (
    ClientHelloPlayerSupport,
    StreamStartPlayer,
    SupportedAudioFormat,
    pack_player_audio_header,
)
from aiosendspin.models.types import Activity, AudioCodec, Roles

from .conftest import make_sdk_client


def _player_support(*, channels: int = 2) -> ClientHelloPlayerSupport:
    return ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(
                codec=AudioCodec.PCM, sample_rate=48_000, bit_depth=24, channels=channels
            ),
            SupportedAudioFormat(
                codec=AudioCodec.FLAC, sample_rate=48_000, bit_depth=24, channels=channels
            ),
        ],
        buffer_capacity=100_000,
        supported_commands=[],
    )


@pytest.mark.parametrize("channels", [1, 2, 3, 6, 8])
def test_pcm_format_accepts_player_channel_counts(channels: int) -> None:
    """PCMFormat accepts every player@v1 channel count, including 5.1 and 7.1."""
    fmt = PCMFormat(sample_rate=48_000, channels=channels, bit_depth=24)
    assert fmt.channels == channels
    assert fmt.frame_size == channels * 3


@pytest.mark.parametrize("channels", [0, 9])
def test_pcm_format_rejects_channel_counts_outside_player_range(channels: int) -> None:
    """PCMFormat rejects a channel count player@v1 does not allow."""
    with pytest.raises(ValueError, match="channels must be from 1 to 8"):
        PCMFormat(sample_rate=48_000, channels=channels, bit_depth=24)


def test_client_rejects_undecodable_advertised_codec() -> None:
    """Advertising a codec the SDK cannot decode fails fast instead of silent no-audio."""
    support = ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(
                codec=AudioCodec.OPUS, sample_rate=48_000, bit_depth=16, channels=2
            ),
        ],
        buffer_capacity=100_000,
        supported_commands=[],
    )
    with pytest.raises(ValueError, match="cannot decode"):
        make_sdk_client(
            client_name="Test Client",
            roles=[Roles.PLAYER],
            player_support=support,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("codec", "header", "audio_data", "channels"),
    [
        (AudioCodec.PCM, None, b"\x01\x00\x00\x02\x00\x00\x03\x00\x00\x04\x00\x00", 2),
        (AudioCodec.FLAC, b"flac-header", b"synthetic-flac-payload", 2),
        (AudioCodec.PCM, None, b"\x01\x00\x00" * 3, 3),
        (AudioCodec.FLAC, b"flac-header", b"synthetic-flac-payload", 3),
        (AudioCodec.PCM, None, b"\x01\x00\x00" * 6, 6),
        (AudioCodec.FLAC, b"flac-header", b"synthetic-flac-payload", 6),
        (AudioCodec.PCM, None, b"\x01\x00\x00" * 8, 8),
        (AudioCodec.FLAC, b"flac-header", b"synthetic-flac-payload", 8),
    ],
)
async def test_audio_callback_receives_negotiated_codec_payload_and_format(
    codec: AudioCodec, header: bytes | None, audio_data: bytes, channels: int
) -> None:
    """Binary dispatch preserves codec bytes and exposes their format and decoded header."""
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(channels=channels),
    )

    captured: list[tuple[int, bytes, AudioFormat, int]] = []
    client.add_audio_chunk_listener(
        lambda ts, payload, fmt, send_ahead: captured.append((ts, payload, fmt, send_ahead))
    )

    connection = SendspinConnection(client)
    connection._activities = [Activity.PLAYBACK]  # noqa: SLF001
    await connection._handle_stream_start(  # noqa: SLF001
        StreamStartMessage(
            payload=StreamStartPayload(
                player=StreamStartPlayer(
                    codec=codec,
                    sample_rate=48_000,
                    channels=channels,
                    bit_depth=24,
                    codec_header=base64.b64encode(header).decode() if header is not None else None,
                )
            )
        )
    )
    connection._handle_binary_message(  # noqa: SLF001
        pack_player_audio_header(123_456, 40_000) + audio_data
    )

    assert len(captured) == 1
    ts, payload, fmt, send_ahead = captured[0]
    assert ts == 123_456
    assert send_ahead == 40_000
    assert payload == audio_data
    assert fmt.codec == codec
    assert fmt.pcm_format.sample_rate == 48_000
    assert fmt.pcm_format.channels == channels
    assert fmt.pcm_format.bit_depth == 24
    assert fmt.codec_header == header
