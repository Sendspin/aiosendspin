"""Tests for client-side codec-aware audio format handling."""

from __future__ import annotations

import base64
import math

import pytest

from aiosendspin.audio.codecs import create_decoder, create_encoder
from aiosendspin.audio.format import _convert_s24_to_s32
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


def _player_support(channels: int = 2) -> ClientHelloPlayerSupport:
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


def _tone_per_channel_pcm_24bit(channels: int, samples: int) -> bytes:
    """Return interleaved 24-bit PCM with a different tone and level on every channel."""
    return b"".join(
        round((50_000 + 20_000 * c) * math.sin(2 * math.pi * 110 * (c + 1) * n / 48_000)).to_bytes(
            3, "little", signed=True
        )
        for n in range(samples)
        for c in range(channels)
    )


def _split_channels_24bit(pcm: bytes, channels: int) -> list[bytes]:
    """Return the samples of each channel of interleaved 24-bit PCM, one entry per channel."""
    stride = channels * 3
    return [
        b"".join(pcm[i : i + 3] for i in range(c * 3, len(pcm), stride)) for c in range(channels)
    ]


@pytest.mark.parametrize("channels", [1, 3, 8])
def test_pcm_format_accepts_channel_count_in_player_range(channels: int) -> None:
    """PCMFormat accepts channel counts from 1 to 8."""
    fmt = PCMFormat(sample_rate=48_000, channels=channels, bit_depth=24)
    assert fmt.channels == channels
    assert fmt.frame_size == channels * 3


@pytest.mark.parametrize("channels", [0, 9])
def test_pcm_format_rejects_channel_count_outside_player_range(channels: int) -> None:
    """PCMFormat rejects a channel count outside 1 to 8."""
    with pytest.raises(ValueError, match="channels must be in range 1-8"):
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
    ("codec", "header", "audio_data"),
    [
        (AudioCodec.PCM, None, b"\x01\x00\x00\x02\x00\x00\x03\x00\x00\x04\x00\x00"),
        (AudioCodec.FLAC, b"flac-header", b"synthetic-flac-payload"),
    ],
)
async def test_audio_callback_receives_negotiated_codec_payload_and_format(
    codec: AudioCodec, header: bytes | None, audio_data: bytes
) -> None:
    """Binary dispatch preserves codec bytes and exposes their format and decoded header."""
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(),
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
                    channels=2,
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
    assert fmt.pcm_format.channels == 2
    assert fmt.pcm_format.bit_depth == 24
    assert fmt.codec_header == header


@pytest.mark.asyncio
@pytest.mark.parametrize("channels", [3, 6])
async def test_stream_start_delivers_multichannel_format_to_audio_callback(channels: int) -> None:
    """A stream/start with more than two channels reaches the audio callback."""
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(channels),
    )

    captured: list[AudioFormat] = []
    client.add_audio_chunk_listener(lambda _ts, _payload, fmt, _send_ahead: captured.append(fmt))

    connection = SendspinConnection(client)
    connection._activities = [Activity.PLAYBACK]  # noqa: SLF001
    await connection._handle_stream_start(  # noqa: SLF001
        StreamStartMessage(
            payload=StreamStartPayload(
                player=StreamStartPlayer(
                    codec=AudioCodec.PCM,
                    sample_rate=48_000,
                    channels=channels,
                    bit_depth=24,
                )
            )
        )
    )
    connection._handle_binary_message(  # noqa: SLF001
        pack_player_audio_header(123_456, 40_000) + (b"\x01\x00\x00" * channels)
    )

    assert len(captured) == 1
    assert captured[0].pcm_format.channels == channels
    assert captured[0].pcm_format.frame_size == channels * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", [AudioCodec.PCM, AudioCodec.FLAC])
async def test_six_channel_audio_keeps_every_channel_in_its_place(codec: AudioCodec) -> None:
    """Six channels of audio reach the callback intact and decode bit exact per channel."""
    channels = 6
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(channels),
    )
    captured: list[tuple[bytes, AudioFormat]] = []
    client.add_audio_chunk_listener(
        lambda _ts, payload, fmt, _ahead: captured.append((payload, fmt))
    )

    encoder = create_encoder(codec.value, sample_rate=48_000, bit_depth=24, channels=channels)
    pcm = _tone_per_channel_pcm_24bit(channels, 2 * encoder.frame_samples)
    # The FLAC encoder takes 24-bit audio in 32-bit containers.
    encoder_input = _convert_s24_to_s32(pcm) if codec is AudioCodec.FLAC else pcm
    chunks = [chunk for chunk, _ in encoder.process(encoder_input, 0, 0) + encoder.flush()]
    header = encoder.get_header()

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
    for chunk in chunks:
        connection._handle_binary_message(pack_player_audio_header(0, 40_000) + chunk)  # noqa: SLF001

    assert [payload for payload, _ in captured] == chunks
    fmt = captured[0][1]
    assert fmt.pcm_format.channels == channels
    assert fmt.pcm_format.frame_size == channels * 3
    decoder = create_decoder(
        fmt.codec.value,
        sample_rate=fmt.pcm_format.sample_rate,
        bit_depth=fmt.pcm_format.bit_depth,
        channels=fmt.pcm_format.channels,
        codec_header=fmt.codec_header,
    )
    decoded = b"".join(decoder.decode(payload) for payload, _ in captured) + decoder.flush()

    expected = _split_channels_24bit(pcm, channels)
    assert len(set(expected)) == channels
    assert len(decoded) == len(pcm)
    assert _split_channels_24bit(decoded, channels) == expected
