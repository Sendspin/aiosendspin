"""Tests for the simplified PlayerV1Role (v1) implementation."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from aiosendspin.models import AudioCodec
from aiosendspin.models.core import (
    ClientStatePayload,
    StreamClearMessage,
    StreamEndMessage,
    StreamRequestFormatPayload,
    StreamStartMessage,
)
from aiosendspin.models.player import (
    ClientHelloPlayerSupport,
    MultichannelGroup,
    MultichannelSpeaker,
    PlayerStatePayload,
    StreamRequestFormatPlayer,
    SupportedAudioFormat,
)
from aiosendspin.models.types import BinaryMessageType, PlayerCommand
from aiosendspin.server.audio import AudioFormat
from aiosendspin.server.roles import PlayerV1Role
from aiosendspin.server.roles.base import AudioChunk, AudioRequirements, StreamRequirements
from aiosendspin.server.roles.player.audio_transformers import FlacEncoder, PcmPassthrough
from aiosendspin.server.roles.player.events import (
    MinBufferChangedEvent,
    MultichannelGroupChangedEvent,
    OutputDelayChangedEvent,
    RequiredLeadTimeChangedEvent,
    VolumeChangedEvent,
)

# --- Basic properties ---


def _make_client_stub() -> MagicMock:
    client = MagicMock()
    state_store: dict[str, object] = {}

    def get_or_create_role_state(family: str, cls: type[object]) -> object:
        state_store.setdefault(family, cls())
        return state_store[family]

    client.get_or_create_role_state.side_effect = get_or_create_role_state
    client.info = MagicMock()
    client.info.player_support = None
    client.group = MagicMock()
    client._server = MagicMock()  # noqa: SLF001
    client._logger = MagicMock()  # noqa: SLF001
    client.client_id = "test-client"
    client.connection = None
    client.send_role_message = MagicMock()
    return client


def test_player_role_has_role_id() -> None:
    """PlayerV1Role has role_id of 'player@v1'."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    assert role.role_id == "player@v1"


def test_player_client_state_deviations_flags_legacy_player_state() -> None:
    """A nested legacy player.state is a deviation even when available is present."""
    role = PlayerV1Role(client=_make_client_stub())
    reasons = role.client_state_deviations(
        ClientStatePayload(available=True, player=PlayerStatePayload(state="synchronized"))
    )
    assert any("player.state" in r for r in reasons)


def test_player_client_state_deviations_accepts_compliant_state() -> None:
    """A compliant client/state carrying `available` reports no deviations."""
    role = PlayerV1Role(client=_make_client_stub())
    deviations = role.client_state_deviations(
        ClientStatePayload(
            available=True,
            player=PlayerStatePayload(
                output_delay_ms=0,
                required_lead_time_ms=100,
                min_buffer_ms=200,
                supported_commands=[],
            ),
        )
    )
    assert deviations == []


@pytest.mark.asyncio
async def test_player_on_client_state_uses_legacy_state_when_available_absent() -> None:
    """on_client_state derives availability from legacy player.state when available is absent."""
    client = _make_client_stub()
    client.handle_availability_change = AsyncMock()
    role = PlayerV1Role(client=client)
    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(state="external_source")))
    await asyncio.sleep(0)
    client.handle_availability_change.assert_awaited_once_with(available=False)


@pytest.mark.asyncio
async def test_player_on_client_state_ignores_legacy_state_when_available_present() -> None:
    """on_client_state does not derive availability from player.state when available is present."""
    client = _make_client_stub()
    client.handle_availability_change = AsyncMock()
    role = PlayerV1Role(client=client)
    role.on_client_state(
        ClientStatePayload(available=True, player=PlayerStatePayload(state="synchronized"))
    )
    await asyncio.sleep(0)
    client.handle_availability_change.assert_not_called()


def test_player_role_initial_state_deviations_flags_missing_player_object() -> None:
    """An active player whose initial state carries no player object is reported incomplete."""
    role = PlayerV1Role(client=_make_client_stub())
    assert role.initial_state_deviations(ClientStatePayload(available=True)) != []


def test_player_client_state_deviations_flags_missing_timing() -> None:
    """A player object present but missing the required timing fields is reported incomplete."""
    role = PlayerV1Role(client=_make_client_stub())
    assert (
        role.client_state_deviations(
            ClientStatePayload(available=True, player=PlayerStatePayload(volume=50))
        )
        != []
    )


def test_player_role_initial_state_deviations_accepts_complete_timing() -> None:
    """A player initial state with all required timing fields is accepted."""
    role = PlayerV1Role(client=_make_client_stub())
    payload = ClientStatePayload(
        available=True,
        player=PlayerStatePayload(
            output_delay_ms=0, required_lead_time_ms=100, min_buffer_ms=200, supported_commands=[]
        ),
    )
    assert role.initial_state_deviations(payload) == []


def _stub_with_player_support(legacy_commands: list[PlayerCommand] | None = None) -> MagicMock:
    client = _make_client_stub()
    client.info.player_support = ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16)
        ],
        buffer_capacity=100_000,
        supported_commands=legacy_commands,
    )
    return client


def _complete_timing_state(**overrides: object) -> ClientStatePayload:
    fields: dict[str, object] = {
        "output_delay_ms": 0,
        "required_lead_time_ms": 100,
        "min_buffer_ms": 200,
        "supported_commands": [],
    }
    fields.update(overrides)
    return ClientStatePayload(available=True, player=PlayerStatePayload(**fields))  # type: ignore[arg-type]


def test_player_client_state_deviations_flags_missing_supported_commands() -> None:
    """A player state without supported_commands is reported incomplete."""
    role = PlayerV1Role(client=_stub_with_player_support())
    reasons = role.client_state_deviations(_complete_timing_state(supported_commands=None))
    assert any("supported_commands" in r for r in reasons)


def test_player_client_state_deviations_flags_missing_volume() -> None:
    """A player whose state declares the volume command but omits volume is flagged."""
    role = PlayerV1Role(client=_stub_with_player_support())
    reasons = role.client_state_deviations(
        _complete_timing_state(supported_commands=[PlayerCommand.VOLUME])
    )
    assert any("volume" in r for r in reasons)


def test_player_client_state_deviations_flags_missing_muted() -> None:
    """A player whose state declares the mute command but omits muted is flagged."""
    role = PlayerV1Role(client=_stub_with_player_support())
    reasons = role.client_state_deviations(
        _complete_timing_state(supported_commands=[PlayerCommand.MUTE])
    )
    assert any("muted" in r for r in reasons)


def test_player_client_state_deviations_accepts_declared_commands_reported() -> None:
    """Declared volume/mute commands with their values present are accepted."""
    role = PlayerV1Role(client=_stub_with_player_support())
    payload = _complete_timing_state(
        volume=50, muted=False, supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE]
    )
    assert role.client_state_deviations(payload) == []


def test_player_client_state_deviations_reads_payload_commands() -> None:
    """The state's own list is checked, not the role's previously stored one."""
    role = PlayerV1Role(client=_stub_with_player_support())
    role.state_supported_commands = [PlayerCommand.VOLUME]
    assert role.client_state_deviations(_complete_timing_state()) == []


# DEPRECATED(spec-pr-177): remove in aiosendspin <version>
def test_player_client_state_deviations_legacy_hello_commands() -> None:
    """A pre-#177 hello's commands stand in for an omitted state list, without a second flag."""
    role = PlayerV1Role(client=_stub_with_player_support([PlayerCommand.VOLUME]))
    reasons = role.client_state_deviations(_complete_timing_state(supported_commands=None))
    assert reasons == ["omitted volume despite declaring the volume command"]


# DEPRECATED(spec-pr-195): remove in aiosendspin <version>
def test_player_role_flags_undeclared_format_request() -> None:
    """A request for a format not in the client's declared supported_formats is flagged."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.on_stream_request_format(
        StreamRequestFormatPayload(player=StreamRequestFormatPlayer(sample_rate=96000))
    )
    client.flag_noncompliance.assert_called_once()


# DEPRECATED(spec-pr-195): remove in aiosendspin <version>
def test_player_role_no_flag_for_declared_format_request() -> None:
    """A request matching a declared supported_format is not flagged."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.on_stream_request_format(
        StreamRequestFormatPayload(player=StreamRequestFormatPlayer(sample_rate=48000))
    )
    client.flag_noncompliance.assert_not_called()


# DEPRECATED(spec-pr-195): remove in aiosendspin <version>
def test_player_role_codec_only_request_from_opus_falls_back_to_16_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A codec-only request away from opus does not carry over opus's ignored bit_depth."""
    monkeypatch.setattr("aiosendspin.server.roles.player.capabilities.opus_available", lambda: True)
    client = _make_client_stub()
    pcm = SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16)
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.OPUS, channels=2, sample_rate=48000, bit_depth=0),
        pcm,
    )
    role = PlayerV1Role(client=client)
    role._ensure_preferred_format()  # noqa: SLF001

    role.on_stream_request_format(
        StreamRequestFormatPayload(player=StreamRequestFormatPlayer(codec=AudioCodec.PCM))
    )

    assert role._client_format == pcm  # noqa: SLF001


def test_player_role_accepts_read_only_volume() -> None:
    """A volume reported without the volume command is applied and surfaced, not flagged."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = _complete_timing_state(volume=50, required_lead_time_ms=250, min_buffer_ms=1000)

    assert role.client_state_deviations(payload) == []
    role.on_client_state(payload)

    assert role.volume == 50
    client._signal_event.assert_called_once_with(VolumeChangedEvent(volume=50, muted=False))  # noqa: SLF001
    role.set_volume(20)
    client.send_message.assert_not_called()


def test_player_role_accepts_read_only_muted() -> None:
    """A muted state reported without the mute command is applied and surfaced, not flagged."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = _complete_timing_state(muted=True, required_lead_time_ms=250, min_buffer_ms=1000)

    assert role.client_state_deviations(payload) == []
    role.on_client_state(payload)

    assert role.muted is True
    client._signal_event.assert_called_once_with(VolumeChangedEvent(volume=100, muted=True))  # noqa: SLF001
    role.set_mute(False)
    client.send_message.assert_not_called()


def test_player_role_has_role_family() -> None:
    """PlayerV1Role has role_family of 'player'."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    assert role.role_family == "player"


def test_player_role_has_preferred_format_property() -> None:
    """PlayerV1Role exposes preferred_format property."""
    client = _make_client_stub()
    audio_format = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    role = PlayerV1Role(client=client, preferred_format=audio_format)
    assert role.preferred_format == audio_format


# --- StreamRequirements ---


def test_player_role_get_stream_requirements_returns_stream_requirements() -> None:
    """PlayerV1Role.get_stream_requirements() returns StreamRequirements."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    req = role.get_stream_requirements()
    assert isinstance(req, StreamRequirements)


# --- AudioRequirements ---


def test_player_role_get_audio_requirements_returns_stored_requirements() -> None:
    """PlayerV1Role.get_audio_requirements() returns stored requirements."""
    client = _make_client_stub()
    audio_req = AudioRequirements(sample_rate=48000, bit_depth=16, channels=2)
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    assert role.get_audio_requirements() is audio_req


def test_player_role_get_audio_requirements_returns_none_when_not_set() -> None:
    """PlayerV1Role.get_audio_requirements() returns None when not set."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    assert role.get_audio_requirements() is None


def test_player_role_get_audio_requirements_refreshes_when_channel_changes() -> None:
    """PlayerV1Role refreshes cached requirements if resolver channel changed."""
    client = _make_client_stub()
    cached_channel = uuid4()
    refreshed_channel = uuid4()
    client.group.get_channel_for_player.return_value = refreshed_channel

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
        channel_id=cached_channel,
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    refreshed_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
        channel_id=refreshed_channel,
    )

    def _refresh(*, force: bool = False) -> None:
        assert force is True
        role._audio_requirements = refreshed_req  # noqa: SLF001

    role._ensure_audio_requirements = MagicMock(side_effect=_refresh)  # type: ignore[method-assign]  # noqa: SLF001

    req = role.get_audio_requirements()

    role._ensure_audio_requirements.assert_called_once()  # type: ignore[attr-defined]  # noqa: SLF001
    assert req is refreshed_req


# --- BinaryHandling ---


def test_player_role_get_binary_handling_returns_handling_for_audio_chunk() -> None:
    """PlayerV1Role returns BinaryHandling for AUDIO_CHUNK message type."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    handling = role.get_binary_handling(BinaryMessageType.AUDIO_CHUNK.value)

    assert handling is not None
    assert handling.drop_late is True
    assert handling.buffer_track is True


def test_player_role_get_binary_handling_returns_none_for_unknown_type() -> None:
    """PlayerV1Role returns None for unknown message types."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    handling = role.get_binary_handling(999)  # Unknown type

    assert handling is None


# --- on_connect / on_disconnect ---


def test_player_role_on_connect_resets_stream_state() -> None:
    """on_connect() resets stream started flag."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role._stream_started = True  # noqa: SLF001
    role.on_connect()
    assert role._stream_started is False  # noqa: SLF001


def test_player_role_on_disconnect_resets_stream_state() -> None:
    """on_disconnect() resets stream started flag."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role._stream_started = True  # noqa: SLF001
    role.on_disconnect()
    assert role._stream_started is False  # noqa: SLF001


# --- on_stream_start ---


def test_player_role_on_stream_start_sets_pending_flag() -> None:
    """on_stream_start() sets _pending_stream_start to True (deferred send)."""
    client = _make_client_stub()
    client.send_message = MagicMock()

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = MagicMock()  # noqa: SLF001

    role.on_stream_start()

    # Message is deferred until first audio chunk
    client.send_role_message.assert_not_called()
    assert role._pending_stream_start is True  # noqa: SLF001


def test_player_role_on_stream_start_resets_binary_timing() -> None:
    """on_stream_start() should reset stale late-drop timing and log state."""
    client = _make_client_stub()

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_start_time_us = 12345  # noqa: SLF001
    role._late_skips_since_log = 4  # noqa: SLF001
    role._last_late_log_s = 42.0  # noqa: SLF001

    role.on_stream_start()

    assert role._stream_start_time_us is None  # noqa: SLF001
    assert role._late_skips_since_log == 0  # noqa: SLF001
    assert role._last_late_log_s is None  # noqa: SLF001
    assert role._pending_stream_start is True  # noqa: SLF001


def test_player_role_on_audio_chunk_sends_deferred_stream_start_with_pcm() -> None:
    """on_audio_chunk() sends deferred stream/start with PCM codec."""
    client = _make_client_stub()
    client.send_message = MagicMock()
    client.send_binary = MagicMock(return_value=True)

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._pending_stream_start = True  # noqa: SLF001

    chunk = AudioChunk(data=b"\x00" * 100, timestamp_us=0, duration_us=25000, byte_count=100)
    role.on_audio_chunk(chunk)

    client.send_role_message.assert_called_once()
    _role, msg = client.send_role_message.call_args.args
    assert isinstance(msg, StreamStartMessage)
    assert msg.payload.player.sample_rate == 48000
    assert msg.payload.player.bit_depth == 16
    assert msg.payload.player.channels == 2
    assert msg.payload.player.codec == AudioCodec.PCM
    assert msg.payload.player.codec_header is None
    assert role._pending_stream_start is False  # noqa: SLF001
    assert role._stream_started is True  # noqa: SLF001


def test_player_role_on_audio_chunk_sends_deferred_stream_start_with_flac() -> None:
    """on_audio_chunk() sends deferred stream/start with FLAC codec and header."""
    client = _make_client_stub()
    client.send_message = MagicMock()
    client.send_binary = MagicMock(return_value=True)

    encoder = FlacEncoder(sample_rate=48000, bit_depth=16, channels=2)
    # Force encoder to initialize so we get a header
    encoder._ensure_initialized()  # noqa: SLF001

    audio_req = AudioRequirements(sample_rate=48000, bit_depth=16, channels=2, transformer=encoder)
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._pending_stream_start = True  # noqa: SLF001

    chunk = AudioChunk(data=b"\x00" * 100, timestamp_us=0, duration_us=25000, byte_count=100)
    role.on_audio_chunk(chunk)

    client.send_role_message.assert_called_once()
    _role, msg = client.send_role_message.call_args.args
    assert isinstance(msg, StreamStartMessage)
    assert msg.payload.player.codec == AudioCodec.FLAC
    assert msg.payload.player.codec_header is not None  # FLAC has header
    assert role._pending_stream_start is False  # noqa: SLF001
    assert role._stream_started is True  # noqa: SLF001


def test_player_role_on_stream_start_sets_stream_started_flag_on_first_chunk() -> None:
    """_stream_started is set to True when stream/start is sent on first chunk."""
    client = _make_client_stub()
    client.send_message = MagicMock()
    client.send_binary = MagicMock(return_value=True)

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = False  # noqa: SLF001

    role.on_stream_start()
    assert role._stream_started is False  # noqa: SLF001 - not yet

    chunk = AudioChunk(data=b"\x00" * 100, timestamp_us=0, duration_us=25000, byte_count=100)
    role.on_audio_chunk(chunk)

    assert role._stream_started is True  # noqa: SLF001


def test_player_role_on_stream_start_noop_without_audio_requirements() -> None:
    """on_stream_start() is no-op when no audio requirements."""
    client = _make_client_stub()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001

    role.on_stream_start()

    client.send_role_message.assert_not_called()


def test_player_role_on_stream_start_noop_without_transport() -> None:
    """on_stream_start() is no-op when no transport."""
    client = _make_client_stub()
    client.send_message = MagicMock()

    audio_req = AudioRequirements(
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
    )
    role = PlayerV1Role(client=client, audio_requirements=audio_req)
    role._client.connection = None  # noqa: SLF001

    role.on_stream_start()

    client.send_role_message.assert_not_called()


# --- on_audio_chunk ---


def test_player_role_on_audio_chunk_sends_on_success() -> None:
    """on_audio_chunk() sends chunk when connected."""
    client = MagicMock()
    client.send_binary.return_value = True

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    chunk = AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=5)
    result = role.on_audio_chunk(chunk)

    assert result is None
    client.send_binary.assert_called_once()


def test_player_role_on_audio_chunk_leaves_header_to_connection() -> None:
    """on_audio_chunk() sends the raw payload and asks the connection for the header."""
    sent_data: list[tuple[bytes, dict[str, object]]] = []
    client = MagicMock()

    def capture_send(data: bytes, **kwargs: object) -> bool:
        sent_data.append((data, kwargs))
        return True

    client.send_binary.side_effect = capture_send

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    chunk = AudioChunk(data=b"\x01\x02\x03", timestamp_us=123_456, duration_us=25000, byte_count=3)
    role.on_audio_chunk(chunk)

    assert len(sent_data) == 1
    data, kwargs = sent_data[0]
    assert data == b"\x01\x02\x03"
    assert kwargs["message_type"] == BinaryMessageType.AUDIO_CHUNK.value
    assert kwargs["timestamp_us"] == 123_456
    assert kwargs["player_audio_header"] is True


def test_player_role_on_audio_chunk_passes_buffer_metadata() -> None:
    """on_audio_chunk() passes buffer tracking metadata to send_binary."""
    client = _make_client_stub()
    client.send_binary.return_value = True

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    chunk = AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=100)
    role.on_audio_chunk(chunk)

    call_kwargs = client.send_binary.call_args.kwargs
    assert call_kwargs["buffer_end_time_us"] == 1000 + 25000
    # The 13-byte audio chunk header counts with the payload.
    assert call_kwargs["buffer_byte_count"] == 13 + 100
    assert call_kwargs["duration_us"] == 25000


def test_player_role_output_delay_reaches_the_buffer_tracker() -> None:
    """The buffer end time stays raw; the tracker applies the latest reported output delay."""
    client = _make_client_stub()
    client.send_binary.return_value = True
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role.on_connect()
    role._stream_started = True  # noqa: SLF001
    tracker = role.get_buffer_tracker()
    assert tracker is not None

    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(output_delay_ms=500)))
    role.on_audio_chunk(
        AudioChunk(data=b"audio", timestamp_us=1_000_000, duration_us=25_000, byte_count=100)
    )

    assert client.send_binary.call_args.kwargs["buffer_end_time_us"] == 1_025_000
    assert tracker.output_delay_us == 500_000


def test_player_role_on_audio_chunk_ignores_send_return_value() -> None:
    """on_audio_chunk() is fire-and-forget and ignores send return values."""
    client = MagicMock()
    client.send_binary.return_value = None

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    chunk = AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=5)
    result = role.on_audio_chunk(chunk)

    assert result is None


def test_player_role_on_audio_chunk_drops_when_stream_not_started() -> None:
    """on_audio_chunk() drops stale chunks after lifecycle reset."""
    client = _make_client_stub()
    client.connection = MagicMock()

    role = PlayerV1Role(client=client)
    role._stream_started = False  # noqa: SLF001
    role._pending_stream_start = False  # noqa: SLF001

    chunk = AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=5)
    role.on_audio_chunk(chunk)

    client.send_role_message.assert_not_called()
    client.send_binary.assert_not_called()
    client._logger.debug.assert_called_once_with(  # noqa: SLF001
        "Dropping stale player audio chunk without active stream for %s",
        client.client_id,
    )


def test_player_role_on_audio_chunk_drops_silently_when_disconnected() -> None:
    """Disconnected stale chunks should be ignored without misleading logs."""
    client = _make_client_stub()

    role = PlayerV1Role(client=client)
    role._stream_started = False  # noqa: SLF001
    role._pending_stream_start = False  # noqa: SLF001

    chunk = AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=5)
    role.on_audio_chunk(chunk)

    client.send_role_message.assert_not_called()
    client.send_binary.assert_not_called()
    client._logger.debug.assert_not_called()  # noqa: SLF001


# --- on_stream_clear ---


def test_player_role_on_stream_clear_sends_message() -> None:
    """on_stream_clear() sends stream/clear message."""
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._client.connection.drop_queued_in_place_stream_start.return_value = 0  # noqa: SLF001
    role._buffer_tracker = None  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    role.on_stream_clear()

    client.send_role_message.assert_called_once()
    _role, msg = client.send_role_message.call_args.args
    assert isinstance(msg, StreamClearMessage)
    assert msg.payload.roles == ["player"]


def test_player_role_on_stream_clear_keeps_stream_started() -> None:
    """on_stream_clear() preserves _stream_started per spec.

    stream/clear discards buffered audio but does not end the stream, so
    the previously announced format stays valid and the role remains
    "started" from the client's perspective.
    """
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._client.connection.drop_queued_in_place_stream_start.return_value = 0  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001
    role._buffer_tracker = None  # noqa: SLF001

    role.on_stream_clear()

    assert role._stream_started is True  # noqa: SLF001


def test_player_role_on_stream_clear_resets_buffer_tracker() -> None:
    """on_stream_clear() resets buffer tracker if present."""
    client = MagicMock()
    client.send_message = MagicMock()
    buffer_tracker = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._buffer_tracker = buffer_tracker  # noqa: SLF001

    role.on_stream_clear()

    buffer_tracker.reset.assert_called_once()


def test_player_role_on_stream_clear_noop_without_transport() -> None:
    """on_stream_clear() is no-op when no transport."""
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = None  # noqa: SLF001

    role.on_stream_clear()

    client.send_role_message.assert_not_called()


# --- on_stream_end ---


def test_player_role_on_stream_end_sends_message() -> None:
    """on_stream_end() sends stream/end message."""
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._buffer_tracker = None  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    role.on_stream_end()

    client.send_role_message.assert_called_once()
    _role, msg = client.send_role_message.call_args.args
    assert isinstance(msg, StreamEndMessage)
    assert msg.payload.roles == ["player"]


def test_player_role_on_stream_end_resets_stream_started() -> None:
    """on_stream_end() resets _stream_started flag."""
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001
    role._buffer_tracker = None  # noqa: SLF001

    role.on_stream_end()

    assert role._stream_started is False  # noqa: SLF001


def test_player_role_on_stream_end_resets_buffer_tracker() -> None:
    """on_stream_end() resets buffer tracker if present."""
    client = MagicMock()
    client.send_message = MagicMock()
    buffer_tracker = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._buffer_tracker = buffer_tracker  # noqa: SLF001

    role.on_stream_end()

    buffer_tracker.reset.assert_called_once()


def test_player_role_on_stream_end_noop_without_transport() -> None:
    """on_stream_end() is no-op when no transport."""
    client = MagicMock()
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = None  # noqa: SLF001

    role.on_stream_end()

    client.send_role_message.assert_not_called()


def test_player_role_drops_audio_chunk_after_stream_end() -> None:
    """Chunks arriving after stream/end must be suppressed."""
    client = MagicMock()
    client.send_binary.return_value = True
    client.send_message = MagicMock()

    role = PlayerV1Role(client=client)
    role._client.connection = MagicMock()  # noqa: SLF001
    role._stream_started = True  # noqa: SLF001

    role.on_stream_end()
    role.on_audio_chunk(
        AudioChunk(data=b"audio", timestamp_us=1000, duration_us=25000, byte_count=5)
    )

    # only stream/end should be sent
    client.send_role_message.assert_called_once()
    client.send_binary.assert_not_called()


def test_player_role_on_group_changed_resets_buffer_and_timing() -> None:
    """on_group_changed() should reset stale buffer/timing state from old group."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    state = role._state()  # noqa: SLF001
    buffer_tracker = MagicMock()
    state.buffer_tracker = buffer_tracker
    role._stream_started = True  # noqa: SLF001
    role._pending_stream_start = True  # noqa: SLF001
    role._stream_start_time_us = 12345  # noqa: SLF001

    role.on_group_changed(object())

    buffer_tracker.reset.assert_called_once()
    assert role._stream_started is False  # noqa: SLF001
    assert role._pending_stream_start is False  # noqa: SLF001
    assert role._stream_start_time_us is None  # noqa: SLF001


# --- _ensure_preferred_format ---


def _make_player_support(*formats: SupportedAudioFormat) -> ClientHelloPlayerSupport:
    return ClientHelloPlayerSupport(
        supported_formats=list(formats),
        buffer_capacity=65536,
    )


def test_ensure_preferred_format_sets_format_from_compatible_list() -> None:
    """_ensure_preferred_format() picks compatible[0] as the preferred format."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)

    role._ensure_preferred_format()  # noqa: SLF001

    assert role._preferred_format == AudioFormat(sample_rate=48000, bit_depth=16, channels=2)  # noqa: SLF001
    assert role._preferred_codec == AudioCodec.FLAC  # noqa: SLF001


def test_ensure_preferred_format_resets_to_new_priority_on_reconnect() -> None:
    """On reconnect, _ensure_preferred_format() always resets to the new first priority.

    This holds even when the previously stored format is still in the compatible list.
    """
    client = _make_client_stub()

    # First connect: FLAC is first priority
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=96000, bit_depth=24),
    )
    role = PlayerV1Role(client=client)
    role._ensure_preferred_format()  # noqa: SLF001

    assert role._preferred_codec == AudioCodec.FLAC  # noqa: SLF001

    # Reconnect: client reorders — PCM 96k/24 is now first (e.g. user passed --audio-format)
    # FLAC is still in the list (compatible), but must no longer be preferred
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=96000, bit_depth=24),
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
    )
    role._ensure_preferred_format()  # noqa: SLF001

    assert role._preferred_format == AudioFormat(sample_rate=96000, bit_depth=24, channels=2)  # noqa: SLF001
    assert role._preferred_codec == AudioCodec.PCM  # noqa: SLF001


def test_set_preferred_format_persists_across_reconnect() -> None:
    """set_preferred_format() remains active after reconnect until cleared."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=96000, bit_depth=24),
    )
    role = PlayerV1Role(client=client)
    role._ensure_preferred_format()  # noqa: SLF001

    assert role.set_preferred_format(
        AudioFormat(sample_rate=96000, bit_depth=24, channels=2),
        AudioCodec.PCM,
    )

    # Reconnect with FLAC still first priority - sticky override should still win.
    role._ensure_preferred_format()  # noqa: SLF001
    assert role._preferred_format == AudioFormat(sample_rate=96000, bit_depth=24, channels=2)  # noqa: SLF001
    assert role._preferred_codec == AudioCodec.PCM  # noqa: SLF001


def test_set_preferred_format_codec_only_uses_first_matching_codec_format() -> None:
    """Codec-only override picks first compatible format for that codec."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=44100, bit_depth=16),
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=96000, bit_depth=24),
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)
    role._ensure_preferred_format()  # noqa: SLF001

    assert role.set_preferred_format(None, AudioCodec.FLAC)
    assert role._preferred_format == AudioFormat(sample_rate=44100, bit_depth=16, channels=2)  # noqa: SLF001
    assert role._preferred_codec == AudioCodec.FLAC  # noqa: SLF001


def test_set_preferred_format_clear_mid_stream_notifies_group() -> None:
    """Clearing override mid-stream should defer stream/start and invalidate caches."""
    client = _make_client_stub()
    client.group.has_active_stream = False
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=96000, bit_depth=24),
    )
    role = PlayerV1Role(client=client)
    role._ensure_preferred_format()  # noqa: SLF001
    assert role.set_preferred_format(
        AudioFormat(sample_rate=96000, bit_depth=24, channels=2),
        AudioCodec.PCM,
    )

    role._pending_stream_start = False  # noqa: SLF001
    client.group.on_role_format_changed.reset_mock()
    client.group.has_active_stream = True

    assert role.set_preferred_format(None)
    assert role._pending_stream_start is True  # noqa: SLF001
    client.group.on_role_format_changed.assert_called_once_with(role, resume_at_us=None)


def test_ensure_preferred_format_noop_when_no_player_support() -> None:
    """_ensure_preferred_format() does nothing when player_support is None."""
    client = _make_client_stub()
    client.info.player_support = None
    role = PlayerV1Role(client=client)
    role._preferred_format = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)  # noqa: SLF001

    role._ensure_preferred_format()  # noqa: SLF001

    # Unchanged — no support info yet
    assert role._preferred_format == AudioFormat(sample_rate=44100, bit_depth=16, channels=2)  # noqa: SLF001


def test_player_role_reconnect_without_encodable_format_clears_format() -> None:
    """A reconnect listing no encodable format drops the previous connection's format."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)
    role.on_connect()
    assert role.get_audio_requirements() is not None

    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=8),
    )
    role.on_connect()

    assert role.get_audio_requirements() is None


def test_preferred_format_override_used_as_fallback_when_no_client_support() -> None:
    """preferred_format returns _preferred_format_override when _preferred_format is None."""
    client = _make_client_stub()
    client.info.player_support = None
    override = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    role = PlayerV1Role(client=client, preferred_format=override)

    # _ensure_preferred_format() is a no-op without player_support, so override is used
    role._ensure_preferred_format()  # noqa: SLF001

    assert role.preferred_format is override


def test_preferred_format_override_superseded_after_client_hello() -> None:
    """Once client sends supported_formats, _ensure_preferred_format() uses the client list.

    The constructor override becomes irrelevant after the first client/hello.
    """
    client = _make_client_stub()
    override = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client, preferred_format=override)

    role._ensure_preferred_format()  # noqa: SLF001

    # _preferred_format now set from client hello, so override is shadowed
    assert role._preferred_format == AudioFormat(sample_rate=48000, bit_depth=16, channels=2)  # noqa: SLF001
    assert role.preferred_format == AudioFormat(sample_rate=48000, bit_depth=16, channels=2)


# --- Output delay ---


def test_output_delay_default_zero() -> None:
    """Output delay defaults to 0."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    assert role.output_delay_ms == 0


def test_on_client_state_updates_output_delay() -> None:
    """on_client_state() updates output_delay_ms and fires event."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = ClientStatePayload(player=PlayerStatePayload(output_delay_ms=300))
    role.on_client_state(payload)
    assert role.output_delay_ms == 300
    client._signal_event.assert_called_once()  # noqa: SLF001


def test_on_client_state_no_event_if_unchanged() -> None:
    """on_client_state() does not fire event when delay is unchanged."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = ClientStatePayload(player=PlayerStatePayload(output_delay_ms=0))
    role.on_client_state(payload)
    client._signal_event.assert_not_called()  # noqa: SLF001


def test_timing_defaults() -> None:
    """Lead time defaults to 250 ms and min buffer to 1000 ms."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    assert role.required_lead_time_ms == 250
    assert role.min_buffer_ms == 1000
    assert role.get_required_lead_time_us() == 250_000
    assert role.get_min_buffer_us() == 1_000_000


def test_on_client_state_updates_required_lead_time() -> None:
    """on_client_state() updates required_lead_time_ms and fires its event."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = ClientStatePayload(player=PlayerStatePayload(required_lead_time_ms=80))
    role.on_client_state(payload)
    assert role.required_lead_time_ms == 80
    assert role.get_required_lead_time_us() == 80_000
    event = client._signal_event.call_args[0][0]  # noqa: SLF001
    assert isinstance(event, RequiredLeadTimeChangedEvent)
    assert event.required_lead_time_ms == 80


def test_on_client_state_updates_min_buffer() -> None:
    """on_client_state() updates min_buffer_ms and fires its event."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = ClientStatePayload(player=PlayerStatePayload(min_buffer_ms=1500))
    role.on_client_state(payload)
    assert role.min_buffer_ms == 1500
    assert role.get_min_buffer_us() == 1_500_000
    event = client._signal_event.call_args[0][0]  # noqa: SLF001
    assert isinstance(event, MinBufferChangedEvent)
    assert event.min_buffer_ms == 1500


def test_timing_fields_above_server_maximum_are_clamped() -> None:
    """Timing values above the server maximums are stored as reported but honoured at them."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(required_lead_time_ms=45_000, min_buffer_ms=60_000)
        )
    )
    assert role.required_lead_time_ms == 45_000
    assert role.min_buffer_ms == 60_000
    assert role.get_required_lead_time_us() == 30_000_000
    assert role.get_min_buffer_us() == 5_000_000
    client.flag_noncompliance.assert_not_called()


def test_partial_client_state_does_not_reset_timing_fields() -> None:
    """A delta carrying only `volume` must leave timing fields and events untouched."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)

    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(
                volume=80,
                output_delay_ms=400,
                required_lead_time_ms=120,
                min_buffer_ms=600,
            )
        )
    )
    assert role.output_delay_ms == 400
    assert role.required_lead_time_ms == 120
    assert role.min_buffer_ms == 600

    client._signal_event.reset_mock()  # noqa: SLF001

    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(volume=70)))

    assert role.output_delay_ms == 400
    assert role.required_lead_time_ms == 120
    assert role.min_buffer_ms == 600
    emitted_types = [
        type(call.args[0])
        for call in client._signal_event.call_args_list  # noqa: SLF001
    ]
    assert OutputDelayChangedEvent not in emitted_types
    assert RequiredLeadTimeChangedEvent not in emitted_types
    assert MinBufferChangedEvent not in emitted_types
    assert VolumeChangedEvent in emitted_types


def test_explicit_zero_output_delay_in_delta_updates_field() -> None:
    """A delta of output_delay_ms=0 sets the field to 0 and fires its event."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(output_delay_ms=400)))
    assert role.output_delay_ms == 400

    client._signal_event.reset_mock()  # noqa: SLF001

    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(output_delay_ms=0)))

    assert role.output_delay_ms == 0
    event = client._signal_event.call_args[0][0]  # noqa: SLF001
    assert isinstance(event, OutputDelayChangedEvent)
    assert event.output_delay_ms == 0


def test_on_client_state_updates_supported_commands() -> None:
    """on_client_state() updates state_supported_commands."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    payload = ClientStatePayload(
        player=PlayerStatePayload(supported_commands=[PlayerCommand.SET_OUTPUT_DELAY])
    )
    role.on_client_state(payload)
    assert PlayerCommand.SET_OUTPUT_DELAY in role.state_supported_commands


def test_volume_and_mute_commands_follow_latest_state_list() -> None:
    """A mid-session supported_commands change alters which commands are sent."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE])
        )
    )
    role.set_volume(30)
    role.set_mute(True)
    assert [c.args[0].payload.player.command for c in client.send_message.call_args_list] == [
        PlayerCommand.VOLUME,
        PlayerCommand.MUTE,
    ]

    client.send_message.reset_mock()
    role.on_client_state(
        ClientStatePayload(player=PlayerStatePayload(supported_commands=[PlayerCommand.MUTE]))
    )
    role.set_volume(40)
    role.set_mute(False)
    assert [c.args[0].payload.player.command for c in client.send_message.call_args_list] == [
        PlayerCommand.MUTE
    ]

    client.send_message.reset_mock()
    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(volume=10)))
    role.set_mute(True)
    client.send_message.assert_called_once()


def test_volume_event_listener_sees_same_state_commands() -> None:
    """A listener reacting to VolumeChangedEvent gates on the commands from the same state."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    client._signal_event.side_effect = lambda _event: role.set_volume(20)  # noqa: SLF001

    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(volume=50, supported_commands=[PlayerCommand.VOLUME])
        )
    )

    client.send_message.assert_called_once()


def test_on_connect_resets_supported_commands() -> None:
    """A reconnecting player starts with no commands until its client/state declares them."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.VOLUME, PlayerCommand.SET_OUTPUT_DELAY]

    role.on_connect()

    assert role.state_supported_commands == []


def test_on_connect_clears_supported_commands_before_joining_group() -> None:
    """The group recomputes on join without the previous connection's commands."""
    client = _make_client_stub()
    client.info.player_support = _make_player_support(
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16),
    )
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.VOLUME, PlayerCommand.MUTE]
    seen_on_join: list[tuple[int | None, bool | None]] = []
    group_role = client.group.group_role.return_value
    group_role.subscribe.side_effect = lambda r: seen_on_join.append(
        (r.get_player_volume(), r.get_player_muted())
    )

    role.on_connect()

    assert seen_on_join == [(None, None)]


def test_player_volume_and_muted_require_supported_commands() -> None:
    """Reported volume/mute count for the group only while their commands are supported."""
    role = PlayerV1Role(client=_make_client_stub())

    role.on_client_state(
        ClientStatePayload(player=PlayerStatePayload(volume=40, muted=True, supported_commands=[]))
    )
    assert (role.volume, role.muted) == (40, True)
    assert role.get_player_volume() is None
    assert role.get_player_muted() is None

    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE])
        )
    )
    assert role.get_player_volume() == 40
    assert role.get_player_muted() is True


def test_supported_commands_change_emits_volume_event() -> None:
    """Adding or removing volume/mute support emits VolumeChangedEvent with unchanged values."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.on_client_state(
        ClientStatePayload(player=PlayerStatePayload(volume=40, supported_commands=[]))
    )

    for commands in ([PlayerCommand.VOLUME], [PlayerCommand.VOLUME, PlayerCommand.MUTE], []):
        client._signal_event.reset_mock()  # noqa: SLF001
        role.on_client_state(
            ClientStatePayload(player=PlayerStatePayload(supported_commands=commands))
        )
        client._signal_event.assert_called_once_with(  # noqa: SLF001
            VolumeChangedEvent(volume=40, muted=False)
        )

    client._signal_event.reset_mock()  # noqa: SLF001
    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(supported_commands=[PlayerCommand.SET_OUTPUT_DELAY])
        )
    )
    client._signal_event.assert_not_called()  # noqa: SLF001


# DEPRECATED(spec-pr-177): remove in aiosendspin <version>
def test_legacy_hello_commands_apply_from_first_state() -> None:
    """A pre-#177 hello's commands apply once a client/state arrives, even one without a list."""
    client = _stub_with_player_support([PlayerCommand.VOLUME, PlayerCommand.MUTE])
    role = PlayerV1Role(client=client)

    role.on_connect()
    role.set_volume(30)
    client.send_message.assert_not_called()

    role.on_client_state(ClientStatePayload(player=PlayerStatePayload(volume=50)))
    assert role.state_supported_commands == [PlayerCommand.VOLUME, PlayerCommand.MUTE]
    role.set_volume(30)
    client.send_message.assert_called_once()


# DEPRECATED(spec-pr-177): remove in aiosendspin <version>
def test_legacy_hello_commands_extend_state_list() -> None:
    """A pre-#177 state list is kept alongside the hello's commands, not in place of them."""
    client = _stub_with_player_support([PlayerCommand.VOLUME, PlayerCommand.MUTE])
    role = PlayerV1Role(client=client)
    role.on_connect()

    role.on_client_state(
        ClientStatePayload(
            player=PlayerStatePayload(
                supported_commands=[PlayerCommand.SET_STATIC_DELAY, PlayerCommand.VOLUME]
            )
        )
    )
    assert role.state_supported_commands == [
        PlayerCommand.VOLUME,
        PlayerCommand.MUTE,
        PlayerCommand.SET_STATIC_DELAY,
    ]


def test_set_output_delay_sends_command() -> None:
    """set_output_delay() sends command when client supports it."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_OUTPUT_DELAY]
    role.set_output_delay(500)
    client.send_message.assert_called_once()


def test_set_output_delay_noop_without_support() -> None:
    """set_output_delay() is a no-op when client doesn't support it."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.set_output_delay(500)
    client.send_message.assert_not_called()


# DEPRECATED(spec-pr-164): remove in aiosendspin <version>
def test_set_output_delay_addresses_client_using_pre_rename_command() -> None:
    """A client that only declared set_static_delay still gets a delay command it understands."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_STATIC_DELAY]

    role.set_output_delay(500)

    client.send_message.assert_called_once()
    sent = client.send_message.call_args.args[0]
    assert sent.payload.player.command == PlayerCommand.SET_STATIC_DELAY
    assert sent.payload.player.output_delay_ms == 500
    assert sent.payload.player.to_dict() == {"command": "set_static_delay", "static_delay_ms": 500}


# DEPRECATED(spec-pr-164): remove in aiosendspin <version>
def test_set_output_delay_prefers_current_command_when_both_declared() -> None:
    """A client declaring both spellings is addressed with the current one."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_STATIC_DELAY, PlayerCommand.SET_OUTPUT_DELAY]

    role.set_output_delay(500)

    sent = client.send_message.call_args.args[0]
    assert sent.payload.player.command == PlayerCommand.SET_OUTPUT_DELAY


# DEPRECATED(spec-pr-164): remove in aiosendspin <version>
def test_player_client_state_deviations_flags_pre_rename_delay_key() -> None:
    """A client/state using static_delay_ms is a deviation."""
    role = PlayerV1Role(client=_make_client_stub())
    payload = ClientStatePayload(
        available=True,
        player=PlayerStatePayload.from_dict({"static_delay_ms": 250}),
    )
    reasons = role.client_state_deviations(payload)
    assert any("static_delay_ms" in r for r in reasons)


# DEPRECATED(spec-pr-164): remove in aiosendspin <version>
def test_player_client_state_deviations_flags_pre_rename_command_name() -> None:
    """Declaring set_static_delay in supported_commands is a deviation."""
    role = PlayerV1Role(client=_make_client_stub())
    payload = ClientStatePayload(
        available=True,
        player=PlayerStatePayload(supported_commands=[PlayerCommand.SET_STATIC_DELAY]),
    )
    reasons = role.client_state_deviations(payload)
    assert any("set_static_delay" in r for r in reasons)


# --- Multichannel groups ---

_GROUP = MultichannelGroup(
    id="dkq0o1sWbDR216UH6JWUM70eQpyjPgJqPaGo-PGWC88",
    name="Living room",
    speakers=[MultichannelSpeaker(channel="front_left")],
)


def _multichannel_events(client: MagicMock) -> list[MultichannelGroup | None]:
    return [
        call.args[0].multichannel_group
        for call in client._signal_event.call_args_list  # noqa: SLF001
        if isinstance(call.args[0], MultichannelGroupChangedEvent)
    ]


def test_player_role_reports_the_multichannel_group_once_per_change() -> None:
    """A reported multichannel group is stored, with one event per change."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)

    role.on_client_state(_complete_timing_state(multichannel_group=_GROUP))
    role.on_client_state(_complete_timing_state(multichannel_group=_GROUP))

    assert role.multichannel_group == _GROUP
    assert _multichannel_events(client) == [_GROUP]


def test_player_role_absent_multichannel_group_means_none() -> None:
    """A player object without a multichannel group reports membership of none."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.on_client_state(_complete_timing_state(multichannel_group=_GROUP))

    role.on_client_state(_complete_timing_state())

    assert role.multichannel_group is None
    assert _multichannel_events(client) == [_GROUP, None]


def test_player_role_keeps_the_multichannel_group_across_reconnect() -> None:
    """The multichannel group stays known while the client reconnects."""
    client = _make_client_stub()
    PlayerV1Role(client=client).on_client_state(_complete_timing_state(multichannel_group=_GROUP))

    role = PlayerV1Role(client=client)
    role.on_connect()

    assert role.multichannel_group == _GROUP


def test_player_role_flags_and_ignores_an_invalid_multichannel_group() -> None:
    """An invalid reported multichannel group is flagged and keeps the stored one."""
    client = _make_client_stub()
    role = PlayerV1Role(client=client)
    role.on_client_state(_complete_timing_state(multichannel_group=_GROUP))
    invalid = MultichannelGroup(id="short", speakers=[MultichannelSpeaker(channel="lfe")])
    state = _complete_timing_state(multichannel_group=invalid)

    reasons = role.client_state_deviations(state)
    role.on_client_state(state)

    assert reasons == ["reported an invalid multichannel_group: id is not 43 base64url characters"]
    assert role.multichannel_group == _GROUP
    assert _multichannel_events(client) == [_GROUP]


def test_player_client_state_deviations_ignores_unknown_commands() -> None:
    """A supported command this implementation does not know is no deviation."""
    role = PlayerV1Role(client=_make_client_stub())
    state = ClientStatePayload(
        available=True,
        player=PlayerStatePayload.from_dict(
            {
                "output_delay_ms": 0,
                "required_lead_time_ms": 100,
                "min_buffer_ms": 200,
                "supported_commands": ["teleport"],
            }
        ),
    )

    assert role.client_state_deviations(state) == []


def test_set_multichannel_group_sends_the_group() -> None:
    """set_multichannel_group() sends the group to a player that lists the command."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_MULTICHANNEL_GROUP]

    role.set_multichannel_group(_GROUP)

    sent = client.send_message.call_args.args[0]
    assert sent.payload.player.command == PlayerCommand.SET_MULTICHANNEL_GROUP
    assert sent.payload.player.multichannel_group == _GROUP


def test_set_multichannel_group_none_removes_it() -> None:
    """set_multichannel_group(None) sends the command without a group."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_MULTICHANNEL_GROUP]

    role.set_multichannel_group(None)

    sent = client.send_message.call_args.args[0]
    assert sent.payload.player.to_dict() == {"command": "set_multichannel_group"}


def test_set_multichannel_group_noop_without_support() -> None:
    """set_multichannel_group() sends nothing to a player that does not list the command."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)

    role.set_multichannel_group(_GROUP)

    client.send_message.assert_not_called()


def test_set_multichannel_group_rejects_an_invalid_group() -> None:
    """set_multichannel_group() raises for a group outside the spec's limits."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_MULTICHANNEL_GROUP]

    with pytest.raises(ValueError, match="9 speakers"):
        role.set_multichannel_group(
            MultichannelGroup(id=_GROUP.id, speakers=[MultichannelSpeaker("lfe")] * 9)
        )
    client.send_message.assert_not_called()


@pytest.mark.parametrize(("speakers", "accepted"), [(1, True), (2, True), (3, False)])
def test_set_multichannel_group_needs_a_format_per_speaker_count(
    speakers: int, *, accepted: bool
) -> None:
    """A player gets more than one speaker only with a format of that many channels."""
    client = _stub_with_player_support()
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_MULTICHANNEL_GROUP]
    group = MultichannelGroup(id=_GROUP.id, speakers=[MultichannelSpeaker("lfe")] * speakers)

    if accepted:
        role.set_multichannel_group(group)
        client.send_message.assert_called_once()
    else:
        with pytest.raises(ValueError, match="3 channels"):
            role.set_multichannel_group(group)


def test_set_multichannel_group_counts_formats_this_server_cannot_encode() -> None:
    """The speaker count is checked against the formats the player declares, encodable or not."""
    client = _stub_with_player_support()
    client.info.player_support.supported_formats = [
        SupportedAudioFormat(codec=AudioCodec.PCM, channels=1, sample_rate=48000, bit_depth=16),
        SupportedAudioFormat(codec=AudioCodec.FLAC, channels=2, sample_rate=48000, bit_depth=32),
    ]
    role = PlayerV1Role(client=client)
    role.state_supported_commands = [PlayerCommand.SET_MULTICHANNEL_GROUP]
    assert role.get_supported_formats() == client.info.player_support.supported_formats[:1]

    role.set_multichannel_group(
        MultichannelGroup(id=_GROUP.id, speakers=[MultichannelSpeaker("lfe")] * 2)
    )

    client.send_message.assert_called_once()
