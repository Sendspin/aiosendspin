"""Player stream/start follows the latest client/state: its availability and its timing."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import pytest
from PIL import Image

from aiosendspin.models.artwork import ArtworkStatePayload
from aiosendspin.models.core import ClientHelloPayload, ClientStatePayload, StreamStartMessage
from aiosendspin.models.source import SourceStatePayload
from aiosendspin.models.types import AudioCodec, PlaybackStateType, Roles
from aiosendspin.models.visualizer import VisualizerStatePayload
from aiosendspin.noise.trust_store import PskCategory
from aiosendspin.server.audio import AudioFormat
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.clock import LoopClock
from aiosendspin.server.connection import SendspinConnection
from aiosendspin.server.group import SendspinGroup
from aiosendspin.server.push_stream import PushStream
from aiosendspin.server.roles.artwork.group import ArtworkGroupRole
from tests.server.test_group_add_client import _DummyConnection, _DummyServer, _make_player
from tests.server.test_group_add_client import _hello as _owner_hello
from tests.server.test_role_activation import (
    _ALTERNATE_FORMAT,
    _ARTWORK_CHANNEL,
    _PLAYER_STATE,
    _client,
    _connect,
    _hello,
    _set_approved,
)

_FORMAT = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)


@dataclass(slots=True)
class _Server(_DummyServer):
    allow_noncompliant_clients: bool = True


class _RecordingConnection(_DummyConnection):
    def __init__(self) -> None:
        super().__init__()
        self.binary_count = 0

    def send_binary(self, data: bytes, **kwargs: object) -> bool:  # noqa: ARG002
        self.binary_count += 1
        return True


def _player(server: _Server, client_id: str) -> tuple[SendspinClient, _RecordingConnection]:
    client = _make_player(server, client_id)
    connection = _RecordingConnection()
    client._connection = connection  # type: ignore[assignment]  # noqa: SLF001
    return client, connection


def _stream_starts(connection: _DummyConnection) -> list[object]:
    return [msg for _, msg in connection.role_messages if isinstance(msg, StreamStartMessage)]


async def _commit(stream: PushStream) -> None:
    stream.prepare_audio(bytes(4800 * 4), _FORMAT)
    await stream.commit_audio()


@pytest.mark.asyncio
async def test_start_stream_holds_stream_start_until_available() -> None:
    """A stream started for an unavailable player sends nothing until it becomes available."""
    loop = asyncio.get_running_loop()
    player, connection = _player(_Server(loop=loop, clock=LoopClock(loop)), "player")
    await player.handle_availability_change(available=False)

    stream = player.group.start_stream()
    await _commit(stream)

    assert _stream_starts(connection) == []
    assert connection.binary_count == 0

    await player.handle_availability_change(available=True)
    await _commit(stream)

    assert len(_stream_starts(connection)) == 1
    assert connection.binary_count > 0
    stream.stop()


@pytest.mark.asyncio
async def test_add_client_sends_no_stream_start_to_unavailable_player() -> None:
    """Adding an unavailable player to a playing group sends it no stream/start."""
    loop = asyncio.get_running_loop()
    server = _Server(loop=loop, clock=LoopClock(loop))
    owner, owner_connection = _player(server, "owner")
    joiner, joiner_connection = _player(server, "joiner")
    stream = owner.group.start_stream()
    await _commit(stream)
    await joiner.handle_availability_change(available=False)

    await owner.group.add_client(joiner)
    await _commit(stream)

    assert len(_stream_starts(owner_connection)) == 1
    assert _stream_starts(joiner_connection) == []
    assert joiner_connection.binary_count == 0
    stream.stop()


async def _joiner_in_playing_group(
    monkeypatch: pytest.MonkeyPatch, audio_s: int, hello: ClientHelloPayload | None = None
) -> tuple[SendspinConnection, PushStream]:
    """Return a connection awaiting its initial client/state, grouped with a playing owner."""
    conn, _fake = await _connect(hello or _hello([Roles.PLAYER.value]), send_state=False)
    conn._subscribe_activity_events()  # noqa: SLF001
    server = conn._server  # noqa: SLF001
    monkeypatch.setattr(
        server, "request_client_playback_connection", lambda _client_id: False, raising=False
    )
    joiner = _client(conn)
    owner = SendspinClient(server, client_id="owner")  # type: ignore[arg-type]
    SendspinGroup(server, owner)  # type: ignore[arg-type]
    owner.attach_connection(
        _RecordingConnection(),  # type: ignore[arg-type]
        client_info=_owner_hello("owner"),
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    owner.mark_connected()
    await owner.group.add_client(joiner)
    stream = owner.group.start_stream()
    # The owner's PCM is ready for immediate replay.
    stream.prepare_audio(bytes(48000 * audio_s * 4), _FORMAT)
    await stream.commit_audio()
    return conn, stream


def _queued_player_entries(conn: SendspinConnection) -> list[Any]:
    return [entry for _, _, entry in conn._role_queues.get("player", [])]  # noqa: SLF001


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [True, False])
async def test_initial_state_availability_applies_before_the_stream_join(
    available: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An initial client/state joins a playing group only when it reports available: true."""
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=2)

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=available, player=_PLAYER_STATE)
    )

    queued = _queued_player_entries(conn)
    starts = [entry for entry in queued if isinstance(entry.json_message, StreamStartMessage)]
    assert len(starts) == (1 if available else 0)
    assert any(entry.binary is not None for entry in queued) is available
    stream.stop()


@pytest.mark.asyncio
async def test_initial_state_timing_applies_before_the_stream_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The late-join replay starts at the lead the initial client/state reports."""
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=4)
    lead_ms = 1_500
    state = dataclasses.replace(_PLAYER_STATE, required_lead_time_ms=lead_ms, min_buffer_ms=0)
    now_us = conn._server.clock.now_us()  # noqa: SLF001

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=state)
    )

    binary = [entry for entry in _queued_player_entries(conn) if entry.binary is not None]
    assert binary
    assert min(entry.timestamp_us for entry in binary) >= now_us + lead_ms * 1_000
    stream.stop()


@pytest.mark.asyncio
async def test_player_available_after_initial_state_starts_near_the_playhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A player that opens unavailable starts at the playhead, not at the producer's tail."""
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=10)
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE)
    )
    now_us = conn._server.clock.now_us()  # noqa: SLF001

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    await _commit(stream)

    binary = [entry for entry in _queued_player_entries(conn) if entry.binary is not None]
    assert binary
    assert min(entry.timestamp_us for entry in binary) < now_us + 2_000_000
    stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reconnect_roles",
    [[Roles.PLAYER.value], [Roles.PLAYER.value, Roles.CONTROLLER.value]],
    ids=["warm", "cold"],
)
async def test_reconnecting_player_keeps_its_group_and_resumes_audio(
    reconnect_roles: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The available: false that opens a reconnect keeps the group; audio follows the true."""
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=2)
    joiner = _client(conn)
    group = joiner.group
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    await conn.disconnect()
    # The cold reconnect's changed hello calls a hook the mock server lacks.
    monkeypatch.setattr(
        conn._server,  # noqa: SLF001
        "_signal_client_updated",
        lambda _client_id: None,
        raising=False,
    )

    conn, _fake = await _connect(
        _hello(reconnect_roles),
        send_state=False,
        server=conn._server,  # type: ignore[arg-type]  # noqa: SLF001
    )
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE)
    )
    await _commit(stream)

    assert joiner.group is group
    assert _queued_player_entries(conn) == []

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    await _commit(stream)

    queued = _queued_player_entries(conn)
    assert len([e for e in queued if isinstance(e.json_message, StreamStartMessage)]) == 1
    assert any(entry.binary is not None for entry in queued)
    stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("hello_mid_commit", [False, True], ids=["between_commits", "mid_commit"])
async def test_warm_reconnect_resumes_without_a_gap_when_audio_precedes_the_state(
    hello_mid_commit: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audio committed between the reconnect hello and its client/state reaches the replay."""
    conn, _fake = await _connect(_hello([Roles.PLAYER.value]), send_state=False)
    server = conn._server  # noqa: SLF001
    monkeypatch.setattr(
        server, "request_client_playback_connection", lambda _client_id: False, raising=False
    )
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    stream = _client(conn).group.start_stream()
    for _ in range(3):
        await _commit(stream)
    await conn.disconnect()
    await _commit(stream)

    async def reconnect() -> SendspinConnection:
        new_conn, _fake = await _connect(
            _hello([Roles.PLAYER.value]),
            send_state=False,
            server=server,  # type: ignore[arg-type]
        )
        return new_conn

    if hello_mid_commit:
        original_resample = stream._resample_for_roles  # noqa: SLF001
        reconnected: list[SendspinConnection] = []

        async def resample_during_reconnect(*args: Any, **kwargs: Any) -> Any:
            if not reconnected:
                reconnected.append(await reconnect())
            return await original_resample(*args, **kwargs)

        monkeypatch.setattr(stream, "_resample_for_roles", resample_during_reconnect)
        await _commit(stream)
        conn = reconnected[0]
    else:
        conn = await reconnect()
        for _ in range(2):
            await _commit(stream)
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    await _commit(stream)

    binary = [entry for entry in _queued_player_entries(conn) if entry.binary is not None]
    assert len(binary) > 1
    for previous, entry in pairwise(binary):
        assert previous.binary is not None
        assert entry.timestamp_us == previous.timestamp_us + (previous.binary.duration_us or 0)
    stream.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", [AudioCodec.PCM, AudioCodec.FLAC])
@pytest.mark.parametrize("before_state", [True, False], ids=["before_state", "after_state"])
async def test_warm_reconnect_during_replay_uses_the_announced_format(
    monkeypatch: pytest.MonkeyPatch,
    codec: AudioCodec,
    before_state: bool,  # noqa: FBT001
) -> None:
    """A replay that spans a reconnect must wait for, and match, the new client/state."""
    monkeypatch.setattr(LoopClock, "now_us", lambda _self: 0)
    hello = _hello([Roles.PLAYER.value])
    assert hello.player_support is not None
    formats = hello.player_support.supported_formats
    flac = dataclasses.replace(formats[0], codec=AudioCodec.FLAC)
    formats.append(flac)
    audio_s = 4
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=audio_s, hello=hello)
    encoding = asyncio.Event()
    resume = asyncio.Event()
    encode = stream._encode_catchup_sequence  # noqa: SLF001

    async def paused_encode(*args: Any, **kwargs: Any) -> Any:
        encoding.set()
        await resume.wait()
        return await encode(*args, **kwargs)

    monkeypatch.setattr(stream, "_encode_catchup_sequence", paused_encode)
    flac_state = dataclasses.replace(_PLAYER_STATE, format=flac)
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=flac_state)
    )
    await asyncio.wait_for(encoding.wait(), timeout=2)
    peer = conn._server.get_or_create_client("peer")  # noqa: SLF001
    peer_connection = _RecordingConnection()
    peer_hello = _owner_hello("peer")
    assert peer_hello.player_support is not None
    peer_hello.player_support.supported_formats[:] = [flac]
    peer.attach_connection(
        peer_connection,  # type: ignore[arg-type]
        client_info=peer_hello,
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    peer.mark_connected()
    await _client(conn).group.add_client(peer)

    await conn.disconnect()
    conn, _fake = await _connect(
        hello,
        send_state=False,
        server=conn._server,  # type: ignore[arg-type]  # noqa: SLF001
    )
    if before_state:
        resume.set()
        await asyncio.gather(*stream._catchup_tasks.values())  # noqa: SLF001
        assert not _queued_player_entries(conn)

    state = flac_state if codec == AudioCodec.FLAC else _PLAYER_STATE
    await conn._handle_client_state(ClientStatePayload(available=True, player=state))  # noqa: SLF001
    resume.set()
    await asyncio.gather(*stream._catchup_tasks.values())  # noqa: SLF001

    queued = _queued_player_entries(conn)
    (start,) = [e.json_message for e in queued if isinstance(e.json_message, StreamStartMessage)]
    assert start.payload.player is not None
    assert start.payload.player.codec == codec
    audio = [e.binary.data for e in queued if e.binary is not None]
    assert peer_connection.binary_count > 0
    if codec == AudioCodec.PCM:
        assert b"".join(audio) == bytes(48000 * audio_s * 4)
    else:
        assert len(audio) == peer_connection.binary_count
    stream.stop()


@pytest.mark.asyncio
async def test_warm_reconnect_with_a_new_format_starts_near_the_playhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconnect that changes format replays from the playhead, not from audio committed since."""
    conn, _fake = await _connect(_hello([Roles.PLAYER.value]), send_state=False)
    server = conn._server  # noqa: SLF001
    monkeypatch.setattr(
        server, "request_client_playback_connection", lambda _client_id: False, raising=False
    )
    monkeypatch.setattr(server, "_signal_client_updated", lambda _client_id: None, raising=False)
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    stream = _client(conn).group.start_stream()
    for _ in range(20):
        await _commit(stream)
    await conn.disconnect()

    hello = _hello([Roles.PLAYER.value])
    assert hello.player_support is not None
    hello = dataclasses.replace(
        hello,
        player_support=dataclasses.replace(
            hello.player_support, supported_formats=[_ALTERNATE_FORMAT]
        ),
    )
    conn, _fake = await _connect(hello, send_state=False, server=server)  # type: ignore[arg-type]
    await _commit(stream)
    now_us = server.clock.now_us()
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )
    await asyncio.gather(*stream._catchup_tasks.values())  # noqa: SLF001

    binary = [entry for entry in _queued_player_entries(conn) if entry.binary is not None]
    assert binary
    assert min(entry.timestamp_us for entry in binary) < now_us + 1_000_000
    stream.stop()


@pytest.mark.asyncio
async def test_initial_unavailable_state_leaves_a_solo_group_playing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The available: false that opens a connection does not stop the client's solo group."""
    conn, _fake = await _connect(_hello([Roles.PLAYER.value]), send_state=False)
    monkeypatch.setattr(
        conn._server,  # noqa: SLF001
        "request_client_playback_connection",
        lambda _client_id: False,
        raising=False,
    )
    group = _client(conn).group
    stream = group.start_stream()

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE)
    )

    assert not _client(conn).available
    assert group.playback_state == PlaybackStateType.PLAYING
    stream.stop()


@pytest.mark.asyncio
async def test_first_state_after_roles_activate_leaves_a_solo_group_playing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first available: false on a connection opened without roles keeps its group playing."""
    conn, _fake = await _connect(_hello([Roles.PLAYER.value]), trusted=False)
    monkeypatch.setattr(
        conn._server,  # noqa: SLF001
        "request_client_playback_connection",
        lambda _client_id: False,
        raising=False,
    )
    await _set_approved(conn, trusted=True)
    group = _client(conn).group
    stream = group.start_stream()

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE)
    )

    assert not _client(conn).available
    assert group.playback_state == PlaybackStateType.PLAYING
    stream.stop()


@pytest.mark.asyncio
async def test_initial_unavailable_state_keeps_a_source_in_its_group() -> None:
    """The available: false that opens a source's connection keeps it in a shared group."""
    conn, _fake = await _connect(
        _hello([Roles.SOURCE.value]), send_state=False, category=PskCategory.LONG_TERM
    )
    source = _client(conn)
    owner = SendspinClient(conn._server, client_id="owner")  # type: ignore[arg-type]  # noqa: SLF001
    group = SendspinGroup(conn._server, owner)  # type: ignore[arg-type]  # noqa: SLF001
    await group.add_client(source)

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, source=SourceStatePayload())
    )

    assert source.group is group
    assert not source.available


@pytest.mark.asyncio
async def test_unavailable_after_the_initial_state_leaves_the_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later available: false moves the client to a solo group it stays in once available."""
    conn, stream = await _joiner_in_playing_group(monkeypatch, audio_s=2)
    joiner = _client(conn)
    group = joiner.group
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE)
    )
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE)
    )

    assert joiner.group is not group
    assert joiner.group.clients == [joiner]
    stream.stop()


@pytest.mark.asyncio
async def test_artwork_starts_with_the_current_image_once_available() -> None:
    """Artwork declared while unavailable gets its stream/start and current image once available."""
    conn, _fake = await _connect(_hello([Roles.ARTWORK.value]), send_state=False)
    group_role = _client(conn).group.group_role("artwork")
    assert isinstance(group_role, ArtworkGroupRole)
    await group_role.set_album_artwork(Image.new("RGB", (10, 10)))
    artwork = ArtworkStatePayload(channels=[_ARTWORK_CHANNEL])

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, artwork=artwork)
    )
    assert not conn._role_queues.get("artwork")  # noqa: SLF001

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, artwork=artwork)
    )
    for _ in range(200):
        queued = [entry for _, _, entry in sorted(conn._role_queues.get("artwork", []))]  # noqa: SLF001
        if any(entry.binary is not None for entry in queued):
            break
        await asyncio.sleep(0.01)

    assert isinstance(queued[0].json_message, StreamStartMessage)
    assert queued[1].binary is not None


@pytest.mark.asyncio
async def test_artwork_starts_with_the_channels_of_the_state_that_makes_it_available() -> None:
    """A client/state reporting available: true with new channels starts only those channels."""
    conn, _fake = await _connect(_hello([Roles.ARTWORK.value]), send_state=False)
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(
            available=False, artwork=ArtworkStatePayload(channels=[_ARTWORK_CHANNEL])
        )
    )
    channel = dataclasses.replace(_ARTWORK_CHANNEL, width=600)

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, artwork=ArtworkStatePayload(channels=[channel]))
    )

    starts = [
        entry.json_message.payload.artwork
        for _, _, entry in conn._role_queues.get("artwork", [])  # noqa: SLF001
        if isinstance(entry.json_message, StreamStartMessage)
    ]
    assert [start.channels[0].width for start in starts] == [channel.width]


@pytest.mark.asyncio
async def test_visualizer_stream_starts_once_the_reconnected_client_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A visualizer in a playing group gets stream/start only once the client is available."""
    conn, stream = await _joiner_in_playing_group(
        monkeypatch, audio_s=2, hello=_hello([Roles.PLAYER.value, Roles.VISUALIZER.value])
    )
    visualizer = VisualizerStatePayload(types=["loudness"], rate_max=30)

    def _visualizer_starts() -> list[Any]:
        return [
            entry
            for _, _, entry in conn._role_queues.get("visualizer", [])  # noqa: SLF001
            if isinstance(entry.json_message, StreamStartMessage)
        ]

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=False, player=_PLAYER_STATE, visualizer=visualizer)
    )
    await _commit(stream)
    assert _visualizer_starts() == []

    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, player=_PLAYER_STATE, visualizer=visualizer)
    )
    await _commit(stream)
    await asyncio.gather(*stream._catchup_tasks.values())  # noqa: SLF001

    assert len(_visualizer_starts()) == 1
    stream.stop()


@pytest.mark.asyncio
async def test_legacy_external_source_player_gets_stream_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client in the legacy `external_source` state gets stream/start to leave it."""
    conn, _fake = await _connect(_hello([Roles.PLAYER.value]))
    conn._subscribe_activity_events()  # noqa: SLF001
    monkeypatch.setattr(
        conn._server,  # noqa: SLF001
        "request_client_playback_connection",
        lambda _client_id: False,
        raising=False,
    )
    await conn._handle_client_state(  # noqa: SLF001
        ClientStatePayload.from_dict(
            {"state": "external_source", "player": _PLAYER_STATE.to_dict()}
        )
    )
    assert not _client(conn).available

    stream = _client(conn).group.start_stream()
    await _commit(stream)

    queued = _queued_player_entries(conn)
    assert len([e for e in queued if isinstance(e.json_message, StreamStartMessage)]) == 1
    assert any(entry.binary is not None for entry in queued)
    stream.stop()
