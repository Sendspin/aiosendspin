"""A client that holds a pairing record offers lasting settings only on paired sessions."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest

from aiosendspin.client.connection import SendspinConnection
from aiosendspin.models.core import (
    ActivatePairing,
    ClientLevelCommandPayload,
    ServerCommandPayload,
)
from aiosendspin.models.player import (
    ClientHelloPlayerSupport,
    MultichannelGroup,
    MultichannelSpeaker,
    PlayerCommandPayload,
    SupportedAudioFormat,
)
from aiosendspin.models.types import (
    AudioCodec,
    ClientLevelCommand,
    PairMethod,
    PlayerCommand,
    Roles,
)
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    ClientPairingStore,
    InMemoryClientPairingStore,
    PskCategory,
    ResolvedPsk,
)
from tests.conftest import ProbedPairingStore, make_sdk_client

_PSK = b"\x01" * 32


def _player_support() -> ClientHelloPlayerSupport:
    return ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48_000, bit_depth=16)
        ],
        buffer_capacity=100_000,
    )


async def _connection(
    category: PskCategory,
    *,
    holds_record: bool,
    store: ClientPairingStore | None = None,
    player_commands: tuple[PlayerCommand, ...] = (
        PlayerCommand.VOLUME,
        PlayerCommand.SET_OUTPUT_DELAY,
    ),
    client_commands: tuple[ClientLevelCommand, ...] = (ClientLevelCommand.SET_NAME,),
) -> tuple[SendspinConnection, list[dict[str, Any]]]:
    """Return a connected player connection keyed by `category`, and the messages it sends."""
    store = store or InMemoryClientPairingStore()
    if holds_record:
        await store.store_record(ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s"))
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(),
        state_supported_commands=list(player_commands),
        client_supported_commands=list(client_commands),
        pairing_store=store,
    )
    connection = SendspinConnection(client)
    sent: list[dict[str, Any]] = []

    async def _capture(payload: str) -> None:
        sent.append(json.loads(payload))

    connection._ws = MagicMock(closed=False)  # noqa: SLF001
    connection._connected = True  # noqa: SLF001
    connection._active_roles = [Roles.PLAYER.value]  # noqa: SLF001
    connection._send_message = _capture  # type: ignore[method-assign]  # noqa: SLF001
    connection._noise_psk = ResolvedPsk("psk-id", _PSK, category)  # noqa: SLF001
    client._admitted_connection = connection  # noqa: SLF001
    return connection, sent


def _player_commands(message: dict[str, Any]) -> list[str]:
    return list(message["payload"]["player"]["supported_commands"])


@pytest.mark.parametrize("category", [PskCategory.SENTINEL, PskCategory.PAIRING])
async def test_paired_client_omits_set_output_delay_on_unpaired_session(
    category: PskCategory,
) -> None:
    """A client holding a pairing record neither lists nor applies set_output_delay unpaired."""
    connection, sent = await _connection(category, holds_record=True)

    await connection.send_player_state(available=True, volume=50, muted=False)
    await connection._handle_server_command(  # noqa: SLF001
        _set_output_delay_command(250)
    )

    assert _player_commands(sent[-1]) == ["volume"]
    assert connection.output_delay_ms == 0.0


async def test_unpaired_client_offers_set_output_delay_on_unpaired_session() -> None:
    """A client holding no pairing record lists set_output_delay on an unpaired session."""
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=False)

    await connection.send_player_state(available=True, volume=50, muted=False)
    await connection._handle_server_command(  # noqa: SLF001
        _set_output_delay_command(250)
    )

    assert _player_commands(sent[-1]) == ["volume", "set_output_delay"]
    assert connection.output_delay_ms == 250.0


async def test_paired_session_offers_set_output_delay() -> None:
    """A client holding a pairing record lists set_output_delay on a paired session."""
    connection, sent = await _connection(PskCategory.LONG_TERM, holds_record=True)

    await connection.send_player_state(available=True, volume=50, muted=False)

    assert _player_commands(sent[-1]) == ["volume", "set_output_delay"]


async def test_state_after_promotion_to_paired_session_offers_set_output_delay() -> None:
    """The state resent once the session is paired lists set_output_delay again."""
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=True)
    await connection.send_player_state(available=True, volume=50, muted=False)

    connection._noise_psk = ResolvedPsk("psk-id", _PSK, PskCategory.LONG_TERM)  # noqa: SLF001
    await connection.send_full_player_state()

    assert _player_commands(sent[0]) == ["volume"]
    assert _player_commands(sent[1]) == ["volume", "set_output_delay"]


async def test_player_state_that_waited_on_the_pairing_store_reports_the_latest_values() -> None:
    """A player state that waited on the pairing store reports the volume and mute set meanwhile."""
    store = ProbedPairingStore()
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=False, store=store)
    hold = store.hold = asyncio.Event()

    first = asyncio.create_task(
        connection.send_player_state(available=True, volume=10, muted=False)
    )
    await asyncio.sleep(0)
    await connection.send_player_state(available=True, volume=20, muted=True)
    hold.set()
    await first

    players = [message["payload"]["player"] for message in sent]
    assert [(player["volume"], player["muted"]) for player in players] == [(20, True)] * 2


async def test_state_whose_store_read_ends_on_a_paired_session_offers_set_output_delay() -> None:
    """A state whose store read was pending while the session was paired lists the command."""
    store = ProbedPairingStore()
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=True, store=store)
    hold = store.hold = asyncio.Event()

    state = asyncio.create_task(
        connection.send_player_state(available=True, volume=50, muted=False)
    )
    await asyncio.sleep(0)
    connection._noise_psk = ResolvedPsk("psk-id", _PSK, PskCategory.LONG_TERM)  # noqa: SLF001
    hold.set()
    await state

    assert _player_commands(sent[-1]) == ["volume", "set_output_delay"]


async def test_client_without_paired_only_commands_never_reads_the_pairing_store() -> None:
    """A client that offers no paired-only command sends its state without reading the store."""
    store = ProbedPairingStore()
    connection, sent = await _connection(
        PskCategory.SENTINEL,
        holds_record=True,
        store=store,
        player_commands=(PlayerCommand.VOLUME,),
        client_commands=(),
    )
    store.fail_reads = True

    await connection.send_player_state(available=True, volume=50, muted=False)
    await connection.send_available(available=True)

    assert _player_commands(sent[0]) == ["volume"]


def _set_output_delay_command(delay_ms: int) -> ServerCommandPayload:
    return ServerCommandPayload(
        player=PlayerCommandPayload(
            command=PlayerCommand.SET_OUTPUT_DELAY, output_delay_ms=delay_ms
        )
    )


async def test_set_output_delay_listed_before_a_pairing_record_is_ignored_after_it() -> None:
    """A record stored after the state was sent stops set_output_delay on the unpaired session."""
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=False)
    await connection.send_player_state(available=True, volume=50, muted=False)
    assert _player_commands(sent[-1]) == ["volume", "set_output_delay"]

    await connection._client.pairing_store.store_record(  # noqa: SLF001
        ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
    )
    await connection._handle_server_command(  # noqa: SLF001
        _set_output_delay_command(250)
    )

    assert connection.output_delay_ms == 0.0


async def test_listed_command_is_ignored_after_a_pairing_record_once_no_longer_offered() -> None:
    """A listed command the app stopped offering is still refused once a record is held."""
    connection, _ = await _connection(PskCategory.SENTINEL, holds_record=False)
    await connection.send_player_state(available=True, volume=50, muted=False)
    client = connection._client  # noqa: SLF001
    await client.pairing_store.store_record(
        ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
    )
    client.state_supported_commands.remove(PlayerCommand.SET_OUTPUT_DELAY)

    await connection._handle_server_command(  # noqa: SLF001
        _set_output_delay_command(250)
    )

    assert connection.output_delay_ms == 0.0


async def test_command_is_accepted_when_the_session_is_paired_during_its_store_read() -> None:
    """The decision on an arriving command reads the session key after the store read."""
    store = ProbedPairingStore()
    connection, _ = await _connection(PskCategory.SENTINEL, holds_record=False, store=store)
    await connection.send_player_state(available=True, volume=50, muted=False)
    await store.store_record(ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s"))
    hold = store.hold = asyncio.Event()

    command = asyncio.create_task(
        connection._handle_server_command(_set_output_delay_command(250))  # noqa: SLF001
    )
    await store.holding.wait()
    connection._noise_psk = ResolvedPsk("psk-id", _PSK, PskCategory.LONG_TERM)  # noqa: SLF001
    hold.set()
    await command

    assert connection.output_delay_ms == 250.0


async def test_state_after_a_pairing_finalize_omits_paired_only_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Between a pairing finalize and the re-handshake, the unpaired session lists none of them."""
    connection, sent = await _connection(PskCategory.PAIRING, holds_record=False)
    connection._server_id = "server-1"  # noqa: SLF001
    connection._selected_pairing = ActivatePairing(method=PairMethod.PAIRING_PSK)  # noqa: SLF001

    async def _pair(
        *_: object, on_finalize: Callable[[], None], store: ClientPairingStore, **__: object
    ) -> None:
        on_finalize()
        await store.store_record(ClientPairingRecord(psk_id="new", psk=_PSK, server_id="server-1"))

    monkeypatch.setattr("aiosendspin.client.connection.run_pairing_psk_client", _pair)

    await connection._run_pairing_protocol(MagicMock(), 0)  # noqa: SLF001
    await connection.send_player_state(available=True, volume=50, muted=False)

    assert _player_commands(sent[-1]) == ["volume"]


@pytest.mark.parametrize(
    ("category", "holds_record", "offered"),
    [
        (PskCategory.SENTINEL, True, []),
        (PskCategory.SENTINEL, False, ["set_name"]),
        (PskCategory.LONG_TERM, True, ["set_name"]),
    ],
)
async def test_set_name_follows_the_pairing_rule(
    category: PskCategory, *, holds_record: bool, offered: list[str]
) -> None:
    """set_name is listed and applied only where the session may offer it."""
    connection, sent = await _connection(category, holds_record=holds_record)

    await connection.send_available(available=True)
    await connection._handle_server_command(  # noqa: SLF001
        ServerCommandPayload(
            client=ClientLevelCommandPayload(command=ClientLevelCommand.SET_NAME, name="Den")
        )
    )

    assert sent[0]["payload"]["client"]["supported_commands"] == offered
    assert (connection._client.client_name == "Den") == bool(offered)  # noqa: SLF001


async def test_set_name_listed_before_a_pairing_record_is_ignored_after_it() -> None:
    """A record stored after the state was sent stops set_name on the unpaired session."""
    connection, sent = await _connection(PskCategory.SENTINEL, holds_record=False)
    await connection.send_available(available=True)
    assert sent[-1]["payload"]["client"]["supported_commands"] == ["set_name"]

    await connection._client.pairing_store.store_record(  # noqa: SLF001
        ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
    )
    await connection._handle_server_command(  # noqa: SLF001
        ServerCommandPayload(
            client=ClientLevelCommandPayload(command=ClientLevelCommand.SET_NAME, name="Den")
        )
    )

    assert connection._client.client_name == "Test Client"  # noqa: SLF001


async def test_set_name_alone_is_not_listed_unpaired_while_a_record_is_held() -> None:
    """A client offering only set_name still leaves it out on an unpaired session with a record."""
    connection, sent = await _connection(
        PskCategory.SENTINEL, holds_record=True, player_commands=(PlayerCommand.VOLUME,)
    )

    await connection.send_available(available=True)

    assert sent[-1]["payload"]["client"]["supported_commands"] == []


@pytest.mark.parametrize(
    ("category", "holds_record", "offered"),
    [
        (PskCategory.SENTINEL, True, ["volume"]),
        (PskCategory.SENTINEL, False, ["volume", "set_multichannel_group"]),
        (PskCategory.LONG_TERM, True, ["volume", "set_multichannel_group"]),
    ],
)
async def test_set_multichannel_group_follows_the_pairing_rule(
    category: PskCategory, *, holds_record: bool, offered: list[str]
) -> None:
    """set_multichannel_group is listed only where the session may offer it."""
    connection, sent = await _connection(
        category,
        holds_record=holds_record,
        player_commands=(PlayerCommand.VOLUME, PlayerCommand.SET_MULTICHANNEL_GROUP),
    )

    await connection.send_player_state(available=True, volume=50, muted=False)

    assert _player_commands(sent[-1]) == offered


async def test_set_multichannel_group_listed_before_a_pairing_record_is_ignored_after_it() -> None:
    """A record stored after the state was sent stops set_multichannel_group unpaired."""
    connection, sent = await _connection(
        PskCategory.SENTINEL,
        holds_record=False,
        player_commands=(PlayerCommand.SET_MULTICHANNEL_GROUP,),
    )
    await connection.send_player_state(available=True, volume=50, muted=False)
    assert _player_commands(sent[-1]) == ["set_multichannel_group"]

    await connection._client.pairing_store.store_record(  # noqa: SLF001
        ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
    )
    await connection._handle_server_command(  # noqa: SLF001
        ServerCommandPayload(
            player=PlayerCommandPayload(
                command=PlayerCommand.SET_MULTICHANNEL_GROUP,
                multichannel_group=MultichannelGroup(
                    id="A" * 43, speakers=[MultichannelSpeaker(channel="lfe")]
                ),
            )
        )
    )

    assert connection._client.multichannel_group is None  # noqa: SLF001
