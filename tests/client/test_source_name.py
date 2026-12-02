"""The client keeps the name a server gives its input with set_name and reports it."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiosendspin.client import SendspinClient
from aiosendspin.client.connection import SendspinConnection
from aiosendspin.models.core import ServerCommandPayload
from aiosendspin.models.source import SourceCommandPayload
from aiosendspin.models.types import Activity, Roles, SignalState, SourceCommand
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    ClientPairingStore,
    PskCategory,
    ResolvedPsk,
)
from tests.conftest import ProbedPairingStore, make_sdk_client


def _connection(
    commands: list[SourceCommand] | None = None,
    *,
    name: str | None = None,
    source_active: bool = True,
    pairing_store: ClientPairingStore | None = None,
) -> tuple[SendspinClient, SendspinConnection, list[dict[str, Any]]]:
    """Return an admitted source connection, and the messages it sends."""
    client = make_sdk_client(
        client_name="Living room",
        roles=[Roles.SOURCE],
        source_supported_commands=commands,
        source_name=name,
        pairing_store=pairing_store,
    )
    connection = SendspinConnection(client)
    sent: list[dict[str, Any]] = []

    async def _capture(payload: str) -> None:
        sent.append(json.loads(payload))

    connection._ws = MagicMock(closed=False)  # noqa: SLF001
    connection._connected = True  # noqa: SLF001
    connection._active_roles = [Roles.SOURCE.value] if source_active else []  # noqa: SLF001
    connection._activities = [Activity.PLAYBACK]  # noqa: SLF001
    connection._send_message = _capture  # type: ignore[method-assign]  # noqa: SLF001
    connection.is_time_synchronized = lambda: True  # type: ignore[method-assign]
    connection.disconnect = AsyncMock()  # type: ignore[method-assign]
    client._admitted_connection = connection  # noqa: SLF001
    return client, connection, sent


def _set_name(name: str) -> ServerCommandPayload:
    return ServerCommandPayload(source=SourceCommandPayload(command="set_name", name=name))


def _source(message: dict[str, Any]) -> dict[str, Any]:
    return dict(message["payload"]["source"])


async def test_source_state_carries_commands_and_name() -> None:
    """A source offering set_name reports its commands and input name."""
    _, connection, sent = _connection([SourceCommand.SET_NAME], name="Record player")

    await connection.send_source_state()

    assert _source(sent[-1]) == {
        "signal": "absent",
        "supported_commands": ["set_name"],
        "name": "Record player",
    }


async def test_fixed_input_reports_its_name_without_commands() -> None:
    """An input with a fixed name reports it and lists no command."""
    _, connection, sent = _connection(name="Optical")

    await connection.send_source_state()

    assert _source(sent[-1]) == {"signal": "absent", "name": "Optical"}


async def test_set_name_names_the_input_and_reports_it() -> None:
    """set_name stores the name, notifies listeners and reports it."""
    client, connection, sent = _connection([SourceCommand.SET_NAME])
    names: list[str | None] = []
    client.add_source_name_listener(names.append)
    await connection.send_source_state()

    await connection._handle_server_command(_set_name("Record player"))  # noqa: SLF001

    assert client.source_name == "Record player"
    assert names == ["Record player"]
    assert _source(sent[-1])["name"] == "Record player"


async def test_set_name_with_an_empty_name_removes_it() -> None:
    """An empty name removes the input name, which is then left out of the state."""
    client, connection, sent = _connection([SourceCommand.SET_NAME], name="Record player")
    names: list[str | None] = []
    client.add_source_name_listener(names.append)
    await connection.send_source_state()

    await connection._handle_server_command(_set_name(""))  # noqa: SLF001

    assert client.source_name is None
    assert names == [None]
    assert "name" not in _source(sent[-1])


async def test_unlisted_set_name_is_ignored() -> None:
    """A set_name the source did not list leaves the name unchanged."""
    client, connection, sent = _connection(name="Optical")
    await connection.send_source_state()

    await connection._handle_server_command(_set_name("Record player"))  # noqa: SLF001

    assert client.source_name == "Optical"
    assert len(sent) == 1


async def test_overlong_set_name_closes_the_connection() -> None:
    """A source set_name with a name over 64 UTF-8 bytes is a protocol error."""
    client, connection, _ = _connection([SourceCommand.SET_NAME])
    await connection.send_source_state()
    message = {
        "type": "server/command",
        "payload": {"source": {"command": "set_name", "name": "é" * 33}},
    }

    await connection._handle_json_message(json.dumps(message), connection.now_us())  # noqa: SLF001
    assert connection._protocol_error_task is not None  # noqa: SLF001
    await connection._protocol_error_task  # noqa: SLF001

    connection.disconnect.assert_awaited_once()  # type: ignore[attr-defined]
    assert client.source_name is None


async def test_set_name_for_an_inactive_source_role_is_ignored_unvalidated() -> None:
    """A source object while the source role is inactive is ignored without validation."""
    client, connection, _ = _connection([SourceCommand.SET_NAME])
    await connection.send_source_state()
    connection._active_roles = []  # noqa: SLF001
    message = {
        "type": "server/command",
        "payload": {"source": {"command": "set_name", "name": "é" * 33}},
    }

    await connection._handle_json_message(json.dumps(message), connection.now_us())  # noqa: SLF001
    await connection._handle_server_command(_set_name("Record player"))  # noqa: SLF001

    assert connection._protocol_error_task is None  # noqa: SLF001
    assert client.source_name is None


async def test_local_set_source_name_reports_it() -> None:
    """A local rename notifies listeners once and reports the name, cut to 64 UTF-8 bytes."""
    client, _, sent = _connection()
    names: list[str | None] = []
    client.add_source_name_listener(names.append)

    await client.set_source_name("é" * 40)
    await client.set_source_name("é" * 40)

    assert client.source_name == "é" * 40
    assert names == ["é" * 40]
    assert _source(sent[-1])["name"] == "é" * 32


async def test_set_source_name_requires_the_source_role() -> None:
    """Naming the input of a client without the source role is refused."""
    client = make_sdk_client(client_name="Kitchen", roles=[Roles.CONTROLLER])

    with pytest.raises(ValueError, match="SOURCE role"):
        await client.set_source_name("Record player")


_PSK = b"\x01" * 32


@pytest.mark.parametrize(
    ("category", "holds_record", "offered"),
    [
        (PskCategory.SENTINEL, True, None),
        (PskCategory.SENTINEL, False, ["set_name"]),
        (PskCategory.LONG_TERM, True, ["set_name"]),
    ],
)
async def test_set_name_follows_the_pairing_rule(
    category: PskCategory, *, holds_record: bool, offered: list[str] | None
) -> None:
    """The source set_name is listed and applied only where the session may offer it."""
    client, connection, sent = _connection([SourceCommand.SET_NAME])
    connection._noise_psk = ResolvedPsk("psk-id", _PSK, category)  # noqa: SLF001
    if holds_record:
        await client.pairing_store.store_record(
            ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
        )

    await connection.send_source_state()
    await connection._handle_server_command(_set_name("Record player"))  # noqa: SLF001

    assert _source(sent[0]).get("supported_commands") == offered
    assert (client.source_name == "Record player") == bool(offered)


async def test_set_name_listed_before_a_pairing_record_is_ignored_after_it() -> None:
    """A record stored after the state was sent stops the source set_name unpaired."""
    client, connection, sent = _connection([SourceCommand.SET_NAME])
    connection._noise_psk = ResolvedPsk("psk-id", _PSK, PskCategory.SENTINEL)  # noqa: SLF001
    await connection.send_source_state()
    assert _source(sent[-1])["supported_commands"] == ["set_name"]

    await client.pairing_store.store_record(
        ClientPairingRecord(psk_id="psk-id", psk=_PSK, server_id="s")
    )
    await connection._handle_server_command(_set_name("Record player"))  # noqa: SLF001

    assert client.source_name is None


async def test_source_name_report_carries_the_signal_at_the_time_it_is_sent() -> None:
    """A source name report that waited on the pairing store sends the signal set meanwhile."""
    store = ProbedPairingStore()
    client, _, sent = _connection([SourceCommand.SET_NAME], pairing_store=store)
    hold = store.hold = asyncio.Event()

    rename = asyncio.create_task(client.set_source_name("Record player"))
    await asyncio.sleep(0)
    await client.set_source_signal(SignalState.PRESENT)
    hold.set()
    await rename

    assert [_source(message)["signal"] for message in sent] == ["present", "present"]
    assert [_source(message)["name"] for message in sent] == ["Record player"] * 2
