"""The client keeps the name a server gives it with set_name and reports it."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from aiosendspin.client import SendspinClient
from aiosendspin.client.connection import SendspinConnection
from aiosendspin.models.core import ClientLevelCommandPayload, ServerCommandPayload
from aiosendspin.models.types import ClientLevelCommand, Roles
from aiosendspin.noise.trust_store import ClientPairingStore
from tests.conftest import ProbedPairingStore, make_sdk_client


def _connection(
    commands: list[ClientLevelCommand] | None = None,
    *,
    active_roles: tuple[Roles, ...] = (Roles.CONTROLLER,),
    initial_state_sent: bool = True,
    pairing_store: ClientPairingStore | None = None,
) -> tuple[SendspinClient, SendspinConnection, list[dict[str, Any]]]:
    """Return an admitted connection of a client named Kitchen, and the messages it sends."""
    client = make_sdk_client(
        client_name="Kitchen",
        roles=[Roles.CONTROLLER],
        client_supported_commands=commands,
        pairing_store=pairing_store,
    )
    connection = SendspinConnection(client)
    sent: list[dict[str, Any]] = []

    async def _capture(payload: str) -> None:
        sent.append(json.loads(payload))

    connection._ws = MagicMock(closed=False)  # noqa: SLF001
    connection._connected = True  # noqa: SLF001
    connection._active_roles = [role.value for role in active_roles]  # noqa: SLF001
    connection._initial_state_sent = initial_state_sent  # noqa: SLF001
    connection._send_message = _capture  # type: ignore[method-assign]  # noqa: SLF001
    connection.disconnect = AsyncMock()  # type: ignore[method-assign]
    client._admitted_connection = connection  # noqa: SLF001
    return client, connection, sent


def _set_name(name: str) -> ServerCommandPayload:
    return ServerCommandPayload(
        client=ClientLevelCommandPayload(command=ClientLevelCommand.SET_NAME, name=name)
    )


async def test_client_state_carries_the_client_object() -> None:
    """A client offering set_name reports its commands and name in client/state."""
    _, connection, sent = _connection([ClientLevelCommand.SET_NAME])

    await connection.send_available(available=True)

    assert sent[-1]["payload"]["client"] == {"supported_commands": ["set_name"], "name": "Kitchen"}


async def test_client_state_omits_the_client_object_without_client_commands() -> None:
    """A client offering no client-level command sends no client object."""
    _, connection, sent = _connection()

    await connection.send_available(available=True)

    assert "client" not in sent[-1]["payload"]


async def test_set_name_renames_the_client_and_reports_it() -> None:
    """set_name stores the name, notifies listeners, reports it and uses it in the hello."""
    client, connection, sent = _connection([ClientLevelCommand.SET_NAME])
    names: list[str] = []
    client.add_client_name_listener(names.append)
    await connection.send_available(available=True)

    await connection._handle_server_command(_set_name("Den"))  # noqa: SLF001

    hello = await connection._build_client_hello()  # noqa: SLF001
    assert client.client_name == "Den"
    assert names == ["Den"]
    assert sent[-1]["payload"]["client"]["name"] == "Den"
    assert hello.payload.name == "Den"


async def test_unlisted_set_name_is_ignored() -> None:
    """A set_name the client did not list leaves the name unchanged."""
    client, connection, sent = _connection()
    await connection.send_available(available=True)

    await connection._handle_server_command(_set_name("Den"))  # noqa: SLF001

    assert client.client_name == "Kitchen"
    assert len(sent) == 1


async def test_overlong_set_name_closes_the_connection() -> None:
    """A set_name with a name over 64 UTF-8 bytes is a protocol error."""
    client, connection, _ = _connection([ClientLevelCommand.SET_NAME])
    await connection.send_available(available=True)
    message = {
        "type": "server/command",
        "payload": {"client": {"command": "set_name", "name": "é" * 33}},
    }

    await connection._handle_json_message(json.dumps(message), connection.now_us())  # noqa: SLF001
    assert connection._protocol_error_task is not None  # noqa: SLF001
    await connection._protocol_error_task  # noqa: SLF001

    connection.disconnect.assert_awaited_once()  # type: ignore[attr-defined]
    assert client.client_name == "Kitchen"


async def test_set_client_name_reports_the_new_name() -> None:
    """A local rename notifies listeners and reports the name, cut to 64 UTF-8 bytes."""
    client, _, sent = _connection([ClientLevelCommand.SET_NAME])
    names: list[str] = []
    client.add_client_name_listener(names.append)

    await client.set_client_name("é" * 40)

    assert client.client_name == "é" * 40
    assert names == ["é" * 40]
    assert sent[-1]["payload"]["client"]["name"] == "é" * 32


async def test_name_listener_fires_on_changes_only() -> None:
    """Renaming to the current name notifies no listener."""
    client, _, _ = _connection([ClientLevelCommand.SET_NAME])
    names: list[str] = []
    remove = client.add_client_name_listener(names.append)

    await client.set_client_name("Kitchen")
    await client.set_client_name("Den")
    remove()
    await client.set_client_name("Hall")

    assert names == ["Den"]


async def test_set_client_name_sends_nothing_before_a_role_was_active() -> None:
    """A connection that never had an active role gets no client/state for a rename."""
    client, connection, sent = _connection(
        [ClientLevelCommand.SET_NAME], active_roles=(), initial_state_sent=False
    )

    await client.set_client_name("Den")
    await connection._send_full_client_state()  # noqa: SLF001

    assert sent == []


async def test_set_client_name_is_reported_after_the_roles_were_removed() -> None:
    """A connection that sent its initial state reports a rename, also with no role left."""
    client, connection, sent = _connection([ClientLevelCommand.SET_NAME])
    connection._active_roles = []  # noqa: SLF001

    await client.set_client_name("Den")

    assert [message["payload"]["client"]["name"] for message in sent] == ["Den"]


async def test_set_client_name_before_the_initial_state_is_carried_by_it() -> None:
    """A rename before the initial client/state sends nothing; the initial state carries it."""
    client, connection, sent = _connection([ClientLevelCommand.SET_NAME], initial_state_sent=False)

    await client.set_client_name("Den")
    assert sent == []
    await connection._send_full_client_state()  # noqa: SLF001

    assert [message["payload"]["client"]["name"] for message in sent] == ["Den"]


async def test_rename_report_carries_the_availability_at_the_time_it_is_sent() -> None:
    """A rename report that waited on the pairing store sends the availability set meanwhile."""
    store = ProbedPairingStore()
    client, connection, sent = _connection([ClientLevelCommand.SET_NAME], pairing_store=store)
    hold = store.hold = asyncio.Event()

    rename = asyncio.create_task(client.set_client_name("Den"))
    await asyncio.sleep(0)
    await connection.send_available(available=False)
    hold.set()
    await rename

    assert [message["payload"]["available"] for message in sent] == [False, False]
    assert [message["payload"]["client"]["name"] for message in sent] == ["Den", "Den"]
