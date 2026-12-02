"""A server renames clients with set_name and follows the name they report."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiosendspin.models.core import (
    ClientHelloPayload,
    ClientLevelStatePayload,
    ClientStatePayload,
    GroupUpdateMessage,
    ServerCommandMessage,
)
from aiosendspin.models.types import ClientLevelCommand
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server import ClientAddedEvent, SendspinServer
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.clock import LoopClock
from aiosendspin.server.compliance import ClientComplianceError
from aiosendspin.server.connection import SendspinConnection
from aiosendspin.server.events import ClientEvent, ClientNameChangedEvent
from aiosendspin.server.group import SendspinGroup


@dataclass(slots=True)
class _DummyServer:
    loop: asyncio.AbstractEventLoop
    clock: LoopClock
    id: str = "srv"
    name: str = "server"
    allow_noncompliant_clients: bool = True
    _clients: dict[str, SendspinClient] = dataclasses.field(default_factory=dict)

    def is_external_player(self, client_id: str) -> bool:  # noqa: ARG002
        return False

    def on_client_first_connect(self, client_id: str) -> None:
        pass

    def _signal_client_updated(self, client_id: str) -> None:
        pass

    def _signal_client_connected(self, client_id: str) -> None:
        pass

    def _signal_client_disconnected(self, client_id: str, goodbye_reason: object) -> None:
        pass

    @property
    def connected_clients(self) -> list[SendspinClient]:
        return [c for c in self._clients.values() if c.is_connected]


class _RecordingConnection:
    receives_group_updates = True

    def __init__(self) -> None:
        self.messages: list[object] = []

    async def disconnect(self, *, retry_connection: bool = True) -> None:  # noqa: ARG002
        return

    def send_message(self, message: object) -> None:
        self.messages.append(message)

    def send_role_message(self, role: str, message: object) -> None:
        pass

    def send_binary(self, data: bytes, **kwargs: object) -> bool:  # noqa: ARG002
        return True


def _hello(name: str) -> ClientHelloPayload:
    return ClientHelloPayload(client_id="client-1", name=name, supported_roles=[])


def _attach(client: SendspinClient, name: str) -> _RecordingConnection:
    connection = _RecordingConnection()
    client.attach_connection(
        connection,  # type: ignore[arg-type]
        client_info=_hello(name),
        negotiated_roles=[],
        active_roles=[],
    )
    client.mark_connected()
    return connection


def _client(*, strict: bool = False) -> tuple[SendspinClient, list[ClientEvent]]:
    """Return a connected client named Kitchen in a group of its own, and its events."""
    loop = asyncio.get_running_loop()
    server = _DummyServer(loop=loop, clock=LoopClock(loop), allow_noncompliant_clients=not strict)
    client = SendspinClient(server, client_id="client-1")  # type: ignore[arg-type]
    server._clients[client.client_id] = client  # noqa: SLF001
    SendspinGroup(server, client)  # type: ignore[arg-type]
    _attach(client, "Kitchen")
    events: list[ClientEvent] = []
    client.add_event_listener(lambda _client, event: events.append(event))
    return client, events


async def _report(client: SendspinClient, state: ClientLevelStatePayload | None) -> None:
    """Feed a client/state carrying `state` through the server connection."""
    loop = asyncio.get_running_loop()
    connection = SendspinConnection(
        _DummyServer(loop=loop, clock=LoopClock(loop)),  # type: ignore[arg-type]
        wsock_client=MagicMock(),
    )
    connection._client = client  # noqa: SLF001
    connection._initial_state_received = True  # noqa: SLF001
    connection._client_state_received = True  # noqa: SLF001
    await connection._handle_client_state(  # noqa: SLF001
        ClientStatePayload(available=True, client=state)
    )


def _sent_names(client: SendspinClient) -> list[str | None]:
    connection = client.connection
    assert isinstance(connection, _RecordingConnection)
    return [
        m.payload.client.name
        for m in connection.messages
        if isinstance(m, ServerCommandMessage) and m.payload.client is not None
    ]


def _name_events(events: list[ClientEvent]) -> list[str]:
    return [e.name for e in events if isinstance(e, ClientNameChangedEvent)]


async def test_set_name_sends_the_client_command_when_listed() -> None:
    """set_name sends the client-level command once the client lists it."""
    client, _ = _client()
    await _report(
        client, ClientLevelStatePayload(supported_commands=[ClientLevelCommand.SET_NAME], name="K")
    )

    client.set_name("Living room")

    assert client.supported_commands == [ClientLevelCommand.SET_NAME]
    assert _sent_names(client) == ["Living room"]


async def test_set_name_does_nothing_unless_listed() -> None:
    """set_name sends nothing to a client that does not list set_name."""
    client, _ = _client()
    await _report(client, ClientLevelStatePayload(supported_commands=[], name="Kitchen"))

    client.set_name("Living room")

    assert _sent_names(client) == []


async def test_set_name_sends_at_most_64_bytes() -> None:
    """A name over 64 UTF-8 bytes is cut at a character boundary."""
    client, _ = _client()
    await _report(
        client, ClientLevelStatePayload(supported_commands=[ClientLevelCommand.SET_NAME], name="K")
    )

    client.set_name("a" + "é" * 40)

    assert _sent_names(client) == ["a" + "é" * 31]


async def test_reported_name_replaces_the_hello_name() -> None:
    """The name in the client object replaces the hello's name, with one event per change."""
    client, events = _client()
    state = ClientLevelStatePayload(supported_commands=[ClientLevelCommand.SET_NAME], name="Den")

    await _report(client, state)
    await _report(client, state)

    assert client.name == "Den"
    assert _name_events(events) == ["Den"]


async def test_group_without_own_name_follows_the_reported_name() -> None:
    """A group named after its founding member publishes the member's new name."""
    client, _ = _client()

    await _report(client, ClientLevelStatePayload(supported_commands=[], name="Den"))

    connection = client.connection
    assert isinstance(connection, _RecordingConnection)
    updates = [m for m in connection.messages if isinstance(m, GroupUpdateMessage)]
    assert updates[-1].payload.group_name == "Den"


async def test_new_hello_name_fires_the_event() -> None:
    """A reconnect whose hello carries another name reports the change."""
    client, events = _client()

    _attach(client, "Kitchen")
    _attach(client, "Den")

    assert client.name == "Den"
    assert _name_events(events) == ["Den"]


async def test_supported_commands_reset_on_reconnect() -> None:
    """A new connection offers no client-level command until its client/state lists one."""
    client, _ = _client()
    await _report(
        client, ClientLevelStatePayload(supported_commands=[ClientLevelCommand.SET_NAME], name="K")
    )

    _attach(client, "Kitchen")
    client.set_name("Den")

    assert client.supported_commands == []
    assert _sent_names(client) == []


async def test_client_object_without_client_level_fields_keeps_the_state() -> None:
    """A client/state without a client object leaves the commands and the name unchanged."""
    client, _ = _client()
    await _report(
        client, ClientLevelStatePayload(supported_commands=[ClientLevelCommand.SET_NAME], name="K")
    )

    await _report(client, None)

    assert client.supported_commands == [ClientLevelCommand.SET_NAME]
    assert client.name == "K"


async def test_overlong_reported_name_is_flagged_and_truncated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reported name over 64 UTF-8 bytes is flagged and kept to 64 bytes."""
    client, _ = _client()

    await _report(client, ClientLevelStatePayload(supported_commands=[], name="é" * 40))

    assert client.name == "é" * 32
    assert "client/state reported a client name over 64 bytes" in caplog.text


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        (ClientLevelStatePayload(name="Den"), "omitted the required client supported_commands"),
        (ClientLevelStatePayload(supported_commands=[]), "omitted the required client name"),
    ],
)
async def test_client_object_missing_a_field_is_flagged(
    caplog: pytest.LogCaptureFixture, state: ClientLevelStatePayload, reason: str
) -> None:
    """A client object without one of its required fields is flagged."""
    client, _ = _client()

    await _report(client, state)

    assert f"client/state {reason}" in caplog.text


async def test_strict_server_rejects_an_overlong_name_before_applying_it() -> None:
    """A strict server rejects an overlong reported name without renaming the client."""
    client, events = _client(strict=True)

    with pytest.raises(ClientComplianceError):
        await _report(client, ClientLevelStatePayload(supported_commands=[], name="é" * 40))

    assert client.name == "Kitchen"
    assert _name_events(events) == []


async def test_unknown_client_command_is_not_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """An unknown client-level command is ignored without flagging the client."""
    client, _ = _client(strict=True)

    await _report(
        client,
        ClientLevelStatePayload.from_dict(
            {"supported_commands": ["reboot", "set_name"], "name": "Kitchen"}
        ),
    )

    assert client.supported_commands == [ClientLevelCommand.SET_NAME]
    assert "non-compliant" not in caplog.text


async def test_added_event_sees_the_reported_name_and_commands() -> None:
    """A listener for the added event reads the name and commands of the initial state."""
    session = MagicMock(closed=True, close=AsyncMock())
    server = SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="server",
        client_session=session,
        pairing_store=InMemoryServerPairingStore(),
    )
    seen: list[tuple[str, list[ClientLevelCommand]]] = []

    def _on_event(_server: SendspinServer, event: object) -> None:
        if isinstance(event, ClientAddedEvent):
            added = server.get_client(event.client_id)
            assert added is not None
            seen.append((added.name, list(added.supported_commands)))

    server.add_event_listener(_on_event)
    client = server.get_or_create_client("client-1")
    client.attach_connection(
        _RecordingConnection(),  # type: ignore[arg-type]
        client_info=_hello("Kitchen"),
        negotiated_roles=[],
        active_roles=[],
    )
    connection = SendspinConnection(server, wsock_client=MagicMock())
    connection._client = client  # noqa: SLF001
    connection._initial_state_awaited = True  # noqa: SLF001

    await connection._handle_client_state(  # noqa: SLF001
        ClientStatePayload(
            available=True,
            client=ClientLevelStatePayload(
                supported_commands=[ClientLevelCommand.SET_NAME], name="Den"
            ),
        )
    )

    assert seen == [("Den", [ClientLevelCommand.SET_NAME])]
