"""Closing a ``SendspinServer`` over real WebSocket connections."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiosendspin.client import SendspinClient
from aiosendspin.models.types import Roles
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server.server import SendspinServer
from tests.conftest import make_sdk_client


class _FakeZeroconf:
    """Zeroconf double whose unregister takes a moment, as sending the goodbyes does."""

    while_unregistering: Callable[[], Awaitable[None]] | None = None

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.zeroconf = MagicMock()
        self.async_register_service = AsyncMock()
        self.async_close = AsyncMock()

    async def async_unregister_service(self, _info: object) -> Awaitable[None]:
        """Return the broadcast to wait for, like ``AsyncZeroconf``."""
        return self._broadcast()

    async def _broadcast(self) -> None:
        if self.while_unregistering is not None:
            await self.while_unregistering()
        await asyncio.sleep(0.1)


@pytest.fixture(autouse=True)
def fake_mdns(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Keep the tests off the network and return the service browser."""
    browser = MagicMock(async_cancel=AsyncMock())
    monkeypatch.setattr("aiosendspin.server.server.AsyncZeroconf", _FakeZeroconf)
    monkeypatch.setattr(
        "aiosendspin.server.server.AsyncServiceBrowser", MagicMock(return_value=browser)
    )
    return browser


async def _start(server: SendspinServer) -> int:
    """Start ``server`` on a free loopback port and return the port."""
    await server.start_server(port=0, host="127.0.0.1")
    assert server._app_runner is not None  # noqa: SLF001
    port: int = server._app_runner.addresses[0][1]  # noqa: SLF001
    return port


def _make_server() -> SendspinServer:
    return SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=InMemoryServerPairingStore(),
    )


async def _connect(server: SendspinServer, port: int) -> SendspinClient:
    """Return a client that ``server`` lists as connected."""
    client = make_sdk_client(client_name="c", roles=[Roles.CONTROLLER])
    await client.connect(f"ws://127.0.0.1:{port}{SendspinServer.API_PATH}")
    async with asyncio.timeout(2):
        while not server.connected_clients:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    return client


async def test_close_does_not_wait_for_a_client_that_redials_at_once() -> None:
    """A client that redials when it is disconnected is refused, so closing stays quick."""
    server = _make_server()
    port = await _start(server)
    client = await _connect(server, port)
    disconnected = asyncio.Event()
    client.add_disconnect_listener(disconnected.set)

    async def redial() -> None:
        await disconnected.wait()
        await client.connect(f"ws://127.0.0.1:{port}{SendspinServer.API_PATH}")

    redial_task = asyncio.create_task(redial())
    try:
        async with asyncio.timeout(2):
            await server.close()
            with pytest.raises(OSError, match="Cannot connect"):
                await redial_task
    finally:
        redial_task.cancel()
        await client.disconnect()


async def test_close_refuses_a_request_on_an_already_accepted_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A socket accepted before the listener closed gets no session."""
    server = _make_server()
    port = await _start(server)
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    # Connected only means the socket is queued. Wait until the server has taken it.
    runner = server._app_runner  # noqa: SLF001
    assert runner is not None
    assert runner.server is not None
    async with asyncio.timeout(2):
        while not runner.server.connections:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
    status_lines: list[bytes] = []

    async def request_session() -> None:
        writer.write(
            f"GET {SendspinServer.API_PATH} HTTP/1.1\r\nHost: test\r\n"
            "Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n".encode()
        )
        status_lines.append(await reader.readline())

    monkeypatch.setattr(_FakeZeroconf, "while_unregistering", staticmethod(request_session))
    try:
        async with asyncio.timeout(2):
            await server.close()
    finally:
        writer.close()

    assert status_lines == [b"HTTP/1.1 503 Server is closing\r\n"]


async def test_close_stops_discovery_before_disconnecting_clients(fake_mdns: MagicMock) -> None:
    """Discovery is stopped by the time the clients are disconnected."""
    server = _make_server()
    client = await _connect(server, await _start(server))
    browser_cancels_at_disconnect: list[int] = []
    client.add_disconnect_listener(
        lambda: browser_cancels_at_disconnect.append(fake_mdns.async_cancel.await_count)
    )

    try:
        await server.close()

        async with asyncio.timeout(2):
            while not browser_cancels_at_disconnect:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        assert browser_cancels_at_disconnect == [1]
    finally:
        await client.disconnect()


async def test_closed_server_can_be_closed_again_and_restarted() -> None:
    """A second close is harmless, and a restarted server takes clients again."""
    server = _make_server()
    await _start(server)
    await server.close()
    await server.close()

    client = await _connect(server, await _start(server))

    await client.disconnect()
    await server.close()
