"""End-to-end: the client reports which goodbye reason ended its connection."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from aiosendspin.client import ConnectionRejectedError
from aiosendspin.client.client import SendspinClient as SdkClient
from aiosendspin.client.connection import SendspinConnection as SdkConnection
from aiosendspin.models.core import GroupUpdatePayload, ServerActivatePayload
from aiosendspin.models.types import Activity, GoodbyeReason, Roles
from aiosendspin.noise.keys import Identity, generate_psk, psk_id_for
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    InMemoryClientPairingStore,
    InMemoryServerPairingStore,
    ServerPairingRecord,
)
from aiosendspin.server.server import SendspinServer
from tests.conftest import make_sdk_client


@asynccontextmanager
async def _served_client(*, paired: bool) -> AsyncIterator[tuple[SendspinServer, SdkClient, str]]:
    """Yield a served server, a controller client and the server's URL."""
    server = SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=InMemoryServerPairingStore(),
    )
    identity = Identity.generate()
    client_store = InMemoryClientPairingStore()
    if paired:
        psk = generate_psk()
        await server.pairing_store.store_record(
            ServerPairingRecord(
                psk_id=psk_id_for(psk), psk=psk, client_id=identity.peer_id, pair_methods=[]
            )
        )
        await client_store.store_record(
            ClientPairingRecord(psk_id=psk_id_for(psk), psk=psk, server_id=server.id)
        )
    client = make_sdk_client(
        identity=identity, pairing_store=client_store, client_name="c", roles=[Roles.CONTROLLER]
    )
    app = web.Application()
    app.router.add_get(SendspinServer.API_PATH, server.on_client_connect)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield server, client, f"ws://127.0.0.1:{test_server.port}{SendspinServer.API_PATH}"
    finally:
        await client.disconnect()
        await test_server.close()
        await server.close()


async def _connect_and_record(client: SdkClient, url: str) -> list[GoodbyeReason | None]:
    reasons: list[GoodbyeReason | None] = []
    client.add_connection_ended_listener(reasons.append)
    await client.connect(url)
    return reasons


async def _wait_for(reasons: list[GoodbyeReason | None]) -> None:
    async with asyncio.timeout(5):
        while not reasons:  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def _await_server_connection(server: SendspinServer, client_id: str) -> None:
    async with asyncio.timeout(5):
        while (c := server.get_client(client_id)) is None or c.connection is None:  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def test_unpair_reports_unpaired() -> None:
    """A connection closed after server/unpair reports ``unpaired``."""
    async with _served_client(paired=True) as (server, client, url):
        reasons = await _connect_and_record(client, url)
        await _await_server_connection(server, client.identity.peer_id)

        await server.unpair(client.identity.peer_id)
        await _wait_for(reasons)

        assert reasons == [GoodbyeReason.UNPAIRED]


async def test_app_disconnect_reports_its_reason() -> None:
    """``disconnect(reason)`` reports that reason."""
    async with _served_client(paired=True) as (_server, client, url):
        reasons = await _connect_and_record(client, url)

        await client.disconnect(GoodbyeReason.USER_REQUEST)

        assert reasons == [GoodbyeReason.USER_REQUEST]


async def test_drop_without_goodbye_reports_none() -> None:
    """A connection the server drops reports no goodbye reason."""
    async with _served_client(paired=True) as (server, client, url):
        reasons = await _connect_and_record(client, url)
        await _await_server_connection(server, client.identity.peer_id)
        server_client = server.get_client(client.identity.peer_id)
        assert server_client is not None
        assert server_client.connection is not None

        await server_client.connection.disconnect()
        await _wait_for(reasons)

        assert reasons == [None]


async def test_protocol_error_reports_its_reason_and_ends_without_goodbye() -> None:
    """A protocol error names its reason to protocol listeners and ends with no goodbye."""
    async with _served_client(paired=True) as (_server, client, url):
        reasons = await _connect_and_record(client, url)
        protocol_errors: list[str] = []
        remove = client.add_protocol_error_listener(protocol_errors.append)
        connection = client._admitted_connection  # noqa: SLF001
        assert connection is not None

        connection._handle_group_update(GroupUpdatePayload(group_id="short"))  # noqa: SLF001
        await _wait_for(reasons)
        remove()

        assert protocol_errors == ["group/update group_id is not 43 base64url characters"]
        assert reasons == [None]


async def test_refused_dial_raises_with_its_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dial whose activation the client refuses raises with the goodbye reason it sent."""
    receive_activate = SdkConnection._receive_server_activate  # noqa: SLF001

    async def activate_playback(self: SdkConnection) -> ServerActivatePayload:
        await receive_activate(self)
        return ServerActivatePayload(activities=[Activity.PLAYBACK])

    monkeypatch.setattr(SdkConnection, "_receive_server_activate", activate_playback)
    async with _served_client(paired=False) as (_server, client, url):
        reasons: list[GoodbyeReason | None] = []
        client.add_connection_ended_listener(reasons.append)

        with pytest.raises(ConnectionRejectedError) as excinfo:
            await client.connect(url)

        assert excinfo.value.reason is GoodbyeReason.PAIRING_REQUIRED
        assert reasons == []
