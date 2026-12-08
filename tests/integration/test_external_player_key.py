"""End-to-end tests for binding a client key to an external player."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer

from aiosendspin.client.client import SendspinClient as SdkClient
from aiosendspin.models.core import ClientHelloMessage, ClientHelloPayload
from aiosendspin.models.types import PairMethod, Roles
from aiosendspin.noise.keys import Identity, generate_psk, psk_id_for
from aiosendspin.noise.pairing import PairingAttempt
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    InMemoryClientPairingStore,
    InMemoryServerPairingStore,
    PairingPsk,
    PskCategory,
    ServerPairingRecord,
)
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.server import SendspinServer
from tests.conftest import make_sdk_client

PLAYER_ID = "cast-aa:bb:cc:dd:ee:ff"
REPLACEMENT_KEY = "A" * 43


def _player_hello() -> ClientHelloPayload:
    return ClientHelloPayload(
        client_id=PLAYER_ID,
        name="Kitchen",
        version=1,
        supported_roles=[Roles.CONTROLLER.value],
    )


def _make_server(
    store: InMemoryServerPairingStore | None = None, *, allow_unencrypted: bool = False
) -> SendspinServer:
    server = SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=store or InMemoryServerPairingStore(),
        allow_unencrypted=allow_unencrypted,
    )
    server.register_external_player(_player_hello(), on_stream_start=lambda _request: None)
    return server


@asynccontextmanager
async def _serve(server: SendspinServer) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_get(SendspinServer.API_PATH, server.on_client_connect)
    test_server = TestServer(app)
    await test_server.start_server()
    try:
        yield f"ws://127.0.0.1:{test_server.port}{SendspinServer.API_PATH}"
    finally:
        await test_server.close()
        await server.close()


@asynccontextmanager
async def _connected(
    url: str, identity: Identity, store: InMemoryClientPairingStore | None = None
) -> AsyncIterator[SdkClient]:
    client = make_sdk_client(
        identity=identity, pairing_store=store, client_name="c", roles=[Roles.CONTROLLER]
    )
    await client.connect(url)
    try:
        yield client
    finally:
        await client.disconnect()


async def _await_connected(server: SendspinServer, client_id: str) -> SendspinClient:
    async with asyncio.timeout(5):
        while True:
            client = server.get_client(client_id)
            if client is not None and client.is_connected and client.connection is not None:
                return client
            await asyncio.sleep(0.01)


async def _await_disconnected(server: SendspinServer, client_id: str) -> None:
    async with asyncio.timeout(5):
        while (client := server.get_client(client_id)) is not None and client.is_connected:  # noqa: ASYNC110
            await asyncio.sleep(0.01)


async def test_bound_key_attaches_to_external_player() -> None:
    """A connection authenticated as the bound key is the external player."""
    server = _make_server()
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    async with _serve(server) as url, _connected(url, identity):
        await _await_connected(server, PLAYER_ID)
        assert server.get_client(identity.peer_id) is None


async def test_unbound_key_becomes_its_own_client() -> None:
    """A key other than the bound one connects as a client of its own."""
    server = _make_server()
    server.bind_external_player_key(PLAYER_ID, Identity.generate().peer_id)
    other = Identity.generate()
    async with _serve(server) as url, _connected(url, other):
        await _await_connected(server, other.peer_id)
        player = server.get_client(PLAYER_ID)
        assert player is not None
        assert not player.is_connected


async def test_binding_survives_a_reconnect() -> None:
    """The next connection of a bound key attaches to the external player again."""
    server = _make_server()
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    async with _serve(server) as url:
        async with _connected(url, identity):
            await _await_connected(server, PLAYER_ID)
        await _await_disconnected(server, PLAYER_ID)
        async with _connected(url, identity):
            await _await_connected(server, PLAYER_ID)
        assert server.get_client(identity.peer_id) is None


async def test_removing_the_binding_detaches_the_next_connection() -> None:
    """After the binding is removed, the key connects as a client of its own."""
    server = _make_server()
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    async with _serve(server) as url:
        async with _connected(url, identity):
            await _await_connected(server, PLAYER_ID)
        await _await_disconnected(server, PLAYER_ID)
        server.bind_external_player_key(PLAYER_ID, None)
        assert server.external_player_key(PLAYER_ID) is None
        async with _connected(url, identity):
            await _await_connected(server, identity.peer_id)


async def test_binding_a_connected_key_closes_its_connection() -> None:
    """A key connected as a client of its own is closed when it gets bound."""
    server = _make_server()
    identity = Identity.generate()
    async with _serve(server) as url, _connected(url, identity) as client:
        await _await_connected(server, identity.peer_id)
        server.bind_external_player_key(PLAYER_ID, identity.peer_id)
        await _await_disconnected(server, identity.peer_id)
        async with asyncio.timeout(5):
            while client.connected:  # noqa: ASYNC110
                await asyncio.sleep(0.01)


async def test_unencrypted_connection_cannot_claim_a_bound_player() -> None:
    """A legacy hello naming an external player with a bound key is refused."""
    server = _make_server(allow_unencrypted=True)
    server.bind_external_player_key(PLAYER_ID, Identity.generate().peer_id)
    async with (
        _serve(server) as url,
        ClientSession() as session,
        session.ws_connect(url) as ws,
    ):
        await ws.send_str(ClientHelloMessage(payload=_player_hello()).to_json())
        msg = await asyncio.wait_for(ws.receive(), timeout=5)
        assert msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED)
    player = server.get_client(PLAYER_ID)
    assert player is not None
    assert not player.is_connected


async def test_token_pairing_of_a_bound_client_is_stored_under_the_key() -> None:
    """Pairing the external player with the key's token stores the record under the key."""
    store = InMemoryServerPairingStore()
    server = _make_server(store)
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    pairing_psk = generate_psk()
    client_store = InMemoryClientPairingStore()
    await client_store.set_pairing_psk(PairingPsk(psk_id=psk_id_for(pairing_psk), psk=pairing_psk))
    async with _serve(server) as url, _connected(url, identity, client_store) as client:
        await _await_connected(server, PLAYER_ID)
        await server.initiate_pairing(
            PLAYER_ID,
            PairingAttempt(
                PairMethod.PAIRING_PSK, client_id=identity.peer_id, pairing_psk=pairing_psk
            ),
        )
        assert await store.record_by_client_id(identity.peer_id) is not None
        assert await store.record_by_client_id(PLAYER_ID) is None
        assert client.noise_psk is not None
        assert client.noise_psk.category is PskCategory.LONG_TERM


async def test_unpair_by_external_player_id_removes_the_connected_key_record() -> None:
    """Unpair with the external player's id removes the record of the key it is connected as."""
    store = InMemoryServerPairingStore()
    server = _make_server(store)
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    client_store = InMemoryClientPairingStore()
    for client_id in (identity.peer_id, REPLACEMENT_KEY):
        psk = generate_psk()
        await store.store_record(
            ServerPairingRecord(
                psk_id=psk_id_for(psk), psk=psk, client_id=client_id, pair_methods=[]
            )
        )
        if client_id == identity.peer_id:
            await client_store.store_record(
                ClientPairingRecord(psk_id=psk_id_for(psk), psk=psk, server_id=server.id)
            )
    async with _serve(server) as url, _connected(url, identity, client_store):
        await _await_connected(server, PLAYER_ID)
        server.bind_external_player_key(PLAYER_ID, REPLACEMENT_KEY)
        await server.unpair(PLAYER_ID)
        assert await store.record_by_client_id(identity.peer_id) is None
        assert await store.record_by_client_id(REPLACEMENT_KEY) is not None


async def test_unpaired_approval_of_the_external_player_reaches_the_bound_key() -> None:
    """approve_unpaired with the external player's id activates the bound key's connection."""
    server = _make_server()
    identity = Identity.generate()
    server.bind_external_player_key(PLAYER_ID, identity.peer_id)
    await server.approve_unpaired(PLAYER_ID)
    client_store = InMemoryClientPairingStore()
    config = await client_store.get_pairing_config()
    await client_store.store_pairing_config(replace(config, unpaired_access_enabled=True))
    async with _serve(server) as url, _connected(url, identity, client_store):
        player = await _await_connected(server, PLAYER_ID)
        assert player.active_roles


async def test_binding_a_key_again_moves_it() -> None:
    """A key bound to a second external player is no longer bound to the first."""
    server = _make_server()
    other_hello = ClientHelloPayload(
        client_id="cast-other", name="Hall", version=1, supported_roles=[Roles.CONTROLLER.value]
    )
    server.register_external_player(other_hello, on_stream_start=lambda _request: None)
    key_id = Identity.generate().peer_id
    server.bind_external_player_key(PLAYER_ID, key_id)
    server.bind_external_player_key("cast-other", key_id)
    assert server.external_player_key(PLAYER_ID) is None
    assert server.external_player_key("cast-other") == key_id
    await server.close()


async def test_bind_refuses_an_unregistered_player_or_a_non_key() -> None:
    """Only a registered external player and a client id in key form can be bound."""
    server = _make_server()
    with pytest.raises(ValueError, match="registered external player"):
        server.bind_external_player_key("not-registered", Identity.generate().peer_id)
    with pytest.raises(ValueError, match="key form"):
        server.bind_external_player_key(PLAYER_ID, "not-a-key")
    await server.close()
