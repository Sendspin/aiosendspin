"""The ``withhold_roles`` query of a connection request, over a real WebSocket."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer

from aiosendspin.models.core import ClientHelloMessage, ClientHelloPayload
from aiosendspin.models.player import ClientHelloPlayerSupport, SupportedAudioFormat
from aiosendspin.models.types import AudioCodec, Roles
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


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", ["player@v1", "controller@v1", "metadata@v1"]),
        ("?withhold_roles=controller", ["player@v1", "metadata@v1"]),
    ],
)
async def test_paired_client_activation_leaves_out_a_withheld_family(
    query: str, expected: list[str]
) -> None:
    """Even a long-term paired client gets no role of a family its request withholds."""
    server_store = InMemoryServerPairingStore()
    server = SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=server_store,
    )
    identity = Identity.generate()
    client_store = InMemoryClientPairingStore()
    psk = generate_psk()
    await server_store.store_record(
        ServerPairingRecord(
            psk_id=psk_id_for(psk), psk=psk, client_id=identity.peer_id, pair_methods=[]
        )
    )
    await client_store.store_record(
        ClientPairingRecord(psk_id=psk_id_for(psk), psk=psk, server_id=server.id)
    )
    client = make_sdk_client(
        identity=identity,
        pairing_store=client_store,
        client_name="c",
        roles=[Roles.PLAYER, Roles.CONTROLLER, Roles.METADATA],
        player_support=ClientHelloPlayerSupport(
            supported_formats=[
                SupportedAudioFormat(
                    codec=AudioCodec.PCM, channels=2, sample_rate=48000, bit_depth=16
                )
            ],
            buffer_capacity=1_000_000,
        ),
    )

    async with _serve(server) as url:
        try:
            await client.connect(f"{url}{query}")
            async with asyncio.timeout(5):
                while (server_client := server.get_client(identity.peer_id)) is None or (  # noqa: ASYNC110
                    not server_client.is_connected
                ):
                    await asyncio.sleep(0.01)
            assert server_client.active_role_ids == expected
        finally:
            await client.disconnect()


async def test_legacy_server_hello_leaves_out_a_withheld_family() -> None:
    """A legacy client's server/hello leaves out a withheld family."""
    server = SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="test-server",
        pairing_store=InMemoryServerPairingStore(),
        allow_unencrypted=True,
    )
    hello = ClientHelloMessage(
        payload=ClientHelloPayload(
            client_id="legacy-client",
            name="legacy",
            version=1,
            supported_roles=[Roles.CONTROLLER.value, Roles.METADATA.value],
        )
    )
    async with (
        _serve(server) as url,
        ClientSession() as session,
        session.ws_connect(f"{url}?withhold_roles=controller") as ws,
    ):
        await ws.send_str(hello.to_json())
        msg = await asyncio.wait_for(ws.receive(), timeout=5)

    assert msg.type is WSMsgType.TEXT
    assert json.loads(msg.data)["payload"]["active_roles"] == [Roles.METADATA.value]
