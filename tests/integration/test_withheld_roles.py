"""The ``withhold_roles`` query of a connection request, over a real WebSocket."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from aiohttp import ClientSession, WSMsgType, web
from aiohttp.test_utils import TestServer

from aiosendspin.models.core import ClientHelloMessage, ClientHelloPayload
from aiosendspin.models.types import Roles
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server.server import SendspinServer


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
