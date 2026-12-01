"""Tests for the SendspinServer player buffer duration option."""

from __future__ import annotations

import asyncio

import pytest

from aiosendspin.models.types import Roles
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.group import SendspinGroup
from aiosendspin.server.server import SendspinServer
from tests.server.test_sendspin_client_persistence import _DummyConnection, _player_hello


def _make_server(player_max_buffer_duration_ms: int) -> SendspinServer:
    return SendspinServer(
        loop=asyncio.get_running_loop(),
        identity=Identity.generate(),
        server_name="server",
        pairing_store=InMemoryServerPairingStore(),
        player_max_buffer_duration_ms=player_max_buffer_duration_ms,
    )


async def test_players_are_buffered_up_to_the_configured_duration() -> None:
    """A player's buffer accounting caps the buffered duration at the server's option."""
    server = _make_server(60_000)
    try:
        client = SendspinClient(server, client_id="player-1")
        SendspinGroup(server, client)
        client.attach_connection(
            _DummyConnection(),
            client_info=_player_hello("player-1"),
            negotiated_roles=[Roles.PLAYER.value],
            active_roles=[Roles.PLAYER.value],
        )
        role = client.role("player@v1")
        assert role is not None
        buffer_tracker = role.get_buffer_tracker()
        assert buffer_tracker is not None
        assert buffer_tracker.max_duration_us == 60_000_000
    finally:
        await server.close()


async def test_a_non_positive_duration_is_rejected() -> None:
    """A zero duration would turn the duration cap off instead of setting it."""
    with pytest.raises(ValueError, match="must be positive"):
        _make_server(0)
