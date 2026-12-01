"""Tests for the SendspinServer artwork size option."""

from __future__ import annotations

import asyncio

import pytest

from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server.server import SendspinServer


async def test_a_size_below_the_spec_minimum_is_rejected() -> None:
    """Servers must stream artwork channels up to 512 pixels per side unscaled."""
    with pytest.raises(ValueError, match="at least 512"):
        SendspinServer(
            loop=asyncio.get_running_loop(),
            identity=Identity.generate(),
            server_name="server",
            pairing_store=InMemoryServerPairingStore(),
            artwork_max_side_px=511,
        )
