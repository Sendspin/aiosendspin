"""Withholding role families from a connection's activation (the ``withhold_roles`` query)."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import make_mocked_request

from aiosendspin.noise.trust_store import PskCategory, ResolvedPsk
from aiosendspin.server.connection import SendspinConnection, _parse_withheld_roles
from tests.server.test_role_activation import (
    _client,
    _connect,
    _hello,
)

_ROLES = ["player@v1", "controller@v1", "metadata@v1"]


def _bare_connection(*, withheld: frozenset[str], long_term: bool) -> SendspinConnection:
    """Build a connection with only the fields _filter_pairing_roles reads, for a focused test."""
    conn = SendspinConnection.__new__(SendspinConnection)
    conn._approved_role_families = frozenset()  # noqa: SLF001
    conn._withheld_role_families = withheld  # noqa: SLF001
    conn._noise_psk = ResolvedPsk(  # noqa: SLF001
        "id", b"\x00" * 32, PskCategory.LONG_TERM if long_term else PskCategory.SENTINEL
    )
    return conn


def test_parse_withheld_roles_from_the_query() -> None:
    """The query names the withheld families, comma-separated; absent or empty gives none."""
    assert _parse_withheld_roles(
        make_mocked_request("GET", "/sendspin?withhold_roles=controller")
    ) == frozenset({"controller"})
    assert _parse_withheld_roles(
        make_mocked_request("GET", "/sendspin?withhold_roles=controller,%20source")
    ) == frozenset({"controller", "source"})
    assert _parse_withheld_roles(make_mocked_request("GET", "/sendspin")) == frozenset()
    assert (
        _parse_withheld_roles(make_mocked_request("GET", "/sendspin?withhold_roles="))
        == frozenset()
    )


def test_init_reads_the_withheld_roles_from_the_incoming_request() -> None:
    """An incoming connection stores the families named in its request's withhold_roles query."""
    conn = SendspinConnection(
        AsyncMock(), request=make_mocked_request("GET", "/sendspin?withhold_roles=controller")
    )
    assert conn._withheld_role_families == frozenset({"controller"})  # noqa: SLF001


def test_a_dialed_connection_withholds_nothing() -> None:
    """A server-initiated connection has no request, so it withholds no roles."""
    conn = SendspinConnection(AsyncMock(), wsock_client=AsyncMock(), url="ws://host/sendspin")
    assert conn._withheld_role_families == frozenset()  # noqa: SLF001


def test_filter_drops_a_withheld_family() -> None:
    """A withheld family is dropped from activation, pairing-required ones still gated."""
    conn = _bare_connection(withheld=frozenset({"controller"}), long_term=False)
    assert conn._filter_pairing_roles(["player@v1", "controller@v1", "source@v1"]) == [  # noqa: SLF001
        "player@v1"
    ]


def test_filter_drops_a_withheld_family_even_when_long_term_paired() -> None:
    """Withholding is an application policy, so it applies to a long-term paired client too."""
    conn = _bare_connection(withheld=frozenset({"controller"}), long_term=True)
    assert conn._filter_pairing_roles(_ROLES) == ["player@v1", "metadata@v1"]  # noqa: SLF001


def test_no_withheld_family_leaves_roles_untouched() -> None:
    """With nothing withheld the filter only applies the usual pairing gate."""
    conn = _bare_connection(withheld=frozenset(), long_term=True)
    assert conn._filter_pairing_roles(_ROLES) == _ROLES  # noqa: SLF001


@pytest.mark.asyncio
async def test_withheld_family_is_absent_from_the_activation() -> None:
    """A connection that withholds a family never activates it, whatever the client offers."""
    conn, _ = await _connect(_hello(_ROLES), withheld=frozenset({"controller"}))
    assert "controller@v1" not in _client(conn).active_role_ids
    assert "player@v1" in _client(conn).active_role_ids
    assert "metadata@v1" in _client(conn).active_role_ids


@pytest.mark.asyncio
async def test_a_connection_without_withholding_keeps_every_role() -> None:
    """Without the query the same client keeps all of its negotiated roles."""
    conn, _ = await _connect(_hello(_ROLES))
    assert "controller@v1" in _client(conn).active_role_ids
