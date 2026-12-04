"""Withholding role families from a connection's activation (the ``withhold_roles`` query)."""

from __future__ import annotations

from aiohttp.test_utils import make_mocked_request

from aiosendspin.noise.trust_store import PskCategory, ResolvedPsk
from aiosendspin.server.connection import SendspinConnection, _parse_withheld_roles


def _bare_connection(*, withheld: frozenset[str]) -> SendspinConnection:
    """Build a connection with only the fields _filter_pairing_roles reads, for a focused test."""
    conn = SendspinConnection.__new__(SendspinConnection)
    conn._approved_role_families = frozenset()  # noqa: SLF001
    conn._withheld_role_families = withheld  # noqa: SLF001
    conn._noise_psk = ResolvedPsk("id", b"\x00" * 32, PskCategory.SENTINEL)  # noqa: SLF001
    return conn


def test_parse_withheld_roles_from_the_query() -> None:
    """The query names the withheld families, comma-separated; absent or empty gives none."""
    assert _parse_withheld_roles(
        make_mocked_request("GET", "/sendspin?withhold_roles=controller")
    ) == frozenset({"controller"})
    assert _parse_withheld_roles(
        make_mocked_request("GET", "/sendspin?withhold_roles=controller,%20source")
    ) == frozenset({"controller", "source"})
    assert _parse_withheld_roles(
        make_mocked_request("GET", "/sendspin?withhold_roles=&withhold_roles=controller")
    ) == frozenset({"controller"})
    assert _parse_withheld_roles(make_mocked_request("GET", "/sendspin")) == frozenset()
    assert (
        _parse_withheld_roles(make_mocked_request("GET", "/sendspin?withhold_roles="))
        == frozenset()
    )


def test_filter_drops_a_withheld_family() -> None:
    """A withheld family is dropped from activation, pairing-required ones still gated."""
    conn = _bare_connection(withheld=frozenset({"controller"}))
    assert conn._filter_pairing_roles(["player@v1", "controller@v1", "source@v1"]) == [  # noqa: SLF001
        "player@v1"
    ]
