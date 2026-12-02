"""The client-level objects of client/state and server/command."""

from __future__ import annotations

import pytest

from aiosendspin.models.core import (
    ClientLevelCommandPayload,
    ClientLevelStatePayload,
    ClientStatePayload,
    ServerCommandPayload,
)
from aiosendspin.models.types import ClientLevelCommand


def test_client_state_carries_the_client_object() -> None:
    """The client object of client/state round-trips with its commands and name."""
    payload = ClientStatePayload(
        available=True,
        client=ClientLevelStatePayload(
            supported_commands=[ClientLevelCommand.SET_NAME], name="Kitchen"
        ),
    )

    wire = payload.to_dict()

    assert wire["client"] == {"supported_commands": ["set_name"], "name": "Kitchen"}
    assert ClientStatePayload.from_dict(wire) == payload


def test_client_state_drops_unknown_client_commands() -> None:
    """Client-level commands this implementation does not know are dropped."""
    payload = ClientStatePayload.from_dict(
        {"available": True, "client": {"supported_commands": ["reboot", "set_name"], "name": "K"}}
    )

    assert payload.client is not None
    assert payload.client.supported_commands == [ClientLevelCommand.SET_NAME]


def test_client_state_without_client_object() -> None:
    """A client/state without a client object leaves `client` unset."""
    assert ClientStatePayload.from_dict({"available": True}).client is None


def test_server_command_carries_set_name() -> None:
    """The client object of server/command round-trips a set_name command."""
    payload = ServerCommandPayload(
        client=ClientLevelCommandPayload(command=ClientLevelCommand.SET_NAME, name="Kitchen")
    )

    wire = payload.to_dict()

    assert wire == {"client": {"command": "set_name", "name": "Kitchen"}}
    assert ServerCommandPayload.from_dict(wire) == payload


def test_set_name_requires_a_name() -> None:
    """A set_name command without a name is rejected."""
    with pytest.raises(ValueError, match="name"):
        ClientLevelCommandPayload(command=ClientLevelCommand.SET_NAME)
