"""The client keeps the multichannel group a server stores on it and reports it."""

from __future__ import annotations

import json
import secrets
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiosendspin.client import SendspinClient
from aiosendspin.client.connection import SendspinConnection
from aiosendspin.models.core import ServerCommandPayload
from aiosendspin.models.player import (
    ClientHelloPlayerSupport,
    MultichannelGroup,
    MultichannelSpeaker,
    PlayerCommandPayload,
    SupportedAudioFormat,
)
from aiosendspin.models.types import AudioCodec, PlayerCommand, Roles
from tests.conftest import make_sdk_client

_GROUP = MultichannelGroup(
    id=secrets.token_urlsafe(32),
    name="Living room",
    speakers=[MultichannelSpeaker(channel="front_left")],
)


def _player_support() -> ClientHelloPlayerSupport:
    return ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=48_000, bit_depth=16)
        ],
        buffer_capacity=100_000,
    )


async def _connection(
    group: MultichannelGroup | None = None,
    commands: list[PlayerCommand] | None = None,
) -> tuple[SendspinClient, SendspinConnection, list[dict[str, Any]]]:
    """Return an admitted player connection that sent its state, and the messages it sends."""
    client = make_sdk_client(
        client_name="Test Client",
        roles=[Roles.PLAYER],
        player_support=_player_support(),
        state_supported_commands=(
            [PlayerCommand.SET_MULTICHANNEL_GROUP] if commands is None else commands
        ),
        multichannel_group=group,
    )
    connection = SendspinConnection(client)
    sent: list[dict[str, Any]] = []

    async def _capture(payload: str) -> None:
        sent.append(json.loads(payload))

    connection._ws = MagicMock(closed=False)  # noqa: SLF001
    connection._connected = True  # noqa: SLF001
    connection._active_roles = [Roles.PLAYER.value]  # noqa: SLF001
    connection._send_message = _capture  # type: ignore[method-assign]  # noqa: SLF001
    connection.disconnect = AsyncMock()  # type: ignore[method-assign]
    client._admitted_connection = connection  # noqa: SLF001
    await connection.send_player_state(available=True, volume=50, muted=False)
    return client, connection, sent


def _set_multichannel_group(group: MultichannelGroup | None) -> ServerCommandPayload:
    return ServerCommandPayload(
        player=PlayerCommandPayload(
            command=PlayerCommand.SET_MULTICHANNEL_GROUP, multichannel_group=group
        )
    )


def _reported(message: dict[str, Any]) -> Any:
    return message["payload"]["player"].get("multichannel_group")


async def test_player_state_reports_the_stored_multichannel_group() -> None:
    """The multichannel group passed in at creation is reported in the player object."""
    _, _, sent = await _connection(_GROUP)

    assert _reported(sent[-1]) == _GROUP.to_dict()


async def test_set_multichannel_group_stores_and_reports_it() -> None:
    """set_multichannel_group stores the group unchanged, notifies listeners and reports it."""
    client, connection, sent = await _connection()
    groups: list[MultichannelGroup | None] = []
    client.add_multichannel_group_listener(groups.append)
    group = MultichannelGroup(
        id=_GROUP.id, speakers=[MultichannelSpeaker("top_side_left"), MultichannelSpeaker("lfe")]
    )

    await connection._handle_server_command(_set_multichannel_group(group))  # noqa: SLF001

    assert client.multichannel_group == group
    assert groups == [group]
    assert _reported(sent[-1]) == group.to_dict()


async def test_set_multichannel_group_without_group_removes_it() -> None:
    """set_multichannel_group without a group removes the stored one."""
    client, connection, sent = await _connection(_GROUP)
    groups: list[MultichannelGroup | None] = []
    client.add_multichannel_group_listener(groups.append)

    await connection._handle_server_command(_set_multichannel_group(None))  # noqa: SLF001

    assert client.multichannel_group is None
    assert groups == [None]
    assert _reported(sent[-1]) is None


async def test_unlisted_set_multichannel_group_is_ignored() -> None:
    """A set_multichannel_group the client did not list leaves its group unchanged."""
    client, connection, _ = await _connection(commands=[])

    await connection._handle_server_command(_set_multichannel_group(_GROUP))  # noqa: SLF001

    assert client.multichannel_group is None


@pytest.mark.parametrize(
    "group",
    [
        {"id": "A" * 42 + "+", "speakers": [{"channel": "lfe"}]},
        {"id": "A" * 43, "speakers": [{"channel": "lfe"}] * 9},
        {"id": "A" * 43, "speakers": [{"channel": "x" * 33}]},
        {"id": "A" * 43, "name": "é" * 33, "speakers": [{"channel": "lfe"}]},
    ],
)
async def test_malformed_multichannel_group_closes_the_connection(group: dict[str, Any]) -> None:
    """A set_multichannel_group outside the spec's limits is a protocol error."""
    client, connection, _ = await _connection()
    message = {
        "type": "server/command",
        "payload": {"player": {"command": "set_multichannel_group", "multichannel_group": group}},
    }

    await connection._handle_json_message(json.dumps(message), connection.now_us())  # noqa: SLF001
    assert connection._protocol_error_task is not None  # noqa: SLF001
    await connection._protocol_error_task  # noqa: SLF001

    connection.disconnect.assert_awaited_once()  # type: ignore[attr-defined]
    assert client.multichannel_group is None


async def test_local_set_multichannel_group_reports_it() -> None:
    """A multichannel group set up on the device is reported and notified."""
    client, _, sent = await _connection(commands=[])
    groups: list[MultichannelGroup | None] = []
    client.add_multichannel_group_listener(groups.append)

    await client.set_multichannel_group(_GROUP)
    await client.set_multichannel_group(_GROUP)

    assert groups == [_GROUP]
    assert _reported(sent[-1]) == _GROUP.to_dict()


async def test_invalid_multichannel_group_is_rejected_locally() -> None:
    """The client refuses a multichannel group outside the spec's limits."""
    invalid = MultichannelGroup(id="short", speakers=[MultichannelSpeaker("lfe")])
    client, _, _ = await _connection()

    with pytest.raises(ValueError, match="id is not 43 base64url characters"):
        await client.set_multichannel_group(invalid)
    with pytest.raises(ValueError, match="id is not 43 base64url characters"):
        make_sdk_client(
            client_name="Test Client",
            roles=[Roles.PLAYER],
            player_support=_player_support(),
            multichannel_group=invalid,
        )


async def test_malformed_group_for_an_inactive_player_role_is_ignored_unvalidated() -> None:
    """A player object while the player role is inactive is ignored without validation."""
    client, connection, _ = await _connection()
    connection._active_roles = []  # noqa: SLF001
    message = {
        "type": "server/command",
        "payload": {
            "player": {
                "command": "set_multichannel_group",
                "multichannel_group": {"id": "short", "speakers": [{"channel": "lfe"}]},
            }
        },
    }

    await connection._handle_json_message(json.dumps(message), connection.now_us())  # noqa: SLF001

    assert connection._protocol_error_task is None  # noqa: SLF001
    connection.disconnect.assert_not_awaited()  # type: ignore[attr-defined]
    assert client.multichannel_group is None


async def test_listed_command_for_an_inactive_player_role_is_not_applied() -> None:
    """A command listed while the player role was active is ignored once it is inactive."""
    client, connection, _ = await _connection()
    connection._active_roles = []  # noqa: SLF001

    await connection._handle_server_command(_set_multichannel_group(_GROUP))  # noqa: SLF001

    assert client.multichannel_group is None
