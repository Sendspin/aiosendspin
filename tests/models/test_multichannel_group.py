"""The multichannel group of the player object and the set_multichannel_group command."""

from __future__ import annotations

import secrets

import orjson
import pytest

from aiosendspin.models.player import (
    MultichannelGroup,
    MultichannelSpeaker,
    PlayerCommandPayload,
    PlayerStatePayload,
    multichannel_group_violation,
)
from aiosendspin.models.types import PlayerCommand, SpeakerChannel

_GROUP_ID = secrets.token_urlsafe(32)


def _group(*channels: str, name: str | None = "Living room") -> MultichannelGroup:
    return MultichannelGroup(
        id=_GROUP_ID,
        name=name,
        speakers=[MultichannelSpeaker(channel=channel) for channel in channels],
    )


def test_player_state_reports_the_multichannel_group() -> None:
    """The player object round-trips its multichannel group, unknown channels included."""
    payload = PlayerStatePayload(multichannel_group=_group("front_left", "top_side_left"))

    wire = payload.to_dict()

    assert wire["multichannel_group"] == {
        "id": _GROUP_ID,
        "name": "Living room",
        "speakers": [{"channel": "front_left"}, {"channel": "top_side_left"}],
    }
    assert PlayerStatePayload.from_dict(wire) == payload


def test_player_state_without_multichannel_group() -> None:
    """A player that is a member of no multichannel group omits the field."""
    assert "multichannel_group" not in PlayerStatePayload().to_dict()
    assert PlayerStatePayload.from_dict({}).multichannel_group is None


def test_speaker_channel_is_sent_as_its_name() -> None:
    """A SpeakerChannel member serializes as the plain channel name."""
    speaker = MultichannelSpeaker(channel=SpeakerChannel.LFE)

    assert orjson.loads(speaker.to_json()) == {"channel": "lfe"}


def test_set_multichannel_group_command_carries_the_group() -> None:
    """set_multichannel_group round-trips the multichannel group to store."""
    payload = PlayerCommandPayload(
        command=PlayerCommand.SET_MULTICHANNEL_GROUP, multichannel_group=_group("lfe")
    )

    assert PlayerCommandPayload.from_dict(payload.to_dict()) == payload


def test_set_multichannel_group_command_without_group_removes_it() -> None:
    """set_multichannel_group without a group leaves the field out."""
    payload = PlayerCommandPayload(command=PlayerCommand.SET_MULTICHANNEL_GROUP)

    assert payload.to_dict() == {"command": "set_multichannel_group"}


def test_multichannel_group_only_with_its_command() -> None:
    """Another command carrying a multichannel group is rejected."""
    with pytest.raises(ValueError, match="multichannel_group should not"):
        PlayerCommandPayload(
            command=PlayerCommand.VOLUME, volume=5, multichannel_group=_group("lfe")
        )


@pytest.mark.parametrize(
    ("group", "violation"),
    [
        (_group("front_left"), None),
        (_group("front_left", name=None), None),
        (_group("rear_ceiling_left"), None),
        (_group(*["lfe"] * 8), None),
        (_group("front_left", name="é" * 32), None),
        (_group("x" * 32), None),
        (
            MultichannelGroup(id=_GROUP_ID[:42], speakers=[MultichannelSpeaker("lfe")]),
            "id is not 43 base64url characters",
        ),
        (
            MultichannelGroup(id=_GROUP_ID[:42] + "+", speakers=[MultichannelSpeaker("lfe")]),
            "id is not 43 base64url characters",
        ),
        (_group("front_left", name="é" * 33), "name is over 64 bytes"),
        (_group(), "has 0 speakers, not 1-8"),
        (_group(*["lfe"] * 9), "has 9 speakers, not 1-8"),
        (_group("é" * 17), "has a channel over 32 bytes"),
    ],
)
def test_multichannel_group_violation(group: MultichannelGroup, violation: str | None) -> None:
    """Each limit of the spec is reported; an unknown channel within them is not."""
    assert multichannel_group_violation(group) == violation
