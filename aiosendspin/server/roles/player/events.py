"""Player role events."""

from __future__ import annotations

from dataclasses import dataclass

from aiosendspin.models.player import MultichannelGroup, SupportedAudioFormat
from aiosendspin.server.events import ClientRoleEvent, GroupRoleEvent


@dataclass
class VolumeChangedEvent(ClientRoleEvent):
    """The volume or mute status of the player, or whether either is settable, changed."""

    volume: int
    muted: bool


@dataclass
class OutputDelayChangedEvent(ClientRoleEvent):
    """The output delay of the player was changed."""

    output_delay_ms: int


@dataclass
class RequiredLeadTimeChangedEvent(ClientRoleEvent):
    """The player's reported startup lead time was changed."""

    required_lead_time_ms: int


@dataclass
class MinBufferChangedEvent(ClientRoleEvent):
    """The player's reported minimum ongoing buffer duration was changed."""

    min_buffer_ms: int


@dataclass
class MultichannelGroupChangedEvent(ClientRoleEvent):
    """The multichannel group the player reports changed, None when it reports none."""

    multichannel_group: MultichannelGroup | None


@dataclass
class ClientFormatChangedEvent(ClientRoleEvent):
    """The format the player asks for in its client/state changed, None when it asks for none."""

    client_format: SupportedAudioFormat | None


class PlayerGroupEvent(GroupRoleEvent):
    """Base event type for player group role changes."""


@dataclass
class PlayerGroupVolumeChangedEvent(PlayerGroupEvent):
    """The effective group volume changed; it is 100 while no player supports volume."""

    previous_volume: int
    volume: int


@dataclass
class PlayerGroupMuteChangedEvent(PlayerGroupEvent):
    """The effective group mute state changed; it is False while no player supports mute."""

    previous_muted: bool
    muted: bool
