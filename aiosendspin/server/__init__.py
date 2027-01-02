"""
Sendspin Server implementation to connect to and manage Sendspin Clients.

SendspinServer is the core of the music listening experience, responsible for:
- Managing connected clients
- Orchestrating synchronized grouped playback
"""

__all__ = [
    "WITHHOLD_ROLES_QUERY_PARAM",
    "AudioCodec",
    "AudioFormat",
    "ClientAddedEvent",
    "ClientAvailabilityChangedEvent",
    "ClientConnectedEvent",
    "ClientCredentialMismatchEvent",
    "ClientDisconnectedEvent",
    "ClientEvent",
    "ClientFormatChangedEvent",
    "ClientGroupChangedEvent",
    "ClientLeftGroupEvent",
    "ClientNameChangedEvent",
    "ClientRemovedEvent",
    "ClientRoleEvent",
    "ClientUpdatedEvent",
    "ConnectionSecurity",
    "DisconnectBehaviour",
    "ExternalStreamStartCallback",
    "ExternalStreamStartRequest",
    "GroupDeletedEvent",
    "GroupEvent",
    "GroupMemberAddedEvent",
    "GroupMemberRemovedEvent",
    "GroupRoleEvent",
    "GroupStateChangedEvent",
    "MinBufferChangedEvent",
    "MultichannelGroupChangedEvent",
    "OutputDelayChangedEvent",
    "RequiredLeadTimeChangedEvent",
    "SendspinClient",
    "SendspinEvent",
    "SendspinGroup",
    "SendspinServer",
    "SignalState",
    "SourceMetadataChangedEvent",
    "SourceNameChangedEvent",
    "SourceSignalChangedEvent",
    "SourceStream",
    "SourceStreamEndedEvent",
    "SourceStreamStartedEvent",
    "VolumeChangedEvent",
]

from aiosendspin.models.types import AudioCodec, SignalState

from .audio import AudioFormat
from .client import ConnectionSecurity, DisconnectBehaviour, SendspinClient
from .connection import WITHHOLD_ROLES_QUERY_PARAM
from .events import (
    ClientAvailabilityChangedEvent,
    ClientEvent,
    ClientGroupChangedEvent,
    ClientLeftGroupEvent,
    ClientNameChangedEvent,
    ClientRoleEvent,
    GroupDeletedEvent,
    GroupEvent,
    GroupMemberAddedEvent,
    GroupMemberRemovedEvent,
    GroupRoleEvent,
    GroupStateChangedEvent,
)
from .group import (
    SendspinGroup,
)
from .roles.player.events import (
    ClientFormatChangedEvent,
    MinBufferChangedEvent,
    MultichannelGroupChangedEvent,
    OutputDelayChangedEvent,
    RequiredLeadTimeChangedEvent,
    VolumeChangedEvent,
)
from .roles.source import (
    SourceMetadataChangedEvent,
    SourceNameChangedEvent,
    SourceSignalChangedEvent,
    SourceStream,
    SourceStreamEndedEvent,
    SourceStreamStartedEvent,
)
from .server import (
    ClientAddedEvent,
    ClientConnectedEvent,
    ClientCredentialMismatchEvent,
    ClientDisconnectedEvent,
    ClientRemovedEvent,
    ClientUpdatedEvent,
    ExternalStreamStartCallback,
    ExternalStreamStartRequest,
    SendspinEvent,
    SendspinServer,
)
