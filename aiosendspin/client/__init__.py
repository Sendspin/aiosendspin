"""Public interface for the Sendspin client package."""

from aiosendspin.models.types import SECRET_LOCATIONS
from aiosendspin.noise.pairing_code import format_pairing_code

from .client import (
    AudioChunkCallback,
    ClientNameCallback,
    ConnectionEndedCallback,
    DisconnectCallback,
    GroupUpdateCallback,
    MetadataCallback,
    MultichannelGroupCallback,
    OutputDelayCallback,
    ProtocolErrorCallback,
    ScheduledColorCallback,
    ScheduledMetadataCallback,
    SendspinClient,
    SourceNameCallback,
    StreamEndCallback,
    StreamStartCallback,
    VisualizerCallback,
)
from .listener import ClientListener
from .models import (
    AudioFormat,
    ConnectionRejectedError,
    PairingCodeDisplay,
    PairingCodeSpeaker,
    PairingSupport,
    PCMFormat,
    QRCodeDisplay,
    ServerInfo,
)
from .source import SourceCapture
from .time_sync import SendspinTimeFilter

__all__ = [
    "SECRET_LOCATIONS",
    "AudioChunkCallback",
    "AudioFormat",
    "ClientListener",
    "ClientNameCallback",
    "ConnectionEndedCallback",
    "ConnectionRejectedError",
    "DisconnectCallback",
    "GroupUpdateCallback",
    "MetadataCallback",
    "MultichannelGroupCallback",
    "OutputDelayCallback",
    "PCMFormat",
    "PairingCodeDisplay",
    "PairingCodeSpeaker",
    "PairingSupport",
    "ProtocolErrorCallback",
    "QRCodeDisplay",
    "ScheduledColorCallback",
    "ScheduledMetadataCallback",
    "SendspinClient",
    "SendspinTimeFilter",
    "ServerInfo",
    "SourceCapture",
    "SourceNameCallback",
    "StreamEndCallback",
    "StreamStartCallback",
    "VisualizerCallback",
    "format_pairing_code",
]
