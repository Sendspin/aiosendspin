"""Source role protocol messages."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from .base import SendspinConfig, SendspinModel, split_enum_values
from .metadata import Progress
from .types import AudioCodec, ClientMessage, SignalState, SourceCommand

logger = logging.getLogger(__name__)


# DEPRECATED(spec-pr-335): remove in aiosendspin <version>
# Client -> Server: client/hello source@v1 support object
@dataclass
class ClientHelloSourceFeatures(SendspinModel):
    """Optional feature hints for a source client."""

    line_sense: bool | None = None
    """True if the source reports signal/line-sense presence."""

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


@dataclass
class ClientHelloSourceSupport(SendspinModel):
    """Source support configuration."""

    features: ClientHelloSourceFeatures | None = None
    """Optional feature hints."""

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


# Server -> Client: server/hello source@v1 support object
@dataclass
class ServerHelloSourceSupport(SendspinModel):
    """Codecs the server accepts from a source, sent in server/hello."""

    supported_codecs: list[AudioCodec]
    """Codecs accepted in client_stream/start; always includes flac and pcm."""

    @classmethod
    def __pre_deserialize__(cls, d: dict[str, Any]) -> dict[str, Any]:
        """Drop codec identifiers this implementation does not recognize."""
        codecs = d.get("supported_codecs")
        if isinstance(codecs, list):
            known = {codec.value for codec in AudioCodec}
            d = {**d, "supported_codecs": [codec for codec in codecs if codec in known]}
        return super().__pre_deserialize__(d)


# Client -> Server: client/state source object
@dataclass
class SourceMetadata(SendspinModel):
    """What the input audio is, as the source reported it."""

    timestamp: int
    """Server clock time in microseconds at which this metadata takes effect.

    On the timeline of the source audio chunk timestamps: the capture time of the audio it
    describes, and the point ``progress`` is measured at. It may lie in the past.
    """
    title: str | None = None
    artist: str | None = None
    album_artist: str | None = None
    album: str | None = None
    artwork_url: str | None = None
    year: int | None = None
    track: int | None = None
    progress: Progress | None = None
    """Playback position of the input audio, if the source knows it."""

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


# Client -> Server: client/state source object
@dataclass
class SourceStatePayload(SendspinModel):
    """Source state reported in client/state."""

    signal: SignalState | None = None
    """Whether the source has input audio to offer."""
    supported_commands: list[SourceCommand] | None = None
    """Commands the source accepts besides start and stop, absent when it accepts none.

    Commands this implementation does not recognize are dropped during parse.
    """
    name: str | None = None
    """Name of the input, at most 64 bytes in UTF-8, absent while the input has no name."""

    metadata: SourceMetadata | None = None
    """What the input audio is; absent when the source has nothing to report."""

    @classmethod
    def __pre_deserialize__(cls, d: dict[str, Any]) -> dict[str, Any]:
        """Drop unrecognized supported commands, and a malformed metadata object.

        A malformed metadata object is dropped rather than the signal beside it.
        """
        metadata = d.get("metadata")
        if metadata is not None:
            try:
                SourceMetadata.from_dict(metadata)
            except Exception:  # noqa: BLE001
                logger.warning("Ignoring malformed source metadata: %r", metadata)
                d = {key: value for key, value in d.items() if key != "metadata"}
        if "supported_commands" in d:
            commands, _ = split_enum_values(d["supported_commands"], SourceCommand)
            d = d | {"supported_commands": commands}
        return super().__pre_deserialize__(d)

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


# Server -> Client: server/command source object
@dataclass
class SourceCommandPayload(SendspinModel):
    """Source object in server/command message (server-requested streaming change)."""

    command: Literal["start", "stop", "set_name"]
    """'start' requests the source begin streaming, 'stop' requests it stop, 'set_name' names
    the input."""
    name: str | None = None
    """New name of the input, only set if command is set_name; an empty name removes it."""

    def __post_init__(self) -> None:
        """Validate command consistency."""
        if self.command == "set_name":
            if self.name is None:
                raise ValueError("name must be provided when command is 'set_name'")
        elif self.name is not None:
            raise ValueError(f"name should not be provided for command '{self.command}'")

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


# Client -> Server: client-stream/start source object
@dataclass
class ClientStreamStartSource(SendspinModel):
    """Source object in client-stream/start message."""

    codec: AudioCodec
    """Codec of the input stream."""
    channels: int
    sample_rate: int
    bit_depth: int
    codec_header: str | None = None
    """Standard Base64 codec header when required."""

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


@dataclass
class ClientStreamStartPayload(SendspinModel):
    """Payload for client-stream/start message."""

    source: ClientStreamStartSource

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True


@dataclass
class ClientStreamStartMessage(ClientMessage):
    """Message sent by a source client to announce the active input stream format."""

    payload: ClientStreamStartPayload
    # DEPRECATED(spec-pr-163): remove in aiosendspin <version>
    type: Literal["client-stream/start", "client_stream/start"] = "client-stream/start"


# Client -> Server: client-stream/end
@dataclass
class ClientStreamEndPayload(SendspinModel):
    """Empty ``client-stream/end`` payload."""


@dataclass
class ClientStreamEndMessage(ClientMessage):
    """Message sent by a source client to end the current input stream."""

    payload: ClientStreamEndPayload = field(default_factory=ClientStreamEndPayload)
    # DEPRECATED(spec-pr-163): remove in aiosendspin <version>
    type: Literal["client-stream/end", "client_stream/end"] = "client-stream/end"
    payload_missing: bool | None = None
    """Set when the message carried no payload object, recorded for the server to flag.
    Not part of the wire schema (omitted when None)."""

    @classmethod
    def __pre_deserialize__(cls, d: dict[str, Any]) -> dict[str, Any]:
        """Drop a payload that is not an object, recording that it was missing."""
        payload_missing = not isinstance(d.get("payload"), dict)
        normalized = {k: v for k, v in d.items() if k != "payload"} if payload_missing else d
        # Always overwrite so a client cannot spoof the record via the wire.
        return super().__pre_deserialize__(
            normalized | {"payload_missing": payload_missing or None}
        )

    class Config(SendspinConfig):
        """Config for parsing json messages."""

        omit_none = True
