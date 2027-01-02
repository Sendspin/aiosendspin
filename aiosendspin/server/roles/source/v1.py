"""Source role implementation: decode audio captured by a source client."""

from __future__ import annotations

import base64
import binascii
import logging
import time
from typing import TYPE_CHECKING

from aiosendspin.audio.codecs import (
    _flac_chunk_samples,
    create_decoder,
    decoded_bit_depth,
    opus_available,
)
from aiosendspin.audio.format import AudioFormat
from aiosendspin.models.core import ServerCommandMessage, ServerCommandPayload
from aiosendspin.models.source import SourceCommandPayload
from aiosendspin.models.types import AudioCodec, BinaryMessageType, SourceCommand
from aiosendspin.server.roles.base import Role
from aiosendspin.util import FRIENDLY_NAME_MAX_BYTES, WARN_INTERVAL_S, truncate_utf8

from .events import (
    SourceMetadataChangedEvent,
    SourceNameChangedEvent,
    SourceSignalChangedEvent,
    SourceStreamEndedEvent,
    SourceStreamStartedEvent,
)
from .stream import SourceStream

if TYPE_CHECKING:
    from collections.abc import Callable

    from aiosendspin.models.core import ClientStatePayload
    from aiosendspin.models.source import ClientStreamStartPayload, SourceMetadata
    from aiosendspin.models.types import SignalState
    from aiosendspin.server.client import SendspinClient

logger = logging.getLogger(__name__)

_MAX_SAMPLE_RATE = 384_000
_MAX_CHANNELS = 8
_MAX_LEAD_US = 1_000_000
# Lets a source whose capture clock runs slightly fast stay within the lead.
_CLOCK_TOLERANCE = 1.01


class SourceV1Role(Role):
    """Per-connection role that decodes audio streamed up by a source client."""

    def __init__(self, client: SendspinClient | None = None) -> None:
        """Initialize the source role."""
        if client is None:
            raise ValueError("SourceV1Role requires a client")
        self._client = client
        self._group_role = None
        self._decoder: object | None = None
        self._pcm_frame_bytes: int | None = None
        self._max_chunk_bytes = 0
        self._flac_max_blocksize: int | None = None
        self._flac_bits_per_sample = 0
        self._flac_max_samples = 0
        self._flac_max_bytes = 0
        self._decoded_frame_bytes = 0
        self._decoded_bytes_per_s = 0
        # Server time at which the decoded audio so far would finish playing.
        self._audio_end_us = 0
        self._lead_drop_count = 0
        self._last_lead_drop_log_s: float | None = None
        self._stream: SourceStream | None = None
        self._stream_active = False
        # The source object of the client/state this activation requires.
        self._source_state_received = False
        # A start request waiting for can_start; see request_start().
        self._start_queued = False
        # A start was sent after the latest stop, unavailability, removal or disconnect.
        self._stream_wanted = False
        # Stamp decoder output produced during flush.
        self._last_timestamp_us = 0
        self._signal: SignalState | None = None
        self._returning_signal: SignalState | None = None
        self._name: str | None = None
        self._supported_commands: list[SourceCommand] = []
        self._metadata: SourceMetadata | None = None
        self._decode_error_count = 0
        self._last_decode_error_log_s: float | None = None
        self._unsupported_count = 0
        self._last_unsupported_log_s: float | None = None

    @property
    def role_id(self) -> str:
        """Versioned role identifier."""
        return "source@v1"

    @property
    def stream_active(self) -> bool:
        """Whether a stream handle is open for consumers."""
        return self._stream_active

    @property
    def name(self) -> str | None:
        """Name of the input as the source reports it, None while it has none."""
        return self._name

    @property
    def supported_commands(self) -> list[SourceCommand]:
        """Commands besides start and stop the server may send on the current connection."""
        return self._supported_commands

    def handles_inbound_binary(self, message_type: int) -> bool:
        """Return whether this role consumes the source audio message type."""
        return message_type == BinaryMessageType.SOURCE_AUDIO_CHUNK.value

    @property
    def role_family(self) -> str:
        """Role family name for protocol messages."""
        return "source"

    @staticmethod
    def accepted_codecs() -> list[AudioCodec]:
        """Codecs accepted in client-stream/start, as listed in server/hello."""
        codecs = [AudioCodec.FLAC, AudioCodec.PCM]
        if opus_available():
            codecs.append(AudioCodec.OPUS)
        return codecs

    def on_connect(self) -> None:
        """Connect without a group role."""

    def on_disconnect(self) -> None:
        """End any active stream so a waiting consumer is released."""
        self._end_stream()
        self._source_state_received = False
        self._start_queued = False
        self._stream_wanted = False
        self._signal = None
        self._supported_commands = []
        self._metadata = None

    def on_deactivate(self) -> None:
        """End any active stream when the role leaves active_roles."""
        self._end_stream()
        self._source_state_received = False
        self._start_queued = False
        self._stream_wanted = False
        self._signal = None
        self._supported_commands = []
        self._metadata = None
        super().on_deactivate()

    def requires_initial_state(self) -> bool:
        """Require synchronized client state before accepting captured audio."""
        return True

    def initial_state_deviations(self, payload: ClientStatePayload) -> list[str]:
        """Report a client/state that lacks the source object its activation requires."""
        if payload.source is None:
            return ["has an active source role but no source state"]
        return []

    # DEPRECATED(spec-pr-195): remove in aiosendspin <version>
    def on_initial_client_state(self, payload: ClientStatePayload) -> None:  # noqa: ARG002
        """Record the initial client/state, which allows a start even without a source object."""
        # A pre-#195 client may never send the source object. Only its initial client/state
        # stands in, flagged by initial_state_deviations, which a strict server rejects.
        self._source_state_received = True

    def on_hold_released(self) -> None:
        """Send a queued start now that the role's client/state hold is over."""
        self._send_queued_start()

    @property
    def can_start(self) -> bool:
        """Whether `request_start()` may send a start command now."""
        return (
            self._source_state_received
            and self._client.available
            and not self._client.awaits_role_state(self.role_family)
        )

    def request_start(self) -> None:
        """
        Ask the source client to begin streaming (server/command: start).

        While `can_start` is false the request is queued and sent once it turns true.
        `request_stop()`, a disconnect or the role's deactivation cancels it.
        """
        self._start_queued = True
        self._send_queued_start()

    def request_stop(self) -> None:
        """Ask the source client to stop streaming (server/command: stop)."""
        self._start_queued = False
        self._stream_wanted = False
        self.send_message(
            ServerCommandMessage(
                payload=ServerCommandPayload(source=SourceCommandPayload(command="stop"))
            )
        )
        self._refresh_activities()

    def set_name(self, name: str) -> None:
        """
        Name the input, or remove its name with an empty `name`.

        Does nothing unless the source lists `set_name`. The client gets at most 64 bytes of
        the name in UTF-8.
        """
        if SourceCommand.SET_NAME not in self._supported_commands:
            return
        if len(name.encode()) > FRIENDLY_NAME_MAX_BYTES:
            logger.debug(
                "Input name is over %d bytes in UTF-8, the client gets it truncated: %s",
                FRIENDLY_NAME_MAX_BYTES,
                name,
            )
        self.send_message(
            ServerCommandMessage(
                payload=ServerCommandPayload(
                    source=SourceCommandPayload(
                        command="set_name", name=truncate_utf8(name, FRIENDLY_NAME_MAX_BYTES)
                    )
                )
            )
        )

    @staticmethod
    def check_client_stream_start(
        payload: ClientStreamStartPayload, *, on_noncompliance: Callable[[str], None]
    ) -> tuple[AudioFormat, bytes | None] | None:
        """Flag spec violations and return the format and codec header, or None to discard."""
        source = payload.source
        if source.codec not in SourceV1Role.accepted_codecs():
            on_noncompliance(
                f"client-stream/start announced codec {source.codec.value!r}, "
                "which server/hello did not list"
            )
            return None
        if source.codec is not AudioCodec.OPUS and not 1 <= source.bit_depth <= 32:
            on_noncompliance("client-stream/start announced an unsupported bit_depth")
            return None
        if source.codec is AudioCodec.PCM and source.bit_depth % 8:
            # The PCM wire convention only packs whole-byte samples.
            on_noncompliance(
                "client-stream/start announced a pcm bit_depth that is not a whole number of bytes"
            )
            return None
        if source.sample_rate <= 0:
            on_noncompliance("client-stream/start announced an unsupported sample_rate")
            return None
        if source.channels <= 0:
            on_noncompliance("client-stream/start announced an unsupported channels count")
            return None
        audio_format = AudioFormat(
            sample_rate=source.sample_rate,
            bit_depth=decoded_bit_depth(source.codec.value, source.bit_depth),
            channels=source.channels,
        )
        header = None
        if source.codec_header is not None and source.codec is not AudioCodec.FLAC:
            on_noncompliance(f"client-stream/start sent a codec_header for {source.codec.value}")
        elif source.codec_header is not None:
            try:
                header = base64.b64decode(source.codec_header, validate=True)
            except (binascii.Error, ValueError):
                on_noncompliance("client-stream/start codec_header is not valid Base64")
                return None
        if source.codec is AudioCodec.FLAC and (
            header is None
            or len(header) < 42
            or header[:4] != b"fLaC"
            or header[4] & 0x7F
            or int.from_bytes(header[5:8], "big") != 34
        ):
            on_noncompliance("client-stream/start FLAC codec_header must contain STREAMINFO")
            return None
        if header is not None and int.from_bytes(header[18:21], "big") >> 4 != source.sample_rate:
            on_noncompliance(
                "client-stream/start FLAC STREAMINFO sample rate differs from sample_rate"
            )
            return None
        return audio_format, header

    def on_client_stream_start(self, payload: ClientStreamStartPayload) -> None:
        """Build a decoder and a fresh stream handle, then announce it, if a stream is wanted."""
        source = payload.source
        if self._stream_active:
            self._end_stream()

        checked = self.check_client_stream_start(
            payload, on_noncompliance=self._client.flag_noncompliance
        )
        if checked is None:
            return
        # Opus without an OpusHead decodes at most two channels.
        max_channels = 2 if source.codec is AudioCodec.OPUS else _MAX_CHANNELS
        if source.sample_rate > _MAX_SAMPLE_RATE or source.channels > max_channels:
            self._unsupported_count += 1
            now_s = time.monotonic()
            last_log_s = self._last_unsupported_log_s
            if last_log_s is None or now_s - last_log_s >= WARN_INTERVAL_S:
                logger.warning(
                    "Declined %s source stream(s) since last report, latest at %s Hz with "
                    "%s channels, beyond the supported %s Hz and %s channels",
                    self._unsupported_count,
                    source.sample_rate,
                    source.channels,
                    _MAX_SAMPLE_RATE,
                    max_channels,
                )
                self._unsupported_count = 0
                self._last_unsupported_log_s = now_s
            return
        audio_format, header = checked
        if not self._stream_wanted:
            # A response to a start that crossed a stop, unavailability or removal: discard it.
            return
        try:
            # Validate formats before exposing a stream handle.
            audio_format.resolve_av_format()
            self._decoder = create_decoder(
                source.codec.value,
                sample_rate=source.sample_rate,
                bit_depth=source.bit_depth,
                channels=source.channels,
                codec_header=header,
            )
        except (ValueError, ImportError):
            logger.exception("Failed to build source decoder for codec %r", source.codec)
            self._decoder = None
            return

        if source.codec is AudioCodec.PCM:
            self._pcm_frame_bytes = source.bit_depth // 8 * source.channels
        else:
            self._pcm_frame_bytes = None
        # The longest chunk allowed is 150 ms of frames, measured on the decoded PCM.
        decoded_frame_bytes = audio_format.bit_depth // 8 * audio_format.channels
        self._max_chunk_bytes = source.sample_rate * 3 // 20 * decoded_frame_bytes
        self._decoded_frame_bytes = decoded_frame_bytes
        self._decoded_bytes_per_s = source.sample_rate * decoded_frame_bytes
        if source.codec is AudioCodec.FLAC and header is not None:
            self._flac_max_blocksize = int.from_bytes(header[10:12], "big")
            self._flac_bits_per_sample = ((header[20] & 0x01) << 4 | header[21] >> 4) + 1
            # One more block absorbs a frame header pattern that occurs by chance in audio data.
            self._flac_max_samples = source.sample_rate * 3 // 20 + self._flac_max_blocksize
            # No FLAC encoding needs more than twice the decoded size, which bounds the scan.
            self._flac_max_bytes = 2 * self._flac_max_samples * decoded_frame_bytes
        else:
            self._flac_max_blocksize = None
        self._stream = SourceStream(audio_format)
        self._stream_active = True
        self._client._signal_event(  # noqa: SLF001
            SourceStreamStartedEvent(audio_format=audio_format, handle=self._stream)
        )

    def on_binary_chunk(self, message_type: int, timestamp_us: int, data: bytes) -> None:  # noqa: ARG002
        """Decode a source audio chunk into the active stream."""
        if (
            not self._source_state_received
            or not self._stream_active
            or self._stream is None
            or self._decoder is None
        ):
            return
        if self._pcm_frame_bytes is not None and len(data) % self._pcm_frame_bytes:
            self._client.flag_noncompliance(
                "sent a pcm source audio chunk that is not a whole number of frames"
            )
        if self._pcm_frame_bytes is None and not data:
            # An empty packet flushes the decoder and ends decoding for the stream.
            self._client.flag_noncompliance("sent an empty flac or opus source audio chunk")
            return
        now_us = self._client._server.clock.now_us()  # noqa: SLF001
        if self._audio_end_us - now_us > _MAX_LEAD_US:
            self._lead_drop_count += 1
            now_s = time.monotonic()
            last_log_s = self._last_lead_drop_log_s
            if last_log_s is None or now_s - last_log_s >= WARN_INTERVAL_S:
                logger.warning(
                    "Dropped %s source audio chunk(s) since last report: the source runs more "
                    "than %s s ahead of real time",
                    self._lead_drop_count,
                    _MAX_LEAD_US / 1_000_000,
                )
                self._lead_drop_count = 0
                self._last_lead_drop_log_s = now_s
            return
        pcm: bytes | None = None
        # The FLAC decoder decodes every frame in a chunk, and a frame of a few bytes can declare
        # up to 65536 samples, so a chunk of a few kilobytes can decode to minutes of audio.
        # Counting the samples first rejects such chunks without decoding them. An Opus chunk is
        # one packet, which holds at most 120 ms.
        flac_samples = 0
        if self._flac_max_blocksize is not None and len(data) <= self._flac_max_bytes:
            flac_samples = _flac_chunk_samples(
                data,
                max_blocksize=self._flac_max_blocksize,
                bits_per_sample=self._flac_bits_per_sample,
                limit=self._flac_max_samples,
            )
        if self._flac_max_blocksize is not None and (
            len(data) > self._flac_max_bytes or flac_samples > self._flac_max_samples
        ):
            self._client.flag_noncompliance("sent a source audio chunk longer than 150 ms")
        else:
            try:
                pcm = self._decoder.decode(data)  # type: ignore[attr-defined]
            except Exception as err:
                self._client.flag_noncompliance("sent a source audio chunk that failed to decode")
                self._decode_error_count += 1
                now_s = time.monotonic()
                last_log_s = self._last_decode_error_log_s
                if last_log_s is None or now_s - last_log_s >= WARN_INTERVAL_S:
                    logger.warning(
                        "Failed to decode %s source audio chunk(s) since last report: %s",
                        self._decode_error_count,
                        err,
                        exc_info=self._decode_error_count == 1,
                    )
                    self._decode_error_count = 0
                    self._last_decode_error_log_s = now_s
        charged_bytes = len(pcm or b"")
        if self._flac_max_blocksize is not None:
            # Charge what the decoder may have done even when its output was dropped. Half the
            # bytes stays below honest audio and charges chunks without frame headers.
            charged_bytes = max(
                charged_bytes, flac_samples * self._decoded_frame_bytes, len(data) // 2
            )
        self._audio_end_us = max(self._audio_end_us, now_us) + int(
            charged_bytes * 1_000_000 / self._decoded_bytes_per_s / _CLOCK_TOLERANCE
        )
        if pcm is None:
            return
        if len(pcm) > self._max_chunk_bytes:
            self._client.flag_noncompliance("sent a source audio chunk longer than 150 ms")
        # Keep the flush-tail stamp monotonic even if a chunk arrives out of order.
        self._last_timestamp_us = max(self._last_timestamp_us, timestamp_us)
        self._stream._push(pcm, timestamp_us)  # noqa: SLF001

    def on_client_stream_end(self) -> None:
        """End the active stream and release its decoder."""
        self._end_stream()

    def _end_stream(self) -> None:
        """Drain and close the active stream."""
        was_active = self._stream_active
        if self._stream is not None and self._decoder is not None:
            try:
                tail = self._decoder.flush()  # type: ignore[attr-defined]
            except Exception:
                logger.exception("Failed to flush source decoder")
                tail = b""
            self._stream._push(tail, self._last_timestamp_us)  # noqa: SLF001
            self._stream._end()  # noqa: SLF001
        self._stream = None
        self._decoder = None
        self._stream_active = False
        self._last_timestamp_us = 0
        self._decode_error_count = 0
        self._last_decode_error_log_s = None
        if was_active:
            self._client._signal_event(SourceStreamEndedEvent())  # noqa: SLF001

    def client_state_deviations(self, payload: ClientStatePayload) -> list[str]:
        """Report source object fields that violate the spec."""
        source = payload.source
        if source is None:
            return []
        reasons: list[str] = []
        # DEPRECATED(spec-pr-335): remove in aiosendspin <version>
        if source.signal is None:
            reasons.append("source object omitted the required signal")
        if source.name is not None and len(source.name.encode()) > FRIENDLY_NAME_MAX_BYTES:
            reasons.append(f"source object reported a name over {FRIENDLY_NAME_MAX_BYTES} bytes")
        return reasons

    def on_client_state(self, payload: ClientStatePayload) -> None:
        """Send a queued start the state allows, and surface signal, name and metadata changes."""
        source = payload.source
        if source is not None:
            self._source_state_received = True
            # Applied before any event so listeners gate set_name on it.
            self._supported_commands = list(source.supported_commands or [])
            self._apply_name(source.name)
        self._send_queued_start()
        if source is not None:
            self._surface_metadata(source.metadata)
        signal = source.signal if source is not None else None
        if payload.available and not self._client.available:
            # The first signal after the client becomes available again counts as a change.
            # on_availability_changed surfaces it once the client counts as available.
            self._signal = None
            self._returning_signal = signal
        elif signal is not None:
            self._surface_signal(signal)

    @property
    def metadata(self) -> SourceMetadata | None:
        """The metadata the source last reported for its input audio, if any."""
        return self._metadata

    def _surface_metadata(self, metadata: SourceMetadata | None) -> None:
        """Emit an event when the reported metadata differs from the last report."""
        if metadata == self._metadata:
            return
        self._metadata = metadata
        self._client._signal_event(  # noqa: SLF001
            SourceMetadataChangedEvent(metadata=metadata)
        )

    def on_availability_changed(
        self,
        old_available: bool,  # noqa: ARG002, FBT001
        new_available: bool,  # noqa: FBT001
    ) -> None:
        """Send a queued start once available, and treat becoming unavailable as a stop."""
        if new_available:
            self._send_queued_start()
            if self._returning_signal is not None:
                self._surface_signal(self._returning_signal)
                self._returning_signal = None
            return
        self._stream_wanted = False
        self._end_stream()
        self._refresh_activities()

    @property
    def _wants_playback(self) -> bool:
        """Whether the connection must declare 'playback' for a start that is due or sent."""
        return self._stream_wanted or (self._start_queued and self.can_start)

    def _refresh_activities(self) -> None:
        if (connection := self._client.connection) is not None:
            connection._refresh_activities()  # noqa: SLF001

    def _apply_name(self, name: str | None) -> None:
        """Store the reported input name, emitting SourceNameChangedEvent when it changed."""
        name = truncate_utf8(name, FRIENDLY_NAME_MAX_BYTES) if name else None
        if name == self._name:
            return
        self._name = name
        self._client._signal_event(SourceNameChangedEvent(name=name))  # noqa: SLF001

    def _surface_signal(self, signal: SignalState) -> None:
        """Emit SourceSignalChangedEvent when the signal differs from the last one surfaced."""
        if signal == self._signal:
            return
        self._signal = signal
        self._client._signal_event(SourceSignalChangedEvent(signal=signal))  # noqa: SLF001

    def _send_queued_start(self) -> None:
        """Send the queued start command once `can_start` allows it and 'playback' is declared."""
        if not self._start_queued or not self.can_start:
            return
        self._refresh_activities()
        connection = self._client.connection
        if connection is None or not connection._declares_playback:  # noqa: SLF001
            return
        self._start_queued = False
        self._stream_wanted = True
        self.send_message(
            ServerCommandMessage(
                payload=ServerCommandPayload(source=SourceCommandPayload(command="start"))
            )
        )
