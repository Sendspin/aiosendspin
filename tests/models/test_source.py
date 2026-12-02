"""Tests for source role models and their wiring into core payloads."""

from __future__ import annotations

from dataclasses import dataclass

import orjson
import pytest
from mashumaro.exceptions import SuitableVariantNotFoundError

from aiosendspin.models.core import (
    ClientHelloPayload,
    ClientStatePayload,
    PairMethodDescriptor,
    ServerCommandPayload,
    ServerHelloPayload,
    SupportedPairMethods,
)
from aiosendspin.models.source import (
    ClientStreamEndMessage,
    ClientStreamStartMessage,
    ClientStreamStartPayload,
    ClientStreamStartSource,
    ServerHelloSourceSupport,
    SourceCommandPayload,
    SourceStatePayload,
)
from aiosendspin.models.types import (
    AudioCodec,
    ClientMessage,
    SignalState,
    SourceCommand,
    _client_message_tags,
)


def _hello_dict() -> dict:
    return {
        "name": "Kitchen Line-In",
        "supported_roles": ["source@v1"],
        "source@v1_support": {
            "features": {"line_sense": True},
        },
    }


def test_hello_parses_source_support_and_features() -> None:
    """A source client/hello populates source_support with its features."""
    hello = ClientHelloPayload.from_dict(_hello_dict())
    assert hello.source_support is not None
    assert hello.source_support.features is not None
    assert hello.source_support.features.line_sense is True


def test_hello_source_role_needs_no_support_object() -> None:
    """A listed source@v1 without a support object stays activatable."""
    hello = ClientHelloPayload(name="x", supported_roles=["source@v1"])
    assert hello.missing_support_roles is None
    assert hello.activatable_roles == ["source@v1"]


def test_hello_drops_source_support_without_role() -> None:
    """source_support is cleared when source@v1 is not in supported_roles."""
    hello_dict = _hello_dict() | {"supported_roles": ["controller@v1"]}
    assert ClientHelloPayload.from_dict(hello_dict).source_support is None


def test_hello_preserves_supported_pair_methods_positional_argument() -> None:
    """Source support is appended, so it does not displace supported_pair_methods."""
    pair_methods = SupportedPairMethods(pairing_psk=PairMethodDescriptor())
    payload = ClientHelloPayload(
        "Client",
        [],
        None,
        None,
        None,
        None,
        None,
        None,
        pair_methods,
    )

    assert payload.supported_pair_methods == pair_methods
    assert payload.source_support is None


def test_client_state_carries_source_signal() -> None:
    """client/state parses the source subobject, which now carries only signal."""
    payload = ClientStatePayload.from_dict({"source": {"signal": "present"}})
    assert payload.source is not None
    assert payload.source.signal is SignalState.PRESENT


# DEPRECATED(spec-pr-115): remove in aiosendspin <version>
def test_client_state_preserves_legacy_flag_positional_argument() -> None:
    """Source state does not displace existing client/state positional arguments."""
    payload = ClientStatePayload(True, None, True)  # noqa: FBT003

    assert payload.legacy_state_used is True
    assert payload.source is None
    assert payload.to_dict() == {"available": True, "legacy_state_used": True}


def test_server_command_source_carries_start_stop() -> None:
    """server/command carries a required 'start'/'stop' source command."""
    server_cmd = ServerCommandPayload.from_dict({"source": {"command": "start"}})
    assert server_cmd.source is not None
    assert server_cmd.source.command == "start"


def test_server_command_source_requires_command() -> None:
    """The source command field is required (no default) per the simplified spec."""
    from mashumaro.exceptions import InvalidFieldValue  # noqa: PLC0415

    with pytest.raises(InvalidFieldValue):
        ServerCommandPayload.from_dict({"source": {}})


def test_client_stream_messages_dispatch_by_discriminator() -> None:
    """client_stream messages resolve to their concrete classes via the type field."""
    start = ClientMessage.from_json(
        '{"type":"client-stream/start","payload":{"source":'
        '{"codec":"flac","channels":2,"sample_rate":48000,"bit_depth":16,"codec_header":"AAA="}}}'
    )
    assert isinstance(start, ClientStreamStartMessage)
    assert start.payload.source.codec is AudioCodec.FLAC

    end = ClientMessage.from_json('{"type":"client-stream/end"}')
    assert isinstance(end, ClientStreamEndMessage)


def test_client_stream_start_header_optional_for_all_codecs() -> None:
    """Message parsing leaves codec-specific header validation to the source role."""
    for codec in (AudioCodec.OPUS, AudioCodec.FLAC, AudioCodec.PCM):
        src = ClientStreamStartSource(codec=codec, channels=2, sample_rate=48000, bit_depth=16)
        assert src.codec_header is None


# DEPRECATED(spec-pr-163): remove in aiosendspin <version>
def test_superseded_stream_message_names_still_parse() -> None:
    """A source on the pre-rename wire is understood, and says which name it used."""
    start = ClientMessage.from_json(
        '{"type":"client_stream/start","payload":{"source":'
        '{"codec":"pcm","sample_rate":48000,"bit_depth":16,"channels":2}}}'
    )
    end = ClientMessage.from_json('{"type":"client_stream/end"}')

    assert isinstance(start, ClientStreamStartMessage)
    assert isinstance(end, ClientStreamEndMessage)
    assert start.type == "client_stream/start"
    assert end.type == "client_stream/end"


def test_stream_messages_are_emitted_under_the_current_names() -> None:
    """What this client sends is the spelling the spec now uses."""
    assert orjson.loads(ClientStreamEndMessage().to_json()) == {
        "type": "client-stream/end",
        "payload": {},
    }
    payload = ClientStreamStartPayload(
        source=ClientStreamStartSource(
            codec=AudioCodec.PCM, sample_rate=48000, bit_depth=16, channels=2
        )
    )
    raw = orjson.loads(ClientStreamStartMessage(payload=payload).to_json())
    assert raw["type"] == "client-stream/start"


def test_a_client_message_without_a_type_does_not_break_dispatch() -> None:
    """The tagger must tolerate a variant carrying no ``type`` of its own.

    Raising there would take down parsing for every client message, not just source ones.
    """

    @dataclass
    class _UntaggedClientMessage(ClientMessage):
        """A subclass that declares no wire name, as a mixin or base might."""

    assert _client_message_tags(_UntaggedClientMessage) == []

    # Force the variant map to be rebuilt, so every subclass is put to the tagger rather
    # than answered from what an earlier parse cached.
    with pytest.raises(SuitableVariantNotFoundError):
        ClientMessage.from_json('{"type":"nope/not-a-message"}')
    parsed = ClientMessage.from_json('{"type":"client-stream/end"}')
    assert isinstance(parsed, ClientStreamEndMessage)


def test_server_hello_serializes_source_support_under_versioned_alias() -> None:
    """The accepted source codecs round-trip under the wire key ``source@v1_support``."""
    hello = ServerHelloPayload(
        name="Server",
        source_support=ServerHelloSourceSupport(
            supported_codecs=[AudioCodec.FLAC, AudioCodec.PCM, AudioCodec.OPUS]
        ),
    )

    assert hello.to_dict()["source@v1_support"] == {"supported_codecs": ["flac", "pcm", "opus"]}
    parsed = ServerHelloPayload.from_json(hello.to_json())
    assert parsed.source_support is not None
    assert parsed.source_support.supported_codecs == [
        AudioCodec.FLAC,
        AudioCodec.PCM,
        AudioCodec.OPUS,
    ]


def test_server_hello_carries_languages_alongside_source_support() -> None:
    """Both optional server/hello fields round-trip together."""
    hello = ServerHelloPayload(
        name="s",
        languages=["nl-NL", "en"],
        source_support=ServerHelloSourceSupport(supported_codecs=[AudioCodec.PCM]),
    )

    assert hello.to_dict() == {
        "name": "s",
        "languages": ["nl-NL", "en"],
        "source@v1_support": {"supported_codecs": ["pcm"]},
    }
    assert ServerHelloPayload.from_json(hello.to_json()) == hello


def test_server_hello_omits_source_support_when_absent() -> None:
    """A server without source support neither sends nor expects the support object."""
    assert ServerHelloPayload(name="s").to_dict() == {"name": "s"}
    assert ServerHelloPayload.from_json('{"name":"s"}').source_support is None


def test_server_hello_ignores_unknown_source_codecs() -> None:
    """Codec identifiers this implementation does not recognize are dropped."""
    hello = ServerHelloPayload.from_json(
        '{"name":"s","source@v1_support":{"supported_codecs":["flac","pcm","aac"]}}'
    )

    assert hello.source_support is not None
    assert hello.source_support.supported_codecs == [AudioCodec.FLAC, AudioCodec.PCM]


def test_client_state_source_carries_commands_and_name() -> None:
    """The source object round-trips its commands and input name."""
    payload = ClientStatePayload(
        source=SourceStatePayload(
            signal=SignalState.ABSENT,
            supported_commands=[SourceCommand.SET_NAME],
            name="Record player",
        )
    )

    wire = payload.to_dict()

    assert wire["source"] == {
        "signal": "absent",
        "supported_commands": ["set_name"],
        "name": "Record player",
    }
    assert ClientStatePayload.from_dict(wire) == payload


def test_client_state_source_without_commands_or_name() -> None:
    """A source that accepts no command and has no name leaves both fields out."""
    payload = ClientStatePayload.from_dict({"source": {"signal": "present"}})

    assert payload.source is not None
    assert payload.source.supported_commands is None
    assert payload.source.name is None
    assert payload.to_dict()["source"] == {"signal": "present"}


def test_client_state_source_drops_unknown_commands() -> None:
    """Source commands this implementation does not know are dropped."""
    payload = ClientStatePayload.from_dict(
        {"source": {"signal": "present", "supported_commands": ["rewind", "set_name"]}}
    )

    assert payload.source is not None
    assert payload.source.supported_commands == [SourceCommand.SET_NAME]


@pytest.mark.parametrize("name", ["Record player", ""])
def test_server_command_source_carries_set_name(name: str) -> None:
    """server/command carries set_name with the new name; an empty name is kept as sent."""
    payload = ServerCommandPayload(source=SourceCommandPayload(command="set_name", name=name))

    wire = payload.to_dict()

    assert wire == {"source": {"command": "set_name", "name": name}}
    assert ServerCommandPayload.from_dict(wire) == payload


def test_server_command_source_set_name_requires_a_name() -> None:
    """A set_name without a name is rejected."""
    with pytest.raises(ValueError, match="name must be provided"):
        SourceCommandPayload(command="set_name")


def test_server_command_source_name_only_with_set_name() -> None:
    """A start or stop carrying a name is rejected."""
    with pytest.raises(ValueError, match="name should not be provided"):
        SourceCommandPayload(command="start", name="Record player")
