"""Focused tests for PushStream behavior with persistent SendspinClient objects."""

from __future__ import annotations

import asyncio
import logging
import math
import struct
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock
from uuid import UUID

if TYPE_CHECKING:
    from collections.abc import Callable

import numpy as np
import pytest

from aiosendspin.audio.codecs import create_decoder
from aiosendspin.models.core import (
    ClientStatePayload,
    StreamClearMessage,
    StreamEndMessage,
    StreamStartMessage,
)
from aiosendspin.models.player import (
    PLAYER_AUDIO_HEADER_SIZE,
    ClientHelloPlayerSupport,
    PlayerStatePayload,
    SupportedAudioFormat,
    pack_player_audio_header,
    unpack_player_audio_header,
)
from aiosendspin.models.types import AudioCodec, PlayerCommand, Roles
from aiosendspin.server import push_stream as push_stream_module
from aiosendspin.server.audio import AudioFormat
from aiosendspin.server.audio_transformers import TransformerPool
from aiosendspin.server.channels import MAIN_CHANNEL
from aiosendspin.server.client import SendspinClient
from aiosendspin.server.clock import LoopClock, ManualClock
from aiosendspin.server.connection import SendspinConnection
from aiosendspin.server.group import SendspinGroup
from aiosendspin.server.push_stream import (
    DEFAULT_INITIAL_DELAY_US,
    CachedChunk,
    CachedPCMChunk,
    PushStream,
)
from aiosendspin.server.roles import AudioChunk, AudioRequirements
from aiosendspin.server.roles.player.audio_transformers import (
    FlacEncoder,
    OpusEncoder,
    PcmPassthrough,
)
from aiosendspin.server.roles.visualizer.v1 import VisualizerV1Role
from tests.server.roles.visualizer.test_v1 import _connect, _make_client_stub


@dataclass(slots=True)
class _DummyServer:
    loop: Any
    clock: Any
    id: str = "srv"
    name: str = "server"
    player_max_buffer_duration_ms: int = 30_000

    def is_external_player(self, client_id: str) -> bool:  # noqa: ARG002
        return False

    def _signal_client_connected(self, client_id: str) -> None:
        pass

    def _signal_client_disconnected(self, client_id: str, goodbye_reason: object = None) -> None:
        pass


class _DummyGroup:
    def __init__(self, clients: list[SendspinClient]) -> None:
        self.clients = clients
        self.transformer_pool = TransformerPool()
        self._push_stream: PushStream | None = None
        self.has_active_stream = False

    group_name = "dummy group"

    def _publish_if_name_changed(self, previous: str) -> None:  # noqa: ARG002
        return

    def on_client_disconnected(self, client: SendspinClient) -> None:  # noqa: ARG002
        return

    def on_client_connected(self, client: SendspinClient) -> None:  # noqa: ARG002
        return

    def _register_client_events(self, client: SendspinClient) -> None:  # noqa: ARG002
        return

    def group_role(self, family: str) -> None:  # noqa: ARG002
        return None

    def get_channel_for_player(self, player_id: str) -> UUID:  # noqa: ARG002
        return MAIN_CHANNEL

    def on_role_format_changed(self, role: Any, *, resume_at_us: int | None = None) -> None:
        if self._push_stream is not None and not self._push_stream.is_stopped:
            self._push_stream.on_role_format_changed(role, resume_at_us=resume_at_us)

    _pruning = False
    prune_transformer_pool = SendspinGroup.prune_transformer_pool


class _FakeConnection:
    _declares_playback = True

    def __init__(self) -> None:
        self.sent_json: list[object] = []
        self.sent_binary: list[bytes] = []
        self.wire: list[object] = []
        self.buffer_tracker = None
        self.dropped_pending_binary: list[list[str] | None] = []

    async def disconnect(self, *, retry_connection: bool = True) -> None:  # noqa: ARG002
        return

    def drop_pending_binary(self, roles: list[str] | None) -> None:
        self.dropped_pending_binary.append(roles)

    def drop_queued_in_place_stream_start(self, role: str) -> int:  # noqa: ARG002
        return 0

    def send_message(self, message: object) -> None:
        self.sent_json.append(message)

    def send_role_message(self, role: str, message: object) -> None:  # noqa: ARG002
        self.sent_json.append(message)
        self.wire.append(message)

    def send_binary(
        self,
        data: bytes,
        *,
        role: str,  # noqa: ARG002
        timestamp_us: int,
        message_type: int,  # noqa: ARG002
        buffer_end_time_us: int | None = None,
        buffer_byte_count: int | None = None,
        duration_us: int | None = None,
        player_audio_header: bool = False,
        epoch_exempt: bool = False,  # noqa: ARG002
    ) -> bool:
        if player_audio_header:
            data = pack_player_audio_header(timestamp_us, 0) + data
        self.sent_binary.append(data)
        self.wire.append(data)
        if (
            self.buffer_tracker is not None
            and buffer_end_time_us is not None
            and buffer_byte_count is not None
        ):
            self.buffer_tracker.register(buffer_end_time_us, buffer_byte_count, duration_us or 0)
        return True


class _DummyRole:
    role_family = "player"

    def __init__(
        self,
        requirements: AudioRequirements,
        *,
        output_delay_us: int = 0,
        replay_from_pcm_cache: bool = False,
        required_lead_time_us: int = DEFAULT_INITIAL_DELAY_US,
        min_buffer_us: int = 0,
        supports_timestamped_clear: bool = True,
    ) -> None:
        self._requirements = requirements
        self._supports_timestamped_clear = supports_timestamped_clear
        self.clears: list[int] = []
        self._output_delay_us = output_delay_us
        self._replay_from_pcm_cache = replay_from_pcm_cache
        self._required_lead_time_us = required_lead_time_us
        self._min_buffer_us = min_buffer_us
        self.received: list[AudioChunk] = []
        self.started = 0

    def get_audio_requirements(self) -> AudioRequirements | None:
        return self._requirements

    def replay_from_pcm_cache(self) -> bool:
        return self._replay_from_pcm_cache

    def get_output_delay_us(self) -> int:
        return self._output_delay_us

    def get_required_lead_time_us(self) -> int:
        return self._required_lead_time_us

    def get_min_buffer_us(self) -> int:
        return self._min_buffer_us

    def get_join_delay_s(self) -> float:
        return 0.0

    def on_stream_start(self) -> None:
        self.started += 1

    def on_audio_chunk(self, chunk: AudioChunk) -> None:
        self.received.append(chunk)

    def on_stream_end(self) -> None:
        return

    def on_stream_clear(self) -> None:
        return

    def supports_timestamped_clear(self) -> bool:
        return self._supports_timestamped_clear

    def on_stream_clear_from(self, cut_us: int, chunk_start_us: int) -> None:  # noqa: ARG002
        self.clears.append(chunk_start_us)
        self.received = [chunk for chunk in self.received if chunk.timestamp_us < chunk_start_us]


class _DummyClient:
    def __init__(self, roles: list[_DummyRole]) -> None:
        self.client_id = "dummy"
        self.is_connected = True
        self.has_warm_reattached_roles = False
        self.has_warm_disconnected_roles = False
        self.available = True
        self.active_roles = roles
        self.connection = _FakeConnection()

    def awaits_role_state(self, role_family: str) -> bool:  # noqa: ARG002
        return False

    def awaits_playback(self, role: _DummyRole) -> bool:  # noqa: ARG002
        return False


def _expand_packed_s24_to_s32(data: bytes) -> bytes:
    """Expand packed s24 PCM to PyAV's left-aligned s32 representation."""
    if sys.byteorder == "little":
        return b"".join(b"\x00" + data[i : i + 3] for i in range(0, len(data), 3))
    return b"".join(data[i : i + 3] + b"\x00" for i in range(0, len(data), 3))


def _packed_s24_pcm_25ms() -> bytes:
    """Build one 25ms stereo PCM chunk with a stable packed-s24 byte pattern."""
    return bytes([0x11, 0x21, 0x31, 0x12, 0x22, 0x32]) * 1200


def _make_connected_player(
    mock_loop: Any,
    group: _DummyGroup,
    client_id: str,
    *,
    clock: Any | None = None,
) -> tuple[SendspinClient, _FakeConnection]:
    """Create a connected player client with a fake connection."""
    server_clock = clock or LoopClock(mock_loop)
    server = _DummyServer(loop=mock_loop, clock=server_clock)
    client = SendspinClient(server, client_id=client_id)
    client._group = group  # noqa: SLF001
    group.clients.append(client)

    conn = _FakeConnection()
    hello = type("Hello", (), {})()
    hello.client_id = client_id
    hello.name = client_id
    hello.device_info = None
    hello.player_support = ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(
                codec=AudioCodec.PCM,
                channels=2,
                sample_rate=48000,
                bit_depth=16,
            ),
            SupportedAudioFormat(
                codec=AudioCodec.FLAC,
                channels=2,
                sample_rate=48000,
                bit_depth=16,
            ),
        ],
        buffer_capacity=200_000,
        supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE],
    )
    hello.artwork_support = None
    hello.visualizer_support = None

    client.attach_connection(
        conn,
        client_info=hello,
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    client.mark_connected()
    role = client.role("player@v1")
    if role is not None:
        conn.buffer_tracker = role.get_buffer_tracker()

    # Set up audio requirements on the player role for hook-based streaming
    if role is not None:
        transformer = group.transformer_pool.get_or_create(
            PcmPassthrough,
            channel_id=MAIN_CHANNEL.int,
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            frame_duration_us=25_000,
        )
        role._audio_requirements = AudioRequirements(  # noqa: SLF001
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )

    return client, conn


@pytest.mark.asyncio
async def test_late_join_target_includes_player_output_delay() -> None:
    """Late-join target should use raw timestamps far enough ahead for delayed players."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    client, _ = _make_connected_player(loop, group, "p1", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.output_delay_ms = 5_000

    stream = PushStream(loop=loop, clock=clock, group=group)

    # now + max(min_buffer=1000ms, required_lead=250ms) + output_delay=5s
    assert stream.get_late_join_target_timestamp_us(role=role) == 7_000_000


@pytest.mark.asyncio
async def test_live_send_ahead_uses_min_buffer_not_required_lead() -> None:
    """Live streams floor at min_buffer + static and do not extend toward required_lead."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    client, _ = _make_connected_player(loop, group, "p1", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.output_delay_ms = 0
    role.min_buffer_ms = 200
    role.required_lead_time_ms = 400  # must be ignored for live

    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.set_live_source(is_live=True)

    req = role.get_audio_requirements()
    assert req is not None
    assert req.transformer is not None
    assert stream._role_send_ahead_us(role) == 200_000 + req.transformer.frame_duration_us  # noqa: SLF001


@pytest.mark.asyncio
async def test_late_join_target_uses_required_lead_time() -> None:
    """Required lead time bumps the floor when it exceeds the static minimum."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    client, _ = _make_connected_player(loop, group, "p1", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.output_delay_ms = 5_000
    role.required_lead_time_ms = 400
    role.min_buffer_ms = 100  # below required_lead, so required_lead is the binding floor

    stream = PushStream(loop=loop, clock=clock, group=group)

    # now + max(100ms min_buffer, 400ms required_lead) + 5s output_delay
    assert stream.get_late_join_target_timestamp_us(role=role) == 6_400_000


@pytest.mark.asyncio
async def test_late_join_target_matches_fresh_start_floor() -> None:
    """A rejoin gets the buffer horizon the client advertised, same as a fresh start.

    Anchoring late joins at required_lead_time alone left a regrouped or reconnected
    player with a fraction of the jitter headroom the same client gets on a fresh
    start, so ordinary network jitter pushed chunks past their play deadline.
    """
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    client, _ = _make_connected_player(loop, group, "p1", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.output_delay_ms = 0
    role.required_lead_time_ms = 250
    role.min_buffer_ms = 1_000

    stream = PushStream(loop=loop, clock=clock, group=group)

    # now + max(1s min_buffer, 250ms required_lead)
    assert stream.get_late_join_target_timestamp_us(role=role) == 2_000_000


@pytest.mark.asyncio
async def test_non_main_join_rebase_includes_player_output_delay() -> None:
    """Solo-channel rejoin should clamp raw timing high enough for output delay."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    client, _ = _make_connected_player(loop, group, "p1", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.output_delay_ms = 5_000

    channel_id = UUID("77777777-7777-7777-7777-777777777777")
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream._channel_timing[channel_id] = clock.now_us() + 30_000_000  # noqa: SLF001
    group.clients = [client]

    stream._rebase_far_ahead_join_tail(channel_id, role)  # noqa: SLF001

    req = role.get_audio_requirements()
    assert req is not None
    assert req.transformer is not None
    expected_us = 7_000_000 + req.transformer.frame_duration_us
    assert stream._channel_timing[channel_id] == expected_us  # noqa: SLF001


@pytest.mark.asyncio
async def test_commit_audio_sends_stream_start_and_binary(mock_loop: Any) -> None:
    """commit_audio sends stream/start and at least one binary audio chunk."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    assert any(isinstance(m, StreamStartMessage) for m in conn.sent_json)
    assert conn.sent_binary, "expected at least one binary chunk"
    header = unpack_player_audio_header(conn.sent_binary[0])
    assert header.message_type == 4  # BinaryMessageType.AUDIO_CHUNK
    role = client.role("player@v1")
    assert role is not None
    buffer_tracker = role.get_buffer_tracker()
    assert buffer_tracker is not None
    assert buffer_tracker.buffered_bytes > 0


@pytest.mark.asyncio
async def test_commit_audio_float_input_quantizes_at_output_edge(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Float input should be quantized at the output edge for integer player requirements."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")

    quantize_calls = 0
    original_quantizer = push_stream_module._quantizer_state  # noqa: SLF001

    def _counted_quantizer(**kwargs: Any) -> object:
        nonlocal quantize_calls
        quantize_calls += 1
        return original_quantizer(**kwargs)

    monkeypatch.setattr(push_stream_module, "_quantizer_state", _counted_quantizer)

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(9600),  # 25ms @ 48kHz stereo f32
        AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float"),
    )
    await stream.commit_audio()

    assert quantize_calls > 0
    assert conn.sent_binary


def test_quantize_float_to_s16_uses_triangular_hp_dither(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Float to s16 quantization should request triangular_hp dithering."""
    captured_dither_methods: list[str | None] = []
    original_build_resample_graph = push_stream_module._build_resample_graph  # noqa: SLF001

    def _record_build_resample_graph(
        *,
        source_av_format: str,
        source_layout: str,
        source_sample_rate: int,
        target_av_format: str,
        target_layout: str,
        target_sample_rate: int,
        dither_method: str | None = None,
    ) -> object:
        if source_av_format == "flt" and target_av_format == "s16":
            captured_dither_methods.append(dither_method)
        return original_build_resample_graph(
            source_av_format=source_av_format,
            source_layout=source_layout,
            source_sample_rate=source_sample_rate,
            target_av_format=target_av_format,
            target_layout=target_layout,
            target_sample_rate=target_sample_rate,
            dither_method=dither_method,
        )

    monkeypatch.setattr(push_stream_module, "_build_resample_graph", _record_build_resample_graph)

    group = _DummyGroup(clients=[])
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=group)
    push_stream_module._quantize_float_pcm(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        pcm_data=bytes(9600),  # 25ms @ 48kHz stereo f32
        output_ts=0,
        sample_rate=48_000,
        channels=2,
        target_bit_depth=16,
        resampler_cache=stream._resamplers,  # noqa: SLF001
    )

    assert captured_dither_methods
    assert captured_dither_methods[-1] == "triangular_hp"


def test_resampler_jump_detection_uses_input_timeline() -> None:
    """Jump detection must compare against an input-timeline reference.

    Long-FIR resamplers (e.g. soxr precision=30) emit fewer samples than the
    rate-conversion ratio until warmed up, so the output-side pending_timestamp_us
    naturally lags input_timestamp_us by tens of ms even during steady-state
    contiguous streaming. If jump detection compares that output-side cursor to
    the input timestamp, every call exceeds the jump tolerance and moves the
    output cursor. In 5.1.0 the same misfire rebuilt the graph cold and discarded
    ~35% of audio for float@48k → flac@44.1k/16 (the MA Sendspin provider's default
    input path).
    """
    source = AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float")
    target = AudioFormat(sample_rate=44_100, bit_depth=32, channels=2, sample_type="float")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=44_100,
        target_channels=2,
        target_bit_depth=32,
        target_sample_type="float",
    )
    state = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001

    chunk_samples = 4_800
    chunk_bytes = bytes(chunk_samples * 2 * 4)  # stereo f32
    input_duration_us = 100_000
    first_input_ts = 250_000
    input_ts = first_input_ts
    num_chunks = 20

    for _ in range(num_chunks):
        push_stream_module._resample_pcm_standalone(  # noqa: SLF001
            state, chunk_bytes, source, input_ts
        )
        input_ts += input_duration_us

    # The input-side cursor must advance by exactly the cumulative input duration,
    # independent of how many output samples the resampler has emitted so far.
    expected_pending_input_us = first_input_ts + num_chunks * input_duration_us
    assert state.pending_input_timestamp_us == expected_pending_input_us, (
        "pending_input_timestamp_us must track the input timeline — drift detection "
        "that uses pending_timestamp_us (which tracks output duration) mis-fires "
        "on every call for long-FIR resamplers."
    )

    # The next contiguous call must not be flagged as drift.
    drift_us = abs(state.pending_input_timestamp_us - input_ts)
    assert drift_us == 0, (
        f"Contiguous input stream should produce zero drift; got {drift_us}us. "
        "This is the invariant that keeps the output cursor from moving on "
        "every commit."
    )


@pytest.mark.asyncio
async def test_stop_sends_stream_end_and_resets_buffer_tracker(mock_loop: Any) -> None:
    """Stop sends stream/end and resets BufferTracker state."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()
    role = client.role("player@v1")
    assert role is not None
    buffer_tracker = role.get_buffer_tracker()
    assert buffer_tracker is not None
    assert buffer_tracker.buffered_bytes > 0

    stream.stop()
    assert any(isinstance(m, StreamEndMessage) for m in conn.sent_json)
    assert buffer_tracker.buffered_bytes == 0


@pytest.mark.asyncio
async def test_stop_during_inflight_commit_suppresses_audio_delivery(mock_loop: Any) -> None:
    """Stopping during an in-flight commit should not deliver post-stop audio chunks."""
    group = _DummyGroup(clients=[])
    _, conn = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    entered_delivery = asyncio.Event()
    release_delivery = asyncio.Event()
    original_deliver = stream._deliver_audio_to_roles  # noqa: SLF001

    async def _gated_deliver(
        prepared: dict[UUID, tuple[bytes, AudioFormat]],
        channel_play_start: dict[UUID, int],
        *,
        commit_generation: int | None = None,
    ) -> dict[object, list[CachedChunk]]:
        entered_delivery.set()
        await release_delivery.wait()
        return await original_deliver(
            prepared,
            channel_play_start,
            commit_generation=commit_generation,
        )

    stream._deliver_audio_to_roles = _gated_deliver  # type: ignore[method-assign]  # noqa: SLF001

    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    commit_task = asyncio.create_task(stream.commit_audio())
    await asyncio.wait_for(entered_delivery.wait(), timeout=1.0)

    stream.stop()
    release_delivery.set()
    await commit_task

    # The stream stopped before its first chunk, so it was never announced or ended.
    assert not any(isinstance(m, (StreamStartMessage, StreamEndMessage)) for m in conn.sent_json)
    assert not conn.sent_binary


@pytest.mark.asyncio
async def test_stop_ends_stream_of_role_rejoining_after_format_change(mock_loop: Any) -> None:
    """A role deferred to the join path by a mid-commit format change still gets stream/end."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    pcm_format = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), pcm_format)
    await stream.commit_audio()
    assert any(isinstance(m, StreamStartMessage) for m in conn.sent_json)

    entered_delivery = asyncio.Event()
    release_delivery = asyncio.Event()
    original_deliver = stream._deliver_audio_to_roles  # noqa: SLF001

    async def _gated_deliver(
        prepared: dict[UUID, tuple[bytes, AudioFormat]],
        channel_play_start: dict[UUID, int],
        *,
        commit_generation: int | None = None,
    ) -> dict[object, list[CachedChunk]]:
        entered_delivery.set()
        await release_delivery.wait()
        return await original_deliver(
            prepared,
            channel_play_start,
            commit_generation=commit_generation,
        )

    stream._deliver_audio_to_roles = _gated_deliver  # type: ignore[method-assign]  # noqa: SLF001

    stream.prepare_audio(bytes(4800), pcm_format)
    commit_task = asyncio.create_task(stream.commit_audio())
    await asyncio.wait_for(entered_delivery.wait(), timeout=1.0)

    role = client.role("player@v1")
    assert role is not None
    stream.on_role_format_changed(role, resume_at_us=0)
    stream.stop()
    release_delivery.set()
    await commit_task

    assert any(isinstance(m, StreamEndMessage) for m in conn.sent_json)


@pytest.mark.asyncio
async def test_role_leave_during_inflight_commit_suppresses_stale_audio(mock_loop: Any) -> None:
    """A role ended/removed during commit must not receive stale audio."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    entered_transform = asyncio.Event()
    release_transform = asyncio.Event()
    original_transform = stream._transform_and_deliver  # noqa: SLF001

    async def _gated_transform(
        roles_by_pcm: dict[tuple[UUID, int, int, int], list[tuple[Any, Any, Any]]],
        resampled_pcm: dict[tuple[UUID, int, int, int], Any],
        *,
        commit_generation: int | None = None,
    ) -> dict[object, list[CachedChunk]]:
        entered_transform.set()
        await release_transform.wait()
        return await original_transform(
            roles_by_pcm,
            resampled_pcm,
            commit_generation=commit_generation,
        )

    stream._transform_and_deliver = _gated_transform  # type: ignore[method-assign]  # noqa: SLF001

    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    commit_task = asyncio.create_task(stream.commit_audio())
    await asyncio.wait_for(entered_transform.wait(), timeout=1.0)

    role = client.role("player@v1")
    assert role is not None
    role.on_stream_end()
    stream.on_role_leave(role)
    group.clients.remove(client)

    release_transform.set()
    await commit_task

    assert not any(isinstance(m, (StreamStartMessage, StreamEndMessage)) for m in conn.sent_json)
    assert not conn.sent_binary


@pytest.mark.asyncio
async def test_clear_sends_stream_clear(mock_loop: Any) -> None:
    """Clear sends stream/clear to connected players."""
    group = _DummyGroup(clients=[])
    _, conn = _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    stream.clear()
    assert any(isinstance(m, StreamClearMessage) for m in conn.sent_json)


@pytest.mark.asyncio
async def test_stop_resets_transformers_without_delivering_tail_frames(mock_loop: Any) -> None:
    """stop() resets transformers but never delivers flushed tail frames.

    flush_audio() delivers the tail while it can still play, so
    emitting it here would only pollute the client's buffer tracker
    without serving any playback purpose.
    """
    reset_calls = 0

    class FlushingTransformer:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return [(b"tail", 25_000)]

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            nonlocal reset_calls
            reset_calls += 1

    group = _DummyGroup(clients=[])
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=FlushingTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.stop()

    assert role.received == []
    assert reset_calls == 1


@pytest.mark.asyncio
async def test_clear_does_not_send_stream_end(mock_loop: Any) -> None:
    """Clear must not emit stream/end (spec forbids it during transitions)."""
    group = _DummyGroup(clients=[])
    _, conn = _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    stream.clear()
    assert not any(isinstance(m, StreamEndMessage) for m in conn.sent_json)


@pytest.mark.asyncio
async def test_clear_bumps_stream_generation(mock_loop: Any) -> None:
    """clear() bumps stream_generation so in-flight commits bail out.

    Without the bump, role state machines that preserve _stream_started
    across stream/clear would deliver stale chunks from concurrent
    commit_audio() coroutines after the clear takes effect.
    """
    group = _DummyGroup(clients=[])
    _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    before = stream._stream_generation  # noqa: SLF001
    stream.clear()
    assert stream._stream_generation == before + 1  # noqa: SLF001


@pytest.mark.asyncio
async def test_clear_during_inflight_commit_suppresses_audio_delivery(mock_loop: Any) -> None:
    """A clear() running during an in-flight commit must abort the delivery."""
    group = _DummyGroup(clients=[])
    _, conn = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    entered_delivery = asyncio.Event()
    release_delivery = asyncio.Event()
    original_deliver = stream._deliver_audio_to_roles  # noqa: SLF001

    async def _gated_deliver(
        prepared: dict[UUID, tuple[bytes, AudioFormat]],
        channel_play_start: dict[UUID, int],
        *,
        commit_generation: int | None = None,
    ) -> dict[object, list[CachedChunk]]:
        entered_delivery.set()
        await release_delivery.wait()
        return await original_deliver(
            prepared,
            channel_play_start,
            commit_generation=commit_generation,
        )

    stream._deliver_audio_to_roles = _gated_deliver  # type: ignore[method-assign]  # noqa: SLF001

    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    commit_task = asyncio.create_task(stream.commit_audio())
    await asyncio.wait_for(entered_delivery.wait(), timeout=1.0)

    stream.clear()
    release_delivery.set()
    await commit_task

    assert not any(isinstance(m, (StreamStartMessage, StreamClearMessage)) for m in conn.sent_json)
    assert not conn.sent_binary


class _BlockingTransformer:
    """Transformer whose process() parks its thread until `release` is set."""

    pending_timestamp_us: int | None = None
    frame_duration_us = 25_000

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.process_thread: int | None = None
        self.in_process = False
        self.reset_calls = 0
        self.reset_overlapped_process = False

    def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
        self.process_thread = threading.get_ident()
        self.in_process = True
        self.entered.set()
        self.release.wait()
        self.in_process = False
        return [(pcm, 25_000)]

    def flush(self) -> list[tuple[bytes, int]]:
        return []

    def get_header(self) -> bytes | None:
        return None

    def reset(self) -> None:
        self.reset_calls += 1
        self.reset_overlapped_process |= self.in_process
        # Unblock process() so an overlapping reset fails the test instead of hanging it.
        self.release.set()


class _ReleaseBeforeAcquire:
    """Lock proxy that releases a parked transformer right before waiting for the lock."""

    def __init__(self, lock: threading.Lock, release: threading.Event) -> None:
        self._lock = lock
        self._release = release

    def __enter__(self) -> None:
        self._release.set()
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()


def _blocking_transformer_stream(
    mock_loop: Any,
) -> tuple[PushStream, _DummyRole, _BlockingTransformer]:
    transformer = _BlockingTransformer()
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=transformer,  # type: ignore[arg-type]
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group = _DummyGroup(clients=[])
    group.clients.append(_DummyClient([role]))  # type: ignore[arg-type]
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    return stream, role, transformer


@pytest.mark.asyncio
async def test_encode_runs_off_loop_and_stop_reset_waits_for_it(mock_loop: Any) -> None:
    """Encoding runs on a worker thread, and stop() never resets a transformer mid-process()."""
    stream, role, transformer = _blocking_transformer_stream(mock_loop)
    commit_task = asyncio.create_task(stream.commit_audio())

    # The loop keeps running while the worker is parked inside process().
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    assert transformer.in_process
    assert transformer.process_thread != threading.get_ident()

    # The worker already holds the real lock; stop() goes through the proxy,
    # which lets process() finish only once stop() is about to wait for it.
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )
    stream.stop()
    await commit_task

    assert transformer.reset_calls == 1
    assert not transformer.reset_overlapped_process
    assert role.received == []


@pytest.mark.asyncio
async def test_overlapping_commits_run_dsp_one_at_a_time_in_order(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second commit waits for the first commit's worker before starting its own DSP."""
    stream, role, transformer = _blocking_transformer_stream(mock_loop)
    in_flight = 0
    max_in_flight = 0
    original_run_off_loop = push_stream_module._run_off_loop  # noqa: SLF001

    async def _tracked_run_off_loop(func: Any, /, *args: object) -> Any:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            return await original_run_off_loop(func, *args)
        finally:
            in_flight -= 1

    monkeypatch.setattr(push_stream_module, "_run_off_loop", _tracked_run_off_loop)

    first = asyncio.create_task(stream.commit_audio())
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    second = asyncio.create_task(stream.commit_audio())
    for _ in range(5):
        await asyncio.sleep(0)
    assert in_flight == 1
    assert stream._commit_dsp_lock.locked()  # noqa: SLF001

    transformer.release.set()
    first_start_us, second_start_us = await asyncio.gather(first, second)

    assert max_in_flight == 1
    assert first_start_us < second_start_us
    assert [chunk.timestamp_us for chunk in role.received] == [first_start_us, second_start_us]


@pytest.mark.asyncio
async def test_cancelled_commit_waits_for_its_worker(mock_loop: Any) -> None:
    """Cancelling commit_audio() completes only once its worker thread has finished."""
    stream, _role, transformer = _blocking_transformer_stream(mock_loop)
    commit_task = asyncio.create_task(stream.commit_audio())
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)

    for _ in range(2):
        commit_task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not commit_task.done()
    assert stream._commit_in_flight == 1  # noqa: SLF001

    transformer.release.set()
    with pytest.raises(asyncio.CancelledError):
        await commit_task
    assert not transformer.in_process
    assert stream._commit_in_flight == 0  # noqa: SLF001


@pytest.mark.asyncio
async def test_run_off_loop_retrieves_worker_error_after_cancel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A worker that fails after its caller was cancelled is logged, not left unretrieved."""
    entered = threading.Event()
    release = threading.Event()

    def _failing_worker() -> None:
        entered.set()
        release.wait()
        raise ValueError("worker failed")

    task = asyncio.create_task(push_stream_module._run_off_loop(_failing_worker))  # noqa: SLF001
    assert await asyncio.to_thread(entered.wait, 5.0)
    task.cancel()
    await asyncio.sleep(0)
    release.set()

    with (
        caplog.at_level("DEBUG", logger=push_stream_module.__name__),
        pytest.raises(asyncio.CancelledError),
    ):
        await task
    assert any(record.exc_info and record.exc_info[0] is ValueError for record in caplog.records)


def _track_worker_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the name of every function PushStream hands to a worker thread from now on."""
    calls: list[str] = []
    original_run_off_loop = push_stream_module._run_off_loop  # noqa: SLF001

    async def _tracked_run_off_loop(func: Any, /, *args: object) -> Any:
        calls.append(func.__name__)
        return await original_run_off_loop(func, *args)

    monkeypatch.setattr(push_stream_module, "_run_off_loop", _tracked_run_off_loop)
    return calls


def _transformer_role(
    group: _DummyGroup, transformer_cls: type[Any], bit_depth: int = 16
) -> _DummyRole:
    transformer = group.transformer_pool.get_or_create(
        transformer_cls,
        channel_id=MAIN_CHANNEL.int,
        sample_rate=48000,
        bit_depth=bit_depth,
        channels=2,
        frame_duration_us=25_000,
    )
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=bit_depth,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))
    return role


_S16_48K = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
_F32_48K = AudioFormat(sample_rate=48000, bit_depth=32, channels=2, sample_type="float")


@pytest.mark.asyncio
async def test_pcm_commit_at_the_source_format_stays_on_the_loop(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit that only frames PCM uses no worker thread and still yields to the loop."""
    group = _DummyGroup(clients=[])
    role = _transformer_role(group, PcmPassthrough)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), _S16_48K)
    await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)
    loop_ran: list[bool] = []
    asyncio.get_running_loop().call_soon(loop_ran.append, True)  # noqa: FBT003

    stream.prepare_audio(bytes(4800), _S16_48K)
    await stream.commit_audio()

    assert calls == []
    assert loop_ran
    assert len(role.received) == 2


@pytest.mark.asyncio
async def test_large_pcm_commit_encodes_on_a_worker(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A commit with more PCM than the loop limit is framed on a worker thread."""
    group = _DummyGroup(clients=[])
    _transformer_role(group, PcmPassthrough)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), _S16_48K)
    await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)

    stream.prepare_audio(bytes(48000 * 4), _S16_48K)
    await stream.commit_audio()

    assert calls == ["_encode_transforms"]


@pytest.mark.asyncio
async def test_subclass_of_a_builtin_transformer_runs_on_a_worker(mock_loop: Any) -> None:
    """Only the exact built-in classes run on the loop, so application code never does."""
    process_threads: list[int] = []

    class _ApplicationPcm(PcmPassthrough):
        def process(
            self, pcm: bytes, timestamp_us: int, duration_us: int
        ) -> list[tuple[bytes, int]]:
            process_threads.append(threading.get_ident())
            return super().process(pcm, timestamp_us, duration_us)

    group = _DummyGroup(clients=[])
    _transformer_role(group, _ApplicationPcm)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    for _ in range(2):
        stream.prepare_audio(bytes(4800), _S16_48K)
        await stream.commit_audio()

    assert len(process_threads) == 2
    assert threading.get_ident() not in process_threads


@pytest.mark.asyncio
async def test_float_commit_quantizes_every_depth_in_one_worker_call(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Float audio for several integer depths is quantized in a single worker call."""
    group = _DummyGroup(clients=[])
    for bit_depth in (16, 24):
        _transformer_role(group, PcmPassthrough, bit_depth)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(960 * 8), _F32_48K)
    await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)

    stream.prepare_audio(bytes(960 * 8), _F32_48K)
    await stream.commit_audio()

    assert calls == ["_quantize_resampled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("encoder_cls", [FlacEncoder, OpusEncoder])
async def test_encoder_uses_a_worker_only_for_commits_that_complete_a_block(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch, encoder_cls: type[FlacEncoder | OpusEncoder]
) -> None:
    """An encoder that only buffers a commit runs on the loop, one that encodes on a worker."""
    group = _DummyGroup(clients=[])
    role = _transformer_role(group, encoder_cls)
    block_frames = role.get_audio_requirements().transformer.frame_samples  # type: ignore[union-attr]
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(240 * 4), _S16_48K)
    await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)

    stream.prepare_audio(bytes((block_frames - 480) * 4), _S16_48K)
    await stream.commit_audio()
    assert calls == []

    stream.prepare_audio(bytes(240 * 4), _S16_48K)
    await stream.commit_audio()
    assert calls == ["_encode_transforms"]

    stream.prepare_audio(bytes(240 * 4), _S16_48K)
    await stream.commit_audio()
    assert calls == ["_encode_transforms"]


@pytest.mark.asyncio
async def test_encoder_uses_a_worker_after_a_jump_in_its_input_timeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A commit that follows a long pause can reopen the encoder, so it runs on a worker."""
    group = _DummyGroup(clients=[])
    _transformer_role(group, FlacEncoder)
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=asyncio.get_running_loop(), clock=clock, group=group)  # type: ignore[arg-type]
    for _ in range(2):
        stream.prepare_audio(bytes(240 * 4), _S16_48K)
        await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)

    clock.advance_us(5_000_000)
    stream.prepare_audio(bytes(240 * 4), _S16_48K)
    await stream.commit_audio()

    assert calls == ["_encode_transforms"]


@pytest.mark.asyncio
async def test_large_packed_24_bit_commit_is_expanded_on_a_worker(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pass-through still converts packed 24-bit PCM, which a large commit does on a worker."""
    group = _DummyGroup(clients=[])
    _transformer_role(group, PcmPassthrough, 24)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)  # type: ignore[arg-type]
    s24_48k = AudioFormat(sample_rate=48000, bit_depth=24, channels=2)
    stream.prepare_audio(bytes(4800 * 6), s24_48k)
    await stream.commit_audio()
    calls = _track_worker_calls(monkeypatch)

    stream.prepare_audio(bytes(4800 * 6), s24_48k)
    await stream.commit_audio()
    assert calls == []

    stream.prepare_audio(bytes(48000 * 6), s24_48k)
    await stream.commit_audio()
    assert calls == ["_resample_pcm_standalone", "_encode_transforms"]


@pytest.mark.asyncio
async def test_loop_and_worker_paths_deliver_identical_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PCM and FLAC players get the same chunks whether encoding runs on the loop or a worker."""
    rng = np.random.default_rng(7)
    commits = [
        (rng.random((960, 2), dtype=np.float32) - 0.5).astype("<f4").tobytes() for _ in range(30)
    ]

    async def _deliver() -> tuple[list[list[tuple[int, int, bytes]]], int]:
        group = _DummyGroup(clients=[])
        roles = [_transformer_role(group, cls) for cls in (PcmPassthrough, FlacEncoder)]
        stream = PushStream(
            loop=asyncio.get_running_loop(),
            clock=ManualClock(now_us_value=1_000_000),
            group=group,  # type: ignore[arg-type]
        )
        with monkeypatch.context() as tracking:
            calls = _track_worker_calls(tracking)
            for pcm in commits:
                stream.prepare_audio(pcm, _F32_48K)
                await stream.commit_audio()
        received = [
            [(chunk.timestamp_us, chunk.duration_us, bytes(chunk.data)) for chunk in role.received]
            for role in roles
        ]
        return received, len(calls)

    on_loop, loop_worker_calls = await _deliver()
    monkeypatch.setattr(push_stream_module, "_LOOP_ENCODE_MAX_BYTES", -1)
    on_worker, worker_calls = await _deliver()

    assert all(on_loop)
    assert on_loop == on_worker
    assert loop_worker_calls < worker_calls


@pytest.mark.asyncio
async def test_stop_with_keep_stream_suppresses_stream_end(mock_loop: Any) -> None:
    """stop(keep_stream=True) tears down transport without emitting stream/end."""
    group = _DummyGroup(clients=[])
    _, conn = _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    stream.stop(keep_stream=True)

    assert stream.is_stopped
    assert not any(isinstance(m, StreamEndMessage) for m in conn.sent_json)


@pytest.mark.asyncio
async def test_transient_disconnect_keeps_role_in_audio_pipeline(mock_loop: Any) -> None:
    """Transient disconnect keeps role processing active, but transport send remains no-op."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    role = client.role("player@v1")
    assert role is not None
    original_on_audio_chunk = role.on_audio_chunk
    on_audio_chunk_spy = MagicMock(side_effect=original_on_audio_chunk)
    role.on_audio_chunk = on_audio_chunk_spy  # type: ignore[method-assign]

    client.detach_connection(None)
    assert client.has_warm_disconnected_roles

    conn.sent_binary.clear()
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    assert on_audio_chunk_spy.call_count > 0
    assert not conn.sent_binary


@pytest.mark.asyncio
async def test_on_role_join_sends_catchup_chunks(mock_loop: Any) -> None:
    """Late join via on_role_join triggers stream/start and cached audio catch-up."""
    group = _DummyGroup(clients=[])
    _, conn1 = _make_connected_player(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()
    assert conn1.sent_binary

    client2, conn2 = _make_connected_player(mock_loop, group, "p2")
    role2 = client2.role("player@v1")
    assert role2 is not None
    role2.get_join_delay_s = MagicMock(return_value=0.0)
    stream.on_role_join(role2)

    assert any(isinstance(m, StreamStartMessage) for m in conn2.sent_json)
    assert conn2.sent_binary, "expected catch-up binary chunks"


@pytest.mark.asyncio
async def test_pcm_cache_catchup_for_uncached_codec() -> None:
    """PCM cache should enable catch-up when TransformKey cache is empty."""

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    stream = PushStream(
        loop=loop,
        clock=LoopClock(loop),
        group=group,
    )
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()
    for _ in range(50):
        if role2.received:
            break
        await asyncio.sleep(0.01)

    assert role2.started == 1
    assert role2.received


async def _drain_catchup_tasks(stream: PushStream) -> None:
    """Run the loop until every catch-up task has finished, re-raising any failure."""
    while pending := [t for t in stream._catchup_tasks.values() if not t.done()]:  # noqa: SLF001
        done, _ = await asyncio.wait(pending)
        for task in done:
            if not task.cancelled():
                # surface a crashed catch-up here instead of leaving the caller to fail
                # on a missing-audio assertion that says nothing about the real cause
                task.result()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_non_main_pcm_catchup_does_not_anchor_to_far_channel_tail() -> None:
    """Non-main PCM catch-up should start near now, not at a far-ahead channel tail."""

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    channel_id = UUID("77777777-7777-7777-7777-777777777777")
    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(channel_id)

    now_us = clock.now_us()
    frame_duration_us = 25_000

    # Simulate ~31s of cached PCM spanning near-now through far future.
    # Reconnect catch-up should start near now, not at the channel tail.
    pcm_chunks = deque[CachedPCMChunk]()
    for i in range(1240):
        ts = now_us - 100_000 + i * frame_duration_us
        pcm_chunks.append(
            CachedPCMChunk(
                timestamp_us=ts,
                duration_us=frame_duration_us,
                pcm_data=bytes(4800),
                sample_rate=48000,
                bit_depth=16,
                channels=2,
            )
        )
    stream._pcm_chunk_cache[channel_id.int] = pcm_chunks  # noqa: SLF001
    stream._channel_timing[channel_id] = now_us + 30_000_000  # noqa: SLF001

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))

    stream.on_role_join(role2)
    await _drain_catchup_tasks(stream)

    assert role2.started == 1
    assert role2.received
    assert role2.received[0].timestamp_us - now_us < 500_000


@pytest.mark.asyncio
@pytest.mark.parametrize("encode_us", [0, 3_000])
async def test_non_main_pcm_catchup_first_chunk_meets_send_ahead(encode_us: int) -> None:
    """Each joiner's first chunk meets its send-ahead after warm-up and encoding."""

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            clock.advance_us(encode_us)
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    channel_id = UUID("77777777-7777-7777-7777-777777777777")
    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(channel_id)

    now_us = clock.now_us()
    pcm_chunks = deque[CachedPCMChunk]()
    for i in range(80):
        pcm_chunks.append(
            CachedPCMChunk(
                timestamp_us=now_us - 90_000 + i * 25_000,
                duration_us=25_000,
                pcm_data=bytes(4800),
                sample_rate=48000,
                bit_depth=16,
                channels=2,
            )
        )
    stream._pcm_chunk_cache[channel_id.int] = pcm_chunks  # noqa: SLF001
    stream._channel_timing[channel_id] = now_us + 30_000_000  # noqa: SLF001

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        ),
        output_delay_us=100_000,
        required_lead_time_us=0,
        min_buffer_us=200_000,
    )
    role3 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        ),
        output_delay_us=100_000,
        required_lead_time_us=0,
        min_buffer_us=500_000,
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)
    group.clients.append(_DummyClient([role3]))
    stream.on_role_join(role3)
    await _drain_catchup_tasks(stream)

    assert role2.received
    assert 300_000 <= role2.received[0].timestamp_us - clock.now_us() < 325_000
    assert role3.received
    assert 600_000 <= role3.received[0].timestamp_us - clock.now_us() < 625_000


async def _setup_deep_buffer_catchup_join(
    joiner_transformer: Any = None,
) -> tuple[PushStream, _DummyRole, int]:
    """Build a deep-buffer main-channel catch-up join and return (stream, joiner, tail).

    A live role drives an established 24-to-16-bit resampler, the PCM cache
    spans near-now through a far-ahead tail, and the joiner has just joined
    with its own TransformKey so its catch-up task is created but not yet run.
    """

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    stream.prepare_audio(
        bytes(7200),  # 25ms @ 48kHz stereo 24-bit
        AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
    )
    await stream.commit_audio()

    now_us = clock.now_us()
    frame_duration_us = 25_000
    chunk_count = 1240

    pcm_chunks = deque[CachedPCMChunk]()
    for i in range(chunk_count):
        ts = now_us - 100_000 + i * frame_duration_us
        pcm_chunks.append(
            CachedPCMChunk(
                timestamp_us=ts,
                duration_us=frame_duration_us,
                pcm_data=bytes(7200),
                sample_rate=48000,
                bit_depth=24,
                channels=2,
            )
        )
    tail_us = now_us - 100_000 + chunk_count * frame_duration_us
    stream._pcm_chunk_cache[MAIN_CHANNEL.int] = pcm_chunks  # noqa: SLF001
    stream._channel_timing[MAIN_CHANNEL] = tail_us  # noqa: SLF001
    stream._channel_timing_residue[MAIN_CHANNEL] = 0  # noqa: SLF001

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB() if joiner_transformer is None else joiner_transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))

    stream.on_role_join(role2)
    return stream, role2, tail_us


@pytest.mark.asyncio
async def test_catchup_handoff_commit_race_does_not_overlap() -> None:
    """A commit racing the catch-up hand-off must not deliver duplicate audio.

    The commit caches its PCM, then yields so the catch-up task consumes it
    through the shared encoder. The resumed commit must not feed the same
    samples to that encoder again.
    """
    stream, role2, _tail_us = await _setup_deep_buffer_catchup_join()

    # Commit immediately so the hand-off happens mid-commit.
    stream.prepare_audio(
        bytes(7200),
        AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
    )
    await stream.commit_audio()
    await _drain_catchup_tasks(stream)

    received = sorted(role2.received, key=lambda c: c.timestamp_us)
    assert received
    for prev, nxt in pairwise(received):
        assert nxt.timestamp_us >= prev.timestamp_us + prev.duration_us


@pytest.mark.asyncio
async def test_catchup_handoff_delivers_contiguous_audio() -> None:
    """Audio across the catch-up hand-off has no gaps through later commits."""
    stream, role2, tail_us = await _setup_deep_buffer_catchup_join()
    await _drain_catchup_tasks(stream)

    for _ in range(3):
        stream.prepare_audio(
            bytes(7200),
            AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
        )
        await stream.commit_audio()

    received = sorted(role2.received, key=lambda c: c.timestamp_us)
    assert received
    for prev, nxt in pairwise(received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us
    last = received[-1]
    assert last.timestamp_us + last.duration_us == tail_us + 3 * 25_000


@pytest.mark.asyncio
async def test_catchup_keeps_overlapping_commit_during_catchup() -> None:
    """A chunk committed during catch-up that overlaps the cached tail still reaches the joiner."""
    stream, role2, tail_us = await _setup_deep_buffer_catchup_join()

    stream.prepare_audio(
        bytes(7200),
        AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
    )
    await stream.commit_audio(play_start_us=tail_us - 5_000)
    await _drain_catchup_tasks(stream)

    received = sorted(role2.received, key=lambda c: c.timestamp_us)
    assert received
    for prev, nxt in pairwise(received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us
    # The 20 ms past the old tail arrives as 960 s16 stereo frames.
    last = received[-1]
    assert (last.timestamp_us, len(last.data)) == (tail_us, 960 * 4)


class _CountingBlockingTransformer(_BlockingTransformer):
    """Blocking transformer that counts its process() calls and survives a reset while idle."""

    lookahead_us = 0

    def __init__(self) -> None:
        super().__init__()
        self.process_calls = 0

    def process(self, pcm: bytes, ts: int, dur: int) -> list[tuple[bytes, int]]:
        self.process_calls += 1
        return super().process(pcm, ts, dur)

    def reset(self) -> None:
        self.reset_calls += 1
        self.reset_overlapped_process |= self.in_process
        if self.in_process:
            # Unblock process() so an overlapping reset fails the test instead of hanging it.
            self.release.set()


@pytest.mark.asyncio
async def test_rejoin_while_cancelled_catchup_worker_call_is_pending_gets_the_whole_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled catch-up's pending worker call encodes nothing and leaves its key alone."""
    entered = threading.Event()
    gate = threading.Event()
    outputs: list[list[CachedChunk]] = []
    encode_slice = PushStream._encode_pcm_slice  # noqa: SLF001

    def _gated_encode_slice(*args: Any) -> list[CachedChunk]:
        output: list[CachedChunk] = []
        outputs.append(output)
        entered.set()
        gate.wait(5.0)
        output.extend(encode_slice(*args))
        return output

    monkeypatch.setattr(PushStream, "_encode_pcm_slice", _gated_encode_slice)
    stream, joiner, tail_us = await _setup_deep_buffer_catchup_join()
    (cancelled,) = stream._catchup_tasks.values()  # noqa: SLF001
    assert await asyncio.to_thread(entered.wait, 5.0)

    stream.on_role_leave(joiner)  # type: ignore[arg-type]
    stream.on_role_join(joiner)  # type: ignore[arg-type]
    gate.set()
    await asyncio.wait([cancelled])
    await _drain_catchup_tasks(stream)

    reference_stream, reference, _tail_us = await _setup_deep_buffer_catchup_join()
    await _drain_catchup_tasks(reference_stream)

    assert outputs[0] == []
    assert reference.received
    assert [(c.timestamp_us, c.duration_us) for c in joiner.received] == [
        (c.timestamp_us, c.duration_us) for c in reference.received
    ]
    last = joiner.received[-1]
    assert last.timestamp_us + last.duration_us == tail_us


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("joiner_count", "leave_during_commit", "first_delay_us"),
    [(1, True, 0), (2, False, 0), (2, True, 0), (2, False, 2_000_000)],
)
async def test_join_during_commit_after_same_format_leave_gets_the_whole_replay(
    monkeypatch: pytest.MonkeyPatch,
    joiner_count: int,
    first_delay_us: int,
    *,
    leave_during_commit: bool,
) -> None:
    """Each deferred joiner gets the replay even if the commit grouped the previous user."""
    resample_entered = asyncio.Event()
    resample_gate = asyncio.Event()
    resample_for_roles = PushStream._resample_for_roles  # noqa: SLF001

    async def _gated_resample_for_roles(self: PushStream, *args: Any, **kwargs: Any) -> Any:
        resample_entered.set()
        await resample_gate.wait()
        return await resample_for_roles(self, *args, **kwargs)

    stream, leaver, tail_us = await _setup_deep_buffer_catchup_join()
    await _drain_catchup_tasks(stream)
    group = stream._group  # noqa: SLF001

    def leave() -> None:
        group.clients = [c for c in group.clients if leaver not in c.active_roles]
        stream.on_role_leave(leaver)  # type: ignore[arg-type]

    if not leave_during_commit:
        leave()
    monkeypatch.setattr(PushStream, "_resample_for_roles", _gated_resample_for_roles)
    fmt = AudioFormat(sample_rate=48000, bit_depth=24, channels=2)
    stream.prepare_audio(bytes(7200), fmt)
    commit = asyncio.create_task(stream.commit_audio())
    await resample_entered.wait()

    if leave_during_commit:
        leave()
    req = leaver.get_audio_requirements()
    assert req is not None
    joiners = [_DummyRole(req) for _ in range(joiner_count)]
    for joiner in joiners:
        group.clients.append(_DummyClient([joiner]))
        stream.on_role_join(joiner)  # type: ignore[arg-type]
    if first_delay_us:
        # Make the later target come first regardless of weak set iteration order.
        first = next(iter(stream._pending_join_roles))  # noqa: SLF001
        monkeypatch.setattr(first, "get_output_delay_us", lambda: first_delay_us)
    resample_gate.set()
    await commit
    await _drain_catchup_tasks(stream)
    stream.prepare_audio(bytes(7200), fmt)
    await stream.commit_audio()

    assert leaver.received
    expected = [(c.timestamp_us, c.duration_us) for c in leaver.received]
    expected.extend([(tail_us, 25_000), (tail_us + 25_000, 25_000)])
    for joiner in joiners:
        start_us = leaver.received[0].timestamp_us + joiner.get_output_delay_us()
        assert [(c.timestamp_us, c.duration_us) for c in joiner.received] == [
            span for span in expected if span[0] >= start_us
        ]


@pytest.mark.asyncio
async def test_deferred_format_change_and_fresh_join_share_replay_from_the_earlier_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The switching player resumes at its old tail while the new player gets the backlog."""
    switching = _make_role(required_lead_time_us=100_000)
    group = _DummyGroup(clients=[_DummyClient([switching])])
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    for start_us in range(100_000, 5_000_000, 100_000):
        stream.prepare_audio(bytes(19200), fmt)
        await stream.commit_audio(play_start_us=start_us)

    last = switching.received[-1]
    resume_at_us = last.timestamp_us + last.duration_us
    switching.received.clear()
    old_req = switching.get_audio_requirements()
    assert old_req is not None
    req = replace(
        old_req,
        transformer=PcmPassthrough(
            sample_rate=48000, bit_depth=16, channels=2, chunk_duration_us=25_000
        ),
    )
    joiner = _DummyRole(req, required_lead_time_us=200_000)
    resample = stream._resample_for_roles  # noqa: SLF001

    async def resample_with_joins(*args: Any, **kwargs: Any) -> Any:
        switching._requirements = req  # noqa: SLF001
        stream.on_role_format_changed(switching, resume_at_us=resume_at_us)  # type: ignore[arg-type]
        group.clients.append(_DummyClient([joiner]))
        stream.on_role_join(joiner)  # type: ignore[arg-type]
        return await resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_joins)
    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    await _drain_catchup_tasks(stream)

    assert [c.timestamp_us for c in joiner.received] == list(range(200_000, 5_025_000, 25_000))
    assert [c.timestamp_us for c in switching.received] == [5_000_000]


@pytest.mark.asyncio
async def test_stop_while_catchup_encodes_ends_it_at_the_chunk_in_progress() -> None:
    """stop() resets a catch-up's encoder after the chunk in progress and never encodes again."""
    transformer = _CountingBlockingTransformer()
    stream, _joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    (cancelled,) = stream._catchup_tasks.values()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    # Out of the audio pipeline, so only the cancelled catch-up resets the joiner's encoder.
    stream._group.clients[-1].awaits_role_state = lambda _family: True  # type: ignore[method-assign]  # noqa: SLF001
    # The worker already holds the real lock. stop() goes through the proxy,
    # which lets process() finish only once stop() is about to wait for it.
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )

    reset_calls_before_stop = transformer.reset_calls
    stream.stop()
    reset_calls = transformer.reset_calls
    await asyncio.wait([cancelled])

    assert reset_calls == reset_calls_before_stop + 1
    assert not transformer.reset_overlapped_process
    assert transformer.process_calls == 1
    assert transformer.reset_calls == reset_calls


@pytest.mark.asyncio
async def test_leave_while_catchup_encodes_leaves_its_key_to_a_replacement() -> None:
    """A catch-up cancelled by a leave encodes nothing after its reset and leaves the key alone."""
    transformer = _CountingBlockingTransformer()
    stream, joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    ((cache_key, cancelled),) = stream._catchup_tasks.items()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )

    reset_calls_before_leave = transformer.reset_calls
    stream.on_role_leave(joiner)  # type: ignore[arg-type]
    reset_calls = transformer.reset_calls
    # A replacement on the same key goes live before the cancelled catch-up finishes.
    replacement_chunk = CachedChunk(
        timestamp_us=0, duration_us=25_000, payload=b"live", byte_count=4
    )
    stream._role_chunk_cache[cache_key] = deque([replacement_chunk])  # noqa: SLF001
    stream._transform_last_input_end_us[cache_key] = 25_000  # noqa: SLF001
    await asyncio.wait([cancelled])

    assert reset_calls > reset_calls_before_leave
    assert not transformer.reset_overlapped_process
    assert transformer.process_calls == 1
    assert transformer.reset_calls == reset_calls
    assert list(stream._role_chunk_cache[cache_key]) == [replacement_chunk]  # noqa: SLF001
    assert stream._transform_last_input_end_us[cache_key] == 25_000  # noqa: SLF001


@pytest.mark.asyncio
async def test_leave_while_catchup_encodes_clears_its_key_for_a_waiting_join() -> None:
    """A leave that cancels a catch-up clears its key, also with a same-format join waiting."""
    transformer = _CountingBlockingTransformer()
    stream, joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    ((cache_key, cancelled),) = stream._catchup_tasks.items()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    waiting = _DummyRole(replace(joiner.get_audio_requirements()))
    stream._group.clients.append(_DummyClient([waiting]))  # noqa: SLF001
    # Its join waits for a commit in flight.
    stream._pending_join_roles.add(waiting)  # type: ignore[arg-type]  # noqa: SLF001
    partial = CachedChunk(timestamp_us=0, duration_us=25_000, payload=b"partial", byte_count=7)
    stream._role_chunk_cache[cache_key] = deque([partial])  # noqa: SLF001
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )

    reset_calls_before_leave = transformer.reset_calls
    stream.on_role_leave(joiner)  # type: ignore[arg-type]
    # Unblock the worker so a leave that skips the lock fails the test instead of hanging it.
    transformer.release.set()
    await asyncio.wait([cancelled])

    assert cache_key not in stream._role_chunk_cache  # noqa: SLF001
    assert cache_key not in stream._transform_last_input_end_us  # noqa: SLF001
    assert transformer.reset_calls == reset_calls_before_leave + 1
    assert not transformer.reset_overlapped_process


@pytest.mark.asyncio
async def test_format_change_while_catchup_encodes_clears_the_old_key() -> None:
    """A format change drops the old key's input end only after the catch-up chunk in progress."""
    transformer = _CountingBlockingTransformer()
    stream, joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    ((old_key, cancelled),) = stream._catchup_tasks.items()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )
    new_transformer = _CountingBlockingTransformer()
    new_transformer.release.set()
    joiner._requirements = replace(  # noqa: SLF001
        joiner.get_audio_requirements(), sample_rate=44_100, transformer=new_transformer
    )

    stream.on_role_format_changed(joiner)  # type: ignore[arg-type]
    await asyncio.wait([cancelled])
    await _drain_catchup_tasks(stream)

    assert old_key not in stream._transform_last_input_end_us  # noqa: SLF001


def _move_to_another_channel(role: _DummyRole) -> None:
    moved = _CountingBlockingTransformer()
    moved.release.set()
    role._requirements = replace(  # noqa: SLF001
        role.get_audio_requirements(),
        channel_id=UUID("77777777-7777-7777-7777-777777777777"),
        transformer=moved,
    )


@pytest.mark.asyncio
async def test_leave_after_a_channel_move_clears_the_key_its_catchup_started_on() -> None:
    """A leave clears its cancelled catch-up's key, also once the role reports another channel."""
    transformer = _CountingBlockingTransformer()
    stream, joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    ((old_key, cancelled),) = stream._catchup_tasks.items()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    partial = CachedChunk(timestamp_us=0, duration_us=25_000, payload=b"partial", byte_count=7)
    stream._role_chunk_cache[old_key] = deque([partial])  # noqa: SLF001
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )
    _move_to_another_channel(joiner)

    reset_calls_before_leave = transformer.reset_calls
    stream.on_role_leave(joiner)  # type: ignore[arg-type]
    await asyncio.wait([cancelled])

    assert old_key not in stream._role_chunk_cache  # noqa: SLF001
    assert transformer.reset_calls == reset_calls_before_leave + 1
    assert not transformer.reset_overlapped_process


@pytest.mark.asyncio
async def test_clear_after_a_channel_move_resets_the_encoder_its_catchup_started_with() -> None:
    """clear() resets a catch-up's encoder, also once the role reports another channel."""
    transformer = _CountingBlockingTransformer()
    stream, joiner, _tail_us = await _setup_deep_buffer_catchup_join(transformer)
    (cancelled,) = stream._catchup_tasks.values()  # noqa: SLF001
    assert await asyncio.to_thread(transformer.entered.wait, 5.0)
    stream._transformer_lock = _ReleaseBeforeAcquire(  # type: ignore[assignment]  # noqa: SLF001
        stream._transformer_lock,  # noqa: SLF001
        transformer.release,
    )
    _move_to_another_channel(joiner)

    reset_calls_before_clear = transformer.reset_calls
    stream.clear()
    await asyncio.wait([cancelled])

    assert transformer.reset_calls == reset_calls_before_clear + 1
    assert not transformer.reset_overlapped_process


@pytest.mark.asyncio
async def test_late_joiner_shares_group_timeline() -> None:
    """A late joiner must land on the same absolute timeline as the existing member.

    Every device schedules playback off the absolute timestamp in each chunk, so
    two players are in sync only if identical audio reaches them with identical
    timestamps. This drives a normal (near-now) group: role1 plays, role2 joins
    mid-stream through the PCM-cache catch-up path, then more live audio commits.

    Invariant: every timestamp role2 receives is also a timestamp role1 receives
    (a contiguous suffix of the shared timeline), with no anchor offset. A failure
    here would reproduce the reported "out of sync after grouping" symptom.
    """

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    def commit_one() -> None:
        stream.prepare_audio(
            bytes(7200),  # 25ms @ 48kHz stereo 24-bit
            AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
        )

    # role1 plays two live chunks alone; both are cached as PCM for catch-up.
    commit_one()
    await stream.commit_audio()
    commit_one()
    await stream.commit_audio()

    # role2 joins mid-stream. replay_from_pcm_cache forces the catch-up path
    # (its own TransformKey, distinct transformer) rather than skipping replay.
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        replay_from_pcm_cache=True,
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)

    # Two more live chunks land after the join.
    commit_one()
    await stream.commit_audio()
    commit_one()
    await stream.commit_audio()

    await _drain_catchup_tasks(stream)

    assert role2.started >= 1
    assert role2.received, "joiner was stranded with no audio"

    role2_ts = sorted(c.timestamp_us for c in role2.received)
    role1_ts = {c.timestamp_us for c in role1.received}

    # role2's timeline is contiguous (no gap that would glitch playback).
    for prev, nxt in pairwise(sorted(role2.received, key=lambda c: c.timestamp_us)):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us

    # Core sync invariant: role2 sits on role1's exact timeline, no offset.
    assert set(role2_ts) <= role1_ts, (
        f"joiner desynced from group: role2={role2_ts} not a subset of role1={sorted(role1_ts)}"
    )


@pytest.mark.asyncio
async def test_second_joiner_during_catchup_gets_the_catchup_audio() -> None:
    """A role that joins while another role with the same format catches up gets the same audio."""

    class TransformerA:
        pending_timestamp_us: int | None = None
        frame_bytes = 4800
        held_frames = 0

        def __init__(self) -> None:
            self._buffer = b""

        @property
        def frame_duration_us(self) -> int:
            return self.frame_bytes * 1_000_000 // (48000 * 4)

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            self._buffer += pcm
            frames = []
            while len(self._buffer) >= (1 + self.held_frames) * self.frame_bytes:
                frames.append((self._buffer[: self.frame_bytes], self.frame_duration_us))
                self._buffer = self._buffer[self.frame_bytes :]
            return frames

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            self._buffer = b""

    class TransformerB(TransformerA):
        frame_bytes = 1920
        held_frames = 1

    def make_role(transformer: TransformerA) -> _DummyRole:
        return _DummyRole(
            AudioRequirements(
                sample_rate=48000,
                bit_depth=16,
                channels=2,
                transformer=transformer,
                channel_id=MAIN_CHANNEL,
                frame_duration_us=transformer.frame_duration_us,
            ),
            replay_from_pcm_cache=True,
        )

    group = _DummyGroup(clients=[])
    role1 = make_role(TransformerA())
    group.clients.append(_DummyClient([role1]))
    clock = ManualClock()
    stream = PushStream(loop=asyncio.get_running_loop(), clock=clock, group=group)

    async def commit_one() -> None:
        stream.prepare_audio(bytes(7200), AudioFormat(sample_rate=48000, bit_depth=24, channels=2))
        await stream.commit_audio()

    for _ in range(4):
        await commit_one()

    transformer_b = TransformerB()
    role2 = make_role(transformer_b)
    role3 = make_role(transformer_b)
    # The join target lies past the one frame the encoder emits for the last cached
    # chunk, so the catch-up caches that frame and waits for more audio.
    tail_us = role1.received[-1].timestamp_us + role1.received[-1].duration_us
    target_us = stream.get_late_join_target_timestamp_us(role=role2, channel_id=MAIN_CHANNEL)
    clock.advance_us(tail_us - 12_000 - target_us)
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)
    group.clients.append(_DummyClient([role3]))
    stream.on_role_join(role3)

    for _ in range(2):
        await commit_one()
    await _drain_catchup_tasks(stream)
    await commit_one()

    assert role2.received
    assert [c.timestamp_us for c in role3.received] == [c.timestamp_us for c in role2.received]


@pytest.mark.asyncio
async def test_late_joiner_on_own_channel_shares_timeline_after_stall() -> None:
    """A joiner on its own channel must share the timeline even after a production stall.

    Members that need per-player audio processing get their own channel, so the
    join introduces a channel with no timing yet. If audio production has stalled
    meanwhile, the next commit rebases the timeline up to the send-ahead floor;
    the new channel must land on the existing member's timeline rather than one
    rebase beyond it.
    """
    joiner_channel = UUID("2a4f6e8c-0b1d-4f3a-9c5e-7d8f0a1b2c3d")
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    # The existing member plays alone, establishing the shared timeline.
    stream.prepare_audio(bytes(4800), fmt)  # 25ms @ 48kHz stereo 16-bit
    await stream.commit_audio()

    # Production stalls: the clock runs past the audio already scheduled, so the
    # timeline sits below now + send-ahead and the next commit has to rebase it.
    clock.advance_us(DEFAULT_INITIAL_DELAY_US + 200_000)

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=joiner_channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)

    # First commit carrying the joiner's channel.
    role1_already_received = len(role1.received)
    stream.prepare_audio(bytes(4800), fmt)
    stream.prepare_audio(bytes(4800), fmt, channel_id=joiner_channel)
    await stream.commit_audio()

    role1_joint = role1.received[role1_already_received:]
    assert role1_joint, "existing member received nothing from the joint commit"
    assert role2.received, "joiner was stranded with no audio"

    role1_start_us = min(chunk.timestamp_us for chunk in role1_joint)
    role2_start_us = min(chunk.timestamp_us for chunk in role2.received)

    # Core sync invariant: the joiner's channel sits on the existing timeline.
    assert role2_start_us == role1_start_us, (
        f"joiner desynced by {role2_start_us - role1_start_us}us from the existing member"
    )
    # The rebase must still leave that shared timeline in the future.
    assert role1_start_us >= clock.now_us()


@pytest.mark.asyncio
async def test_main_join_with_established_resampler_backfills_near_now() -> None:
    """Deeply-buffered main-channel join must backfill near now, not inherit the tail.

    When a live role already drives a non-passthrough resampler at the joiner's
    target shape and the channel tail sits far ahead (deep producer buffer), the
    join must still replay buffered PCM from the playhead instead of skipping to
    live audio that does not arrive until the tail.
    """

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    # Commit one 24-bit chunk so role1 establishes a non-passthrough resampler
    # (source 24-bit to target 16-bit) at the joiner's target shape.
    stream.prepare_audio(
        bytes(7200),  # 25ms @ 48kHz stereo 24-bit
        AudioFormat(sample_rate=48000, bit_depth=24, channels=2),
    )
    await stream.commit_audio()
    role1_req = role1.get_audio_requirements()
    assert role1_req is not None
    assert stream._has_established_resampler_for(role1_req, MAIN_CHANNEL)  # noqa: SLF001

    now_us = clock.now_us()
    frame_duration_us = 25_000

    # ~31s of cached 24-bit PCM spanning near-now into the future, channel tail
    # parked 30s ahead to model a deep buffered source.
    pcm_chunks = deque[CachedPCMChunk]()
    for i in range(1240):
        ts = now_us - 100_000 + i * frame_duration_us
        pcm_chunks.append(
            CachedPCMChunk(
                timestamp_us=ts,
                duration_us=frame_duration_us,
                pcm_data=bytes(7200),
                sample_rate=48000,
                bit_depth=24,
                channels=2,
            )
        )
    stream._pcm_chunk_cache[MAIN_CHANNEL.int] = pcm_chunks  # noqa: SLF001
    stream._channel_timing[MAIN_CHANNEL] = now_us + 30_000_000  # noqa: SLF001

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))

    stream.on_role_join(role2)
    await _drain_catchup_tasks(stream)

    assert role2.started == 1
    assert role2.received
    assert role2.received[0].timestamp_us - now_us < 500_000


@pytest.mark.asyncio
async def test_non_main_join_without_cache_rebases_far_ahead_tail() -> None:
    """When no catch-up cache exists, non-main rejoin should not wait at a far channel tail."""

    class Transformer:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    channel_id = UUID("66666666-6666-6666-6666-666666666666")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=Transformer(),
            channel_id=channel_id,
            frame_duration_us=25_000,
        )
    )
    group = _DummyGroup(clients=[_DummyClient([role])])

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    now_us = clock.now_us()
    stream._channel_timing[channel_id] = now_us + 30_000_000  # noqa: SLF001

    stream.on_role_join(role)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        channel_id=channel_id,
    )
    await stream.commit_audio()

    assert role.started == 1
    assert role.received
    assert role.received[0].timestamp_us - now_us < 500_000


@pytest.mark.asyncio
async def test_non_main_join_with_committed_timeline_does_not_rebase_backward() -> None:
    """Cache-miss rejoin must keep committed dedicated channels on shared timeline."""
    channel_id = UUID("55555555-5555-5555-5555-555555555555")
    role_main = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role_join = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel_id,
            frame_duration_us=25_000,
        )
    )
    group = _DummyGroup(clients=[_DummyClient([role_main]), _DummyClient([role_join])])

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Simulate an established shared timeline where both channels already committed audio.
    shared_start_us = clock.now_us() + 500_000
    stream._channel_timing[MAIN_CHANNEL] = shared_start_us  # noqa: SLF001
    stream._channel_timing[channel_id] = shared_start_us  # noqa: SLF001
    stream._channels_with_committed_audio.add(MAIN_CHANNEL)  # noqa: SLF001
    stream._channels_with_committed_audio.add(channel_id)  # noqa: SLF001

    stream.on_role_join(role_join)

    # Rejoin must not rewind dedicated-channel timing toward now.
    assert stream._channel_timing[channel_id] == shared_start_us  # noqa: SLF001

    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    stream.prepare_audio(bytes(4800), fmt, channel_id=channel_id)
    await stream.commit_audio()

    assert role_main.received
    assert role_join.received
    assert role_join.started == 1
    assert role_join.received[0].timestamp_us == role_main.received[0].timestamp_us


@pytest.mark.asyncio
async def test_transform_dedup_uses_transform_key_not_instance(mock_loop: Any) -> None:
    """Transformer dedupe should be based on TransformKey, not instance id."""

    class CountingTransformer:
        calls = 0
        pending_timestamp_us: int | None = None

        def __init__(self) -> None:
            self._frame_duration_us = 25_000

        @property
        def frame_duration_us(self) -> int:
            return self._frame_duration_us

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            CountingTransformer.calls += 1
            return [(pcm, self._frame_duration_us)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    CountingTransformer.calls = 0
    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.extend([_DummyClient([role1]), _DummyClient([role2])])

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    assert CountingTransformer.calls == 1


@pytest.mark.asyncio
async def test_transform_key_separates_frame_duration(mock_loop: Any) -> None:
    """Different frame_duration_us should not share transformer work."""

    class CountingTransformer:
        calls = 0
        pending_timestamp_us: int | None = None

        def __init__(self, frame_duration_us: int) -> None:
            self._frame_duration_us = frame_duration_us

        @property
        def frame_duration_us(self) -> int:
            return self._frame_duration_us

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            CountingTransformer.calls += 1
            return [(pcm, self._frame_duration_us)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    CountingTransformer.calls = 0
    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(25_000),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(50_000),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=50_000,
        )
    )
    group.clients.extend([_DummyClient([role1]), _DummyClient([role2])])

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    assert CountingTransformer.calls == 2


@pytest.mark.asyncio
async def test_long_gap_reset_is_handled_in_push_stream() -> None:
    """PushStream resets transformer state after long production gaps."""

    class ResetTrackingTransformer:
        pending_timestamp_us: int | None = None

        def __init__(self) -> None:
            self.reset_calls = 0

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            self.reset_calls += 1

    transformer = ResetTrackingTransformer()
    group = _DummyGroup(clients=[])
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    assert transformer.reset_calls == 0

    clock.advance_us(2_000_000)
    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    assert transformer.reset_calls == 1


@pytest.mark.asyncio
async def test_medium_gap_does_not_reset_transformer() -> None:
    """PushStream does not reset transformer state for medium gaps."""

    class ResetTrackingTransformer:
        pending_timestamp_us: int | None = None

        def __init__(self) -> None:
            self.reset_calls = 0

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            self.reset_calls += 1

    transformer = ResetTrackingTransformer()
    group = _DummyGroup(clients=[])
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    assert transformer.reset_calls == 0

    clock.advance_us(500_000)
    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    assert transformer.reset_calls == 0


@pytest.mark.asyncio
async def test_timeline_jump_the_transformer_did_not_follow_resets_it(mock_loop: Any) -> None:
    """A transformer whose timeline is far from its next input drops the audio it still holds."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # 30 ms against 25 ms frames leaves 5 ms in the transformer.
    stream.prepare_audio(_tone(1, 1440), _FORMAT_48K)
    start_us = await stream.commit_audio()
    # Stands for a timeline that ran away: the stream is a second ahead of the transformer.
    (tkey,) = stream._transform_last_input_end_us  # noqa: SLF001
    stream._transform_ts_offset_us[tkey] = 1_000_000  # noqa: SLF001
    stream.prepare_audio(_tone(2, 1440), _FORMAT_48K)
    next_us = await stream.commit_audio()

    assert [chunk.timestamp_us for chunk in role.received] == [start_us, next_us]
    assert set(np.frombuffer(role.received[1].data, dtype="<i2").tolist()) == {2}


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["clear", "stop"])
@pytest.mark.parametrize("outside", ["awaiting state", "not in the group"])
async def test_role_outside_the_pipeline_at_a_clear_or_stop_restarts_with_a_fresh_encoder(
    outside: str, boundary: str
) -> None:
    """Audio after a clear or stop starts afresh, also for a role the stream did not see then."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    (client,) = group.clients
    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    # 30 ms against 25 ms frames leaves 5 ms in the encoder.
    stream.prepare_audio(_tone(1, 1440), _FORMAT_48K)
    await stream.commit_audio()
    if outside == "awaiting state":
        client.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    else:
        group.clients.remove(client)
    # The new timeline starts too close to the old one to count as a jump.
    clock.advance_us(100_000)
    if boundary == "clear":
        stream.clear()
    else:
        stream.stop()
        stream = PushStream(loop=loop, clock=clock, group=group)
    client.awaits_role_state = lambda _family: False  # type: ignore[method-assign]
    group.clients[:] = [client]
    stream.on_role_join(role)  # type: ignore[arg-type]
    stream.prepare_audio(_tone(2, 1440), _FORMAT_48K)
    restart_us = await stream.commit_audio()

    restarted = role.received[-1]
    samples = np.frombuffer(restarted.data, dtype="<i2").tolist()
    assert (restarted.timestamp_us, set(samples)) == (restart_us, {2})


@pytest.mark.asyncio
async def test_late_join_uses_cached_chunks_across_role_recreation(mock_loop: Any) -> None:
    """Late join uses cache even if transformer instance changes."""

    class PassTransformer:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=PassTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    client1 = _DummyClient([role1])
    group.clients.append(client1)

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()
    assert role1.received

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=PassTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    stream.on_role_join(role2)

    assert role2.started == 1
    assert role2.received


@pytest.mark.asyncio
async def test_send_cached_chunks_skips_chunk_starting_in_the_past(mock_loop: Any) -> None:
    """Cached replay sends only chunks whose start timestamp is still in the future."""
    group = _DummyGroup(clients=[])
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=PcmPassthrough(sample_rate=48000, bit_depth=16, channels=2),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    now_us = stream._clock.now_us()  # noqa: SLF001
    overlapping = CachedChunk(
        timestamp_us=now_us - 500_000,
        duration_us=1_000_000,
        payload=b"a",
        byte_count=1,
    )
    future = CachedChunk(
        timestamp_us=now_us + 100_000,
        duration_us=25_000,
        payload=b"b",
        byte_count=1,
    )

    stream._send_cached_chunks_to_role(  # noqa: SLF001
        role, [overlapping, future], now_us
    )
    assert [chunk.timestamp_us for chunk in role.received] == [future.timestamp_us]


@pytest.mark.asyncio
async def test_transform_key_separates_channels(mock_loop: Any) -> None:
    """TransformKey includes channel_id to avoid cross-channel sharing."""

    class CountingTransformer:
        calls = 0
        pending_timestamp_us: int | None = None

        def __init__(self) -> None:
            self._frame_duration_us = 25_000

        @property
        def frame_duration_us(self) -> int:
            return self._frame_duration_us

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            CountingTransformer.calls += 1
            return [(pcm, self._frame_duration_us)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    CountingTransformer.calls = 0
    group = _DummyGroup(clients=[])
    other_channel = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=CountingTransformer(),
            channel_id=other_channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.extend([_DummyClient([role1]), _DummyClient([role2])])

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        channel_id=MAIN_CHANNEL,
    )
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        channel_id=other_channel,
    )
    await stream.commit_audio()

    assert CountingTransformer.calls == 2


def _make_connected_player_multi_format(
    mock_loop: Any,
    group: _DummyGroup,
    client_id: str,
) -> tuple[SendspinClient, _FakeConnection]:
    """Create a connected player client that supports PCM 48kHz and PCM 44.1kHz."""
    server = _DummyServer(loop=mock_loop, clock=LoopClock(mock_loop))
    client = SendspinClient(server, client_id=client_id)
    client._group = group  # noqa: SLF001
    group.clients.append(client)

    conn = _FakeConnection()
    hello = type("Hello", (), {})()
    hello.client_id = client_id
    hello.name = client_id
    hello.device_info = None
    hello.player_support = ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(
                codec=AudioCodec.PCM,
                channels=2,
                sample_rate=48000,
                bit_depth=16,
            ),
            SupportedAudioFormat(
                codec=AudioCodec.PCM,
                channels=2,
                sample_rate=44100,
                bit_depth=16,
            ),
        ],
        buffer_capacity=200_000,
        supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE],
    )
    hello.artwork_support = None
    hello.visualizer_support = None

    client.attach_connection(
        conn,
        client_info=hello,
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    client.mark_connected()

    return client, conn


def _format_state(sample_rate: int) -> ClientStatePayload:
    """Return a client/state preferring PCM stereo 16-bit at `sample_rate`."""
    return ClientStatePayload(
        player=PlayerStatePayload(
            format=SupportedAudioFormat(
                codec=AudioCodec.PCM, channels=2, sample_rate=sample_rate, bit_depth=16
            )
        )
    )


class _JoiningGroup(_DummyGroup):
    """Dummy group that joins a connected client's roles to the active stream."""

    def on_client_disconnected(self, client: SendspinClient) -> None:  # noqa: ARG002
        return

    def on_client_connected(self, client: SendspinClient) -> None:
        if self._push_stream is not None and not self._push_stream.is_stopped:
            for role in client.active_roles:
                if role.get_audio_requirements() is not None:
                    self._push_stream.on_role_join(role)


@pytest.mark.asyncio
async def test_reconnect_announces_initial_state_format(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reconnecting player's first stream/start carries its initial client/state format."""
    group = _JoiningGroup(clients=[])
    format_changes = MagicMock(wraps=group.on_role_format_changed)
    monkeypatch.setattr(group, "on_role_format_changed", format_changes)
    client, _conn = _make_connected_player_multi_format(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True
    for _ in range(4):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()
    role = client.role("player@v1")
    assert role is not None
    role.get_join_delay_s = MagicMock(return_value=0.0)  # type: ignore[method-assign]

    hello = client.info
    client.detach_connection(None)
    conn = _FakeConnection()
    client.attach_connection(
        conn,
        client_info=hello,
        negotiated_roles=[Roles.PLAYER.value],
        active_roles=[Roles.PLAYER.value],
    )
    dispatcher = SendspinConnection(
        MagicMock(loop=mock_loop, clock=LoopClock(mock_loop)), wsock_client=MagicMock()
    )
    dispatcher._client = client  # noqa: SLF001
    initial = _format_state(44100)
    assert initial.player is not None
    initial.available = True
    initial.player.volume = 50
    initial.player.muted = False
    initial.player.output_delay_ms = 0
    initial.player.required_lead_time_ms = 0
    initial.player.min_buffer_ms = 0
    initial.player.supported_commands = []

    await dispatcher._handle_client_state(initial)  # noqa: SLF001
    for _ in range(5):
        await asyncio.sleep(0)

    stream_starts = [msg for msg in conn.sent_json if isinstance(msg, StreamStartMessage)]
    assert len(stream_starts) == 1
    assert stream_starts[0].payload.player is not None
    assert stream_starts[0].payload.player.sample_rate == 44100
    assert conn.sent_binary
    format_changes.assert_not_called()


@pytest.mark.asyncio
async def test_format_change_during_active_stream(mock_loop: Any) -> None:
    """A mid-stream format change continues the timeline after the last old-format chunk."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player_multi_format(mock_loop, group, "p1")
    clock = LoopClock(mock_loop)

    stream = PushStream(loop=mock_loop, clock=clock, group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True

    # 30ms commits against 25ms frames leave the last frame ending inside a commit.
    for _ in range(21):
        stream.prepare_audio(
            bytes(5760),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()

    pre_change_binary_count = len(conn.sent_binary)
    # A 4800-byte PCM frame at 48kHz stereo 16-bit lasts 25ms.
    pre_change_end_us = unpack_player_audio_header(conn.sent_binary[-1]).timestamp_us + 25_000
    conn.sent_json.clear()

    role = client.role("player@v1")
    assert role is not None
    role.on_client_state(_format_state(44100))
    # Let the boundary-scheduled catch-up task deliver its replay chunks.
    for _ in range(5):
        await asyncio.sleep(0)

    for _ in range(4):
        stream.prepare_audio(
            bytes(5760),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()

    stream_starts = [msg for msg in conn.sent_json if isinstance(msg, StreamStartMessage)]
    assert len(stream_starts) == 1
    assert stream_starts[0].payload.player is not None
    assert stream_starts[0].payload.player.sample_rate == 44100
    assert not any(isinstance(msg, StreamClearMessage) for msg in conn.sent_json)
    assert conn.dropped_pending_binary == []

    post_change_binary = conn.sent_binary[pre_change_binary_count:]
    assert post_change_binary
    assert all(len(frame) != PLAYER_AUDIO_HEADER_SIZE + 4800 for frame in post_change_binary)
    timestamps = [unpack_player_audio_header(frame).timestamp_us for frame in post_change_binary]
    assert timestamps[0] == pre_change_end_us
    assert timestamps == sorted(set(timestamps))


@pytest.mark.asyncio
async def test_format_change_during_inflight_commit_aborts_old_format_delivery(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A format request landing mid-commit must not deliver old-format audio.

    commit_audio() groups roles under the current AudioRequirements before
    its first await, so a request processed during resampling previously let
    the commit deliver old-format chunks behind a stream/start built from the
    NEW requirements. The boundary synchronously defers the role to the join
    path, which excludes it from that commit's live delivery and re-encodes
    that commit's audio in the new format.
    """
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player_multi_format(mock_loop, group, "p1")
    clock = LoopClock(mock_loop)

    stream = PushStream(loop=mock_loop, clock=clock, group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True

    # Establish the stream at 48kHz PCM
    for _ in range(2):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()
    assert conn.sent_binary

    role = client.role("player@v1")
    assert role is not None
    old_tkey = stream._build_transform_key(  # noqa: SLF001
        role.get_audio_requirements(), MAIN_CHANNEL, role
    )
    pre_change_end_us = unpack_player_audio_header(conn.sent_binary[-1]).timestamp_us + 25_000
    conn.sent_json.clear()
    conn.sent_binary.clear()

    # Land the format request after the commit has grouped roles under the
    # old requirements, but before encoding and delivery.
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    original_resample = stream._resample_for_roles  # noqa: SLF001
    format_request_fired = False

    async def resample_with_midflight_format_change(*args: Any, **kwargs: Any) -> Any:
        nonlocal format_request_fired
        if not format_request_fired:
            format_request_fired = True
            role.on_client_state(_format_state(44100))
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_midflight_format_change)
    await stream.commit_audio()

    # The boundary defers the rejoin until the in-flight commit's cleanup, so
    # let the catch-up task deliver its new-format replay chunks.
    for _ in range(5):
        await asyncio.sleep(0)

    # The excluded commit must not repopulate the evicted old-format cache.
    assert not stream._role_chunk_cache.get(old_tkey)  # noqa: SLF001

    stream.prepare_audio(
        bytes(4408),
        AudioFormat(sample_rate=44100, bit_depth=16, channels=2),
    )
    await stream.commit_audio()
    for _ in range(5):
        await asyncio.sleep(0)

    stream_starts = [msg for msg in conn.sent_json if isinstance(msg, StreamStartMessage)]
    assert len(stream_starts) == 1
    assert stream_starts[0].payload.player is not None
    assert stream_starts[0].payload.player.sample_rate == 44100
    # Only new-format audio follows, re-encoded from where the last old-format chunk ended.
    assert conn.sent_binary
    assert all(len(frame) != PLAYER_AUDIO_HEADER_SIZE + 4800 for frame in conn.sent_binary)
    assert unpack_player_audio_header(conn.sent_binary[0]).timestamp_us == pre_change_end_us


@pytest.mark.asyncio
async def test_join_during_inflight_commit_replays_that_commit_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejoin deferred by an in-flight commit replays that commit's chunk without a hole."""
    loop = asyncio.get_running_loop()
    group = _DummyGroup(clients=[])
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=group.transformer_pool.get_or_create(
                PcmPassthrough,
                channel_id=MAIN_CHANNEL.int,
                sample_rate=48000,
                bit_depth=16,
                channels=2,
                frame_duration_us=25_000,
            ),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))  # type: ignore[arg-type]
    stream = PushStream(loop=loop, clock=ManualClock(now_us_value=1_000_000), group=group)  # type: ignore[arg-type]
    audio_format = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    for _ in range(4):
        stream.prepare_audio(bytes(4800), audio_format)
        await stream.commit_audio()

    original_resample = stream._resample_for_roles  # noqa: SLF001
    join_fired = False

    async def resample_with_midflight_join(*args: Any, **kwargs: Any) -> Any:
        nonlocal join_fired
        if not join_fired:
            join_fired = True
            stream.on_role_join(role)
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_midflight_join)
    role.received.clear()
    for _ in range(2):
        stream.prepare_audio(bytes(4800), audio_format)
        await stream.commit_audio()

    assert len(role.received) == 6
    for previous, chunk in pairwise(role.received):
        assert chunk.timestamp_us == previous.timestamp_us + previous.duration_us


@pytest.mark.asyncio
async def test_format_change_preserves_peer_audio(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One player's mid-commit format change must not cost peers any audio.

    Regression for the stream-global generation bump: aborting the whole
    in-flight commit dropped its window for every player on the stream.
    The pending-join exclusion must contain the change to the requesting
    player.
    """
    group = _DummyGroup(clients=[])
    client_a, conn_a = _make_connected_player_multi_format(mock_loop, group, "p1")
    _client_b, conn_b = _make_connected_player_multi_format(mock_loop, group, "p2")
    clock = LoopClock(mock_loop)

    stream = PushStream(loop=mock_loop, clock=clock, group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True

    # Both players receive the same 48kHz PCM windows.
    for _ in range(3):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()
    peer_chunks_before = len(conn_b.sent_binary)
    assert peer_chunks_before > 0
    # B's own stream/start from the initial start is expected; ignore it here.
    conn_b.sent_json.clear()

    # Player A's format request lands after the commit grouped roles, but
    # before encoding and delivery.
    role_a = client_a.role("player@v1")
    assert role_a is not None
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    original_resample = stream._resample_for_roles  # noqa: SLF001
    fired = False

    async def resample_with_midflight_format_change(*args: Any, **kwargs: Any) -> Any:
        nonlocal fired
        if not fired:
            fired = True
            role_a.on_client_state(_format_state(44100))
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_midflight_format_change)
    await stream.commit_audio()
    for _ in range(5):
        await asyncio.sleep(0)

    # The unchanged peer received the in-flight commit's window: exactly one
    # more 48kHz chunk, contiguous with its previous timeline, and no
    # stream/start disruption of its own.
    peer_chunks = conn_b.sent_binary[peer_chunks_before:]
    assert len(peer_chunks) == 1
    assert len(peer_chunks[0]) == PLAYER_AUDIO_HEADER_SIZE + 4800
    prev_header = unpack_player_audio_header(conn_b.sent_binary[peer_chunks_before - 1])
    this_header = unpack_player_audio_header(peer_chunks[0])
    assert this_header.timestamp_us == prev_header.timestamp_us + 25_000
    assert not any(isinstance(msg, StreamStartMessage) for msg in conn_b.sent_json)

    # The changing player got no old-format frame behind its boundary.
    assert all(
        len(frame) != PLAYER_AUDIO_HEADER_SIZE + 4800
        for frame in conn_a.sent_binary[peer_chunks_before:]
    )


@pytest.mark.asyncio
async def test_format_change_onto_a_peer_format_resends_no_audio(mock_loop: Any) -> None:
    """Switching to the format a peer already streams sends nothing before the old end."""
    group = _DummyGroup(clients=[])
    client_a, conn_a = _make_connected_player_multi_format(mock_loop, group, "p1")
    client_b, _conn_b = _make_connected_player_multi_format(mock_loop, group, "p2")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True
    role_a = client_a.role("player@v1")
    role_b = client_b.role("player@v1")
    assert role_a is not None
    assert role_b is not None
    role_b.on_client_state(_format_state(44100))

    for _ in range(20):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()
    pre_change_count = len(conn_a.sent_binary)
    pre_change_end_us = unpack_player_audio_header(conn_a.sent_binary[-1]).timestamp_us + 25_000

    role_a.on_client_state(_format_state(44100))
    for _ in range(5):
        await asyncio.sleep(0)
    for _ in range(4):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()

    timestamps = [
        unpack_player_audio_header(frame).timestamp_us
        for frame in conn_a.sent_binary[pre_change_count:]
    ]
    assert timestamps
    assert all(timestamp_us >= pre_change_end_us for timestamp_us in timestamps)


@pytest.mark.asyncio
async def test_format_change_into_a_peer_catch_up_resends_no_audio(mock_loop: Any) -> None:
    """Joining the catch-up a late peer started sends nothing before the old end."""
    group = _DummyGroup(clients=[])
    client_a, conn_a = _make_connected_player_multi_format(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True
    for _ in range(20):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()
    pre_change_count = len(conn_a.sent_binary)
    pre_change_end_us = unpack_player_audio_header(conn_a.sent_binary[-1]).timestamp_us + 25_000

    client_b, _conn_b = _make_connected_player_multi_format(mock_loop, group, "p2")
    role_a = client_a.role("player@v1")
    role_b = client_b.role("player@v1")
    assert role_a is not None
    assert role_b is not None
    # The peer's switch starts a near-playhead catch-up that the player then joins.
    role_b.on_client_state(_format_state(44100))
    role_a.on_client_state(_format_state(44100))
    for _ in range(5):
        await asyncio.sleep(0)
    for _ in range(4):
        stream.prepare_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
        )
        await stream.commit_audio()

    timestamps = [
        unpack_player_audio_header(frame).timestamp_us
        for frame in conn_a.sent_binary[pre_change_count:]
    ]
    assert timestamps
    assert all(timestamp_us >= pre_change_end_us for timestamp_us in timestamps)


# --- Historical Audio Tests ---


@pytest.mark.asyncio
async def test_historical_audio_raises_on_active_channel(mock_loop: Any) -> None:
    """prepare_historical_audio() raises ValueError on channel with active timing."""
    group = _DummyGroup(clients=[])
    _make_connected_player(mock_loop, group, "p1")

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # Commit audio to establish timing on MAIN_CHANNEL
    stream.prepare_audio(
        bytes(4800),
        AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
    )
    await stream.commit_audio()

    # Now historical audio on MAIN_CHANNEL should raise
    with pytest.raises(ValueError, match="already has active timing"):
        stream.prepare_historical_audio(
            bytes(4800),
            AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
            channel_id=MAIN_CHANNEL,
        )


@pytest.mark.asyncio
async def test_historical_audio_allows_synthetic_timing_channel() -> None:
    """Historical audio is allowed when channel timing exists but no audio was committed on it."""
    group = _DummyGroup(clients=[])
    other_channel = UUID("99999999-9999-9999-9999-999999999999")
    role_main = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role_other = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=other_channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.extend([_DummyClient([role_main]), _DummyClient([role_other])])

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Commit MAIN only: other_channel gets synthetic timing, but no committed audio.
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    await stream.commit_audio()

    synthetic_tail_us = stream._channel_timing[other_channel]  # noqa: SLF001
    assert synthetic_tail_us > 0

    # Should not raise: channel has synthetic timing only.
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=other_channel)
    await stream.commit_audio()

    assert role_other.received
    first_hist = role_other.received[0]
    assert first_hist.timestamp_us + first_hist.duration_us == synthetic_tail_us
    assert stream._channel_timing[other_channel] == synthetic_tail_us  # noqa: SLF001


@pytest.mark.asyncio
async def test_historical_audio_raises_after_historical_commit_on_channel() -> None:
    """Reject historical injection after the channel has committed historical audio."""
    group = _DummyGroup(clients=[])
    channel = UUID("88888888-8888-8888-8888-888888888888")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)
    await stream.commit_audio()

    with pytest.raises(ValueError, match="already has active timing"):
        stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt", "after_chunk"),
    [(PushStream.clear, 1), (PushStream.clear, 2), (PushStream.stop, 1)],
)
async def test_interrupt_historical_injection(
    interrupt: Callable[[PushStream], None], after_chunk: int
) -> None:
    """A clear or stop during the yield after a chunk must discard the remaining history."""
    loop = asyncio.get_running_loop()

    class InterruptingRole(_DummyRole):
        def on_audio_chunk(self, chunk: AudioChunk) -> None:
            super().on_audio_chunk(chunk)
            if len(self.received) == after_chunk:
                loop.call_soon(interrupt, stream)

    role = InterruptingRole(AudioRequirements(sample_rate=48000, bit_depth=16, channels=2))
    group = _DummyGroup(clients=[_DummyClient([role])])
    stream = PushStream(loop=loop, clock=ManualClock(), group=group)
    stream.prepare_historical_audio(_tone(1), _FORMAT_48K)
    stream.prepare_historical_audio(_tone(2), _FORMAT_48K)

    timestamp = await stream.commit_audio()

    assert len(role.received) == after_chunk
    assert not stream.get_cached_pcm_chunks()
    if interrupt is PushStream.clear:
        assert timestamp == DEFAULT_INITIAL_DELAY_US
        stream.prepare_historical_audio(_tone(3), _FORMAT_48K)
    else:
        assert timestamp == role.received[0].timestamp_us + role.received[0].duration_us


@pytest.mark.asyncio
async def test_historical_audio_respects_explicit_start_time() -> None:
    """Historical audio can be anchored to an explicit start timestamp."""
    group = _DummyGroup(clients=[])
    channel = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    explicit_start_us = 5_000_000
    stream.prepare_historical_audio(
        bytes(4800),
        fmt,
        channel_id=channel,
        start_time_us=explicit_start_us,
    )
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    assert role.received
    assert role.received[0].timestamp_us == explicit_start_us
    assert role.received[1].timestamp_us == explicit_start_us + role.received[0].duration_us


@pytest.mark.asyncio
async def test_historical_audio_skips_stale_delivery_but_advances_timing() -> None:
    """Historical chunks that are already stale are not delivered to active roles."""
    group = _DummyGroup(clients=[])
    channel = UUID("abababab-abab-abab-abab-aaaaaaaaaaaa")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=loop, clock=clock, group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel, start_time_us=100_000)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    # Delivery is skipped because chunks are fully before now + DEFAULT_INITIAL_DELAY_US.
    assert not role.received
    assert role.started == 0

    # Timing/cache still advance so future live chunks stay aligned.
    assert stream._channel_timing[channel] == 150_000  # noqa: SLF001


@pytest.mark.asyncio
async def test_historical_audio_skips_chunk_straddling_send_ahead() -> None:
    """A historical chunk starting before the send-ahead floor is not delivered."""
    group = _DummyGroup(clients=[])
    channel = UUID("abababab-abab-abab-abab-bbbbbbbbbbbb")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=loop, clock=clock, group=group)

    floor_us = clock.now_us() + DEFAULT_INITIAL_DELAY_US
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(
        bytes(4800), fmt, channel_id=channel, start_time_us=floor_us - 10_000
    )
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    assert [chunk.timestamp_us for chunk in role.received] == [floor_us + 15_000]


@pytest.mark.asyncio
async def test_historical_audio_only_no_live() -> None:
    """Historical-only commit (no prepare_audio) bootstraps channel with correct timing."""
    group = _DummyGroup(clients=[])
    channel = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)

    # Queue two historical chunks
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    # Channel should have received audio
    assert role.started == 1
    assert len(role.received) >= 2

    # Timestamps should be consecutive
    first_ts = role.received[0].timestamp_us
    second_ts = role.received[1].timestamp_us
    expected_duration = 25_000  # 4800 bytes at 48kHz/16bit/stereo = 25ms
    assert second_ts == first_ts + expected_duration


@pytest.mark.asyncio
async def test_historical_plus_live_seamless_transition(mock_loop: Any) -> None:
    """Historical audio followed by live audio has seamless timestamps."""
    group = _DummyGroup(clients=[])
    channel = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    clock = LoopClock(mock_loop)
    stream = PushStream(loop=mock_loop, clock=clock, group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Queue historical chunk
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)
    # Queue live chunk
    stream.prepare_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    assert role.started == 1
    assert len(role.received) >= 2

    # With frozen clock, live chunk timestamp should exactly follow historical
    historical_end = role.received[0].timestamp_us + role.received[0].duration_us
    live_start = role.received[1].timestamp_us
    assert live_start == historical_end


@pytest.mark.asyncio
async def test_historical_on_one_channel_live_on_another() -> None:
    """Historical on one channel, live-only on another in same commit."""
    group = _DummyGroup(clients=[])
    hist_channel = UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")
    stale_channel = UUID("eeeeeeee-0000-0000-0000-eeeeeeeeeeee")

    role_hist = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=hist_channel,
            frame_duration_us=25_000,
        )
    )
    role_live = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.extend([_DummyClient([role_hist]), _DummyClient([role_live])])

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=loop, clock=clock, group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Seed main timeline, then add stale committed timing from an inactive channel.
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    await stream.commit_audio()
    stream._channel_timing[stale_channel] = 900_000  # noqa: SLF001
    stream._channels_with_committed_audio.add(stale_channel)  # noqa: SLF001

    # Historical on hist_channel, live on MAIN_CHANNEL
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=hist_channel)
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)

    await stream.commit_audio()

    assert role_hist.started == 1
    assert role_hist.received
    assert role_live.started == 1
    assert role_live.received
    assert (
        role_hist.received[-1].timestamp_us + role_hist.received[-1].duration_us
        == role_live.received[-1].timestamp_us
    )


@pytest.mark.asyncio
async def test_missing_channel_commits_keep_channel_timing_aligned() -> None:
    """Channels that miss commits should still advance on the shared timeline."""
    group = _DummyGroup(clients=[])
    other_channel = UUID("abababab-abab-abab-abab-abababababab")
    role_main = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role_other = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=other_channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.extend([_DummyClient([role_main]), _DummyClient([role_other])])

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Two commits with only MAIN_CHANNEL prepared.
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    play_start_1 = await stream.commit_audio()
    clock.advance_us(25_000)
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    play_start_2 = await stream.commit_audio()
    clock.advance_us(25_000)

    # DSP channel resumes: first timestamp should be aligned to current shared timeline.
    stream.prepare_audio(bytes(4800), fmt, channel_id=other_channel)
    play_start_3 = await stream.commit_audio()

    assert play_start_2 == play_start_1 + 25_000
    assert play_start_3 == play_start_2 + 25_000
    assert role_other.received
    assert role_other.received[0].timestamp_us == play_start_3


@pytest.mark.asyncio
async def test_late_introduced_channel_aligns_with_existing_timeline() -> None:
    """A channel added late should start on the same timeline as existing channels."""
    group = _DummyGroup(clients=[])
    other_channel = UUID("cdcdcdcd-cdcd-cdcd-cdcd-cdcdcdcdcdcd")
    role_main = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role_main]))

    loop = asyncio.get_running_loop()
    clock = ManualClock()
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Let MAIN_CHANNEL get far ahead of wall clock (no clock advancement).
    for _ in range(40):
        stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
        await stream.commit_audio()

    role_other = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=other_channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role_other]))
    stream.on_role_join(role_other)

    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    stream.prepare_audio(bytes(4800), fmt, channel_id=other_channel)
    await stream.commit_audio()

    assert role_main.received
    assert role_other.received
    assert role_main.received[-1].timestamp_us == role_other.received[-1].timestamp_us


@pytest.mark.asyncio
async def test_stale_committed_channel_does_not_inflate_active_timeline() -> None:
    """Stale committed timing must not force larger-than-audio timeline rebases."""
    group = _DummyGroup(clients=[])
    stale_channel = UUID("efeefeee-eeee-eeee-eeee-eeeeeeeeeeee")
    role_main = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role_main]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # Seed a stale committed channel with no active subscribers.
    stream._channel_timing[stale_channel] = 1_250_000  # noqa: SLF001
    stream._channels_with_committed_audio.add(stale_channel)  # noqa: SLF001

    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    play_start_1 = await stream.commit_audio()
    clock.advance_us(25_000)
    stream.prepare_audio(bytes(4800), fmt, channel_id=MAIN_CHANNEL)
    play_start_2 = await stream.commit_audio()

    # Timeline should advance by chunk duration (25ms), not by stale-channel rebases.
    assert play_start_2 == play_start_1 + 25_000
    assert len(role_main.received) == 2
    assert role_main.received[1].timestamp_us == role_main.received[0].timestamp_us + 25_000


@pytest.mark.asyncio
async def test_historical_pcm_cache_populated() -> None:
    """Historical audio populates PCM cache when enabled for the channel."""
    group = _DummyGroup(clients=[])
    channel = UUID("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)
    stream.enable_pcm_cache_for_channel(channel)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    cached = stream.get_cached_pcm_chunks(channel)
    assert len(cached) == 2
    assert cached[0].pcm_data == bytes(4800)
    assert cached[1].timestamp_us == cached[0].timestamp_us + cached[0].duration_us


@pytest.mark.asyncio
async def test_historical_no_pcm_cache_without_enable() -> None:
    """Historical audio does not populate PCM cache when not enabled."""
    group = _DummyGroup(clients=[])
    channel = UUID("ffffffff-ffff-ffff-ffff-ffffffffffff")
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))

    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    await stream.commit_audio()

    cached = stream.get_cached_pcm_chunks(channel)
    assert len(cached) == 0


@pytest.mark.asyncio
async def test_clear_clears_historical_buffers(mock_loop: Any) -> None:
    """clear() discards pending historical audio."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    channel = UUID("11111111-1111-1111-1111-111111111111")
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    stream.clear()
    assert not stream._historical_buffers  # noqa: SLF001


@pytest.mark.asyncio
async def test_stop_clears_historical_buffers(mock_loop: Any) -> None:
    """stop() discards pending historical audio."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    channel = UUID("22222222-2222-2222-2222-222222222222")
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)

    stream.stop()
    assert not stream._historical_buffers  # noqa: SLF001


@pytest.mark.asyncio
async def test_late_joiner_after_historical_injection() -> None:
    """Late joiner gets cached chunks after historical audio was injected."""
    group = _DummyGroup(clients=[])
    channel = UUID("33333333-3333-3333-3333-333333333333")
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=ManualClock(now_us_value=1_000_000), group=group)

    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel)
    stream.prepare_audio(bytes(4800), fmt, channel_id=channel)
    await stream.commit_audio()

    assert role1.received

    # Late joiner on the same channel
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)

    assert role2.started == 1
    assert role2.received


@pytest.mark.asyncio
async def test_multi_role_fanout_quantizes_once_per_pcm_key(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple TransformKeys sharing a pcm_key must quantize float PCM only once."""
    group = _DummyGroup(clients=[])
    pool = group.transformer_pool

    # Two roles with different frame durations → different TransformKeys, same pcm_key
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=pool.get_or_create(
                PcmPassthrough,
                channel_id=MAIN_CHANNEL.int,
                sample_rate=48_000,
                bit_depth=16,
                channels=2,
                frame_duration_us=25_000,
            ),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=pool.get_or_create(
                PcmPassthrough,
                channel_id=MAIN_CHANNEL.int,
                sample_rate=48_000,
                bit_depth=16,
                channels=2,
                frame_duration_us=50_000,
            ),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=50_000,
        )
    )
    group.clients.extend([_DummyClient([role1]), _DummyClient([role2])])

    quantize_calls = 0
    original_quantizer = push_stream_module._quantizer_state  # noqa: SLF001

    def _counted_quantizer(**kwargs: Any) -> object:
        nonlocal quantize_calls
        quantize_calls += 1
        return original_quantizer(**kwargs)

    monkeypatch.setattr(push_stream_module, "_quantizer_state", _counted_quantizer)

    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    stream.prepare_audio(
        bytes(9600),  # 25ms @ 48kHz stereo f32
        AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float"),
    )
    await stream.commit_audio()

    assert quantize_calls == 1, f"Expected 1 quantize call per pcm_key, got {quantize_calls}"
    assert role1.received, "role1 should have received audio chunks"
    # role2 may not receive chunks yet because 25ms of data is below its
    # 50ms frame duration — the important assertion is quantize_calls == 1.


@pytest.mark.asyncio
async def test_catchup_quantizer_does_not_share_live_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch-up path must use its own quantizer state, not the shared live cache."""
    resampled_states: list[Any] = []
    original_resample = push_stream_module._resample_pcm_standalone  # noqa: SLF001

    def _tracking_resample(state: Any, pcm: bytes, fmt: Any, ts: int) -> Any:
        resampled_states.append(state)
        return original_resample(state, pcm, fmt, ts)

    monkeypatch.setattr(push_stream_module, "_resample_pcm_standalone", _tracking_resample)

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    class TransformerB(TransformerA):
        pass

    group = _DummyGroup(clients=[])

    # role1 uses TransformerA — its live encoding builds quantizer state in self._resamplers
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=0)
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(MAIN_CHANNEL)

    # Commit several float PCM chunks to build live quantizer state.
    # The clock stays put so the tail runs ahead of the joiner's target and forces catch-up.
    for _ in range(4):
        stream.prepare_audio(
            bytes(9600),  # 25ms @ 48kHz stereo f32
            AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float"),
        )
        await stream.commit_audio()

    live_states = list(stream._resamplers.values())  # noqa: SLF001
    assert any(state.key.target_sample_type == "int" for state in live_states)
    resampled_states.clear()

    # Add a late-joining role with TransformerB — different TransformKey, triggers PCM catch-up
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)
    await _drain_catchup_tasks(stream)

    assert resampled_states, "catch-up should have quantized the cached float PCM"
    shared = [s for s in resampled_states if any(s is live for live in live_states)]
    assert not shared, f"catch-up fed {len(shared)} chunks through the live resampler cache"


async def test_replay_from_pcm_cache_overrides_established_resampler_skip() -> None:
    """Late join with an established resampler at the role's shape.

    A live role builds a resampler at 48k/16/2. When a second role joins with
    that same target shape, the established-resampler guard normally skips PCM
    replay (re-running the shared resampler would shift the live role's audio).
    Analysis-only roles opt in via `replay_from_pcm_cache()` so they get the
    buffered PCM immediately instead of waiting for the next live commit, which
    may sit far ahead behind a producer buffer.

    Asserts the flag is the only thing that flips the decision: same scenario,
    replay=True is fed cached audio; replay=False is not.
    """

    class TransformerA:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    group = _DummyGroup(clients=[])
    live_role = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=TransformerA(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([live_role]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=0)
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(MAIN_CHANNEL)

    for _ in range(4):
        stream.prepare_audio(
            bytes(9600),  # 25ms @ 48kHz stereo f32
            AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float"),
        )
        await stream.commit_audio()
        clock.advance_us(25_000)

    # Force the guarded branch: pretend a non-passthrough resampler already
    # exists at the joining role's target shape. Without the opt-out this
    # short-circuits PCM replay.
    stream._has_established_resampler_for = lambda *_a, **_k: True  # type: ignore[method-assign]  # noqa: SLF001

    # Analysis-only joiner (no transformer => distinct TransformKey from the
    # live role) that opts into PCM-cache replay.
    viz_role = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        replay_from_pcm_cache=True,
        required_lead_time_us=100_000,
    )
    group.clients.append(_DummyClient([viz_role]))
    stream.on_role_join(viz_role)

    for _ in range(50):
        if viz_role.received:
            break
        await asyncio.sleep(0.01)

    assert viz_role.received, "replay_from_pcm_cache role should receive buffered PCM on late join"

    # Control: same scenario, replay disabled => guard skips replay, no audio.
    class TransformerB(TransformerA):
        pass

    plain_role = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=TransformerB(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        replay_from_pcm_cache=False,
    )
    group.clients.append(_DummyClient([plain_role]))
    stream.on_role_join(plain_role)

    for _ in range(20):
        await asyncio.sleep(0.01)

    assert not plain_role.received, "replay-disabled role must not get historical replay"
    assert plain_role.started >= 1, "replay-disabled role should still be started for live audio"


def test_noop_resample_bypasses_graph_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resampling with identical source/target should skip graph construction."""
    build_calls = 0
    original_build = push_stream_module._build_resample_graph  # noqa: SLF001

    def _counting_build(**kwargs: Any) -> object:
        nonlocal build_calls
        build_calls += 1
        return original_build(**kwargs)

    monkeypatch.setattr(push_stream_module, "_build_resample_graph", _counting_build)

    source = AudioFormat(sample_rate=48_000, bit_depth=16, channels=2, sample_type="int")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=48_000,
        target_channels=2,
        target_bit_depth=16,
        target_sample_type="int",
    )
    state = push_stream_module._create_resampler_state(key, source, source)  # noqa: SLF001

    pcm_25ms = bytes(4800)  # 25ms @ 48kHz stereo s16
    result = push_stream_module._resample_pcm_standalone(  # noqa: SLF001
        state, pcm_25ms, source, 1_000_000
    )

    assert build_calls == 0, "No-op resample should not build a filter graph"
    assert result.pcm_data == pcm_25ms, "No-op resample should return input PCM unchanged"
    assert result.sample_count == 1200  # 48000 * 0.025
    assert result.output_start_ts == 1_000_000


def test_24bit_passthrough_expands_to_s32_and_marks_wire_conversion() -> None:
    """Packed s24 passthrough should still normalize to s32 for internal processing."""
    source = AudioFormat(sample_rate=48_000, bit_depth=24, channels=2, sample_type="int")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=48_000,
        target_channels=2,
        target_bit_depth=24,
        target_sample_type="int",
    )
    state = push_stream_module._create_resampler_state(key, source, source)  # noqa: SLF001

    packed_pcm = bytes([0x11, 0x21, 0x31, 0x12, 0x22, 0x32]) * 2
    result = push_stream_module._resample_pcm_standalone(  # noqa: SLF001
        state, packed_pcm, source, 1_000_000
    )

    assert state.is_passthrough
    assert result.pcm_data == _expand_packed_s24_to_s32(packed_pcm)
    assert result.sample_count == 2
    assert result.needs_s32_to_s24_conversion is True


def test_24bit_input_expands_to_s32_before_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packed s24 input must be expanded before writing into an s32 PyAV frame."""
    captured_input: bytes | None = None

    class _CapturingGraph:
        def push(self, frame: Any | None) -> None:
            nonlocal captured_input
            assert frame is not None
            captured_input = bytes(frame.planes[0])

        def pull(self) -> Any:
            raise EOFError

    def _build_capturing_graph(**_kwargs: Any) -> _CapturingGraph:
        return _CapturingGraph()

    monkeypatch.setattr(push_stream_module, "_build_resample_graph", _build_capturing_graph)

    source = AudioFormat(sample_rate=48_000, bit_depth=24, channels=2, sample_type="int")
    target = AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="int")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=48_000,
        target_channels=2,
        target_bit_depth=32,
        target_sample_type="int",
    )
    state = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001

    packed_pcm = bytes([0x11, 0x21, 0x31, 0x12, 0x22, 0x32]) * 2
    push_stream_module._resample_pcm_standalone(  # noqa: SLF001
        state, packed_pcm, source, 1_000_000
    )

    assert captured_input == _expand_packed_s24_to_s32(packed_pcm)


@pytest.mark.asyncio
async def test_encode_pcm_sequence_preserves_packed_s24_for_pcm_passthrough() -> None:
    """Raw PCM output should convert internal s32 back to packed s24 on the wire."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=group)
    encoder = PcmPassthrough(sample_rate=48_000, bit_depth=24, channels=2)
    req = AudioRequirements(
        sample_rate=48_000,
        bit_depth=24,
        channels=2,
        transformer=encoder,
        channel_id=MAIN_CHANNEL,
        frame_duration_us=25_000,
    )
    packed_pcm = _packed_s24_pcm_25ms()
    pcm_chunk = CachedPCMChunk(
        timestamp_us=1_000_000,
        duration_us=25_000,
        pcm_data=packed_pcm,
        sample_rate=48_000,
        bit_depth=24,
        channels=2,
    )

    encoded = await stream._encode_pcm_sequence(  # noqa: SLF001
        [pcm_chunk], encoder, req, MAIN_CHANNEL
    )

    assert len(encoded) == 1
    assert encoded[0].payload == packed_pcm


@pytest.mark.asyncio
async def test_encode_pcm_sequence_expands_s24_before_flac_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLAC encoding should receive AV-format s32 bytes for 24-bit PCM."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=group)
    encoder = FlacEncoder(sample_rate=48_000, bit_depth=24, channels=2)
    captured_chunk: bytes | None = None

    def _fake_ensure_initialized() -> None:
        encoder._initialized = True  # noqa: SLF001
        encoder._chunk_samples = 1200  # noqa: SLF001
        encoder._chunk_duration_us = 25_000  # noqa: SLF001
        encoder._frame_stride = 8  # noqa: SLF001
        encoder._av_format = "s32"  # noqa: SLF001
        encoder._av_layout = "stereo"  # noqa: SLF001

    def _capture_chunk(chunk_pcm: bytes) -> bytes:
        nonlocal captured_chunk
        captured_chunk = chunk_pcm
        return b"flac"

    monkeypatch.setattr(encoder, "_ensure_initialized", _fake_ensure_initialized)
    monkeypatch.setattr(encoder, "_encode_chunk", _capture_chunk)

    req = AudioRequirements(
        sample_rate=48_000,
        bit_depth=24,
        channels=2,
        transformer=encoder,
        channel_id=MAIN_CHANNEL,
        frame_duration_us=25_000,
    )
    packed_pcm = _packed_s24_pcm_25ms()
    pcm_chunk = CachedPCMChunk(
        timestamp_us=1_000_000,
        duration_us=25_000,
        pcm_data=packed_pcm,
        sample_rate=48_000,
        bit_depth=24,
        channels=2,
    )

    encoded = await stream._encode_pcm_sequence(  # noqa: SLF001
        [pcm_chunk], encoder, req, MAIN_CHANNEL
    )

    assert len(encoded) == 1
    assert encoded[0].payload == b"flac"
    assert captured_chunk == _expand_packed_s24_to_s32(packed_pcm)


@pytest.mark.asyncio
async def test_encode_pcm_sequence_encodes_deep_cache_on_worker_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deep PCM cache is encoded in slices on worker threads, without changing output."""
    worker_calls = _track_worker_calls(monkeypatch)

    async def _encode() -> list[CachedChunk]:
        stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=_DummyGroup(clients=[]))
        encoder = PcmPassthrough(sample_rate=48_000, bit_depth=16, channels=2)
        req = AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=encoder,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
        # 3 seconds of cached PCM in 100ms chunks, as the producer buffers it. The source
        # rate differs from the target so a resampler carries FIR state across the slices,
        # and the audio is a ramp rather than silence so any lost state changes the bytes.
        chunks = [
            CachedPCMChunk(
                timestamp_us=1_000_000 + index * 100_000,
                duration_us=100_000,
                pcm_data=bytes((index * 4410 + frame) % 251 for frame in range(4410 * 2 * 2)),
                sample_rate=44_100,
                bit_depth=16,
                channels=2,
            )
            for index in range(30)
        ]
        return await stream._encode_pcm_sequence(chunks, encoder, req, MAIN_CHANNEL)  # noqa: SLF001

    encoded = await _encode()
    sliced_calls = list(worker_calls)
    worker_calls.clear()
    monkeypatch.setattr(push_stream_module, "_PCM_SEQUENCE_SLICE_US", 10**12)
    on_loop_encoded = await _encode()

    assert worker_calls == []
    assert len(sliced_calls) >= 5
    assert set(sliced_calls) == {"_encode_pcm_slice"}
    assert encoded
    assert [(c.timestamp_us, c.duration_us, c.payload) for c in encoded] == [
        (c.timestamp_us, c.duration_us, c.payload) for c in on_loop_encoded
    ]


_HOLD_BACK_FRAMES = 480


class _HoldBackGraph:
    """Resample graph that always holds back the last `_HOLD_BACK_FRAMES` frames until EOF."""

    def __init__(self, graph: Any) -> None:
        self._graph = graph
        self._held = bytearray()
        self._frame_stride = 0
        self._template: tuple[str, str, int] | None = None
        self._eof = False

    def push(self, frame: Any | None) -> None:
        self._graph.push(frame)
        self._eof = frame is None
        for out in push_stream_module._drain_audio_graph(self._graph):  # noqa: SLF001
            self._frame_stride = out.format.bytes * len(out.layout.channels)
            self._template = (out.format.name, out.layout.name, out.sample_rate)
            self._held.extend(bytes(out.planes[0])[: out.samples * self._frame_stride])

    def pull(self) -> Any:
        if self._template is None:
            raise EOFError
        held_frames = len(self._held) // self._frame_stride
        release = held_frames if self._eof else held_frames - _HOLD_BACK_FRAMES
        if release <= 0:
            raise EOFError
        fmt, layout, rate = self._template
        frame = push_stream_module._get_av().AudioFrame(  # noqa: SLF001
            format=fmt, layout=layout, samples=release
        )
        frame.sample_rate = rate
        frame.planes[0].update(bytes(self._held[: release * self._frame_stride]))
        del self._held[: release * self._frame_stride]
        return frame


@pytest.fixture
def hold_back_resampler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every resample graph hold back its last `_HOLD_BACK_FRAMES` frames until EOF."""
    build = push_stream_module._build_resample_graph  # noqa: SLF001
    monkeypatch.setattr(
        push_stream_module,
        "_build_resample_graph",
        lambda **kwargs: _HoldBackGraph(build(**kwargs)),
    )


_RAMP_FRAMES = 1_200


def _ramp_pcm(index: int, bit_depth: int) -> bytes:
    """Return 25 ms of 48 kHz stereo PCM whose 16-bit value counts up across slices."""
    shift = bit_depth - 16
    width = bit_depth // 8
    return b"".join(
        ((value << shift) & ((1 << bit_depth) - 1)).to_bytes(width, "little") * 2
        for value in range(index * _RAMP_FRAMES, (index + 1) * _RAMP_FRAMES)
    )


def _ramp_values(payloads: list[bytes]) -> list[int]:
    """Return the left-channel samples of 16-bit stereo payloads."""
    data = b"".join(payloads)
    return [int.from_bytes(data[i : i + 2], "little") for i in range(0, len(data), 4)]


def test_trimmed_resampler_tail_ends_before_end_us() -> None:
    """A tail longer than the time left before `end_us` is cut, never rounded past it."""
    drained = push_stream_module._ResampledPCM(  # noqa: SLF001
        pcm_data=bytes(17 * 4),
        output_start_ts=349_604,
        sample_count=17,
        needs_s32_to_s24_conversion=False,
        sample_type="int",
    )

    # 350 us before end_us holds 16.8 frames at 48 kHz.
    tail = push_stream_module._trim_tail(drained, 4, 48_000, 349_954)  # noqa: SLF001

    assert tail is not None
    assert tail.output_start_ts + int(tail.sample_count * 1_000_000 / 48_000) <= 349_954


@pytest.mark.asyncio
@pytest.mark.usefixtures("hold_back_resampler")
async def test_source_format_change_keeps_old_resampler_tail() -> None:
    """Audio still held by the old source format's resampler plays before the new format."""
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group = _DummyGroup(clients=[])
    group.clients.append(_DummyClient([role]))
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)

    bit_depths = (32, 32, 24, 24)
    for index, bit_depth in enumerate(bit_depths):
        stream.prepare_audio(
            _ramp_pcm(index, bit_depth),
            AudioFormat(sample_rate=48_000, bit_depth=bit_depth, channels=2),
        )
        await stream.commit_audio()

    for prev, nxt in pairwise(role.received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us
    assert _ramp_values([chunk.data for chunk in role.received]) == list(
        range(len(bit_depths) * _RAMP_FRAMES - _HOLD_BACK_FRAMES)
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("hold_back_resampler")
async def test_format_change_during_source_change_does_not_recache_old_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A player format change while new audio resamples keeps the old key's cache evicted."""
    old_req = AudioRequirements(
        sample_rate=48_000,
        bit_depth=16,
        channels=2,
        transformer=None,
        channel_id=MAIN_CHANNEL,
        frame_duration_us=25_000,
    )
    role = _DummyRole(old_req)
    group = _DummyGroup(clients=[])
    group.clients.append(_DummyClient([role]))
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)

    stream.prepare_audio(
        _ramp_pcm(0, 32), AudioFormat(sample_rate=48_000, bit_depth=32, channels=2)
    )
    await stream.commit_audio()
    old_tkey = stream._build_transform_key(old_req, MAIN_CHANNEL, role)  # noqa: SLF001

    original_resample = stream._resample_for_roles  # noqa: SLF001

    async def resample_with_format_change(*args: Any, **kwargs: Any) -> Any:
        role._requirements = replace(old_req, sample_rate=44_100)  # noqa: SLF001
        stream.on_role_format_changed(role)
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_format_change)
    stream.prepare_audio(
        _ramp_pcm(1, 24), AudioFormat(sample_rate=48_000, bit_depth=24, channels=2)
    )
    await stream.commit_audio()

    assert not stream._role_chunk_cache.get(old_tkey)  # noqa: SLF001


@pytest.mark.asyncio
@pytest.mark.usefixtures("hold_back_resampler")
async def test_catchup_source_format_change_between_batches_keeps_old_resampler_tail() -> None:
    """A source format change between catch-up batches still encodes the old resampler's tail."""
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=_DummyGroup(clients=[]))
    req = AudioRequirements(
        sample_rate=48_000,
        bit_depth=16,
        channels=2,
        transformer=None,
        channel_id=MAIN_CHANNEL,
        frame_duration_us=25_000,
    )
    resamplers: dict[Any, Any] = {}
    quantizers: dict[Any, Any] = {}

    bit_depths = (32, 24)
    encoded: list[CachedChunk] = []
    for index, bit_depth in enumerate(bit_depths):
        chunk = CachedPCMChunk(
            timestamp_us=1_000_000 + index * 25_000,
            duration_us=25_000,
            pcm_data=_ramp_pcm(index, bit_depth),
            sample_rate=48_000,
            bit_depth=bit_depth,
            channels=2,
        )
        encoded += await stream._encode_pcm_sequence(  # noqa: SLF001
            [chunk], None, req, MAIN_CHANNEL, resamplers=resamplers, quantizers=quantizers
        )

    for prev, nxt in pairwise(encoded):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us
    assert _ramp_values([chunk.payload for chunk in encoded]) == list(
        range(len(bit_depths) * _RAMP_FRAMES - _HOLD_BACK_FRAMES)
    )


def test_soxr_fallback_caches_failure_per_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After soxr fails for a format combo, subsequent calls skip straight to swr."""
    # Force _supports_soxr_resampler to return True
    monkeypatch.setattr(push_stream_module, "_supports_soxr_resampler", lambda: True)

    # Replace with a fresh set so test mutations don't leak; monkeypatch restores on teardown
    monkeypatch.setattr(push_stream_module, "_soxr_failed_configs", set())

    av_mod = push_stream_module._get_av()  # noqa: SLF001
    OriginalGraph = av_mod.filter.Graph  # noqa: N806
    soxr_attempt_count = 0

    class _TrackingSoxrGraph:
        """Graph wrapper that fails on soxr and tracks attempts."""

        def __init__(self) -> None:
            self._real = OriginalGraph()

        def add_abuffer(self, **kwargs: Any) -> Any:
            return self._real.add_abuffer(**kwargs)

        def add(self, name: str, args: str = "") -> Any:
            nonlocal soxr_attempt_count
            if "soxr" in args:
                soxr_attempt_count += 1
                raise OSError("simulated soxr failure")
            return self._real.add(name, args)

        def link_nodes(self, *nodes: Any) -> Any:
            return self._real.link_nodes(*nodes)

    monkeypatch.setattr(av_mod.filter, "Graph", _TrackingSoxrGraph)

    # First call: soxr fails, falls back to swr
    push_stream_module._build_resample_graph(  # noqa: SLF001
        source_av_format="s16",
        source_layout="stereo",
        source_sample_rate=44_100,
        target_av_format="s16",
        target_layout="stereo",
        target_sample_rate=48_000,
    )
    first_soxr_attempts = soxr_attempt_count

    # Second call with same format: should skip soxr entirely
    push_stream_module._build_resample_graph(  # noqa: SLF001
        source_av_format="s16",
        source_layout="stereo",
        source_sample_rate=44_100,
        target_av_format="s16",
        target_layout="stereo",
        target_sample_rate=48_000,
    )

    assert first_soxr_attempts == 1, "First call should attempt soxr once"
    assert soxr_attempt_count == 1, (
        f"Second call should skip soxr (cached failure), but got {soxr_attempt_count} attempts"
    )


# ---------------------------------------------------------------------------
# Output delay send-ahead budget tests
# ---------------------------------------------------------------------------

_OUTPUT_DELAY_US = 5_000_000  # 5 s


def _make_role(
    *,
    output_delay_us: int = 0,
    required_lead_time_us: int = DEFAULT_INITIAL_DELAY_US,
    min_buffer_us: int = 0,
    channel_id: UUID = MAIN_CHANNEL,
) -> _DummyRole:
    return _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=None,
            channel_id=channel_id,
            frame_duration_us=25_000,
        ),
        output_delay_us=output_delay_us,
        required_lead_time_us=required_lead_time_us,
        min_buffer_us=min_buffer_us,
    )


@pytest.mark.asyncio
async def test_commit_audio_bootstrap_includes_output_delay() -> None:
    """First commit with a large-delay player pushes timeline forward."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(output_delay_us=_OUTPUT_DELAY_US)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start >= clock.now_us() + DEFAULT_INITIAL_DELAY_US + _OUTPUT_DELAY_US


@pytest.mark.asyncio
async def test_stream_start_waits_for_no_state_while_a_member_plays() -> None:
    """A member still awaiting its first client/state does not hold a group that can play."""
    group = _DummyGroup(clients=[])
    playing = _make_role()
    awaiting = _DummyClient([_make_role()])
    awaiting.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    group.clients.extend([_DummyClient([playing]), awaiting])
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))

    async with asyncio.timeout(1):
        await stream.commit_audio()

    assert playing.received


def _disconnected_member() -> _DummyClient:
    member = _DummyClient([_make_role()])
    member.is_connected = False
    member.connection = None  # type: ignore[assignment]
    member.has_warm_disconnected_roles = True
    return member


def _unavailable_member() -> _DummyClient:
    member = _DummyClient([_make_role()])
    member.available = False
    return member


def _visualizer_member() -> _DummyClient:
    role = _make_role()
    role.role_family = "visualizer"
    return _DummyClient([role])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_member", [_disconnected_member, _unavailable_member, _visualizer_member]
)
async def test_stream_start_waits_while_no_available_player_streams(
    make_member: Callable[[], _DummyClient],
) -> None:
    """A member that plays no audio now does not start the stream without the syncing player."""
    group = _DummyGroup(clients=[])
    member = make_member()
    syncing_role = _make_role(min_buffer_us=2_000_000)
    syncing = _DummyClient([syncing_role])
    syncing.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    group.clients.extend([member, syncing])
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    commit = asyncio.create_task(stream.commit_audio())
    await asyncio.sleep(0.05)

    syncing.awaits_role_state = lambda _family: False  # type: ignore[method-assign]
    stream.on_role_join(syncing_role)  # type: ignore[arg-type]
    start_us = await commit

    assert syncing_role.received[0].timestamp_us == start_us


@pytest.mark.asyncio
async def test_stream_start_stops_waiting_for_a_state_that_never_comes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The start goes ahead after the wait limit and keeps the silent role held."""
    monkeypatch.setattr(push_stream_module, "_FIRST_CLIENT_STATE_WAIT_S", 0.01)
    group = _DummyGroup(clients=[])
    silent_role = _make_role()
    silent = _DummyClient([silent_role])
    silent.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    group.clients.append(silent)
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)  # type: ignore[arg-type]
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))

    async with asyncio.timeout(1):
        await stream.commit_audio()

    assert silent_role.received == []


@pytest.mark.asyncio
async def test_live_stream_start_does_not_wait_for_client_state() -> None:
    """A live source starts at once, since a wait would stay as latency."""
    group = _DummyGroup(clients=[])
    syncing = _DummyClient([_make_role()])
    syncing.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    group.clients.append(syncing)
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)  # type: ignore[arg-type]
    stream.set_live_source(True)
    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))

    async with asyncio.timeout(1):
        await stream.commit_audio()


@pytest.mark.asyncio
async def test_stream_start_with_a_fixed_historical_start_does_not_wait() -> None:
    """Historical audio given a start time keeps it instead of waiting for client/state."""
    group = _DummyGroup(clients=[])
    syncing = _DummyClient([_make_role()])
    syncing.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    group.clients.append(syncing)
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)  # type: ignore[arg-type]
    audio_format = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_historical_audio(bytes(4800), audio_format, start_time_us=500_000)

    async with asyncio.timeout(1):
        await stream.commit_audio()


@pytest.mark.asyncio
async def test_mixed_delay_timeline_uses_largest_output_delay() -> None:
    """With 0 ms and 5 s delay players, timeline anchored for the largest."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role_fast = _make_role(output_delay_us=0)
    role_slow = _make_role(output_delay_us=_OUTPUT_DELAY_US)
    group.clients.extend([_DummyClient([role_fast]), _DummyClient([role_slow])])

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start >= clock.now_us() + DEFAULT_INITIAL_DELAY_US + _OUTPUT_DELAY_US


@pytest.mark.asyncio
async def test_commit_audio_uses_reported_lead_time() -> None:
    """A player reporting a low lead time starts ahead by exactly that lead."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=50_000, min_buffer_us=0, output_delay_us=0)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start == clock.now_us() + 50_000


@pytest.mark.asyncio
async def test_commit_audio_min_buffer_floors_send_ahead() -> None:
    """Live streams: when min_buffer exceeds lead time, the floor follows min_buffer."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=50_000, min_buffer_us=2_000_000, output_delay_us=0)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.set_live_source(is_live=True)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start == clock.now_us() + 2_000_000


@pytest.mark.asyncio
async def test_live_stream_with_zero_min_buffer_schedules_ahead_of_play_time() -> None:
    """A live player reporting min_buffer 0 still gets audio before its play time."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(min_buffer_us=0, output_delay_us=500_000)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.set_live_source(is_live=True)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start - role.get_output_delay_us() > clock.now_us()


@pytest.mark.asyncio
async def test_buffered_stream_with_zero_lead_schedules_ahead_of_play_time() -> None:
    """A buffered player reporting no min_buffer or lead still gets audio before its play time."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=0, min_buffer_us=0, output_delay_us=500_000)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start - role.get_output_delay_us() > clock.now_us()


@pytest.mark.asyncio
async def test_buffered_source_floors_at_min_buffer_at_startup() -> None:
    """Buffered streams floor startup at min_buffer + static (spec 8181237)."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=0, min_buffer_us=15_000_000, output_delay_us=0)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.set_live_source(is_live=False)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    # Buffered floor = max(min_buffer=15s, lead=0) + static(0) = 15s.
    assert play_start == clock.now_us() + 15_000_000


@pytest.mark.asyncio
async def test_explicit_play_start_us_overrides_stale_channel_timing() -> None:
    """Explicit play_start_us is authoritative across mode switches."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=0, min_buffer_us=0, output_delay_us=0)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    # First commit anchors the channel at an explicit start far ahead of "now".
    first_play_start_us = 10_000_000
    stream.prepare_audio(bytes(4800), fmt)
    returned_first = await stream.commit_audio(play_start_us=first_play_start_us)
    assert returned_first == first_play_start_us

    # Subsequent commit with a different play_start_us must overwrite the
    # advanced channel timing, not be ignored because the channel already exists.
    second_play_start_us = 20_000_000
    stream.prepare_audio(bytes(4800), fmt)
    returned_second = await stream.commit_audio(play_start_us=second_play_start_us)
    assert returned_second == second_play_start_us

    # The channel timing now reflects the second play_start_us plus its chunk
    # duration (25ms @ 48kHz stereo s16 = 25_000us), not first + 2 * duration.
    expected_after_advance = second_play_start_us + 25_000
    assert stream._channel_timing[MAIN_CHANNEL] == expected_after_advance  # noqa: SLF001


def _indexed_pcm(first_index: int, frames: int) -> bytes:
    """Return s16 stereo PCM whose left sample holds each frame's index."""
    return b"".join(
        (first_index + i).to_bytes(2, "little", signed=True) + bytes(2) for i in range(frames)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_first_index", "second_frames", "second_start_us", "expected_indices"),
    [
        pytest.param(960, 960, 10_020_000 - 1, [*range(1920)], id="within_tolerance_continues"),
        # 5 ms early = 240 consumed frames; the rest of the chunk is kept.
        pytest.param(
            960, 960, 10_015_000, [*range(960), *range(1200, 1920)], id="overlap_skips_head"
        ),
        pytest.param(960, 960, 10_000_000, [*range(960)], id="fully_consumed_dropped"),
        # A re-pushed chunk shorter than the jump tolerance is still consumed, not jitter.
        pytest.param(936, 24, 10_019_500, [*range(960)], id="short_consumed_not_duplicated"),
        # 19.5 ms early: the 24 tail frames past the cursor are new audio and are kept.
        pytest.param(960, 960, 10_000_500, [*range(960), *range(1896, 1920)], id="short_tail_kept"),
    ],
)
async def test_explicit_commit_overlapping_cursor(
    second_first_index: int, second_frames: int, second_start_us: int, expected_indices: list[int]
) -> None:
    """An explicit start before the cursor only drops audio that was already consumed."""
    group = _DummyGroup(clients=[])
    role = _make_role(required_lead_time_us=0, min_buffer_us=0, output_delay_us=0)
    group.clients.append(_DummyClient([role]))
    stream = PushStream(
        loop=asyncio.get_running_loop(), clock=ManualClock(now_us_value=1_000_000), group=group
    )
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)

    for first_index, frames, start_us in (
        (0, 960, 10_000_000),
        (second_first_index, second_frames, second_start_us),
    ):
        stream.prepare_audio(_indexed_pcm(first_index, frames), fmt)
        await stream.commit_audio(play_start_us=start_us)
    stream.stop()

    received = sorted(role.received, key=lambda c: c.timestamp_us)
    data = b"".join(c.data for c in received)
    indices = [
        int.from_bytes(data[i : i + 2], "little", signed=True) for i in range(0, len(data), 4)
    ]
    assert indices == expected_indices
    for prev, nxt in pairwise(received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us


@pytest.mark.asyncio
async def test_catchup_trims_overlapping_cached_chunk() -> None:
    """A late joiner replays only the unconsumed part of a cached chunk that overlaps."""

    class PassTransformer:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, dur)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    group = _DummyGroup(clients=[])
    group.clients.append(
        _DummyClient([_make_role(required_lead_time_us=0, min_buffer_us=0, output_delay_us=0)])
    )
    stream = PushStream(
        loop=asyncio.get_running_loop(), clock=ManualClock(now_us_value=1_000_000), group=group
    )
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    # The second chunk starts 5 ms (240 frames) before the first one ends.
    for first_index, start_us in ((0, 10_000_000), (960, 10_015_000)):
        stream.prepare_audio(_indexed_pcm(first_index, 960), fmt)
        await stream.commit_audio(play_start_us=start_us)

    joiner = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=PassTransformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        replay_from_pcm_cache=True,
        required_lead_time_us=0,
    )
    group.clients.append(_DummyClient([joiner]))
    stream.on_role_join(joiner)
    await _drain_catchup_tasks(stream)
    stream.stop()

    data = b"".join(c.data for c in sorted(joiner.received, key=lambda c: c.timestamp_us))
    indices = [
        int.from_bytes(data[i : i + 2], "little", signed=True) for i in range(0, len(data), 4)
    ]
    assert indices == [*range(960), *range(1200, 1920)]


@pytest.mark.asyncio
async def test_send_ahead_uses_largest_member_budget() -> None:
    """Live grouped players use a common floor: max(lead, min_buffer) + static across members."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role_low = _make_role(required_lead_time_us=100_000, min_buffer_us=0, output_delay_us=0)
    role_high = _make_role(
        required_lead_time_us=0, min_buffer_us=1_500_000, output_delay_us=200_000
    )
    group.clients.extend([_DummyClient([role_low]), _DummyClient([role_high])])

    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.set_live_source(is_live=True)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    # role_high dominates: max(0, 1_500_000) + 200_000 = 1_700_000.
    assert play_start == clock.now_us() + 1_700_000


@pytest.mark.asyncio
async def test_sleep_to_limit_buffer_accounts_for_output_delay() -> None:
    """Buffer throttle allows extra lead equal to the largest output delay."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(output_delay_us=_OUTPUT_DELAY_US)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    # Timeline 5.25 s ahead — exactly DEFAULT + output_delay
    stream._channel_timing[MAIN_CHANNEL] = (  # noqa: SLF001
        clock.now_us() + DEFAULT_INITIAL_DELAY_US + _OUTPUT_DELAY_US
    )

    # With a 500 ms base buffer, effective limit = 500 ms + 5 s = 5.5 s.
    # ahead_us = 5.25 s < 5.5 s → no sleep.
    await stream.sleep_to_limit_buffer(max_buffer_us=500_000)
    # Test passes by returning immediately (no hang).


@pytest.mark.asyncio
async def test_steady_commit_reads_role_requirements_a_bounded_number_of_times() -> None:
    """A commit and its buffer limit check read a role's requirements at most 5 times."""
    group = _DummyGroup(clients=[])
    role = _make_role()
    group.clients.append(_DummyClient([role]))
    stream = PushStream(loop=asyncio.get_running_loop(), clock=ManualClock(), group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()

    reads = 0
    get_audio_requirements = role.get_audio_requirements

    def counting_get_audio_requirements() -> AudioRequirements | None:
        nonlocal reads
        reads += 1
        return get_audio_requirements()

    role.get_audio_requirements = counting_get_audio_requirements  # type: ignore[method-assign]
    stream.prepare_audio(bytes(4800), fmt)
    await stream.commit_audio()
    await stream.sleep_to_limit_buffer(max_buffer_us=30_000_000)

    assert len(role.received) == 2
    assert reads <= 5


@pytest.mark.asyncio
async def test_historical_stale_filter_includes_output_delay() -> None:
    """Historical chunk between DEFAULT and DEFAULT+output_delay is filtered."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    channel = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
    group = _DummyGroup(clients=[])
    role = _make_role(output_delay_us=_OUTPUT_DELAY_US, channel_id=channel)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    # Place chunk just above the old threshold (now + DEFAULT = 1_250_000) but well
    # below the new threshold (now + DEFAULT + 5s = 6_250_000).  Without the fix
    # this chunk would have been delivered; with the fix it is correctly filtered.
    start_us = clock.now_us() + DEFAULT_INITIAL_DELAY_US + 100_000  # now + 350 ms
    stream.prepare_historical_audio(bytes(4800), fmt, channel_id=channel, start_time_us=start_us)
    await stream.commit_audio()

    assert not role.received
    # Channel timing still advanced (continuity preserved)
    assert channel in stream._channel_timing  # noqa: SLF001


@pytest.mark.asyncio
async def test_zero_delay_regression_commit_audio_unchanged() -> None:
    """With all delays at 0, commit_audio behaves identically to before."""
    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=1_000_000)
    group = _DummyGroup(clients=[])
    role = _make_role(output_delay_us=0)
    group.clients.append(_DummyClient([role]))

    stream = PushStream(loop=loop, clock=clock, group=group)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(bytes(4800), fmt)
    play_start = await stream.commit_audio()

    assert play_start == clock.now_us() + DEFAULT_INITIAL_DELAY_US


# ---------------------------------------------------------------------------
# Regression tests for the resampler timestamp-drift bug.
# ---------------------------------------------------------------------------
#
# `_resample_pcm_standalone` advances `pending_timestamp_us` per call by
# `int(output_samples * 1_000_000 / target_sample_rate)`. When the divisor
# does not divide cleanly (e.g. 44.1kHz with 1102 samples = 24988.66µs), the
# `int(...)` truncation accumulates per-call drift. Combined with the matching
# bug in `PcmPassthrough`, this produced the cliff at the 500ms transformer
# drift threshold in `_encode_for_transform_key`.
#
# The fix uses an integer residue accumulator on `_ResamplerState` so cumulative
# pending exactly matches `total_output_samples * 1_000_000 // target_rate`.


def _make_resampler_state_passthrough(
    *, sample_rate: int, bit_depth: int = 16, channels: int = 2
) -> push_stream_module._ResamplerState:  # type: ignore[name-defined]
    """Build a passthrough resampler state at the given target rate."""
    fmt = AudioFormat(
        sample_rate=sample_rate, bit_depth=bit_depth, channels=channels, sample_type="int"
    )
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=fmt,
        target_sample_rate=sample_rate,
        target_channels=channels,
        target_bit_depth=bit_depth,
        target_sample_type="int",
    )
    return push_stream_module._create_resampler_state(key, fmt, fmt)  # noqa: SLF001


def test_resampler_passthrough_44100_no_drift_per_call() -> None:
    """Passthrough @ 44.1k with 1102 samples advances pending by 24988µs (not 24988.66)."""
    state = _make_resampler_state_passthrough(sample_rate=44100)
    fmt = AudioFormat(sample_rate=44100, bit_depth=16, channels=2, sample_type="int")
    pcm = bytes(1102 * 4)  # 1102 stereo s16 samples
    result = push_stream_module._resample_pcm_standalone(state, pcm, fmt, 0)  # noqa: SLF001
    assert result.output_start_ts == 0
    assert state.pending_timestamp_us == 24988  # int(1102 * 1e6 / 44100)


def test_resampler_passthrough_44100_no_cumulative_drift() -> None:
    """After 10k passthrough calls @ 44.1k, pending == sample-derived elapsed time exactly."""
    state = _make_resampler_state_passthrough(sample_rate=44100)
    fmt = AudioFormat(sample_rate=44100, bit_depth=16, channels=2, sample_type="int")
    pcm_one_chunk = bytes(1102 * 4)
    n_calls = 10_000
    # Each call advances input_ts by exactly 1102 samples worth of µs (using
    # rational arithmetic on the input side too).
    input_residue = 0
    input_ts = 0
    for _ in range(n_calls):
        push_stream_module._resample_pcm_standalone(  # noqa: SLF001
            state, pcm_one_chunk, fmt, input_ts
        )
        input_residue += 1102 * 1_000_000
        delta, input_residue = divmod(input_residue, 44100)
        input_ts += delta

    # Cumulative pending must equal n_calls * 1102 * 1_000_000 // 44100 exactly.
    expected = n_calls * 1102 * 1_000_000 // 44100
    actual = state.pending_timestamp_us
    assert actual is not None
    assert actual == expected, (
        f"resampler accumulated {actual - expected}µs of "
        f"drift over {n_calls} calls — regression of the per-call truncation bug"
    )


def test_resampler_passthrough_jump_clears_residue() -> None:
    """Resampler jump path (input jump over the tolerance) must reset residue."""
    state = _make_resampler_state_passthrough(sample_rate=44100)
    fmt = AudioFormat(sample_rate=44100, bit_depth=16, channels=2, sample_type="int")
    pcm = bytes(1102 * 4)
    # Prime with a few calls so residue accumulates
    for i in range(5):
        push_stream_module._resample_pcm_standalone(state, pcm, fmt, i * 24988)  # noqa: SLF001
    # Now jump input forward by 5 seconds, way beyond the jump tolerance
    new_input_ts = 10_000_000
    push_stream_module._resample_pcm_standalone(state, pcm, fmt, new_input_ts)  # noqa: SLF001
    # After the rebase + one fresh call: pending should be new_input_ts + 24988
    # (one chunk's worth from the fresh anchor, with residue having been reset to 0)
    assert state.pending_timestamp_us == new_input_ts + 24988
    # And the residue carried into the next call should reflect ONE call worth
    # (i.e. residue == 1102 * 1_000_000 % 44100 = 14800)
    assert state.pending_ts_residue == 1102 * 1_000_000 % 44100


@pytest.mark.parametrize(("source_rate", "target_rate"), [(48_000, 44_100), (44_100, 48_000)])
def test_resampler_jumps_keep_output_on_the_input_timeline(
    source_rate: int, target_rate: int
) -> None:
    """Repeated input jumps must not drift the output cursor away from the input cursor."""
    source = AudioFormat(sample_rate=source_rate, bit_depth=16, channels=2)
    target = AudioFormat(sample_rate=target_rate, bit_depth=16, channels=2)
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=target_rate,
        target_channels=2,
        target_bit_depth=16,
        target_sample_type="int",
    )
    contiguous = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001
    jumped = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001
    pcm = bytes(source_rate // 40 * 4)
    contiguous_ts = jumped_ts = 0
    for _ in range(500):
        push_stream_module._resample_pcm_standalone(contiguous, pcm, source, contiguous_ts)  # noqa: SLF001
        push_stream_module._resample_pcm_standalone(jumped, pcm, source, jumped_ts)  # noqa: SLF001
        assert contiguous.pending_input_timestamp_us is not None
        assert jumped.pending_input_timestamp_us is not None
        contiguous_ts = contiguous.pending_input_timestamp_us
        jumped_ts = jumped.pending_input_timestamp_us + 2_000

    assert contiguous.pending_timestamp_us is not None
    assert jumped.pending_timestamp_us is not None
    contiguous_lag_us = contiguous.pending_input_timestamp_us - contiguous.pending_timestamp_us
    jumped_lag_us = jumped.pending_input_timestamp_us - jumped.pending_timestamp_us
    assert abs(jumped_lag_us - contiguous_lag_us) <= 2, (
        f"output lags the input by {jumped_lag_us}us after 499 jumps, {contiguous_lag_us}us without"
    )


def test_resampler_passthrough_48000_zero_drift() -> None:
    """At 48kHz/25ms (clean rate), drift is zero with old or new code — sanity check."""
    state = _make_resampler_state_passthrough(sample_rate=48000)
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2, sample_type="int")
    pcm = bytes(1200 * 4)
    push_stream_module._resample_pcm_standalone(state, pcm, fmt, 0)  # noqa: SLF001
    assert state.pending_timestamp_us == 25_000


def test_resampler_passthrough_initial_state_has_zero_residue() -> None:
    """Freshly created _ResamplerState starts with residue=0."""
    state = _make_resampler_state_passthrough(sample_rate=44100)
    assert state.pending_ts_residue == 0
    assert state.pending_timestamp_us is None


def test_resampler_graph_path_44100_no_cumulative_drift() -> None:
    """48k→44.1k resample via the actual PyAV graph path — the path that triggered the bug."""
    source = AudioFormat(sample_rate=48_000, bit_depth=16, channels=2, sample_type="int")
    target = AudioFormat(sample_rate=44_100, bit_depth=16, channels=2, sample_type="int")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=44_100,
        target_channels=2,
        target_bit_depth=16,
        target_sample_type="int",
    )
    state = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001
    assert not state.is_passthrough  # exercising the graph path

    # Push N calls of 25ms @ 48k = 1200 input samples each
    n_calls = 1000
    input_pcm = bytes(1200 * 4)
    input_residue = 0
    input_ts = 0
    total_output_samples = 0
    last_pending = 0
    for _ in range(n_calls):
        result = push_stream_module._resample_pcm_standalone(  # noqa: SLF001
            state, input_pcm, source, input_ts
        )
        total_output_samples += result.sample_count
        last_pending = state.pending_timestamp_us or 0
        input_residue += 1200 * 1_000_000
        delta, input_residue = divmod(input_residue, 48_000)
        input_ts += delta

    # Cumulative pending must exactly equal total_output_samples * 1e6 // 44100.
    # The graph may produce a slightly variable sample count per call due to
    # FFmpeg's filter buffering, but cumulative is what must be drift-free.
    expected = total_output_samples * 1_000_000 // 44_100
    drift = last_pending - expected
    assert drift == 0, (
        f"graph-path resampler drifted {drift}µs over {n_calls} calls "
        f"({total_output_samples} output samples) — regression of the per-call "
        f"truncation bug at push_stream.py:574"
    )


def test_resampler_pending_input_ts_has_zero_cumulative_drift_at_44100_source() -> None:
    """`pending_input_timestamp_us` must be drift-free for non-clean source rates.

    Plain `int(samples * 1e6 / source_rate)` truncation accumulates per-call error
    at rates that don't divide 1e6 evenly (e.g. 44.1k). Left unchecked, the
    input-side cursor would eventually lag the true input timeline past the
    jump tolerance and cause a spurious cursor jump. The divmod residue
    accumulator must match `total_samples * 1e6 // source_sample_rate` exactly.
    """
    source = AudioFormat(sample_rate=44_100, bit_depth=16, channels=2, sample_type="int")
    target = AudioFormat(sample_rate=44_100, bit_depth=16, channels=2, sample_type="int")
    key = push_stream_module._ResamplerKey(  # noqa: SLF001
        channel_id=MAIN_CHANNEL,
        source_format=source,
        target_sample_rate=44_100,
        target_channels=2,
        target_bit_depth=16,
        target_sample_type="int",
    )
    state = push_stream_module._create_resampler_state(key, source, target)  # noqa: SLF001
    assert state.pending_input_ts_residue == 0

    # 25 ms @ 44.1k = 1102 samples → 24988.66µs actual, rounds to 24988µs.
    # Plain `int(...)` would drop 0.66µs per call. Over 40_800 calls (17 min)
    # the old code would accumulate ~27 ms of input-side lag — enough to cross
    # the jump tolerance spuriously.
    samples_per_call = 1102
    input_pcm = bytes(samples_per_call * 4)
    n_calls = 40_800
    # The caller's `input_timestamp_us` advances along the true input timeline,
    # which is itself drift-free (we use the same divmod pattern here).
    external_residue = 0
    external_ts = 0
    for _ in range(n_calls):
        push_stream_module._resample_pcm_standalone(  # noqa: SLF001
            state, input_pcm, source, external_ts
        )
        external_residue += samples_per_call * 1_000_000
        delta, external_residue = divmod(external_residue, 44_100)
        external_ts += delta

    expected = n_calls * samples_per_call * 1_000_000 // 44_100
    actual = state.pending_input_timestamp_us
    drift = (actual or 0) - expected
    assert drift == 0, (
        f"pending_input_timestamp_us drifted {drift}µs over {n_calls} calls — "
        "regression of the input-side residue accumulator. This would eventually "
        "cross the jump tolerance and trigger a spurious cursor jump."
    )


def test_advance_channel_timing_is_drift_free() -> None:
    """Cumulative `_channel_timing` advance must equal `total_samples * 1e6 // rate`."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=group)
    channel_id = MAIN_CHANNEL
    stream._channel_timing[channel_id] = 0  # noqa: SLF001

    # 1024 samples @ 44.1k ≈ 23219.95µs; lossy int(...) drops ≈0.95µs/chunk.
    samples_per_chunk = 1024
    sample_rate = 44_100
    n_chunks = 1_000
    total_added = 0
    for _ in range(n_chunks):
        total_added += stream._advance_channel_timing(  # noqa: SLF001
            channel_id, samples_per_chunk, sample_rate
        )

    expected = n_chunks * samples_per_chunk * 1_000_000 // sample_rate
    assert stream._channel_timing[channel_id] == expected  # noqa: SLF001
    assert total_added == expected
    lossy = n_chunks * (samples_per_chunk * 1_000_000 // sample_rate)
    assert expected - lossy >= 1, "test rate must produce observable drift"


@pytest.mark.asyncio
async def test_commit_audio_advances_channel_timing_drift_free(mock_loop: Any) -> None:
    """End-to-end: residue accumulator must carry truncation across `commit_audio` calls."""
    group = _DummyGroup(clients=[])
    _client, _conn = _make_connected_player(mock_loop, group, "p1")

    clock = LoopClock(mock_loop)
    stream = PushStream(loop=mock_loop, clock=clock, group=group)

    samples_per_chunk = 1024
    sample_rate = 44_100
    pcm = bytes(samples_per_chunk * 4)
    fmt = AudioFormat(sample_rate=sample_rate, bit_depth=16, channels=2)

    n_commits = 100
    timings: list[int] = []
    for _ in range(n_commits):
        stream.prepare_audio(pcm, fmt)
        await stream.commit_audio()
        timings.append(stream._channel_timing[MAIN_CHANNEL])  # noqa: SLF001

    # Initial timing depends on wall clock (set by _resolve_channel_play_start);
    # subtract the post-first-commit baseline to isolate the residue invariant.
    elapsed = timings[-1] - timings[0]
    total_after_n = (n_commits * samples_per_chunk * 1_000_000) // sample_rate
    total_after_1 = (samples_per_chunk * 1_000_000) // sample_rate
    expected = total_after_n - total_after_1
    assert elapsed == expected, (
        f"channel timing drifted: got {elapsed}µs, expected {expected}µs over "
        f"{n_commits - 1} subsequent commits"
    )
    lossy = (n_commits - 1) * total_after_1
    assert expected - lossy >= 1


def test_advance_channel_timing_resets_residue_on_rate_change() -> None:
    """Residue is modulo the previous rate; switching rates must reset it."""
    group = _DummyGroup(clients=[])
    stream = PushStream(loop=MagicMock(), clock=ManualClock(), group=group)
    channel_id = MAIN_CHANNEL
    stream._channel_timing[channel_id] = 0  # noqa: SLF001

    # 1024 samples @ 44100 leaves a non-zero residue (42100, modulo 44100).
    delta1 = stream._advance_channel_timing(channel_id, 1024, 44_100)  # noqa: SLF001
    assert delta1 == 1024 * 1_000_000 // 44_100  # 23219

    # Switching to 48000 must not carry the 44100-modulus residue into the new
    # divmod, otherwise delta would be 21334 instead of 21333.
    delta2 = stream._advance_channel_timing(channel_id, 1024, 48_000)  # noqa: SLF001
    assert delta2 == 1024 * 1_000_000 // 48_000, (
        f"residue from prior rate bled into new-rate computation: "
        f"got {delta2}µs, expected {1024 * 1_000_000 // 48_000}µs"
    )


@pytest.mark.asyncio
async def test_catchup_drain_advances_encoder_pending_to_live_tip() -> None:
    """Drained FIR tail must advance encoder.pending_timestamp_us to the live tip.

    Without draining, the resampler's FIR holds samples past the catchup tail and
    `encoder.pending_timestamp_us` stays behind the live timeline. The next live
    commit then back-shifts its first chunk via `candidate_base` in
    `_encode_for_transform_key`, putting the joiner ahead of peers.
    """

    class Transformer:
        def __init__(self) -> None:
            self.pending_timestamp_us: int | None = None
            self._buffer = bytearray()
            self._frame_size = 25 * 44_100 * 2 * 2 // 1000  # 25ms @ 44.1kHz stereo s16

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, ts: int, _dur: int) -> list[tuple[bytes, int]]:
            if self.pending_timestamp_us is None:
                self.pending_timestamp_us = ts
            self._buffer.extend(pcm)
            frames: list[tuple[bytes, int]] = []
            while len(self._buffer) >= self._frame_size:
                frames.append((bytes(self._buffer[: self._frame_size]), 25_000))
                del self._buffer[: self._frame_size]
                if self.pending_timestamp_us is not None:
                    self.pending_timestamp_us += 25_000
            return frames

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            self._buffer.clear()
            self.pending_timestamp_us = None

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=48_000,
            bit_depth=16,
            channels=2,
            transformer=Transformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=0)
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(MAIN_CHANNEL)

    for _ in range(8):
        stream.prepare_audio(
            bytes(19_200),  # 100ms @ 48kHz stereo f32
            AudioFormat(sample_rate=48_000, bit_depth=32, channels=2, sample_type="float"),
        )
        await stream.commit_audio()
        clock.advance_us(100_000)

    joining_transformer = Transformer()
    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=44_100,  # rate change forces a real soxr/swr FIR
            bit_depth=16,
            channels=2,
            transformer=joining_transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        required_lead_time_us=100_000,
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)

    for _ in range(50):
        if role2.received:
            break
        await asyncio.sleep(0.01)

    assert role2.received, "catchup produced no chunks"
    catchup_last_end_us = role2.received[-1].timestamp_us + role2.received[-1].duration_us
    channel_tip_us = stream._channel_timing[MAIN_CHANNEL]  # noqa: SLF001
    # Without drain the gap is roughly one FIR group delay (a few ms with swr,
    # ~20 ms with libsoxr at precision=30). With drain it should land within one
    # encoder frame_dur of the live tip.
    gap_us = channel_tip_us - catchup_last_end_us
    assert 0 <= gap_us <= 25_000, (
        f"catchup tail too far behind live tip after drain: "
        f"channel_tip={channel_tip_us}, catchup_last_end={catchup_last_end_us}, "
        f"gap={gap_us}µs"
    )


@pytest.mark.asyncio
async def test_catchup_mid_pass_format_change_keeps_chunks_ordered() -> None:
    """Source-format change mid-catchup must flush the prior resampler in place.

    The PCM cache can hold chunks from multiple source formats (e.g. a sample-rate
    change earlier in the stream). With end-of-pass-only draining, the prior
    resampler's FIR tail would be appended after the new resampler's chunks,
    producing out-of-order timestamps. Flushing on key switch keeps output ordered.
    """

    class Transformer:
        pending_timestamp_us: int | None = None

        @property
        def frame_duration_us(self) -> int:
            return 25_000

        @property
        def lookahead_us(self) -> int:
            return 0

        def process(self, pcm: bytes, _ts: int, _dur: int) -> list[tuple[bytes, int]]:
            return [(pcm, 25_000)]

        def flush(self) -> list[tuple[bytes, int]]:
            return []

        def get_header(self) -> bytes | None:
            return None

        def reset(self) -> None:
            return

    group = _DummyGroup(clients=[])
    role1 = _DummyRole(
        AudioRequirements(
            sample_rate=44_100,
            bit_depth=16,
            channels=2,
            transformer=Transformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role1]))

    loop = asyncio.get_running_loop()
    clock = ManualClock(now_us_value=0)
    stream = PushStream(loop=loop, clock=clock, group=group)
    stream.enable_pcm_cache_for_channel(MAIN_CHANNEL)

    # Two batches of 48k float, then 44.1k float, then back to 48k float — the
    # PCM cache will end up with mixed source formats requiring two distinct
    # resampler keys during catchup.
    formats = [
        (48_000, 4),
        (44_100, 4),
        (48_000, 4),
    ]
    for sample_rate, count in formats:
        # 100 ms of stereo float32 at the chosen rate.
        chunk_bytes = bytes(sample_rate * 2 * 4 // 10)
        for _ in range(count):
            stream.prepare_audio(
                chunk_bytes,
                AudioFormat(sample_rate=sample_rate, bit_depth=32, channels=2, sample_type="float"),
            )
            await stream.commit_audio()
            clock.advance_us(100_000)

    role2 = _DummyRole(
        AudioRequirements(
            sample_rate=44_100,
            bit_depth=16,
            channels=2,
            transformer=Transformer(),
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        ),
        required_lead_time_us=100_000,
    )
    group.clients.append(_DummyClient([role2]))
    stream.on_role_join(role2)

    for _ in range(50):
        if role2.received:
            break
        await asyncio.sleep(0.01)

    assert role2.received, "catchup produced no chunks"
    for prev, nxt in zip(role2.received, role2.received[1:], strict=False):
        assert nxt.timestamp_us >= prev.timestamp_us, (
            f"timestamps out of order across format change: "
            f"{prev.timestamp_us} -> {nxt.timestamp_us}"
        )


def _pcm_passthrough_role(
    group: _DummyGroup,
    bit_depth: int = 16,
    frame_duration_us: int = 25_000,
    sample_rate: int = 48000,
) -> _DummyRole:
    transformer = group.transformer_pool.get_or_create(
        PcmPassthrough,
        channel_id=MAIN_CHANNEL.int,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        channels=2,
        frame_duration_us=frame_duration_us,
    )
    role = _DummyRole(
        AudioRequirements(
            sample_rate=sample_rate,
            bit_depth=bit_depth,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=frame_duration_us,
        )
    )
    group.clients.append(_DummyClient([role]))
    return role


@pytest.mark.asyncio
async def test_flush_audio_delivers_partial_tail_frame(mock_loop: Any) -> None:
    """flush_audio() sends the end of the input that does not fill a whole frame."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # 1500 frames: one full 25 ms frame (1200) plus a 300-frame tail.
    pcm = bytes(range(256)) * 23 + bytes(range(112))
    assert len(pcm) == 6000
    stream.prepare_audio(pcm, AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()
    assert len(role.received) == 1

    await stream.flush_audio()

    assert len(role.received) == 2
    first, tail = role.received
    assert tail.timestamp_us == first.timestamp_us + first.duration_us
    assert first.data + tail.data[:1200] == pcm
    assert tail.data[1200:] == bytes(len(tail.data) - 1200)
    cached = stream._role_chunk_cache  # noqa: SLF001
    assert sum(len(chunks) for chunks in cached.values()) == 2


@pytest.mark.asyncio
async def test_flush_audio_without_buffered_audio_sends_nothing(mock_loop: Any) -> None:
    """flush_audio() is a no-op when the input ended on a frame boundary."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()
    await stream.flush_audio()

    assert len(role.received) == 1


@pytest.mark.asyncio
async def test_flush_audio_after_stop_sends_nothing(mock_loop: Any) -> None:
    """stop() discards the buffered tail, so a later flush_audio() delivers nothing."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    stream.prepare_audio(bytes(6000), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()
    stream.stop()
    await stream.flush_audio()

    assert len(role.received) == 1


@pytest.mark.asyncio
async def test_flush_audio_drains_resampler_tail(mock_loop: Any) -> None:
    """flush_audio() also delivers the samples a resampler still holds back."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # 100 ms at 44.1 kHz resampled to the role's 48 kHz: 4800 output frames.
    pcm = b"\x00\x10" * 2 * 4410
    stream.prepare_audio(pcm, AudioFormat(sample_rate=44100, bit_depth=16, channels=2))
    await stream.commit_audio()
    committed_frames = sum(len(chunk.data) for chunk in role.received) // 4
    assert committed_frames < 4800

    await stream.flush_audio()

    data = b"".join(chunk.data for chunk in role.received)
    frames = [data[i : i + 4] for i in range(0, len(data), 4)]
    last_signal_frame = max(
        i for i, frame in enumerate(frames) if int.from_bytes(frame[:2], "little") > 64
    )
    # Without draining the resampler, its filter tail is replaced by the silence padding
    # the final frame.
    assert last_signal_frame >= 4795
    for prev, nxt in pairwise(role.received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us


@pytest.mark.asyncio
async def test_flush_audio_drains_resampler_tail_of_historical_audio(mock_loop: Any) -> None:
    """flush_audio() drains the resampler of a channel that only received historical audio."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # 100 ms at 44.1 kHz resampled to the role's 48 kHz: 4800 output frames.
    pcm = b"\x00\x10" * 2 * 4410
    stream.prepare_historical_audio(pcm, AudioFormat(sample_rate=44100, bit_depth=16, channels=2))
    await stream.commit_audio()
    await stream.flush_audio()

    data = b"".join(chunk.data for chunk in role.received)
    frames = [data[i : i + 4] for i in range(0, len(data), 4)]
    last_signal_frame = max(
        i for i, frame in enumerate(frames) if int.from_bytes(frame[:2], "little") > 64
    )
    assert last_signal_frame >= 4795


@pytest.mark.asyncio
async def test_flush_audio_drains_shared_resampler_for_each_bit_depth(mock_loop: Any) -> None:
    """Players at different bit depths sharing a float resampler all get its tail."""
    group = _DummyGroup(clients=[])
    role_16 = _pcm_passthrough_role(group, bit_depth=16)
    role_24 = _pcm_passthrough_role(group, bit_depth=24)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # 100 ms of float32 at 44.1 kHz resampled to the roles' 48 kHz: 4800 output frames.
    pcm = struct.pack("<f", 0.125) * 2 * 4410
    stream.prepare_audio(
        pcm, AudioFormat(sample_rate=44100, bit_depth=32, channels=2, sample_type="float")
    )
    await stream.commit_audio()
    await stream.flush_audio()

    for role, sample_bytes in ((role_16, 2), (role_24, 3)):
        data = b"".join(chunk.data for chunk in role.received)
        frame_bytes = 2 * sample_bytes
        last_signal_frame = max(
            i // frame_bytes
            for i in range(0, len(data), frame_bytes)
            if int.from_bytes(data[i : i + sample_bytes], "little", signed=True)
            > 1 << (8 * sample_bytes - 5)
        )
        assert last_signal_frame >= 4795


@pytest.mark.asyncio
async def test_flush_audio_delivers_flac_tail_on_every_channel(mock_loop: Any) -> None:
    """FLAC players on every channel decode the whole input after flush_audio()."""
    second_channel = UUID("00000000-0000-0000-0000-0000000000a2")
    group = _DummyGroup(clients=[])
    players: list[tuple[FlacEncoder, _DummyRole]] = []
    for channel_id in (MAIN_CHANNEL, second_channel):
        transformer = group.transformer_pool.get_or_create(
            FlacEncoder,
            channel_id=channel_id.int,
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            frame_duration_us=25_000,
        )
        role = _DummyRole(
            AudioRequirements(
                sample_rate=48000,
                bit_depth=16,
                channels=2,
                transformer=transformer,
                channel_id=channel_id,
                frame_duration_us=25_000,
            )
        )
        players.append((transformer, role))
    group.clients.append(_DummyClient([role for _, role in players]))
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    # Two full FLAC frames plus a partial one.
    frame_count = 2 * players[0][0].frame_samples + 1000
    pcm = (bytes(range(1, 241)) * (frame_count // 60 + 1))[: frame_count * 4]
    fmt = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
    stream.prepare_audio(pcm, fmt)
    stream.prepare_audio(pcm, fmt, channel_id=second_channel)
    await stream.commit_audio()
    await stream.flush_audio()

    for transformer, role in players:
        decoder = create_decoder(
            "flac",
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            codec_header=transformer.get_header(),
        )
        decoded = b"".join(decoder.decode(chunk.data) for chunk in role.received)
        decoded += decoder.flush()
        assert decoded[: len(pcm)] == pcm
        assert decoded[len(pcm) :] == bytes(len(decoded) - len(pcm))
        for prev, nxt in pairwise(role.received):
            assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us


def _signal_end_us(first_timestamp_us: int, pcm: bytes, sample_rate: int) -> float:
    """Return when the last loud sample of 16-bit stereo `pcm` ends."""
    left = struct.unpack(f"<{len(pcm) // 2}h", pcm)[::2]
    last = max(i for i, sample in enumerate(left) if abs(sample) > 1000)
    return first_timestamp_us + (last + 1) * 1_000_000 / sample_rate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sample_rate", "tail_samples"),
    [(48000, 0), (48000, 700), (16000, 210)],
    ids=["frame_boundary", "short_padding", "low_rate"],
)
async def test_flush_audio_delivers_opus_lookahead(
    mock_loop: Any, sample_rate: int, tail_samples: int
) -> None:
    """Opus players play to the end of the input, like PCM players, after flush_audio()."""
    group = _DummyGroup(clients=[])
    pcm_role = _pcm_passthrough_role(group, sample_rate=sample_rate)
    transformer = group.transformer_pool.get_or_create(
        OpusEncoder,
        channel_id=MAIN_CHANNEL.int,
        sample_rate=sample_rate,
        bit_depth=16,
        channels=2,
        frame_duration_us=20_000,
    )
    opus_role = _DummyRole(
        AudioRequirements(
            sample_rate=sample_rate,
            bit_depth=16,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=20_000,
        )
    )
    group.clients.append(_DummyClient([opus_role]))
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    frame_count = 50 * transformer.frame_samples + tail_samples
    tone = [
        round(8000 * math.sin(2 * math.pi * 1000 * i / sample_rate)) for i in range(frame_count)
    ]
    pcm = b"".join(struct.pack("<hh", sample, sample) for sample in tone)
    stream.prepare_audio(pcm, AudioFormat(sample_rate=sample_rate, bit_depth=16, channels=2))
    await stream.commit_audio()
    await stream.flush_audio()

    pcm_end_us = _signal_end_us(
        pcm_role.received[0].timestamp_us,
        b"".join(chunk.data for chunk in pcm_role.received),
        sample_rate,
    )
    decoder = create_decoder(
        "opus", sample_rate=sample_rate, bit_depth=16, channels=2, codec_header=None
    )
    decoded = b"".join(decoder.decode(chunk.data) for chunk in opus_role.received)
    opus_end_us = _signal_end_us(opus_role.received[0].timestamp_us, decoded, sample_rate)
    assert abs(opus_end_us - pcm_end_us) <= 2 * 1_000_000 / sample_rate


@pytest.mark.asyncio
@pytest.mark.parametrize(("encoder_cls", "codec"), [(FlacEncoder, "flac"), (OpusEncoder, "opus")])
async def test_flush_audio_delivers_stream_shorter_than_one_encoder_frame(
    mock_loop: Any, encoder_cls: type[FlacEncoder | OpusEncoder], codec: str
) -> None:
    """flush_audio() delivers a stream shorter than one encoder frame, on the PCM timeline."""
    group = _DummyGroup(clients=[])
    pcm_role = _pcm_passthrough_role(group)
    transformer = group.transformer_pool.get_or_create(
        encoder_cls,
        channel_id=MAIN_CHANNEL.int,
        sample_rate=48000,
        bit_depth=16,
        channels=2,
        frame_duration_us=25_000,
    )
    role = _DummyRole(
        AudioRequirements(
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            transformer=transformer,
            channel_id=MAIN_CHANNEL,
            frame_duration_us=25_000,
        )
    )
    group.clients.append(_DummyClient([role]))
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    frame_count = 500
    tone = (8000 * np.sin(2 * np.pi * 1000 * np.arange(frame_count) / 48000)).astype(np.int16)
    pcm = np.repeat(tone, 2).tobytes()
    stream.prepare_audio(pcm, AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()
    await stream.flush_audio()

    assert role.received[0].timestamp_us == (
        pcm_role.received[0].timestamp_us - transformer.lookahead_us
    )

    decoder = create_decoder(
        codec, sample_rate=48000, bit_depth=16, channels=2, codec_header=transformer.get_header()
    )
    encoded = b"".join(decoder.decode(chunk.data) for chunk in role.received)
    decoded = np.frombuffer(encoded + decoder.flush(), dtype=np.int16)
    start = transformer.lookahead_us * 48000 // 1_000_000 * 2
    signal = decoded[start : start + len(pcm) // 2]
    if codec == "flac":
        assert signal.tobytes() == pcm
        assert not decoded[start + len(pcm) // 2 :].any()
    else:
        expected = np.repeat(tone, 2).astype(np.float64)
        error = signal.astype(np.float64) - expected
        assert np.sqrt(np.mean(error**2)) < 0.2 * np.sqrt(np.mean(expected**2))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_rate", "resume_before_end_us", "buffer_at_send_ahead", "reuse_reset_encoder"),
    [
        pytest.param(48_000, 0, False, False, id="at_cache_end"),
        pytest.param(48_000, 10_000, False, False, id="in_cache"),
        pytest.param(44_100, 10_000, False, False, id="in_cache_resampled"),
        pytest.param(44_100, 0, True, False, id="steady_state_resampled"),
        pytest.param(48_000, 0, False, True, id="reset_pooled_encoder"),
    ],
)
async def test_switch_into_opus_starts_at_resume_point(
    mock_loop: Any,
    resume_before_end_us: int,
    source_rate: int,
    buffer_at_send_ahead: bool,  # noqa: FBT001
    reuse_reset_encoder: bool,  # noqa: FBT001
) -> None:
    """The first Opus frame after a format change starts where the previous format ended."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    pcm_format = AudioFormat(sample_rate=source_rate, bit_depth=16, channels=2)
    pcm = bytes(source_rate * 25 // 1000 * 4)
    for _ in range(4):
        stream.prepare_audio(pcm, pcm_format)
        await stream.commit_audio()
    resume_at_us = (
        role.received[-1].timestamp_us + role.received[-1].duration_us - resume_before_end_us
    )
    role.received.clear()
    if buffer_at_send_ahead:
        tail_us = stream._channel_timing[MAIN_CHANNEL]  # noqa: SLF001
        mock_loop.time.return_value = (tail_us - stream._role_send_ahead_us(role)) / 1_000_000  # noqa: SLF001

    transformer = group.transformer_pool.get_or_create(
        OpusEncoder,
        channel_id=MAIN_CHANNEL.int,
        sample_rate=48_000,
        bit_depth=16,
        channels=2,
        frame_duration_us=20_000,
    )
    if reuse_reset_encoder:
        transformer.reset()
    role._requirements = replace(  # noqa: SLF001
        role._requirements,  # noqa: SLF001
        transformer=transformer,
        frame_duration_us=20_000,
    )
    stream.on_role_format_changed(role, resume_at_us=resume_at_us)
    for _ in range(4):
        stream.prepare_audio(pcm, pcm_format)
        await stream.commit_audio()
        for _ in range(5):
            await asyncio.sleep(0)

    assert 0 <= role.received[0].timestamp_us - resume_at_us < 1_000_000 // source_rate


@pytest.mark.asyncio
async def test_flush_audio_defers_joins_until_tail_is_cached(mock_loop: Any) -> None:
    """A player joining while the tail is being flushed still receives the tail."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    stream.prepare_audio(bytes(6000), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()

    loop = asyncio.get_running_loop()
    flushing = asyncio.Event()
    gate = threading.Event()
    flush_pipelines = stream._flush_pipelines  # noqa: SLF001

    def gated_flush_pipelines(*args: Any) -> Any:
        loop.call_soon_threadsafe(flushing.set)
        gate.wait(5)
        return flush_pipelines(*args)

    stream._flush_pipelines = gated_flush_pipelines  # type: ignore[method-assign]  # noqa: SLF001
    flush_task = asyncio.create_task(stream.flush_audio())
    await asyncio.wait_for(flushing.wait(), 5)

    joiner = _pcm_passthrough_role(group)
    stream.on_role_join(joiner)
    assert joiner.received == []

    gate.set()
    await flush_task

    assert len(role.received) == 2
    assert [chunk.data for chunk in joiner.received] == [chunk.data for chunk in role.received]


@pytest.mark.asyncio
@pytest.mark.parametrize("join_before_flush", [True, False])
async def test_flush_audio_delivers_tail_to_catching_up_player(
    join_before_flush: bool,  # noqa: FBT001
) -> None:
    """A player whose catch-up runs during or after flush_audio() still receives the tail."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=ManualClock(), group=group)

    # 500 ms plus a 300-frame tail, nonzero so the silence padding stands out.
    pcm = (bytes(range(1, 241)) * 410)[: (24_000 + 300) * 4]
    stream.prepare_audio(pcm, AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()

    # A different frame duration gives the joiner its own encoder, so it catches up.
    if join_before_flush:
        joiner = _pcm_passthrough_role(group, frame_duration_us=20_000)
        stream.on_role_join(joiner)
        assert stream._catchup_tasks  # noqa: SLF001
    await stream.flush_audio()
    if not join_before_flush:
        joiner = _pcm_passthrough_role(group, frame_duration_us=20_000)
        stream.on_role_join(joiner)
        assert stream._catchup_tasks  # noqa: SLF001
    await _drain_catchup_tasks(stream)

    assert joiner.received
    for prev, nxt in pairwise(joiner.received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us
    start_us = joiner.received[0].timestamp_us - role.received[0].timestamp_us
    expected = pcm[start_us * 48000 // 1_000_000 * 4 :]
    data = b"".join(chunk.data for chunk in joiner.received)
    assert data[: len(expected)] == expected
    assert data[len(expected) :] == bytes(len(data) - len(expected))


@pytest.mark.asyncio
async def test_flush_audio_drains_resampler_tail_for_catching_up_player() -> None:
    """A player catching up after flush_audio() also gets the samples its resampler holds back."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    loop = asyncio.get_running_loop()
    stream = PushStream(loop=loop, clock=ManualClock(), group=group)

    # 500 ms at 44.1 kHz resampled to the players' 48 kHz: 24000 output frames.
    pcm = b"\x00\x10" * 2 * 22050
    stream.prepare_audio(pcm, AudioFormat(sample_rate=44100, bit_depth=16, channels=2))
    await stream.commit_audio()
    await stream.flush_audio()

    joiner = _pcm_passthrough_role(group, frame_duration_us=20_000)
    stream.on_role_join(joiner)
    await _drain_catchup_tasks(stream)

    data = b"".join(chunk.data for chunk in joiner.received)
    last_signal_frame = max(
        i // 4 for i in range(0, len(data), 4) if int.from_bytes(data[i : i + 2], "little") > 64
    )
    start_frame = (joiner.received[0].timestamp_us - role.received[0].timestamp_us) * 48 // 1000
    assert start_frame + last_signal_frame >= 23995
    for prev, nxt in pairwise(joiner.received):
        assert nxt.timestamp_us == prev.timestamp_us + prev.duration_us


@pytest.mark.asyncio
async def test_flush_audio_caches_tail_for_warm_reattached_player(mock_loop: Any) -> None:
    """A reattached player waiting for its initial state gets the tail in its replay cache."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)

    stream.prepare_audio(bytes(6000), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))
    await stream.commit_audio()

    client = group.clients[0]
    client.is_connected = False
    client.has_warm_disconnected_roles = False  # type: ignore[attr-defined]
    client.has_cold_preinitialized_roles = False  # type: ignore[attr-defined]
    client.has_warm_reattached_roles = True

    await stream.flush_audio()

    assert len(role.received) == 1
    cached = stream._role_chunk_cache  # noqa: SLF001
    assert sum(len(chunks) for chunks in cached.values()) == 2


@pytest.mark.parametrize(
    "switches",
    [[[44100], [48000]], [[44100, 48000]]],
    ids=["separate-commits", "one-commit"],
)
@pytest.mark.asyncio
async def test_inflight_switch_away_and_back_keeps_audio_aligned(
    mock_loop: Any,
    monkeypatch: pytest.MonkeyPatch,
    switches: list[list[int]],
) -> None:
    """Switching formats away and back mid-commit keeps every sample at its timestamp."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player_multi_format(mock_loop, group, "p1")
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    group._push_stream = stream  # noqa: SLF001
    group.has_active_stream = True
    role = client.role("player@v1")
    assert role is not None
    format_changes = MagicMock(wraps=group.on_role_format_changed)
    monkeypatch.setattr(group, "on_role_format_changed", format_changes)
    original_resample = stream._resample_for_roles  # noqa: SLF001
    next_sample = 0

    async def commit(count: int, switch_to: list[int] | None = None) -> None:
        nonlocal next_sample
        for index in range(count):
            # 30ms commits against 25ms frames leave input buffered in the encoder.
            values = [(next_sample + i) & 0x7FFF for i in range(1440) for _ in (0, 1)]
            next_sample += 1440
            stream.prepare_audio(
                struct.pack(f"<{len(values)}h", *values),
                AudioFormat(sample_rate=48000, bit_depth=16, channels=2),
            )
            if index == 0 and switch_to is not None:

                async def resample_then_switch(*args: Any, **kwargs: Any) -> Any:
                    monkeypatch.setattr(stream, "_resample_for_roles", original_resample)
                    for rate in switch_to:
                        role.on_client_state(_format_state(rate))
                    return await original_resample(*args, **kwargs)

                monkeypatch.setattr(stream, "_resample_for_roles", resample_then_switch)
            await stream.commit_audio()
            for _ in range(5):
                await asyncio.sleep(0)

    await commit(21)
    for switch_to in switches:
        await commit(7, switch_to=switch_to)
    await commit(7)

    assert format_changes.call_count == 2
    # 48kHz frames are 4800 bytes, so their first sample follows from their timestamp.
    first_us = unpack_player_audio_header(conn.sent_binary[0]).timestamp_us
    frames_48k = [f for f in conn.sent_binary if len(f) == PLAYER_AUDIO_HEADER_SIZE + 4800]
    assert len(frames_48k) > 30
    for frame in frames_48k:
        elapsed_us = unpack_player_audio_header(frame).timestamp_us - first_us
        first_value = struct.unpack_from("<h", frame, PLAYER_AUDIO_HEADER_SIZE)[0]
        assert first_value == (elapsed_us * 48 // 1000) & 0x7FFF


def _client_buffer(conn: _FakeConnection) -> list[tuple[int, bytes]]:
    """Apply the sent messages like a player and return its buffered chunks in time order."""
    buffered: dict[int, bytes] = {}
    for item in conn.wire:
        if isinstance(item, StreamClearMessage):
            cut_us = item.payload.from_timestamp
            buffered = {
                ts: data for ts, data in buffered.items() if cut_us is not None and ts < cut_us
            }
        elif isinstance(item, bytes):
            timestamp_us = unpack_player_audio_header(item).timestamp_us
            assert timestamp_us not in buffered
            buffered[timestamp_us] = item[PLAYER_AUDIO_HEADER_SIZE:]
    return sorted(buffered.items())


def _group_stream(mock_loop: Any, group: _DummyGroup) -> PushStream:
    stream = PushStream(loop=mock_loop, clock=LoopClock(mock_loop), group=group)
    group._push_stream = stream  # noqa: SLF001
    return stream


def _tone(value: int, frames: int = 1200) -> bytes:
    return np.full(frames * 2, value, dtype="<i2").tobytes()


_FORMAT_48K = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("offset_us", [10_000, 0])
async def test_clear_from_replaces_audio_from_the_cut(mock_loop: Any, offset_us: int) -> None:
    """A cut inside or at the start of a chunk keeps the audio before it without a gap."""
    group = _DummyGroup(clients=[])
    client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)

    starts = []
    for index in range(80):
        stream.prepare_audio(_tone(index + 1), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    sent_before = {unpack_player_audio_header(data).timestamp_us for data in conn.sent_binary}
    cut_us = starts[60] + offset_us

    assert await stream.clear_from(cut_us) is True
    for _ in range(4):
        stream.prepare_audio(_tone(30_000), _FORMAT_48K)
        assert await stream.commit_audio() >= cut_us
    await stream.flush_audio()

    clears = [msg for msg in conn.wire if isinstance(msg, StreamClearMessage)]
    assert [msg.payload.from_timestamp for msg in clears] == [starts[60]]
    assert starts[60] in sent_before
    assert sum(isinstance(msg, StreamStartMessage) for msg in conn.wire) == 1

    buffered = _client_buffer(conn)
    assert [ts for ts, _ in buffered] == [starts[0] + 25_000 * i for i in range(len(buffered))]
    samples = np.frombuffer(b"".join(data for _, data in buffered), dtype="<i2")[::2]
    expected = np.concatenate(
        [
            np.repeat(np.arange(1, 61), 1200),
            np.full(offset_us * 48 // 1000, 61),
            np.full(4800, 30_000),
        ]
    )
    assert samples[: len(expected)].tolist() == expected.tolist()

    tracker = client.role("player@v1").get_buffer_tracker()
    assert tracker.buffered_bytes == sum(
        PLAYER_AUDIO_HEADER_SIZE + len(data) for _, data in buffered
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_frames", [3200, 1200])
async def test_clear_from_at_a_commit_resends_every_sample(
    mock_loop: Any, chunk_frames: int
) -> None:
    """Audio sent again from a cut is sample exact, also for commits of fractional µs."""
    group = _DummyGroup(clients=[])
    roles = [_pcm_passthrough_role(group), _pcm_passthrough_role(group, frame_duration_us=20_000)]
    stream = _group_stream(mock_loop, group)

    async def commit(signal: np.ndarray) -> list[int]:
        starts = []
        for chunk in signal.reshape(-1, chunk_frames):
            stream.prepare_audio(np.repeat(chunk, 2).tobytes(), _FORMAT_48K)
            starts.append(await stream.commit_audio())
        return starts

    old = (np.arange(30 * chunk_frames) % 30_000).astype(np.int16)
    starts = await commit(old)

    assert await stream.clear_from(starts[23]) is True
    new = -1 - (np.arange(4 * chunk_frames) % 30_000).astype(np.int16)
    await commit(new)
    await stream.flush_audio()

    expected = np.concatenate([old[: 23 * chunk_frames], new])
    for role in roles:
        frame_us = role.get_audio_requirements().frame_duration_us
        timestamps = [chunk.timestamp_us for chunk in role.received]
        assert timestamps == [starts[0] + frame_us * i for i in range(len(timestamps))]
        samples = np.frombuffer(b"".join(chunk.data for chunk in role.received), dtype="<i2")
        assert samples[::2][: len(expected)].tolist() == expected.tolist()


@pytest.mark.asyncio
@pytest.mark.parametrize("sample_rate", [48_000, 44_100])
async def test_clear_from_on_a_frame_inside_a_commit_keeps_no_old_sample(
    mock_loop: Any, sample_rate: int
) -> None:
    """A cut on a frame start inside a commit of fractional µs replaces that frame."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group, sample_rate=sample_rate)
    stream = _group_stream(mock_loop, group)
    pcm_format = AudioFormat(sample_rate=sample_rate, bit_depth=16, channels=2)

    async def commit(signal: np.ndarray) -> list[int]:
        starts = []
        for chunk in signal.reshape(-1, 3200):
            stream.prepare_audio(np.repeat(chunk, 2).tobytes(), pcm_format)
            starts.append(await stream.commit_audio())
        return starts

    old = (np.arange(30 * 3200) % 30_000).astype(np.int16)
    starts = await commit(old)
    # 481 frames last less than the µs from chunk start to cut at 48 kHz, and more at 44.1 kHz.
    cut_frames = 22 * 3200 + 481

    assert await stream.clear_from(starts[0] + cut_frames * 1_000_000 // sample_rate) is True
    new = -1 - np.arange(4 * 3200).astype(np.int16)
    await commit(new)
    await stream.flush_audio()

    samples = np.frombuffer(b"".join(chunk.data for chunk in role.received), dtype="<i2")[::2]
    expected = np.concatenate([old[:cut_frames], new])
    assert samples[: len(expected)].tolist() == expected.tolist()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_index", [52, 53, 54, 55])
async def test_clear_from_resends_the_chunk_at_the_cut_to_a_role_without_frames(
    mock_loop: Any, cut_index: int
) -> None:
    """A role that takes chunks as committed gets the one at the cut again, at each cut there."""
    group = _DummyGroup(clients=[])
    # the second role resamples, so the audio is prepared again from before the cut
    as_committed, _resampled = roles = [
        _DummyRole(AudioRequirements(sample_rate=rate, bit_depth=16, channels=2))
        for rate in (44_100, 48_000)
    ]
    group.clients.extend(_DummyClient([role]) for role in roles)
    stream = _group_stream(mock_loop, group)
    source_format = AudioFormat(sample_rate=44_100, bit_depth=32, channels=2, sample_type="float")
    # 3590 frames at 44.1 kHz are not a whole number of µs long
    sizes = [4410, 3590] * 60

    async def commit(first_index: int, count: int) -> list[int]:
        starts = []
        for frames in sizes[first_index : first_index + count]:
            stream.prepare_audio(bytes(frames * 8), source_format)
            starts.append(await stream.commit_audio())
        return starts

    starts = await commit(0, len(sizes))

    for _ in range(2):
        assert await stream.clear_from(starts[cut_index]) is True
        await commit(cut_index, 4)
    await stream.flush_audio()

    assert as_committed.clears == [starts[cut_index]] * 2
    assert len(as_committed.received) == cut_index + 4
    assert as_committed.received[cut_index].timestamp_us == starts[cut_index]
    for prev, nxt in pairwise(as_committed.received):
        assert abs(nxt.timestamp_us - prev.timestamp_us - prev.duration_us) <= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source_rate", [48_000, 44_100])
@pytest.mark.parametrize("commit_chunks", [1, 40, 120], ids=["25ms", "1s", "3s"])
async def test_clear_from_restarts_each_codec_at_one_of_its_sent_chunks(
    mock_loop: Any, source_rate: int, commit_chunks: int
) -> None:
    """PCM, FLAC and Opus players each continue gapless from a chunk they already got.

    That holds for every length of the commits after the cut.
    """
    group = _DummyGroup(clients=[])
    roles = {"pcm": _pcm_passthrough_role(group)}
    for codec, encoder_cls in (("flac", FlacEncoder), ("opus", OpusEncoder)):
        transformer = group.transformer_pool.get_or_create(
            encoder_cls,
            channel_id=MAIN_CHANNEL.int,
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            frame_duration_us=25_000,
        )
        roles[codec] = _DummyRole(
            AudioRequirements(
                sample_rate=48000,
                bit_depth=16,
                channels=2,
                transformer=transformer,
                channel_id=MAIN_CHANNEL,
                frame_duration_us=25_000,
            )
        )
        group.clients.append(_DummyClient([roles[codec]]))
    stream = _group_stream(mock_loop, group)
    pcm_format = AudioFormat(sample_rate=source_rate, bit_depth=16, channels=2)
    chunk_frames = source_rate // 40

    def tone(hz: int, chunks: int) -> np.ndarray:
        frames = np.arange(chunks * chunk_frames)
        return (8000 * np.sin(2 * np.pi * hz * frames / source_rate)).astype(np.int16)

    async def commit(signal: np.ndarray, chunks: int = 1) -> list[int]:
        starts = []
        for chunk in signal.reshape(-1, chunks * chunk_frames):
            stream.prepare_audio(np.repeat(chunk, 2).tobytes(), pcm_format)
            starts.append(await stream.commit_audio())
        return starts

    old = tone(440, 80)
    starts = await commit(old)
    cut_frames = 60 * chunk_frames + chunk_frames * 2 // 5
    cut_us = starts[60] + 10_000
    sent_before = {codec: {c.timestamp_us for c in role.received} for codec, role in roles.items()}

    assert await stream.clear_from(cut_us) is True
    # At least two commits, so the second one continues an encoder that holds audio.
    new = tone(1000, max(20, 2 * commit_chunks))
    await commit(new, commit_chunks)
    await _drain_catchup_tasks(stream)
    await stream.flush_audio()

    tolerance_us = 2 * 1_000_000 / source_rate
    for codec, role in roles.items():
        chunk_start_us = role.clears[0]
        assert chunk_start_us in sent_before[codec]
        assert chunk_start_us <= cut_us
        resent = [c for c in role.received if c.timestamp_us >= chunk_start_us - tolerance_us]
        assert chunk_start_us <= resent[0].timestamp_us <= chunk_start_us + tolerance_us
        for previous, chunk in pairwise(role.received):
            gap_us = chunk.timestamp_us - previous.timestamp_us - previous.duration_us
            assert abs(gap_us) <= tolerance_us

        if source_rate != 48_000:
            continue
        transformer = role.get_audio_requirements().transformer
        decoder = create_decoder(
            codec,
            sample_rate=48000,
            bit_depth=16,
            channels=2,
            codec_header=transformer.get_header(),
        )
        decoded = b"".join(decoder.decode(chunk.data) for chunk in role.received)
        signal = np.frombuffer(decoded + decoder.flush(), dtype=np.int16)[::2]
        skip = (starts[0] - role.received[0].timestamp_us) * 48 // 1000
        expected = np.concatenate([old[:cut_frames], new])
        signal = signal[skip : skip + len(expected)]
        if codec == "opus":
            error = signal.astype(np.float64) - expected
            assert np.sqrt(np.mean(error**2)) < 0.2 * np.sqrt(np.mean(expected.astype(float) ** 2))
        else:
            assert signal.tolist() == expected.tolist()


@pytest.mark.asyncio
async def test_clear_from_restarts_a_role_outside_the_pipeline_at_the_cut() -> None:
    """A role that awaited its state at the cut gets the whole replacement and no older audio."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    (client,) = group.clients
    clock = ManualClock()
    stream = PushStream(loop=asyncio.get_running_loop(), clock=clock, group=group)

    # 530 ms against 25 ms frames leaves 5 ms in the encoder.
    stream.prepare_audio(_tone(1, 25440), _FORMAT_48K)
    cut_us = await stream.commit_audio() + 450_000
    client.awaits_role_state = lambda _family: True  # type: ignore[method-assign]
    # Late enough that the role, once back, has nothing before the cut to replay.
    clock.advance_us(450_000)
    assert await stream.clear_from(cut_us) is True
    client.awaits_role_state = lambda _family: False  # type: ignore[method-assign]
    stream.on_role_join(role)  # type: ignore[arg-type]
    sent_before = len(role.received)
    stream.prepare_audio(_tone(2, 48000), _FORMAT_48K)
    assert await stream.commit_audio() == cut_us

    replacement = role.received[sent_before:]
    samples = np.frombuffer(b"".join(chunk.data for chunk in replacement), dtype="<i2")
    assert (replacement[0].timestamp_us, len(replacement), set(samples.tolist())) == (
        cut_us,
        40,
        {2},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "lead_time",
        "not_committed",
        "unsupported_role",
        "after_flush",
    ],
)
async def test_clear_from_refuses_without_changing_anything(mock_loop: Any, case: str) -> None:
    """A cut that cannot be made sends nothing and leaves the timeline as it was."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    cut_us = starts[30]

    if case == "lead_time":
        mock_loop.time.return_value = (cut_us - 100_000) / 1_000_000
    elif case == "not_committed":
        cut_us = starts[-1] + 25_000
    elif case == "unsupported_role":
        _pcm_passthrough_role(group)._supports_timestamped_clear = False  # noqa: SLF001
    elif case == "after_flush":
        await stream.flush_audio()
    wire_before = list(conn.wire)

    assert await stream.clear_from(cut_us) is False

    assert conn.wire == wire_before
    assert stream._channel_timing[MAIN_CHANNEL] == starts[-1] + 25_000  # noqa: SLF001
    assert len(stream.get_cached_pcm_chunks()) == 40


@pytest.mark.asyncio
async def test_clear_from_waits_for_a_running_commit(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut requested during a commit is made once that commit delivered its audio."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    original_resample = stream._resample_for_roles  # noqa: SLF001
    cuts = []

    async def resample_with_cut(*args: Any, **kwargs: Any) -> Any:
        if not cuts:
            cuts.append(asyncio.ensure_future(stream.clear_from(starts[30])))
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_cut)
    stream.prepare_audio(bytes(4800), _FORMAT_48K)
    await stream.commit_audio()
    # A producer that commits again right away does not delay the cut.
    stream.prepare_audio(bytes(4800), _FORMAT_48K)
    assert await stream.commit_audio() == starts[30]

    assert await cuts[0] is True
    assert len(conn.sent_binary) == 41
    assert [ts for ts, _ in _client_buffer(conn)] == starts[:30]


@pytest.mark.asyncio
async def test_commit_waits_for_a_cut_after_another_cut_is_cancelled(
    mock_loop: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cut that is still waiting holds new commits back after an overlapping cut is cancelled."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    original_resample = stream._resample_for_roles  # noqa: SLF001
    cuts = []

    async def resample_with_cuts(*args: Any, **kwargs: Any) -> Any:
        if not cuts:
            cuts.append(asyncio.ensure_future(stream.clear_from(starts[30])))
            cuts.append(asyncio.ensure_future(stream.clear_from(starts[20])))
            await asyncio.sleep(0)
            cuts[0].cancel()
            await asyncio.sleep(0)
        return await original_resample(*args, **kwargs)

    monkeypatch.setattr(stream, "_resample_for_roles", resample_with_cuts)
    stream.prepare_audio(bytes(4800), _FORMAT_48K)
    await stream.commit_audio()
    stream.prepare_audio(bytes(4800), _FORMAT_48K)
    assert await stream.commit_audio() == starts[20]

    assert cuts[0].cancelled()
    assert await cuts[1] is True
    assert [ts for ts, _ in _client_buffer(conn)] == starts[:20]


@pytest.mark.asyncio
async def test_clear_from_without_audio_roles_moves_the_timeline_to_the_cut(
    mock_loop: Any,
) -> None:
    """With no role receiving audio, the next commit still continues at the cut."""
    group = _DummyGroup(clients=[])
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())

    assert await stream.clear_from(starts[-1] + 25_000) is False
    assert await stream.clear_from(starts[30] + 10_000) is True

    stream.prepare_audio(bytes(4800), _FORMAT_48K)
    assert await stream.commit_audio() == starts[30] + 10_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offset_us", "join_before_commit"), [(10_000, False), (0, False), (10_000, True)]
)
async def test_late_joiner_after_clear_from_gets_the_replaced_audio(
    mock_loop: Any,
    offset_us: int,
    join_before_commit: bool,  # noqa: FBT001
) -> None:
    """A player that joins after a cut receives the same audio as one that was cut."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for index in range(80):
        stream.prepare_audio(_tone(index + 1), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    assert await stream.clear_from(starts[60] + offset_us) is True

    async def commit_replacement() -> None:
        for _ in range(4):
            stream.prepare_audio(_tone(30_000), _FORMAT_48K)
            await stream.commit_audio()

    if not join_before_commit:
        await commit_replacement()
    joiner, joiner_conn = _make_connected_player(mock_loop, group, "p2")
    stream.on_role_join(joiner.role("player@v1"))
    if join_before_commit:
        await commit_replacement()

    joined = _client_buffer(joiner_conn)
    assert joined[0][0] < starts[60] < joined[-1][0]
    assert joined == [chunk for chunk in _client_buffer(conn) if chunk[0] >= joined[0][0]]


@pytest.mark.asyncio
async def test_clear_from_after_catchup_names_a_chunk_sent_to_the_joiner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed clear just after replay must refer to a chunk the joining player received."""
    loop = asyncio.get_running_loop()
    clock = ManualClock()
    group = _DummyGroup(clients=[_DummyClient([_make_role(required_lead_time_us=0)])])
    stream = PushStream(loop=loop, clock=clock, group=group)
    for index in range(8):
        stream.prepare_audio(_tone(1), _FORMAT_48K)
        await stream.commit_audio(play_start_us=1_000_000 + index * 25_000)

    clock.advance_us(1_000_000)
    client, conn = _make_connected_player(loop, group, "joiner", clock=clock)
    role = client.role("player@v1")
    assert role is not None
    role.min_buffer_ms = role.required_lead_time_ms = 0
    encode = stream._encode_catchup_sequence  # noqa: SLF001

    async def slow_encode(*args: Any, **kwargs: Any) -> list[CachedChunk]:
        chunks = await encode(*args, **kwargs)
        clock.advance_us(35_000)
        return chunks

    monkeypatch.setattr(stream, "_encode_catchup_sequence", slow_encode)
    stream.on_role_join(role)
    await _drain_catchup_tasks(stream)
    sent = {unpack_player_audio_header(data).timestamp_us for data in conn.sent_binary}

    assert await stream.clear_from(1_100_000)
    (clear,) = [msg for msg in conn.wire if isinstance(msg, StreamClearMessage)]
    assert clear.payload.from_timestamp in sent


@pytest.mark.asyncio
async def test_clear_from_right_after_another_cut(
    mock_loop: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A second cut is made while the first one still waits for audio to encode again."""
    caplog.set_level(logging.DEBUG, logger=push_stream_module.__name__)
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    assert await stream.clear_from(starts[30] + 10_000) is True

    assert await stream.clear_from(starts[20] + 10_000) is True
    assert "idle timeout" not in caplog.text

    for _ in range(2):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        await stream.commit_audio()
    assert [ts for ts, _ in _client_buffer(conn)] == [starts[0] + 25_000 * i for i in range(22)]


@pytest.mark.asyncio
async def test_clear_from_cuts_the_visualizer_at_the_cut_itself(mock_loop: Any) -> None:
    """A visualizer sharing a player's audio is cleared at the cut, not at the chunk start."""
    group = _DummyGroup(clients=[])
    _make_connected_player(mock_loop, group, "p1")
    visualizer_client = _make_client_stub()
    visualizer = VisualizerV1Role(client=visualizer_client)
    _connect(visualizer)
    group.clients.append(_DummyClient([visualizer]))
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(80):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    frames_before = visualizer_client.send_binary.call_count
    cut_us = starts[60] + 10_000

    assert await stream.clear_from(cut_us) is True
    # The first frame after the cut needs a full window, more than one chunk.
    for _ in range(2):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        await stream.commit_audio()

    clear = visualizer_client.send_role_message.call_args.args[1]
    assert clear.payload.from_timestamp == cut_us
    resent = [
        call.kwargs["timestamp_us"]
        for call in visualizer_client.send_binary.call_args_list[frames_before:]
    ]
    assert cut_us <= min(resent) < cut_us + 25_000


@pytest.mark.asyncio
async def test_clear_from_at_the_first_cached_chunk(mock_loop: Any) -> None:
    """A cut at the start of the oldest cached audio replaces all of it."""
    group = _DummyGroup(clients=[])
    _client, conn = _make_connected_player(mock_loop, group, "p1")
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(4):
        stream.prepare_audio(_tone(1), _FORMAT_48K)
        starts.append(await stream.commit_audio())

    assert await stream.clear_from(starts[0]) is True

    stream.prepare_audio(_tone(2), _FORMAT_48K)
    assert await stream.commit_audio() == starts[0]
    assert _client_buffer(conn) == [(starts[0], _tone(2))]


@pytest.mark.asyncio
async def test_clear_from_refuses_a_cut_below_the_send_ahead_floor(mock_loop: Any) -> None:
    """A cut the next commit would have to move past is refused."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    role._min_buffer_us = DEFAULT_INITIAL_DELAY_US  # noqa: SLF001
    stream = _group_stream(mock_loop, group)
    starts = []
    for _ in range(40):
        stream.prepare_audio(bytes(4800), _FORMAT_48K)
        starts.append(await stream.commit_audio())
    # Past the role's lead time, but inside the frame its encoder can hold back.
    mock_loop.time.return_value = (starts[30] - DEFAULT_INITIAL_DELAY_US - 10_000) / 1_000_000

    assert await stream.clear_from(starts[30]) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("new_rate", [44_100, 96_000])
@pytest.mark.parametrize("offset_us", [0, 100])
async def test_clear_from_near_a_resampled_chunk_start(
    mock_loop: Any, new_rate: int, offset_us: int
) -> None:
    """A resampled player whose chunk starts at or just before the cut gets no gap."""
    group = _DummyGroup(clients=[])
    role = _pcm_passthrough_role(group)
    other = _pcm_passthrough_role(group, frame_duration_us=20_000)
    stream = _group_stream(mock_loop, group)

    async def commit(rate: int, chunks: int) -> None:
        pcm_format = AudioFormat(sample_rate=rate, bit_depth=32, channels=2, sample_type="float")
        for _ in range(chunks):
            stream.prepare_audio(np.full(rate // 10 * 2, 0.1, dtype="<f4").tobytes(), pcm_format)
            await stream.commit_audio()

    await commit(44_100, 120)
    chunk_us = role.received[401].timestamp_us
    assert chunk_us not in {chunk.timestamp_us for chunk in other.received}
    cut_us = chunk_us + offset_us

    assert await stream.clear_from(cut_us) is True
    await commit(new_rate, 20)
    await stream.flush_audio()

    assert role.clears == [chunk_us - 25_000]
    for received in (role.received, other.received):
        for previous, chunk in pairwise(received):
            gap_us = chunk.timestamp_us - previous.timestamp_us - previous.duration_us
            assert abs(gap_us) <= 2 * 1_000_000 / 44_100


@pytest.mark.asyncio
async def test_commit_is_not_delayed_by_a_saturated_default_executor() -> None:
    """Application jobs filling the loop's default executor must not hold back encoding."""
    loop = asyncio.get_running_loop()
    default_executor = ThreadPoolExecutor(max_workers=2)
    loop.set_default_executor(default_executor)
    release = threading.Event()
    blockers = [loop.run_in_executor(None, release.wait) for _ in range(4)]
    try:
        group = _DummyGroup(clients=[])
        _, conn = _make_connected_player(loop, group, "p1", clock=LoopClock(loop))
        stream = PushStream(loop=loop, clock=LoopClock(loop), group=group)
        stream.prepare_audio(bytes(4800), AudioFormat(sample_rate=48000, bit_depth=16, channels=2))

        loop.call_later(5.0, release.set)

        await stream.commit_audio()

        assert not release.is_set()
        assert conn.sent_binary
    finally:
        release.set()
        await asyncio.gather(*blockers)
        default_executor.shutdown()
