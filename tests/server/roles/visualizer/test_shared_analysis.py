"""Tests for the analysis that grouped visualizer roles with the same config share."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest

from aiosendspin.models.core import ClientStatePayload
from aiosendspin.models.visualizer import (
    BeatTiming,
    ClientHelloVisualizerSupport,
    VisualizerSpectrum,
    VisualizerStatePayload,
)
from aiosendspin.server.roles.base import AudioChunk
from aiosendspin.server.roles.visualizer.features import VisualizerFeatureExtractor
from aiosendspin.server.roles.visualizer.group import VisualizerGroupRole
from aiosendspin.server.roles.visualizer.v1 import VisualizerV1Role

_START_US = 1_000_000


class _Rig:
    """Feeds visualizer roles the way the push stream does: role by role, then back to the loop.

    With `shared` the roles subscribe to one `VisualizerGroupRole`. Without it
    they have no group role, so each runs its own extractor.
    """

    def __init__(self, *, shared: bool) -> None:
        group = MagicMock()
        group._server.loop = asyncio.get_running_loop()  # noqa: SLF001
        group._server.clock.now_us.return_value = 0  # noqa: SLF001
        self._group_role = VisualizerGroupRole(group) if shared else None
        self._roles: dict[str, VisualizerV1Role] = {}
        self._started: set[str] = set()
        self._rng = np.random.default_rng(7)
        self._next_ts_us = _START_US

    def add(
        self,
        name: str,
        *,
        rate_max: int = 30,
        loudness: bool = True,
        bins: int = 16,
        beats: bool = False,
    ) -> None:
        client = MagicMock()
        client.client_id = name
        client.group.group_role.return_value = self._group_role
        client.info.visualizer_support = ClientHelloVisualizerSupport(buffer_capacity=1 << 20)
        client._server.clock.now_us.return_value = 0  # noqa: SLF001
        role = VisualizerV1Role(client=client)
        role.on_connect()
        self._roles[name] = role
        self.request(name, rate_max=rate_max, loudness=loudness, bins=bins, beats=beats)

    def request(
        self,
        name: str,
        *,
        rate_max: int,
        loudness: bool = True,
        bins: int = 16,
        beats: bool = False,
    ) -> None:
        types = ["f_peak", "spectrum", "peak"]
        state = VisualizerStatePayload(
            types=[*(["loudness"] if loudness else []), *types, *(["beat"] if beats else [])],
            rate_max=rate_max,
            spectrum=VisualizerSpectrum(n_disp_bins=bins, scale="mel", f_min=40, f_max=16_000),
        )
        self._roles[name].on_client_state(ClientStatePayload(visualizer=state))

    def beats(self, timestamps_us: list[int]) -> None:
        for role in self._roles.values():
            role.append_beats([BeatTiming(timestamp_us=ts) for ts in timestamps_us])

    def chunks(
        self, count: int, *, duration_ms: int = 100, levels: list[int] | None = None
    ) -> list[AudioChunk]:
        """Return the next chunks of the stream: noise at a random level per chunk, or `levels`."""
        chunks = []
        for index in range(count):
            level = levels[index] if levels else self._rng.choice([200, 2_000, 20_000])
            samples = self._rng.integers(-level, level, size=(48 * duration_ms, 2), dtype="<i2")
            pcm = samples.tobytes()
            chunks.append(
                AudioChunk(
                    data=pcm,
                    timestamp_us=self._next_ts_us,
                    duration_us=duration_ms * 1000,
                    byte_count=len(pcm),
                )
            )
            self._next_ts_us += duration_ms * 1000
        return chunks

    def skip_ms(self, duration_ms: int) -> None:
        self._next_ts_us += duration_ms * 1000

    @property
    def names(self) -> list[str]:
        return list(self._roles)

    def start(self, name: str) -> None:
        self._roles[name].on_stream_start()
        self._started.add(name)

    async def deliver(
        self, chunks_by_name: dict[str, list[AudioChunk]], *, end_turn: bool = True
    ) -> None:
        for name, chunks in chunks_by_name.items():
            if name not in self._started:
                self.start(name)
            for chunk in chunks:
                self._roles[name].on_audio_chunk(chunk)
        if end_turn:
            await asyncio.sleep(0)

    def restart(self) -> None:
        """Have the next delivery start every role again, as a new push stream does."""
        self._started.clear()

    def clear(self) -> None:
        for role in self._roles.values():
            role.on_stream_clear()
        self._started.clear()

    def clear_from(self, cut_us: int, chunk_start_us: int) -> None:
        for role in self._roles.values():
            role.on_stream_clear_from(cut_us, chunk_start_us)

    def sent(self, name: str) -> list[tuple[bytes, int, int]]:
        calls = self._roles[name]._client.send_binary.call_args_list  # noqa: SLF001
        return [
            (call.args[0], call.kwargs["timestamp_us"], call.kwargs["message_type"])
            for call in calls
        ]


async def _steady(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    rig.add("other-rate", rate_max=60)
    rig.add("other-types", loudness=False)
    rig.add("other-spectrum", bins=8)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver(dict.fromkeys(rig.names, chunks))
    for _ in range(2):
        chunks = rig.chunks(4, duration_ms=25)
        await rig.deliver(dict.fromkeys(rig.names, chunks))


async def _beats(rig: _Rig) -> None:
    rig.add("a", beats=True)
    rig.add("b", beats=True)
    for _ in range(2):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.beats(
        [_START_US + offset_us for offset_us in (250_000, 333_000, 490_000, 610_000, 778_000)]
    )
    for _ in range(6):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _late_join(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.add("late-1")
    rig.add("late-2")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks, "late-1": chunks, "late-2": chunks})


async def _restart_within_stream(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.restart()
    rig.skip_ms(1_000)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _stream_clear(rig: _Rig) -> None:
    # Without loudness the hop is longer than the analysis window, so a last frame kept
    # across the clear would delay the first frame after it.
    rig.add("a", rate_max=5, loudness=False)
    rig.add("b", rate_max=5, loudness=False)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.clear()
    await asyncio.sleep(0)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _stream_clear_from(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(4):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.clear_from(_START_US + 250_000, _START_US + 200_000)
    await asyncio.sleep(0)
    rig.skip_ms(-200)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _stream_clear_from_in_the_first_delivery(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    chunks = rig.chunks(2)
    await rig.deliver({"a": chunks, "b": chunks}, end_turn=False)
    rig.clear_from(_START_US + 150_000, _START_US + 100_000)
    await asyncio.sleep(0)
    rig.skip_ms(-100)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _stream_clear_from_in_a_new_role_s_first_delivery(rig: _Rig) -> None:
    rig.add("lagging")
    rig.add("a")
    for _ in range(2):
        chunks = rig.chunks(1)
        await rig.deliver({"lagging": chunks, "a": chunks})
    await rig.deliver({"a": rig.chunks(1, duration_ms=1)})
    rig.add("new")
    chunks = rig.chunks(1)
    await rig.deliver({"lagging": chunks, "a": chunks, "new": chunks}, end_turn=False)
    rig.clear_from(_START_US + 250_000, _START_US + 201_000)
    await asyncio.sleep(0)
    rig.skip_ms(-100)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"lagging": chunks, "a": chunks, "new": chunks})


async def _stream_clear_from_after_leaving(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(2):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    await rig.deliver({"a": rig.chunks(1, duration_ms=1)})
    for _ in range(2):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    rig.clear_from(_START_US + 250_000, _START_US + 200_000)
    await asyncio.sleep(0)
    rig.skip_ms(-201)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _started_on_separate_loop_turns(rig: _Rig) -> None:
    rig.add("a")
    rig.start("a")
    await asyncio.sleep(0)
    rig.add("b")
    rig.start("b")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _missed_delivery(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    # The extractor takes audio after a 1 ms gap as a continuation of what it buffered.
    await rig.deliver({"a": rig.chunks(1, duration_ms=1)})
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _missed_chunk_within_delivery(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    # One audio object for every chunk, so only the timestamps tell them apart.
    chunks = rig.chunks(8, duration_ms=25)
    chunks = [replace(chunk, data=chunks[0].data) for chunk in chunks]
    await rig.deliver({"a": chunks, "b": [*chunks[:2], *chunks[3:]]})
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})


async def _different_audio_at_the_same_time(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    chunks = rig.chunks(1)
    await rig.deliver({"a": chunks, "b": chunks})
    for _ in range(3):
        chunks_a = rig.chunks(1)
        rig.skip_ms(-100)
        await rig.deliver({"a": chunks_a, "b": rig.chunks(1)})


async def _config_change(rig: _Rig) -> None:
    rig.add("a")
    rig.add("b")
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks})
    # At this rate the first frame "b" sends after the change waits for the hop since its
    # last one. "new" has no last frame.
    rig.request("b", rate_max=5, loudness=False)
    rig.add("new", rate_max=5, loudness=False)
    for _ in range(3):
        chunks = rig.chunks(1)
        await rig.deliver({"a": chunks, "b": chunks, "new": chunks})


@pytest.mark.parametrize(
    ("scenario", "extractor_runs"),
    [
        # 11 chunks, once for the config of "a" and "b" and once for each other config.
        (_steady, 44),
        (_beats, 8),
        # 3 chunks for "a" and "b", then 3 for them and 3 for the two that joined together.
        (_late_join, 9),
        (_restart_within_stream, 6),
        (_stream_clear, 6),
        (_stream_clear_from, 7),
        # 2 chunks shared, 1 for "a" alone, 2 for each role, then 3 shared after the clear.
        (_stream_clear_from_after_leaving, 10),
        # 2 chunks shared, then 3 shared after the clear.
        (_stream_clear_from_in_the_first_delivery, 5),
        # 2 chunks shared, 1 for "a" alone, 1 for each role, then 3 shared after the clear.
        (_stream_clear_from_in_a_new_role_s_first_delivery, 9),
        (_started_on_separate_loop_turns, 3),
        # 7 chunks for "a". "b" runs its own extractor for the 3 chunks after the one it missed.
        (_missed_delivery, 10),
        # 11 chunks for "a". The extractor of "b" runs for the 2 chunks it got before the one
        # it missed and for the 8 after it.
        (_missed_chunk_within_delivery, 21),
        # 1 chunk shared, then 3 for each role.
        (_different_audio_at_the_same_time, 7),
        # 3 chunks shared, then 3 for "a", 3 for "b" and 3 for "new".
        (_config_change, 12),
    ],
)
async def test_sharing_roles_send_what_roles_with_own_extractors_send(
    scenario: Callable[[_Rig], Awaitable[None]],
    extractor_runs: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every role sends the same binaries with a shared analysis as with its own extractor."""
    own = _Rig(shared=False)
    await scenario(own)

    runs = 0
    process_chunk = VisualizerFeatureExtractor.process_chunk

    def counting_process_chunk(
        self: VisualizerFeatureExtractor, pcm: bytes, timestamp_us: int
    ) -> list:
        nonlocal runs
        runs += 1
        return process_chunk(self, pcm, timestamp_us)

    monkeypatch.setattr(VisualizerFeatureExtractor, "process_chunk", counting_process_chunk)
    shared = _Rig(shared=True)
    await scenario(shared)

    for name in own._roles:  # noqa: SLF001
        assert own.sent(name)
        assert shared.sent(name) == own.sent(name)
    assert runs == extractor_runs


async def test_analysis_keeps_no_chunks_after_the_delivery() -> None:
    """The shared analysis holds a chunk's audio and frames only until the loop runs again."""
    rig = _Rig(shared=True)
    rig.add("a")

    await rig.deliver({"a": rig.chunks(2)})

    feed = rig._roles["a"]._shared_feed  # noqa: SLF001
    assert feed is not None
    assert not feed._analysis._chunks  # noqa: SLF001
