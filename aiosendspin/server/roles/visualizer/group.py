"""VisualizerGroupRole - group-level visualizer coordination."""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from aiosendspin.models.visualizer import BeatAvailability, BeatTiming
from aiosendspin.server.roles.base import GroupRole, Role
from aiosendspin.server.roles.visualizer.features import VisualizerFeatureExtractor
from aiosendspin.server.roles.visualizer.packing import pack_extracted_frame
from aiosendspin.server.roles.visualizer.types import (
    DownbeatAwareRole,
    VisualizerRoleProtocol,
)

if TYPE_CHECKING:
    import asyncio

    from aiosendspin.models.types import BinaryMessageType
    from aiosendspin.models.visualizer import StreamStartVisualizer
    from aiosendspin.server.group import SendspinGroup
    from aiosendspin.server.roles.base import AudioChunk

# The packed binaries of each extractor frame of a chunk, by frame timestamp.
PackedFrames = list[tuple[int, list[tuple["BinaryMessageType", bytes]]]]


@dataclass(frozen=True, slots=True)
class _AnalyzedChunk:
    """The packed frames of one audio chunk and the extractor's last periodic frame after it."""

    timestamp_us: int
    data: bytes
    frames: PackedFrames
    last_emit_ts_us: int | None


class _SharedAnalysis:
    """One feature extractor for the roles that feed it the same chunks from its first one."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        sample_rate: int,
        channels: int,
        config: StreamStartVisualizer,
        last_emit_ts_us: int | None,
    ) -> None:
        self._loop = loop
        self.config = config
        self.start_last_emit_ts_us = last_emit_ts_us
        self._new_extractor = partial(
            VisualizerFeatureExtractor,
            sample_rate=sample_rate,
            channels=channels,
            config=config,
            last_emit_ts_us=last_emit_ts_us,
        )
        self.extractor = self._new_extractor()
        self.feeds: weakref.WeakSet[SharedAnalysisFeed] = weakref.WeakSet()
        # The chunks of the current delivery. The first is this analysis' chunk `_first_index`.
        self._chunks: list[_AnalyzedChunk] = []
        self._first_index = 0
        # The extractor as it was before `_chunks`, kept while several roles feed it.
        self._start: VisualizerFeatureExtractor | None = None

    @property
    def joinable(self) -> bool:
        """Whether a role that starts now can still take every chunk this analysis got."""
        return self._first_index == 0

    @property
    def untouched(self) -> bool:
        """Whether this analysis has not analyzed a chunk yet."""
        return self._first_index == 0 and not self._chunks

    def analyze(self, index: int, chunk: AudioChunk) -> _AnalyzedChunk | None:
        """Return the analysis of `chunk` as chunk `index`, None when that was another chunk."""
        offset = index - self._first_index
        if offset < len(self._chunks):
            analyzed = self._chunks[offset]
            if analyzed.data is chunk.data and analyzed.timestamp_us == chunk.timestamp_us:
                return analyzed
            return None
        if not self._chunks:
            if self._first_index and len(self.feeds) > 1:
                self._start = copy.deepcopy(self.extractor)
            # The push stream hands a chunk to all its roles before it returns to the loop.
            self._loop.call_soon(self._end_delivery)
        frames = self.extractor.process_chunk(chunk.data, chunk.timestamp_us)
        analyzed = _AnalyzedChunk(
            timestamp_us=chunk.timestamp_us,
            data=chunk.data,
            frames=[
                (frame.timestamp_us, pack_extracted_frame(frame, self.config.types))
                for frame in frames
            ],
            last_emit_ts_us=self.extractor.last_emit_ts_us,
        )
        self._chunks.append(analyzed)
        return analyzed

    def extractor_at(self, index: int) -> VisualizerFeatureExtractor:
        """Return a new extractor in the state this one had before chunk `index`."""
        if self._first_index == 0:
            extractor = self._new_extractor()
        else:
            assert self._start is not None
            extractor = copy.deepcopy(self._start)
        for analyzed in self._chunks[: index - self._first_index]:
            extractor.process_chunk(analyzed.data, analyzed.timestamp_us)
        return extractor

    def _end_delivery(self) -> None:
        """Drop the delivery's chunks, after handing each role that missed one its own extractor."""
        next_index = self._first_index + len(self._chunks)
        for feed in list(self.feeds):
            if feed.index < next_index:
                feed.continue_alone(self.extractor_at(feed.index))
                self.feeds.discard(feed)
        self._first_index = next_index
        self._chunks.clear()
        self._start = None


class SharedAnalysisFeed:
    """One role's place in an analysis it shares with the group's other roles."""

    def __init__(self, analysis: _SharedAnalysis) -> None:
        """Start at the analysis' first chunk."""
        self._analysis = analysis
        self.index = 0
        self._last_emit_ts_us = analysis.start_last_emit_ts_us
        self._own_extractor: VisualizerFeatureExtractor | None = None
        analysis.feeds.add(self)

    @property
    def config(self) -> StreamStartVisualizer:
        """Stream configuration the analysis was created for."""
        return self._analysis.config

    @property
    def last_emit_ts_us(self) -> int | None:
        """Timestamp of the last periodic frame this role got, None before the first."""
        return self._last_emit_ts_us

    @property
    def lookahead_us(self) -> int:
        """How far a chunk's end runs ahead of the latest frame it can produce."""
        return self._analysis.extractor.lookahead_us

    def process_chunk(self, chunk: AudioChunk) -> PackedFrames | None:
        """Return the next chunk's packed frames, None once the role needs its own extractor."""
        if self._own_extractor is not None:
            return None
        analyzed = self._analysis.analyze(self.index, chunk)
        if analyzed is None:
            return None
        self.index += 1
        self._last_emit_ts_us = analyzed.last_emit_ts_us
        return analyzed.frames

    def continue_alone(self, extractor: VisualizerFeatureExtractor) -> None:
        """Leave the analysis with `extractor`, which is in the state of this role's chunks."""
        self._own_extractor = extractor

    def take_extractor(self) -> VisualizerFeatureExtractor:
        """Return an extractor that got exactly the chunks this role got."""
        return self._own_extractor or self._analysis.extractor_at(self.index)


class VisualizerGroupRole(GroupRole):
    """VisualizerGroupRole - group-level visualizer coordination.

    Reliable beat extraction is too computationally intensive to run on
    the fly, so the schedule is not calculated inside aiosendspin. The
    embedding server is responsible for computing beats offline and
    feeding them in via `append_beat_schedule()`.

    The group role is shared across all visualizer wire versions
    (`visualizer@v1`, …). Only members that satisfy
    `VisualizerRoleProtocol` are treated as beat-capable; other wire
    versions that lack the protocol attributes are silently skipped.
    """

    role_family = "visualizer"

    def __init__(self, group: SendspinGroup) -> None:
        """Initialize VisualizerGroupRole."""
        super().__init__(group)
        self._current_beats: list[BeatTiming] = []
        self._beat_availability: BeatAvailability = BeatAvailability.PENDING
        self._tracks_downbeats = False
        # The analyses a role that starts now can join, by what their frames depend on.
        self._joinable_analyses: weakref.WeakValueDictionary[tuple[object, ...], _SharedAnalysis]
        self._joinable_analyses = weakref.WeakValueDictionary()

    @property
    def current_beats(self) -> list[BeatTiming]:
        """Snapshot of beats in the current schedule."""
        return list(self._current_beats)

    @property
    def beat_availability(self) -> BeatAvailability:
        """Current beat availability for this source."""
        return self._beat_availability

    @property
    def beats_wanted(self) -> bool:
        """True if any subscribed visualizer client wants beats.

        The server should gate beat computation on this: skip the
        (expensive) beat analysis while it is False. It reflects
        membership live, so a client joining mid-stream flips it True
        on the next read. Re-check it on the client/group membership
        events the server already receives.
        """
        return any(
            member.wants_beats
            for member in self._members
            if isinstance(member, VisualizerRoleProtocol)
        )

    def set_tracks_downbeats(self, *, tracks: bool) -> None:
        """Declare whether the appended beats identify bar starts.

        Default is False: clients get no downbeat flag, whatever
        `BeatTiming.is_downbeat` says. Call before `append_beat_schedule()`.
        The value holds until the next call, also across cleared schedules.
        It applies to all beats not yet sent, including stored ones replayed
        to late joiners, so clear the schedule before changing it.
        """
        self._tracks_downbeats = tracks
        for role in list(self._members):
            if isinstance(role, DownbeatAwareRole):
                role.set_tracks_downbeats(tracks=tracks)

    def set_beat_availability(self, availability: BeatAvailability) -> None:
        """Declare whether beats will arrive for the current source.

        Default is `PENDING`: beats may still arrive via
        `append_beat_schedule()`; roles defer `beat` in
        `stream/start.types` until the first schedule lands.

        `UNAVAILABLE` tells subscribers no beats will arrive for this
        source — `beat` stays out of the negotiated types and any
        currently stored schedule is dropped (a late joiner must not
        receive stale beats for a source that has been declared
        UNAVAILABLE).
        """
        self._beat_availability = availability
        if availability is BeatAvailability.UNAVAILABLE:
            self._current_beats = []
        # Snapshot members: callbacks may synchronously re-enter the
        # group (e.g. send_binary → backpressure → role disconnect →
        # unsubscribe → _members.remove).
        for role in list(self._members):
            if isinstance(role, VisualizerRoleProtocol):
                role.set_beat_availability(availability)

    def on_member_join(self, role: Role) -> None:
        """Replay downbeat tracking, availability + current schedule to a fresh beat-capable role.

        Roles that don't want beats are skipped (avoids replaying a
        whole-track schedule onto a wire that can't carry it). The
        schedule is filtered to future-only beats relative to the
        current playhead so the joining role's wire-ts guard doesn't
        burn cycles dropping every past beat one by one.
        """
        if not isinstance(role, VisualizerRoleProtocol):
            return
        if isinstance(role, DownbeatAwareRole):
            role.set_tracks_downbeats(tracks=self._tracks_downbeats)
        role.set_beat_availability(self._beat_availability)
        if not role.wants_beats:
            return
        role.clear_beats()
        if not self._current_beats:
            return
        now_us = self._group._server.clock.now_us()  # noqa: SLF001
        future_beats = [b for b in self._current_beats if b.timestamp_us >= now_us]
        if future_beats:
            role.append_beats(future_beats)

    def on_member_leave(self, role: Role) -> None:  # noqa: ARG002
        """No-op override.

        Per-member state (timers, pending queues) is cleaned by the
        role's own `on_disconnect`. The base `GroupRole.unsubscribe`
        removes the member from `self._members` for us. Documented
        here so future maintainers don't add a cleanup that duplicates
        the role-side teardown.
        """
        return

    def append_beat_schedule(self, beats: list[BeatTiming]) -> None:
        """Append upcoming beats and broadcast to subscribers.

        Each BeatTiming carries its server-clock timestamp and a
        downbeat flag. Timestamps within a single call must be strictly
        increasing. Adjacent calls may share a boundary ts (server feeds
        `[..100]` then `[100..200]`); the duplicate head is dropped so
        producers don't have to shift timestamps by 1 µs.

        No-op when availability is `UNAVAILABLE`.
        """
        if self._beat_availability is BeatAvailability.UNAVAILABLE:
            return
        # Snapshot the caller's list so post-call mutations can't change
        # what subscribers see, and so validation runs against a stable
        # iteration order.
        snapshot = list(beats)
        if not snapshot:
            return
        last_ts = self._current_beats[-1].timestamp_us if self._current_beats else None
        # Allow a shared-boundary duplicate at the head (segment seam),
        # then require strictly-increasing inside the segment.
        if last_ts is not None and snapshot and snapshot[0].timestamp_us == last_ts:
            snapshot = snapshot[1:]
        for beat in snapshot:
            if last_ts is not None and beat.timestamp_us <= last_ts:
                raise ValueError(
                    f"beat timestamps must be strictly increasing; "
                    f"got {beat.timestamp_us} after {last_ts}"
                )
            last_ts = beat.timestamp_us
        if not snapshot:
            return
        self._current_beats.extend(snapshot)
        new_segment = list(snapshot)
        for role in list(self._members):
            if isinstance(role, VisualizerRoleProtocol):
                role.append_beats(new_segment)

    def clear_beat_schedule(self, *, from_us: int | None = None) -> None:
        """Drop the stored schedule and broadcast a clear marker.

        Also resets availability to `PENDING` — each track starts fresh,
        so a previous `UNAVAILABLE` declaration does not silently
        block the next track's schedule. Server can redeclare
        `UNAVAILABLE` after the next `append_beat_schedule` if needed.

        With `from_us`, only the stored beats at or after it are dropped and
        nothing is broadcast. Use it after `PushStream.clear_from()`, which
        already drops those beats from the roles.
        """
        if from_us is not None:
            self._current_beats = [b for b in self._current_beats if b.timestamp_us < from_us]
            return
        self._current_beats = []
        self._beat_availability = BeatAvailability.PENDING
        for role in list(self._members):
            if isinstance(role, VisualizerRoleProtocol):
                role.clear_beats()
                role.set_beat_availability(BeatAvailability.PENDING)

    def _join_shared_analysis(
        self,
        config: StreamStartVisualizer,
        *,
        sample_rate: int,
        channels: int,
        last_emit_ts_us: int | None,
        cleared: bool = False,
    ) -> SharedAnalysisFeed:
        """Return a feed of the analysis for roles starting with this config and last frame."""
        key = (
            frozenset(config.types) - {"beat"},
            config.rate_max,
            config.spectrum,
            sample_rate,
            channels,
            last_emit_ts_us,
        )
        analysis = self._joinable_analyses.get(key)
        # A cleared role only shares with the roles cleared with it, not with audio from before.
        if analysis is None or not (analysis.untouched if cleared else analysis.joinable):
            analysis = _SharedAnalysis(
                self._group._server.loop,  # noqa: SLF001
                sample_rate=sample_rate,
                channels=channels,
                config=config,
                last_emit_ts_us=last_emit_ts_us,
            )
            self._joinable_analyses[key] = analysis
        return SharedAnalysisFeed(analysis)
