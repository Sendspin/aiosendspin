"""Tests for ArtworkGroupRole events."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from dataclasses import replace
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from aiosendspin.clock import ManualClock
from aiosendspin.models import BINARY_HEADER_SIZE
from aiosendspin.models.artwork import ArtworkChannel, ClientHelloArtworkSupport
from aiosendspin.models.types import ArtworkSource, PictureFormat
from aiosendspin.server.roles.artwork.events import ArtworkClearedEvent, ArtworkUpdatedEvent
from aiosendspin.server.roles.artwork.group import ArtworkGroupRole, _encode_slots
from aiosendspin.server.roles.artwork.v1 import ArtworkV1Role
from aiosendspin.util import create_task


def _make_group_stub() -> MagicMock:
    group = MagicMock()
    group._server = MagicMock()  # noqa: SLF001
    group._server.clock.now_us.return_value = 123_456  # noqa: SLF001
    return group


@pytest.mark.asyncio
async def test_set_album_artwork_emits_updated_event() -> None:
    """Setting album artwork emits ArtworkUpdatedEvent."""
    group = _make_group_stub()
    agr = ArtworkGroupRole(group)

    image = Image.new("RGB", (320, 240), (255, 0, 0))
    await agr.set_album_artwork(image)

    group._signal_event.assert_called_once()  # noqa: SLF001
    event = group._signal_event.call_args.args[0]  # noqa: SLF001
    assert isinstance(event, ArtworkUpdatedEvent)
    assert event.source == ArtworkSource.ALBUM
    assert event.timestamp_us == 123_456
    assert event.width == 320
    assert event.height == 240


@pytest.mark.asyncio
async def test_clear_album_artwork_emits_cleared_event() -> None:
    """Clearing album artwork emits ArtworkClearedEvent."""
    group = _make_group_stub()
    agr = ArtworkGroupRole(group)
    image = Image.new("RGB", (100, 100), (0, 255, 0))
    await agr.set_album_artwork(image)
    group._signal_event.reset_mock()  # noqa: SLF001

    await agr.set_album_artwork(None)

    group._signal_event.assert_called_once()  # noqa: SLF001
    event = group._signal_event.call_args.args[0]  # noqa: SLF001
    assert isinstance(event, ArtworkClearedEvent)
    assert event.source == ArtworkSource.ALBUM
    assert event.timestamp_us == 123_456
    assert agr.get_album_artwork() is None


def test_encode_letterboxes_to_the_declared_dimensions() -> None:
    """An off-aspect source is padded to exactly the declared size, never cropped."""
    agr = ArtworkGroupRole(_make_group_stub())
    image = Image.new("RGB", (400, 400), (255, 0, 0))

    encoded = agr._process_and_encode_image(image, 800, 480, PictureFormat.PNG)  # noqa: SLF001

    with Image.open(BytesIO(encoded)) as decoded:
        assert decoded.size == (800, 480)
        assert decoded.convert("RGB").getpixel((0, 0)) == (0, 0, 0)


def test_encode_fits_a_wide_image_into_a_one_pixel_channel() -> None:
    """A fitted side that rounds below one pixel is kept at one."""
    agr = ArtworkGroupRole(_make_group_stub())
    image = Image.new("RGB", (3, 2), (255, 0, 0))

    encoded = agr._process_and_encode_image(image, 1, 1, PictureFormat.PNG)  # noqa: SLF001

    with Image.open(BytesIO(encoded)) as decoded:
        assert decoded.size == (1, 1)


# DEPRECATED(spec-pr-168): remove in aiosendspin <version>
def test_encode_still_supports_bmp() -> None:
    """A client declaring the removed 'bmp' format still gets a BMP image."""
    agr = ArtworkGroupRole(_make_group_stub())
    image = Image.new("RGB", (400, 400), (255, 0, 0))

    encoded = agr._process_and_encode_image(image, 320, 320, PictureFormat.BMP)  # noqa: SLF001

    with Image.open(BytesIO(encoded)) as decoded:
        assert decoded.format == "BMP"


_CHANNEL = ArtworkChannel(source=ArtworkSource.ALBUM, format=PictureFormat.PNG, width=2, height=2)


class _Member:
    """Artwork role recording what it is sent, as (red value or None, timestamp)."""

    role_id = "artwork@v1"

    def __init__(self, *, can_cancel: bool = True, size: int = 2) -> None:
        self.sent: list[tuple[int | None, int] | tuple[str]] = []
        self.channels = {0: replace(_CHANNEL, width=size, height=size)}
        self._can_cancel = can_cancel

    def get_channel_configs(self) -> dict[int, ArtworkChannel]:
        return self.channels

    def send_artwork(self, _channel: int, image_data: bytes, timestamp_us: int) -> None:
        with Image.open(BytesIO(image_data)) as image:
            self.sent.append((image.getpixel((0, 0))[0], timestamp_us))

    def send_artwork_cleared(self, _channel: int, timestamp_us: int) -> None:
        self.sent.append((None, timestamp_us))

    def cancel_scheduled_artwork(self, _channel: int) -> bool:
        self.sent.append(("cancel",))
        return self._can_cancel

    def uses_single_message_framing(self) -> bool:
        return not self._can_cancel


def _make_scheduling_group() -> tuple[MagicMock, ManualClock]:
    clock = ManualClock(now_us_value=1_000_000)
    group = MagicMock()
    group._server.clock = clock  # noqa: SLF001
    return group, clock


def _image(red: int) -> Image.Image:
    return Image.new("RGB", (2, 2), (red, 0, 0))


def _gate_encoding(
    agr: ArtworkGroupRole,
    monkeypatch: pytest.MonkeyPatch,
    *,
    started: threading.Event | None = None,
) -> threading.Event:
    """Hold every image encode until the returned event is set."""
    release = threading.Event()
    encode = agr._process_and_encode_image  # noqa: SLF001

    def _gated(*args: Any) -> bytes:
        if started is not None:
            started.set()
        release.wait(5)
        return encode(*args)

    monkeypatch.setattr(agr, "_process_and_encode_image", _gated)
    return release


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_scheduled_artwork_is_sent_and_takes_effect_later() -> None:
    """Future artwork is sent with its timestamp, reported now, and current once due."""
    group, clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    member = _Member()
    agr._members = [member]  # type: ignore[list-item]  # noqa: SLF001
    await agr.set_album_artwork(_image(1))

    await agr.set_album_artwork(_image(2), timestamp_us=1_500_000)

    assert member.sent == [(1, 1_000_000), (2, 1_500_000)]
    event = group._signal_event.call_args.args[0]  # noqa: SLF001
    assert isinstance(event, ArtworkUpdatedEvent)
    assert event.timestamp_us == 1_500_000
    current = agr.get_album_artwork()
    assert current is not None
    assert current.getpixel((0, 0)) == (1, 0, 0)
    clock.advance_us(500_000)
    current = agr.get_album_artwork()
    assert current is not None
    assert current.getpixel((0, 0)) == (2, 0, 0)


@pytest.mark.asyncio
async def test_late_join_gets_current_then_scheduled_artwork() -> None:
    """A joining member gets the current image as of now, then the scheduled clear."""
    group, clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    await agr.set_album_artwork(None, timestamp_us=1_500_000)
    clock.advance_us(100_000)

    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()

    assert member.sent == [(1, 1_100_000), (None, 1_500_000)]


@pytest.mark.asyncio
async def test_join_without_artwork_clears_the_channel() -> None:
    """A member joining a group with no artwork gets a clear, not the image it still shows."""
    group, _ = _make_scheduling_group()
    agr = ArtworkGroupRole(group)

    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()

    assert member.sent == [(None, 1_000_000)]


@pytest.mark.asyncio
async def test_late_join_after_scheduled_artwork_took_effect() -> None:
    """Once due, scheduled artwork is the joining member's current image."""
    group, clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(2), timestamp_us=1_500_000)
    clock.advance_us(500_000)

    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()

    assert member.sent == [(2, 1_500_000)]


@pytest.mark.asyncio
async def test_artwork_set_during_replay_is_sent_after_it() -> None:
    """Artwork set while a replay is encoding reaches the member after the replay."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    await agr.set_album_artwork(_image(2), timestamp_us=1_500_000)
    member = _Member()

    agr.subscribe(member)  # type: ignore[arg-type]
    await agr.set_album_artwork(_image(3), timestamp_us=1_600_000)
    await _settle()

    assert member.sent == [(1, 1_000_000), (2, 1_500_000), (3, 1_600_000)]


@pytest.mark.asyncio
async def test_warm_reconnect_replay_waits_for_send_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member rejoining while a send to it is encoding gets the replay after that send."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    release = _gate_encoding(agr, monkeypatch)

    send = asyncio.create_task(agr.set_album_artwork(_image(2), timestamp_us=1_500_000))
    lock = agr._send_lock(member, 0)  # type: ignore[arg-type]  # noqa: SLF001
    while not lock.locked():  # noqa: ASYNC110
        await asyncio.sleep(0)
    agr.unsubscribe(member)  # type: ignore[arg-type]
    agr.subscribe(member)  # type: ignore[arg-type]
    release.set()
    await send
    await _settle()

    assert member.sent == [(1, 1_000_000), (2, 1_500_000), (1, 1_000_000), (2, 1_500_000)]


@pytest.mark.asyncio
async def test_direct_update_skips_a_member_that_moved_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the display that stayed gets the shared image after the new group's replay."""
    old = ArtworkGroupRole(_make_group_stub())
    new = ArtworkGroupRole(_make_group_stub())
    await new.set_album_artwork(_image(200))
    moving, staying = _Member(), _Member()
    for member in (moving, staying):
        old.subscribe(member)  # type: ignore[arg-type]
    started = threading.Event()
    release = _gate_encoding(old, monkeypatch, started=started)

    send = asyncio.create_task(old.set_album_artwork(_image(10)))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        old.unsubscribe(moving)  # type: ignore[arg-type]
        new.subscribe(moving)  # type: ignore[arg-type]
        await new._replay_tasks[moving][0]  # noqa: SLF001
    finally:
        release.set()
        await send

    assert staying.sent == [(None, 123_456), (10, 123_456)]
    assert moving.sent == [(None, 123_456), (200, 123_456)]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["clear", "cancel"])
async def test_member_leave_skips_queued_artwork_changes(operation: str) -> None:
    """A queued clear or cancellation cannot discard artwork from the next group."""
    old = ArtworkGroupRole(_make_group_stub())
    member = _Member()
    old.subscribe(member)  # type: ignore[arg-type]
    await old.set_album_artwork(_image(10), timestamp_us=1_500_000)
    member.sent.clear()

    async with old._send_lock(member, 0):  # noqa: SLF001
        if operation == "clear":
            update = create_task(old.set_album_artwork(None))
        else:
            update = create_task(old.cancel_scheduled(ArtworkSource.ALBUM))
        # Let the per-channel send reach the lock before the member leaves.
        await asyncio.sleep(0)
        old.unsubscribe(member)  # type: ignore[arg-type]
    await update

    assert member.sent == []


@pytest.mark.asyncio
async def test_member_leave_stops_its_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replay still encoding when the member leaves sends nothing."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    member = _Member()
    release = _gate_encoding(agr, monkeypatch)

    agr.subscribe(member)  # type: ignore[arg-type]
    agr.unsubscribe(member)  # type: ignore[arg-type]
    release.set()
    await _settle()

    assert member.sent == []


@pytest.mark.asyncio
async def test_cancel_scheduled_artwork() -> None:
    """Cancelling asks each member to drop the scheduled image and keeps the current one."""
    group, clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    member = _Member()
    legacy = _Member(can_cancel=False)
    agr._members = [member, legacy]  # type: ignore[list-item]  # noqa: SLF001
    await agr.set_album_artwork(_image(1))
    await agr.set_album_artwork(_image(2), timestamp_us=1_500_000)
    clock.advance_us(100_000)

    await agr.cancel_scheduled(ArtworkSource.ALBUM)
    await agr.cancel_scheduled(ArtworkSource.ALBUM)
    await agr.cancel_scheduled(ArtworkSource.ARTIST)

    assert member.sent[2:] == [("cancel",)]
    assert legacy.sent[2:] == [("cancel",), (1, 1_100_000)]
    clock.advance_us(500_000)
    current = agr.get_album_artwork()
    assert current is not None
    assert current.getpixel((0, 0)) == (1, 0, 0)


@pytest.mark.asyncio
async def test_replacing_scheduled_artwork_restates_current_for_single_message_clients() -> None:
    """A single-message client gets the current image restated, then a farther image once due."""
    group, clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    client = MagicMock()
    client.info.artwork_support = ClientHelloArtworkSupport(channels=[_CHANNEL])
    client._server.clock = clock  # noqa: SLF001
    client._server.artwork_max_side_px = 4096  # noqa: SLF001
    client.group.group_role.return_value = agr
    legacy_sent: list[tuple[int | None, int]] = []

    def _record(data: bytes, *, timestamp_us: int, **_: Any) -> None:
        image = data[BINARY_HEADER_SIZE:]
        if not image:
            legacy_sent.append((None, timestamp_us))
            return
        with Image.open(BytesIO(image)) as decoded:
            legacy_sent.append((decoded.getpixel((0, 0))[0], timestamp_us))

    client.send_binary.side_effect = _record
    legacy = ArtworkV1Role(client=client)
    legacy.on_connect()
    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    await agr.set_album_artwork(_image(1))
    await agr.set_album_artwork(_image(2), timestamp_us=2_000_000)
    far_us = 31_000_000

    await agr.set_album_artwork(_image(3), timestamp_us=far_us)
    await _settle()

    assert legacy_sent == [(None, 1_000_000), (1, 1_000_000), (1, 1_000_000)]
    assert member.sent == [(None, 1_000_000), (1, 1_000_000), (2, 2_000_000), (3, far_us)]
    clock.now_us_value = far_us
    legacy._queue_changed.set()  # noqa: SLF001
    await _settle()
    assert legacy_sent[3:] == [(3, far_us)]
    legacy.on_disconnect()


@pytest.mark.asyncio
async def test_replaced_replays_copy_one_image_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replay replaced while encoding keeps the next one from copying the image until done."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    image = _image(1)
    await agr.set_album_artwork(image)
    copies = 0
    copy = image.copy

    def _counted_copy() -> Image.Image:
        nonlocal copies
        copies += 1
        return copy()

    monkeypatch.setattr(image, "copy", _counted_copy)
    member = _Member()
    release = _gate_encoding(agr, monkeypatch)

    for _ in range(5):
        agr.send_current_artwork(member)  # type: ignore[arg-type]
        await _settle()
    copies_while_encoding = copies
    release.set()
    await _settle()

    assert copies_while_encoding == 1
    assert member.sent == [(1, 1_000_000)]


@pytest.mark.asyncio
async def test_encodes_for_many_members_run_two_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Members joining together never have more than two encodes running at once."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    release = threading.Event()
    counter = threading.Lock()
    running = 0
    peak = 0
    encode = agr._process_and_encode_image  # noqa: SLF001

    def _counted(*args: Any) -> bytes:
        nonlocal running, peak
        with counter:
            running += 1
            peak = max(peak, running)
        release.wait(5)
        with counter:
            running -= 1
        return encode(*args)

    monkeypatch.setattr(agr, "_process_and_encode_image", _counted)
    members = [_Member(size=size) for size in (2, 3, 4)]

    for member in members:
        agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    release.set()
    await _settle()

    assert peak <= 2
    assert all(member.sent == [(1, 1_000_000)] for member in members)


@pytest.mark.asyncio
async def test_replays_waiting_for_a_worker_copy_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replays replaced while both workers are busy never copy the image."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    image = _image(1)
    await agr.set_album_artwork(image)
    copies = 0
    copy = image.copy

    def _counted_copy() -> Image.Image:
        nonlocal copies
        copies += 1
        return copy()

    monkeypatch.setattr(image, "copy", _counted_copy)
    release = _gate_encoding(agr, monkeypatch)
    for member in (_Member(size=2), _Member(size=3)):
        agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    waiting = _Member(size=4)

    for _ in range(5):
        agr.send_current_artwork(waiting)  # type: ignore[arg-type]
        await _settle()
    copies_while_busy = copies
    release.set()
    await _settle()

    assert copies_while_busy == 2
    assert waiting.sent == [(1, 1_000_000)]


@pytest.mark.asyncio
async def test_groups_share_the_encode_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A group whose encode waits for another group's workers copies nothing yet."""
    image = _image(1)
    roles = [ArtworkGroupRole(_make_scheduling_group()[0]) for _ in range(2)]
    for agr in roles:
        await agr.set_album_artwork(image)
    copies = 0
    copy = image.copy

    def _counted_copy() -> Image.Image:
        nonlocal copies
        copies += 1
        return copy()

    monkeypatch.setattr(image, "copy", _counted_copy)
    releases = [_gate_encoding(agr, monkeypatch) for agr in roles]
    busy, waiting = roles
    for member in (_Member(size=2), _Member(size=3)):
        busy.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    member = _Member()
    waiting.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    copies_while_busy = copies
    for release in releases:
        release.set()
    await _settle()

    assert copies_while_busy == 2
    assert member.sent == [(1, 1_000_000)]


@pytest.mark.asyncio
async def test_members_share_one_encode_per_channel_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Members asking for the same size and format get the bytes of one encode."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    members = [_Member() for _ in range(5)]
    members[2].channels = {0: replace(_CHANNEL, width=3)}
    members[3].channels = {0: replace(_CHANNEL, height=3)}
    members[4].channels = {0: replace(_CHANNEL, format=PictureFormat.JPEG)}
    agr._members = members  # type: ignore[assignment]  # noqa: SLF001
    encodes = 0
    encode = agr._process_and_encode_image  # noqa: SLF001

    def _counted(*args: Any) -> bytes:
        nonlocal encodes
        encodes += 1
        return encode(*args)

    monkeypatch.setattr(agr, "_process_and_encode_image", _counted)

    await agr.set_album_artwork(_image(1))

    assert encodes == 4
    assert members[0].sent == members[1].sent == [(1, 1_000_000)]


@pytest.mark.asyncio
async def test_member_leaving_mid_encode_keeps_the_send_to_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member leaving while the encode it shares runs does not stop the other's send."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    release = _gate_encoding(agr, monkeypatch)
    leaving, staying = _Member(), _Member()
    for member in (leaving, staying):
        agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()

    agr.unsubscribe(leaving)  # type: ignore[arg-type]
    release.set()
    await _settle()

    assert leaving.sent == []
    assert staying.sent == [(1, 1_000_000)]


@pytest.mark.asyncio
async def test_encode_failing_after_its_replay_left_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An encode that fails after its member left is logged, not left unretrieved."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    started = threading.Event()
    release = threading.Event()

    def _failing(*_: Any) -> bytes:
        started.set()
        release.wait(5)
        raise ValueError("encode failed")

    monkeypatch.setattr(agr, "_process_and_encode_image", _failing)
    member = _Member()
    agr.subscribe(member)  # type: ignore[arg-type]
    assert await asyncio.to_thread(started.wait, 5)

    with caplog.at_level("DEBUG"):
        agr.unsubscribe(member)  # type: ignore[arg-type]
        await _settle()
        release.set()
        await _settle()
        gc.collect()

    failures = [record for record in caplog.records if record.exc_info]
    assert [record.name for record in failures] == ["aiosendspin.server.roles.artwork.group"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["disable_channel", "leave"])
async def test_encode_waiting_for_a_worker_is_skipped_once_nobody_needs_it(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """A member that turns its channel off or leaves while its encode waits is never encoded."""
    group, _clock = _make_scheduling_group()
    agr = ArtworkGroupRole(group)
    await agr.set_album_artwork(_image(1))
    encodes = 0
    encode = agr._process_and_encode_image  # noqa: SLF001

    def _counted(*args: Any) -> bytes:
        nonlocal encodes
        encodes += 1
        return encode(*args)

    monkeypatch.setattr(agr, "_process_and_encode_image", _counted)
    release = _gate_encoding(agr, monkeypatch)
    for member in (_Member(size=2), _Member(size=3)):
        agr.subscribe(member)  # type: ignore[arg-type]
    await _settle()
    waiting = _Member(size=4)
    agr.subscribe(waiting)  # type: ignore[arg-type]
    await _settle()

    if stop == "leave":
        agr.unsubscribe(waiting)  # type: ignore[arg-type]
    else:
        waiting.channels = {}
    release.set()
    await _settle()

    assert encodes == 2
    assert waiting.sent == []


def test_a_loop_whose_encodes_waited_is_freed_once_closed() -> None:
    """The shared encode limit does not keep a closed event loop alive."""

    async def _wait_for_a_slot() -> None:
        slots = _encode_slots()
        held = 0
        while not slots.locked():
            await slots.acquire()
            held += 1
        waiter = asyncio.ensure_future(slots.acquire())
        await asyncio.sleep(0)
        for _ in range(held):
            slots.release()
        await waiter
        slots.release()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(_wait_for_a_slot())
    loop.close()
    freed = weakref.ref(loop)
    del loop
    gc.collect()

    assert freed() is None
