"""ArtworkGroupRole - group-level artwork coordination."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakValueDictionary

from PIL import Image

from aiosendspin.models import BinaryMessageType, pack_binary_header_raw
from aiosendspin.models.artwork import ArtworkChannel
from aiosendspin.models.types import ArtworkSource, PictureFormat
from aiosendspin.server.roles.artwork.events import ArtworkClearedEvent, ArtworkUpdatedEvent
from aiosendspin.server.roles.artwork.types import ArtworkRoleProtocol
from aiosendspin.server.roles.base import GroupRole, Role
from aiosendspin.server.roles.scheduled_state import ScheduledRoleState
from aiosendspin.util import create_task

if TYPE_CHECKING:
    from aiosendspin.server.group import SendspinGroup


logger = logging.getLogger(__name__)

type _Waiter = tuple[ArtworkRoleProtocol, int, ArtworkChannel]

# Bounded so many clients can't run more encodes at once, and kept off the loop's default
# executor that the application uses.
_ENCODE_WORKERS = 2
_ENCODE_EXECUTOR = ThreadPoolExecutor(
    max_workers=_ENCODE_WORKERS, thread_name_prefix="aiosendspin-artwork"
)
# Shared by every group on a loop, so encodes wait here rather than in the executor queue.
_ENCODE_SLOTS: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakValueDictionary()
)


def _encode_slots() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if (slots := _ENCODE_SLOTS.get(loop)) is None:
        slots = _ENCODE_SLOTS[loop] = asyncio.Semaphore(_ENCODE_WORKERS)
    return slots


class ArtworkGroupRole(GroupRole):
    """Coordinate artwork across a group.

    Stores current raw artwork images and pushes encoded images to subscribed
    ArtworkRoles based on their channel preferences.
    """

    role_family = "artwork"

    def __init__(self, group: SendspinGroup) -> None:
        """Initialize ArtworkGroupRole."""
        super().__init__(group)
        self._artwork: dict[ArtworkSource, ScheduledRoleState[Image.Image]] = {}
        # Serialize sends per role channel so a current image never lands after a scheduled
        # one. Kept across a warm reconnect, which reuses the role, so work started before
        # it still runs first.
        self._send_locks: WeakKeyDictionary[ArtworkRoleProtocol, dict[int, asyncio.Lock]] = (
            WeakKeyDictionary()
        )
        self._replay_tasks: dict[ArtworkRoleProtocol, dict[int, asyncio.Task[None]]] = {}
        self._encodes: dict[tuple[object, ...], _SharedEncode] = {}

    def on_member_join(self, role: Role) -> None:
        """Send current artwork to newly joined member."""
        if isinstance(role, ArtworkRoleProtocol):
            self.send_current_artwork(role)

    def on_member_leave(self, role: Role) -> None:
        """Stop sending artwork to the departing member."""
        if isinstance(role, ArtworkRoleProtocol):
            for task in self._replay_tasks.pop(role, {}).values():
                task.cancel()

    def send_current_artwork(self, role: ArtworkRoleProtocol) -> None:
        """Schedule the current image or a clear, then any scheduled image, for each channel."""
        for channel_num, channel_config in role.get_channel_configs().items():
            if channel_config.source == ArtworkSource.NONE:
                continue
            self._schedule_replay(role, channel_num, channel_config)

    def _schedule_replay(
        self, role: ArtworkRoleProtocol, channel: int, channel_config: ArtworkChannel
    ) -> None:
        """Replay the channel's artwork in the background, replacing a replay in progress."""
        tasks = self._replay_tasks.setdefault(role, {})
        if (previous := tasks.get(channel)) is not None:
            previous.cancel()
        task = create_task(self._replay_artwork(role, channel, channel_config))
        tasks[channel] = task
        task.add_done_callback(partial(_forget_task, tasks, channel))

    async def _replay_artwork(
        self,
        role: ArtworkRoleProtocol,
        channel: int,
        channel_config: ArtworkChannel,
    ) -> None:
        """Send the current image or a clear, then any scheduled image, of the channel's source."""
        async with self._send_lock(role, channel):
            state = self._artwork.setdefault(channel_config.source, ScheduledRoleState())
            now_us = self._now_us()
            current = state.current(now_us)
            scheduled = state.pending
            scheduled_us = state.pending_timestamp_us
            await self._encode_and_send(role, current, channel, channel_config, now_us, replay=True)
            if scheduled_us is not None:
                await self._encode_and_send(
                    role, scheduled, channel, channel_config, scheduled_us, replay=True
                )

    async def _send_artwork_to_role_channel(
        self,
        role: ArtworkRoleProtocol,
        image: Image.Image | None,
        channel: int,
        channel_config: ArtworkChannel,
        timestamp_us: int,
    ) -> None:
        """Send artwork to a specific role channel."""
        async with self._send_lock(role, channel):
            await self._encode_and_send(role, image, channel, channel_config, timestamp_us)

    # DEPRECATED(spec-pr-188): remove in aiosendspin <version>
    async def _restate_and_send_to_role_channel(
        self,
        role: ArtworkRoleProtocol,
        current: Image.Image | None,
        now_us: int,
        image: Image.Image | None,
        channel: int,
        channel_config: ArtworkChannel,
        timestamp_us: int,
    ) -> None:
        """Send the current image, discarding the client's scheduled one, then `image`."""
        async with self._send_lock(role, channel):
            await self._encode_and_send(role, current, channel, channel_config, now_us)
            await self._encode_and_send(role, image, channel, channel_config, timestamp_us)

    async def _encode_and_send(
        self,
        role: ArtworkRoleProtocol,
        image: Image.Image | None,
        channel: int,
        channel_config: ArtworkChannel,
        timestamp_us: int,
        *,
        replay: bool = False,
    ) -> None:
        """Encode `image` for the channel and send it, or clear the channel for None."""
        try:
            if image is None:
                if replay or self._is_member(role):
                    role.send_artwork_cleared(channel, timestamp_us)
                return
            waiter = (role, channel, channel_config)
            encode = self._join_encode(image, waiter)
            try:
                img_data = await asyncio.shield(encode.task)
            finally:
                encode.waiters.remove(waiter)
            if img_data is None or not _still_streamed(role, channel, channel_config):
                # Skipped, failed or reconfigured while encoding. A new configuration triggers its
                # own send.
                return
            if replay or self._is_member(role):
                role.send_artwork(channel, img_data, timestamp_us)
        except Exception:
            logger.exception("Failed to send artwork update")

    def _join_encode(self, image: Image.Image, waiter: _Waiter) -> _SharedEncode:
        """Add `waiter` to the running encode of `image` for its encoding, or start one."""
        channel_config = waiter[2]
        key = (id(image), *_encoding(channel_config))
        encode = self._encodes.get(key)
        # A finished encode stays listed until its done callback runs. It may have skipped the
        # image, and the image id may be reused by then.
        if encode is not None and not encode.task.done():
            encode.waiters.append(waiter)
            return encode
        waiters = [waiter]
        task = create_task(self._encode(image, channel_config, waiters))
        encode = self._encodes[key] = _SharedEncode(task, waiters)
        task.add_done_callback(partial(self._forget_encode, key, encode))
        return encode

    async def _encode(
        self,
        image: Image.Image,
        channel_config: ArtworkChannel,
        waiters: list[_Waiter],
    ) -> bytes | None:
        """Return `image` encoded for the channel, or None when nobody waits or encoding fails."""
        # ArtworkChannel requires these for every source but none, which is never sent.
        assert channel_config.width is not None
        assert channel_config.height is not None
        assert channel_config.format is not None
        try:
            # Copy only once a worker is free, so cancelled sends leave no copies queued.
            async with _encode_slots():
                if not any(_still_streamed(*waiter) for waiter in waiters):
                    return None
                return await asyncio.get_running_loop().run_in_executor(
                    _ENCODE_EXECUTOR,
                    self._process_and_encode_image,
                    # Pillow images are not safe to share across concurrent encode tasks.
                    image.copy(),
                    channel_config.width,
                    channel_config.height,
                    channel_config.format,
                )
        except Exception:
            logger.exception("Failed to encode artwork")
            return None

    def _forget_encode(
        self, key: tuple[object, ...], encode: _SharedEncode, _task: asyncio.Task[bytes | None]
    ) -> None:
        if self._encodes.get(key) is encode:
            del self._encodes[key]

    def _send_lock(self, role: ArtworkRoleProtocol, channel: int) -> asyncio.Lock:
        return self._send_locks.setdefault(role, {}).setdefault(channel, asyncio.Lock())

    def get_album_artwork(self) -> Image.Image | None:
        """Return current album artwork, or None if not set."""
        return self._current_artwork(ArtworkSource.ALBUM)

    def get_artist_artwork(self) -> Image.Image | None:
        """Return current artist artwork, or None if not set."""
        return self._current_artwork(ArtworkSource.ARTIST)

    async def set_album_artwork(
        self, image: Image.Image | None, *, timestamp_us: int | None = None
    ) -> None:
        """Set or clear album artwork.

        A future `timestamp_us` schedules the artwork, or its clear, to take effect then,
        replacing artwork already scheduled. It is sent to clients at most 20 seconds
        ahead, and the artwork event fires now, carrying that timestamp. Otherwise the
        artwork applies at once and cancels scheduled artwork. To show two images in
        sequence, schedule the second only after the first took effect.

        Args:
            image: The artwork image to set, or None to clear.
            timestamp_us: Server time in microseconds the artwork takes effect.
        """
        await self._set_artwork(ArtworkSource.ALBUM, image, timestamp_us=timestamp_us)

    async def set_artist_artwork(
        self, image: Image.Image | None, *, timestamp_us: int | None = None
    ) -> None:
        """Set or clear artist artwork.

        A future `timestamp_us` schedules the artwork, or its clear, to take effect then,
        replacing artwork already scheduled. It is sent to clients at most 20 seconds
        ahead, and the artwork event fires now, carrying that timestamp. Otherwise the
        artwork applies at once and cancels scheduled artwork. To show two images in
        sequence, schedule the second only after the first took effect.

        Args:
            image: The artwork image to set, or None to clear.
            timestamp_us: Server time in microseconds the artwork takes effect.
        """
        await self._set_artwork(ArtworkSource.ARTIST, image, timestamp_us=timestamp_us)

    async def _set_artwork(
        self,
        source: ArtworkSource,
        image: Image.Image | None,
        *,
        timestamp_us: int | None = None,
    ) -> None:
        """Set, schedule or clear artwork for a source type."""
        now_us = self._now_us()
        state = self._artwork.setdefault(source, ScheduledRoleState())
        current = state.current(now_us)
        replaces_scheduled = False
        if timestamp_us is not None and timestamp_us > now_us:
            event_timestamp_us = timestamp_us
            replaces_scheduled = state.pending_timestamp_us is not None
            state.schedule(image, event_timestamp_us)
        else:
            event_timestamp_us = now_us if timestamp_us is None else timestamp_us
            state.apply(image)

        sends = []
        for role, channel_num, channel_config in self._member_channels(source):
            # DEPRECATED(spec-pr-188): remove in aiosendspin <version>
            if replaces_scheduled and role.uses_single_message_framing():
                sends.append(
                    self._restate_and_send_to_role_channel(
                        role,
                        current,
                        now_us,
                        image,
                        channel_num,
                        channel_config,
                        event_timestamp_us,
                    )
                )
                continue
            sends.append(
                self._send_artwork_to_role_channel(
                    role, image, channel_num, channel_config, event_timestamp_us
                )
            )
        await asyncio.gather(*sends)

        if image is None:
            self.emit_group_event(
                ArtworkClearedEvent(source=source, timestamp_us=event_timestamp_us)
            )
            return
        self.emit_group_event(
            ArtworkUpdatedEvent(
                source=source,
                timestamp_us=event_timestamp_us,
                width=image.width,
                height=image.height,
            )
        )

    async def cancel_scheduled(self, source: ArtworkSource) -> None:
        """Cancel the artwork scheduled for a source type, if any, keeping the current one.

        No event fires for the cancellation.
        """
        state = self._artwork.get(source)
        if state is None:
            return
        now_us = self._now_us()
        current = state.current(now_us)
        if state.pending_timestamp_us is None:
            return
        state.apply(current)
        await asyncio.gather(
            *(
                self._cancel_role_channel(role, current, channel_num, channel_config, now_us)
                for role, channel_num, channel_config in self._member_channels(source)
            )
        )

    async def _cancel_role_channel(
        self,
        role: ArtworkRoleProtocol,
        current: Image.Image | None,
        channel: int,
        channel_config: ArtworkChannel,
        timestamp_us: int,
    ) -> None:
        """Cancel the channel's scheduled image, re-sending the current one where required."""
        async with self._send_lock(role, channel):
            if self._is_member(role) and not role.cancel_scheduled_artwork(channel):
                await self._encode_and_send(role, current, channel, channel_config, timestamp_us)

    def _current_artwork(self, source: ArtworkSource) -> Image.Image | None:
        state = self._artwork.get(source)
        return None if state is None else state.current(self._now_us())

    def _is_member(self, role: object) -> bool:
        return role in self._members

    def _member_channels(
        self, source: ArtworkSource
    ) -> list[tuple[ArtworkRoleProtocol, int, ArtworkChannel]]:
        """Return each member channel streaming `source`."""
        return [
            (role, channel_num, channel_config)
            for role in self._members
            if isinstance(role, ArtworkRoleProtocol)
            for channel_num, channel_config in role.get_channel_configs().items()
            if channel_config.source == source
        ]

    def _letterbox_image(
        self, image: Image.Image, target_width: int, target_height: int
    ) -> Image.Image:
        """Resize image to fit within target dimensions while preserving aspect ratio."""
        image_aspect = image.width / image.height
        target_aspect = target_width / target_height

        if image_aspect > target_aspect:
            new_width = target_width
            new_height = max(1, int(target_width / image_aspect))
        else:
            new_height = target_height
            new_width = max(1, int(target_height * image_aspect))

        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        letterboxed = Image.new("RGB", (target_width, target_height), (0, 0, 0))
        x_offset = (target_width - new_width) // 2
        y_offset = (target_height - new_height) // 2
        letterboxed.paste(resized, (x_offset, y_offset))

        return letterboxed

    def _process_and_encode_image(
        self,
        image: Image.Image,
        width: int,
        height: int,
        art_format: PictureFormat,
    ) -> bytes:
        """Process and encode image for client."""
        resized_image = self._letterbox_image(image, width, height)

        with BytesIO() as img_bytes:
            if art_format == PictureFormat.JPEG:
                resized_image.save(img_bytes, format="JPEG", quality=85)
            elif art_format == PictureFormat.PNG:
                resized_image.save(img_bytes, format="PNG", compress_level=6)
            # DEPRECATED(spec-pr-168): remove in aiosendspin <version>
            elif art_format == PictureFormat.BMP:
                resized_image.save(img_bytes, format="BMP")
            else:
                raise NotImplementedError(f"Unsupported artwork format: {art_format}")
            img_bytes.seek(0)
            return img_bytes.read()

    def get_binary_message_type(self, channel: int) -> int:
        """Get the binary message type for an artwork channel."""
        return BinaryMessageType.ARTWORK_CHANNEL_0.value + channel

    def pack_artwork_header(self, channel: int, timestamp_us: int) -> bytes:
        """Pack binary header for artwork message."""
        message_type = self.get_binary_message_type(channel)
        return pack_binary_header_raw(message_type, timestamp_us)


@dataclass(slots=True)
class _SharedEncode:
    """An encode shared by every member channel waiting on it."""

    task: asyncio.Task[bytes | None]
    waiters: list[_Waiter]


def _forget_task(
    tasks: dict[int, asyncio.Task[None]], channel: int, task: asyncio.Task[None]
) -> None:
    """Remove a finished replay task unless a newer one replaced it."""
    if tasks.get(channel) is task:
        del tasks[channel]


def _encoding(channel: ArtworkChannel) -> tuple[object, ...]:
    """Return the fields an encoded image depends on."""
    return (channel.source, channel.format, channel.width, channel.height)


def _still_streamed(role: ArtworkRoleProtocol, channel: int, config: ArtworkChannel) -> bool:
    """Return whether the role still streams the channel with the encoding of `config`."""
    current = role.get_channel_configs().get(channel)
    return current is not None and _encoding(current) == _encoding(config)
