"""Utility functions for aiosendspin."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import datetime as dt
import json
import logging
import math
import re
import socket
import sys
from collections.abc import Coroutine, Iterable
from enum import Enum
from typing import Any
from uuid import UUID

_LOGGER = logging.getLogger(__name__)

# Check if eager_start is supported (Python 3.12+)
_SUPPORTS_EAGER_START = sys.version_info >= (3, 12)

TASKS: set[asyncio.Task[Any]] = set()

# Quiet period between repeats of a throttled warning. Each warning reports how
# many occurrences it stands for, so a sustained fault keeps its magnitude visible
# at default level without emitting one line per event.
WARN_INTERVAL_S = 30.0

FRIENDLY_NAME_MAX_BYTES = 64

_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")
_MAX_JSON_DEPTH = 1024


def _parse_finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        msg = f"JSON number out of range: {text}"
        raise ValueError(msg)
    return value


def _json_default(value: Any) -> Any:
    """Convert an enum, date, time, UUID or dataclass to a value the encoder serializes."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Fields starting with an underscore are private and stay off the wire.
        return {
            field.name: getattr(value, field.name)
            for field in dataclasses.fields(value)
            if not field.name.startswith("_")
        }
    msg = f"Object of type {type(value).__name__} is not JSON serializable"
    raise TypeError(msg)


# json.loads and json.dumps build a new decoder or encoder on every call with these options.
_JSON_DECODER = json.JSONDecoder(
    parse_constant=_parse_finite_float, parse_float=_parse_finite_float
)
_JSON_ENCODER = json.JSONEncoder(
    ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_json_default
)


def _check_parsed_json(value: Any, *, check_strings: bool) -> None:
    """Reject nesting deeper than ``_MAX_JSON_DEPTH`` and, if asked, strings with lone surrogates.

    Raises:
        ValueError: If the value nests too deeply or a string cannot be encoded as UTF-8.
    """
    if isinstance(value, str) and check_strings:
        value.encode()
    level = [value] if isinstance(value, (dict, list)) else []
    depth = 0
    while level:
        depth += 1
        if depth > _MAX_JSON_DEPTH:
            msg = "JSON nested too deeply"
            raise ValueError(msg)
        next_level: list[Any] = []
        for container in level:
            if isinstance(container, dict):
                if check_strings:
                    for key in container:
                        key.encode()
                children: Iterable[Any] = container.values()
            else:
                children = container
            for child in children:
                if isinstance(child, (dict, list)):
                    next_level.append(child)
                elif check_strings and isinstance(child, str):
                    child.encode()
        level = next_level


def json_loads(data: str | bytes | bytearray) -> Any:
    """Parse JSON, rejecting NaN, infinite numbers, lone surrogates and overly deep nesting.

    Raises:
        ValueError: If ``data`` is not valid JSON or holds a rejected value.
    """
    text = data if isinstance(data, str) else data.decode()
    try:
        value = _JSON_DECODER.decode(text)
    except RecursionError as exc:
        msg = "JSON nested too deeply"
        raise ValueError(msg) from exc
    check_strings = _SURROGATE_ESCAPE.search(text) is not None
    if check_strings or text.count("[") + text.count("{") > _MAX_JSON_DEPTH:
        _check_parsed_json(value, check_strings=check_strings)
    return value


def json_dumps(value: Any) -> str:
    """Serialize ``value`` as compact JSON, keeping non-ASCII characters unescaped."""
    return _JSON_ENCODER.encode(value)


def _log_task_exception(task: asyncio.Task[Any]) -> None:
    """Log an unhandled exception from a fire-and-forget task."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        _LOGGER.error("Unhandled exception in background task %r", task.get_name(), exc_info=exc)


def create_task[T](
    coro: Coroutine[None, None, T],
    *,
    loop: asyncio.AbstractEventLoop | None = None,
    name: str | None = None,
    eager_start: bool = True,
    context: contextvars.Context | None = None,
) -> asyncio.Task[T]:
    """Create an asyncio task with eager_start=True by default.

    This wrapper ensures tasks begin executing immediately rather than
    waiting for the next event loop iteration, improving performance
    and reducing latency (when supported by the Python version).

    Note: eager_start is only supported in Python 3.12+. On older versions,
    this parameter is ignored and tasks behave normally.

    Args:
        coro: The coroutine to run as a task.
        loop: Optional event loop to use. If None, uses the running loop.
        name: Optional name for the task (for debugging).
        eager_start: Whether to start the task eagerly (default: True).
                     Only used if Python version supports it.
        context: Optional context to run the task in. If None, the task runs
                 in a copy of the current context.

    Returns:
        The created asyncio Task.
    """
    if loop is None:
        loop = asyncio.get_running_loop()

    if _SUPPORTS_EAGER_START and eager_start:
        # Use Task constructor directly - it supports eager_start and schedules automatically
        task = asyncio.Task(coro, loop=loop, name=name, eager_start=True, context=context)
    else:
        task = loop.create_task(coro, name=name, context=context)

    task.add_done_callback(_log_task_exception)
    if task.done():
        return task

    TASKS.add(task)
    task.add_done_callback(TASKS.discard)

    return task


async def finish_despite_cancel[T](coro: Coroutine[None, None, T]) -> tuple[T, bool]:
    """Run ``coro`` through any cancellation, returning its result and whether one arrived.

    ``coro`` must finish on its own: cancels cannot stop it.
    """
    task = asyncio.create_task(coro)
    cancelled = False
    while True:
        try:
            return await asyncio.shield(task), cancelled
        except asyncio.CancelledError:
            if task.cancelled():
                raise
            cancelled = True


def _peek_message_type(text: str) -> str | None:
    """Return the envelope ``type`` of a JSON message, or ``None`` if it has none."""
    try:
        decoded = json_loads(text)
    except ValueError:
        return None
    message_type = decoded.get("type") if isinstance(decoded, dict) else None
    return message_type if isinstance(message_type, str) else None


def truncate_utf8(text: str, max_bytes: int) -> str:
    """Cut ``text`` to at most ``max_bytes`` in UTF-8 without splitting a character."""
    return text.encode()[:max_bytes].decode(errors="ignore")


def get_local_ip() -> str | None:
    """Get a local IP address that can be used for mDNS advertising.

    Returns the IP address of the interface that would be used to connect
    to an external address, or None if no network is available.
    """
    try:
        # Create a UDP socket and connect to an external address
        # This doesn't send any data, just determines which interface would be used
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            result: str = s.getsockname()[0]
            return result
    except OSError:
        return None


class PrefixLoggerAdapter(logging.LoggerAdapter[logging.Logger]):
    """Logger adapter that prefixes every message with a fixed tag."""

    def __init__(self, logger: logging.Logger, prefix: str) -> None:
        """Wrap ``logger`` with a fixed message prefix."""
        super().__init__(logger)
        self._prefix = prefix

    def log(self, level: int, msg: object, *args: object, **kwargs: Any) -> None:
        """Log ``msg`` behind the prefix, which may contain ``%``."""
        if not self.isEnabledFor(level):
            return
        prefix = self._prefix.replace("%", "%%") if args else self._prefix
        kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
        prefixed = f"[{prefix}] {msg}"
        self.logger.log(level, prefixed, *args, **kwargs)
