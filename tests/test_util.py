"""Tests for aiosendspin.util."""

from __future__ import annotations

import asyncio
import logging
from contextvars import Context, ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

import pytest

from aiosendspin.models.types import AudioCodec
from aiosendspin.util import PrefixLoggerAdapter, create_task, json_dumps, json_loads

_CALLER: ContextVar[str | None] = ContextVar("caller", default=None)


@dataclass
class _Reading:
    codec: AudioCodec
    _cache: int = 0


async def test_create_task_logs_fire_and_forget_exception(
    caplog: object,
) -> None:
    """A failing fire-and-forget task logs its exception instead of swallowing it."""

    async def boom() -> None:
        raise ValueError("boom")

    with caplog.at_level(logging.ERROR, logger="aiosendspin.util"):  # type: ignore[attr-defined]
        task = create_task(boom(), eager_start=False)
        await asyncio.sleep(0)  # run the task
        await asyncio.sleep(0)  # let the done callback fire

    assert task.done()
    logged = [r for r in caplog.records if r.name == "aiosendspin.util"]  # type: ignore[attr-defined]
    assert logged, "expected the failing task to be logged"
    assert logged[0].exc_info is not None


@pytest.mark.parametrize("eager_start", [True, False])
async def test_create_task_runs_in_the_given_context(*, eager_start: bool) -> None:
    """A task created with ``context`` runs in it instead of a copy of the caller's context."""

    async def read_caller() -> str | None:
        return _CALLER.get()

    token = _CALLER.set("caller")
    try:
        task = create_task(read_caller(), eager_start=eager_start, context=Context())
    finally:
        _CALLER.reset(token)

    assert await task is None


def test_prefix_logger_adapter_keeps_percent_in_prefix_literal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A client id with ``%`` must not break formatting or hide the real call site."""
    adapter = PrefixLoggerAdapter(logging.getLogger(__name__), "id%s")
    with caplog.at_level(logging.INFO, logger=__name__):
        adapter.info("joined %s", "group")
        adapter.info("left 100%")

    assert caplog.messages == ["[id%s] joined group", "[id%s] left 100%"]
    assert {r.funcName for r in caplog.records} == {
        "test_prefix_logger_adapter_keeps_percent_in_prefix_literal"
    }


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('{"a": NaN}', id="nan"),
        pytest.param('{"a": 1e400}', id="overflowing-number"),
        pytest.param('{"a": "\\ud800"}', id="lone-surrogate"),
        pytest.param('{"\\udc00": 1}', id="lone-surrogate-key"),
        pytest.param("[" * 1025 + "]" * 1025, id="nesting-beyond-limit"),
        pytest.param("[" * 1_000_000 + "]" * 1_000_000, id="nesting-beyond-interpreter-stack"),
    ],
)
def test_json_loads_rejects_values_outside_strict_json(text: str) -> None:
    """Values strict JSON parsers reject raise ValueError, which message handlers catch."""
    with pytest.raises(ValueError):  # noqa: PT011
        json_loads(text)


def test_json_loads_accepts_escaped_surrogate_pair() -> None:
    """Clients that escape non-ASCII characters can still send emoji."""
    assert json_loads('{"name": "\\ud83d\\ude00"}') == {"name": "\U0001f600"}


def test_json_dumps_converts_enums_datetimes_uuids_and_dataclasses() -> None:
    """These types serialize, without the dataclass fields that start with ``_``."""
    value = {
        "at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        "id": UUID("f81d4fae-7dec-11d0-a765-00a0c91e6bf6"),
        "reading": _Reading(AudioCodec.FLAC),
    }
    assert json_dumps(value) == (
        '{"at":"2026-01-02T03:04:05+00:00","id":"f81d4fae-7dec-11d0-a765-00a0c91e6bf6",'
        '"reading":{"codec":"flac"}}'
    )
