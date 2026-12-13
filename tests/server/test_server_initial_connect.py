"""Tests for initial server-initiated connection behavior."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from contextlib import suppress
from contextvars import ContextVar
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientConnectionError, ClientWebSocketResponse

from aiosendspin.models.types import GoodbyeReason, PairMethod
from aiosendspin.noise.keys import Identity, generate_psk
from aiosendspin.noise.pairing import PairingAttempt, PairingDialError, PairingError
from aiosendspin.noise.trust_store import InMemoryServerPairingStore
from aiosendspin.server.connection import SendspinConnection
from aiosendspin.server.server import SendspinServer, _ended_without_redial, _MdnsGoodbyeBlock


class _FailingInitialConnectSession:
    """Client session whose ws_connect fails immediately."""

    def __init__(self) -> None:
        self.closed = False
        self.calls = 0

    def ws_connect(self, *_args: object, **_kwargs: object) -> object:
        """Raise an initial connection error."""
        self.calls += 1
        raise ClientConnectionError("boom")

    async def close(self) -> None:
        """Close session."""
        self.closed = True


class _SuccessfulConnectContext:
    """Async context manager returning a websocket stub."""

    async def __aenter__(self) -> object:
        return MagicMock()

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        return None


class _SuccessfulInitialConnectSession:
    """Client session whose first connection succeeds."""

    def __init__(self) -> None:
        self.closed = True
        self.calls = 0

    def ws_connect(self, *_args: object, **_kwargs: object) -> _SuccessfulConnectContext:
        """Return a successful websocket context manager."""
        self.calls += 1
        return _SuccessfulConnectContext()

    async def close(self) -> None:
        """Close session."""
        self.closed = True


class _PersistentSuccessfulSession:
    """Client session with successful connects and open lifecycle."""

    def __init__(self) -> None:
        self.closed = False
        self.calls = 0

    def ws_connect(self, *_args: object, **_kwargs: object) -> _SuccessfulConnectContext:
        self.calls += 1
        return _SuccessfulConnectContext()

    async def close(self) -> None:
        self.closed = True


class _GatedConnectContext(_SuccessfulConnectContext):
    def __init__(self, gate: asyncio.Event) -> None:
        self._gate = gate

    async def __aenter__(self) -> object:
        await self._gate.wait()
        return MagicMock()


class _GatedSession(_PersistentSuccessfulSession):
    """Client session whose connects wait until ``gate`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()

    def ws_connect(self, *_args: object, **_kwargs: object) -> _GatedConnectContext:
        self.calls += 1
        return _GatedConnectContext(self.gate)


class _FailOnceThenConnectSession:
    """Client session whose first connection fails and second succeeds."""

    def __init__(self) -> None:
        self.closed = True
        self.calls = 0

    def ws_connect(self, *_args: object, **_kwargs: object) -> _SuccessfulConnectContext:
        self.calls += 1
        if self.calls == 1:
            raise ClientConnectionError("offline")
        return _SuccessfulConnectContext()

    async def close(self) -> None:
        self.closed = True


class _ConnectOnceSession(_PersistentSuccessfulSession):
    """Client session whose connections after the first fail."""

    def ws_connect(self, *args: object, **kwargs: object) -> _SuccessfulConnectContext:
        context = super().ws_connect(*args, **kwargs)
        if self.calls > 1:
            raise ClientConnectionError("offline")
        return context


class _FakeAsyncServiceInfo:
    """Configurable AsyncServiceInfo test double."""

    addresses: ClassVar[list[str]] = []
    port: ClassVar[int | None] = None
    properties: ClassVar[dict[bytes, bytes] | None] = None

    def __init__(self, _service_type: str, _name: str) -> None:
        pass

    def load_from_cache(self, _zeroconf: object) -> bool:
        return True

    async def async_request(self, _zeroconf: object, _timeout_ms: int) -> None:
        return

    def parsed_addresses(self) -> list[str]:
        return list(self.addresses)


def _make_server(client_session: object) -> SendspinServer:
    """Create server with injected client session test double."""
    loop = asyncio.get_running_loop()
    return SendspinServer(
        loop=loop,
        identity=Identity.generate(),
        server_name="server",
        client_session=client_session,
        pairing_store=InMemoryServerPairingStore(),
    )


async def _wait_for_connection_task_cleanup(server: SendspinServer, url: str) -> None:
    """Wait until a connection task is removed from bookkeeping."""
    for _ in range(50):
        task = server._connection_tasks.get(url)  # noqa: SLF001
        if task is None:
            return
        if task.done():
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_connect_to_client_and_wait_raises_on_initial_connection_failure() -> None:
    """Initial connection failure should propagate to waiting caller."""
    session = _FailingInitialConnectSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    with pytest.raises(ClientConnectionError):
        await server.connect_to_client_and_wait(url)

    await _wait_for_connection_task_cleanup(server, url)
    assert session.calls == 1
    assert url not in server._connection_tasks  # noqa: SLF001
    assert url not in server._retry_events  # noqa: SLF001


@pytest.mark.asyncio
async def test_connect_to_client_stops_after_initial_failure_without_retry() -> None:
    """Background connection should stop when first attempt fails."""
    session = _FailingInitialConnectSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    server.connect_to_client(url)
    await _wait_for_connection_task_cleanup(server, url)

    assert session.calls == 1
    assert url not in server._connection_tasks  # noqa: SLF001


@pytest.mark.asyncio
async def test_connect_to_client_and_wait_can_retry_initial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in initial retry should wait until an offline client comes online."""
    session = _FailOnceThenConnectSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    class _FakeConnection:
        """Connection double used to bypass full websocket lifecycle."""

        closing = False
        goodbye_reason = None
        should_retry_server_initiated_connection = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            return

        async def handle_client(self) -> None:
            return

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)

    wait_task = asyncio.create_task(
        server.connect_to_client_and_wait(url, retry_initial_connection=True)
    )
    for _ in range(20):
        if session.calls == 1 and url in server._retry_events:  # noqa: SLF001
            break
        await asyncio.sleep(0)

    assert not wait_task.done()
    server._retry_events[url].set()  # noqa: SLF001

    await wait_task

    assert session.calls == 2


class _FailThenConnectSession:
    """Client session whose first ``failures`` connections fail."""

    def __init__(self, failures: int) -> None:
        self.closed = False
        self.calls = 0
        self._failures = failures

    def ws_connect(self, *_args: object, **_kwargs: object) -> _SuccessfulConnectContext:
        self.calls += 1
        if self.calls <= self._failures:
            raise ClientConnectionError("offline")
        return _SuccessfulConnectContext()

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_connect_to_client_and_wait_retries_initial_failure_past_backoff_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Initial retry keeps going at the backoff ceiling until the client is reachable."""
    session = _FailThenConnectSession(failures=4)
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    sleep_calls: list[float] = []

    class _FakeConnection:
        closing = False
        goodbye_reason = None
        should_retry_server_initiated_connection = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            return

        async def handle_client(self) -> None:
            return

    async def _fake_wait_for(awaitable: Awaitable[object], timeout: float) -> None:  # noqa: ASYNC109
        sleep_calls.append(timeout)
        if asyncio.iscoroutine(awaitable):
            awaitable.close()
        raise TimeoutError

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)
    monkeypatch.setattr("aiosendspin.server.server.MAX_RECONNECT_BACKOFF_S", 1.0)
    monkeypatch.setattr("aiosendspin.server.server.asyncio.wait_for", _fake_wait_for)

    await server.connect_to_client_and_wait(url, retry_initial_connection=True)

    assert session.calls == 5
    assert sleep_calls == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.asyncio
async def test_connect_to_client_and_wait_returns_on_initial_success(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Waiting connect call should return once first connection succeeds."""
    session = _SuccessfulInitialConnectSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    class _FakeConnection:
        """Connection double used to bypass full websocket lifecycle."""

        closing = False
        goodbye_reason = None
        should_retry_server_initiated_connection = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            self._wsock_client = wsock_client

        async def handle_client(self) -> None:
            return

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)

    with caplog.at_level(logging.ERROR, logger="aiosendspin.server.server"):
        await server.connect_to_client_and_wait(url)
        await _wait_for_connection_task_cleanup(server, url)

    assert session.calls == 1
    assert url not in server._connection_tasks  # noqa: SLF001
    assert not caplog.records


_DIAL_CALLER: ContextVar[str | None] = ContextVar("dial_caller", default=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("wait", [False, True])
async def test_dial_does_not_see_the_callers_context_variables(
    monkeypatch: pytest.MonkeyPatch, *, wait: bool
) -> None:
    """A dial handles its client without the context variables of the call that started it."""
    server = _make_server(_SuccessfulInitialConnectSession())
    url = "ws://127.0.0.1:9999/sendspin"
    seen: list[str | None] = []

    class _FakeConnection:
        """Connection double recording a context variable while it handles the client."""

        closing = False
        goodbye_reason = None
        should_retry_server_initiated_connection = False

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            seen.append(_DIAL_CALLER.get())

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)

    token = _DIAL_CALLER.set("caller")
    try:
        if wait:
            await server.connect_to_client_and_wait(url)
        else:
            server.connect_to_client(url)
    finally:
        _DIAL_CALLER.reset(token)
    await _wait_for_connection_task_cleanup(server, url)

    assert seen == [None]


@pytest.mark.asyncio
async def test_server_initiated_stops_retrying_on_another_server_goodbye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Server-initiated loop must stop when client disconnects with ANOTHER_SERVER."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    class _FakeConnection:
        closing = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            self.goodbye_reason = GoodbyeReason.ANOTHER_SERVER
            self.should_retry_server_initiated_connection = False

        async def handle_client(self) -> None:
            return

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)

    server.connect_to_client(url)

    for _ in range(40):
        if url not in server._connection_tasks:  # noqa: SLF001
            break
        await asyncio.sleep(0.01)
    else:
        pytest.fail("Connection task was not cleaned up after ANOTHER_SERVER goodbye")

    assert session.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("monotonic_values", "expected_sleeps"),
    [
        # Repeated unstable sessions should grow backoff: 1s -> 2s -> 4s.
        ([0.0, 5.0, 6.0, 9.0, 10.0, 13.0, 14.0, 16.0], [1.0, 2.0, 4.0]),
        # Unstable then stable should reset, then unstable grows again.
        ([0.0, 5.0, 6.0, 18.0, 19.0, 23.0, 24.0, 27.0], [1.0, 1.0, 2.0]),
        # Repeated stable sessions should keep reconnect delay at 1s.
        ([0.0, 12.0, 13.0, 24.0, 25.0, 35.0, 36.0, 49.0], [1.0, 1.0, 1.0]),
    ],
)
async def test_server_initiated_backoff_resets_only_after_stable_session(
    monkeypatch: pytest.MonkeyPatch,
    monotonic_values: list[float],
    expected_sleeps: list[float],
) -> None:
    """Reconnect backoff should reset only after sufficiently long sessions."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    max_attempts = len(monotonic_values) // 2
    attempts = 0
    sleep_calls: list[float] = []
    monotonic_iter = iter(monotonic_values)

    class _FakeConnection:
        closing = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            nonlocal attempts
            attempts += 1
            self.should_retry_server_initiated_connection = attempts < max_attempts
            self.goodbye_reason = None

        async def handle_client(self) -> None:
            return

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def _fake_monotonic() -> float:
        return next(monotonic_iter)

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)
    monkeypatch.setattr(
        "aiosendspin.server.server.time",
        SimpleNamespace(monotonic=_fake_monotonic),
    )
    monkeypatch.setattr("aiosendspin.server.server.asyncio.sleep", _fake_sleep)

    await server._handle_client_connection(url)  # noqa: SLF001

    assert sleep_calls == expected_sleeps


@pytest.mark.asyncio
async def test_reconnects_past_backoff_ceiling_without_giving_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reconnection caps the backoff at its ceiling and never gives up on its own."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    max_attempts = 5
    attempts = 0
    sleep_calls: list[float] = []
    monotonic_iter = iter([float(i) for i in range(2 * max_attempts)])

    class _FakeConnection:
        closing = False
        goodbye_reason = None

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,  # noqa: ARG002
        ) -> None:
            nonlocal attempts
            attempts += 1
            self.should_retry_server_initiated_connection = attempts < max_attempts

        async def handle_client(self) -> None:
            return

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def _fake_monotonic() -> float:
        return next(monotonic_iter)

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)
    monkeypatch.setattr("aiosendspin.server.server.MAX_RECONNECT_BACKOFF_S", 2.0)
    monkeypatch.setattr(
        "aiosendspin.server.server.time",
        SimpleNamespace(monotonic=_fake_monotonic),
    )
    monkeypatch.setattr("aiosendspin.server.server.asyncio.sleep", _fake_sleep)

    await server._handle_client_connection(url)  # noqa: SLF001

    assert session.calls == max_attempts
    assert sleep_calls == [1.0, 2.0, 2.0, 2.0]


def test_should_retry_false_when_closing() -> None:
    """should_retry_server_initiated_connection must be False after disconnect(retry=False)."""
    conn = SendspinConnection(MagicMock(), wsock_client=MagicMock(spec=ClientWebSocketResponse))
    assert conn.should_retry_server_initiated_connection is True
    conn._closing = True  # noqa: SLF001
    assert conn.should_retry_server_initiated_connection is False


@pytest.mark.asyncio
async def test_mdns_removal_cleans_retained_another_server_client() -> None:
    """Removing mDNS entry should clean retained ANOTHER_SERVER clients."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    retained_client = MagicMock()
    retained_client.is_connected = False
    retained_client.cleanup_on_mdns_removal = True

    server._clients = {"client-1": retained_client}  # noqa: SLF001
    server._client_urls = {"client-1": url}  # noqa: SLF001
    server._mdns_client_urls = {"service._sendspin._tcp.local.": url}  # noqa: SLF001
    server.remove_client = AsyncMock()  # type: ignore[method-assign]

    server._handle_service_removed("service._sendspin._tcp.local.")  # noqa: SLF001
    await asyncio.sleep(0)

    server.remove_client.assert_awaited_once_with("client-1")
    assert "client-1" not in server._client_urls  # noqa: SLF001


@pytest.mark.asyncio
async def test_register_client_url_disconnects_stale_url() -> None:
    """Registering a new URL for a client should cancel the connection to the old URL."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    old_url = "ws://127.0.0.1:9998/sendspin"
    new_url = "ws://127.0.0.1:9999/sendspin"

    server.connect_to_client(old_url)
    server.register_client_url("client-1", old_url)
    old_task = server._connection_tasks.get(old_url)  # noqa: SLF001
    assert old_task is not None

    server.register_client_url("client-1", new_url)
    assert old_url not in server._connection_tasks  # noqa: SLF001
    assert old_task.cancelling() > 0


@pytest.mark.asyncio
async def test_register_client_url_keeps_connection_when_url_unchanged() -> None:
    """Re-registering the same URL should not cancel the existing connection."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    server.register_client_url("client-1", url)
    server.connect_to_client(url)
    task = server._connection_tasks.get(url)  # noqa: SLF001
    assert task is not None

    server.register_client_url("client-1", url)
    assert server._connection_tasks.get(url) is task  # noqa: SLF001
    assert task.cancelling() == 0

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_mdns_removal_keeps_non_retained_client() -> None:
    """MDNS removal should not remove clients that are not marked for mDNS cleanup."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    retained_client = MagicMock()
    retained_client.is_connected = False
    retained_client.cleanup_on_mdns_removal = False

    server._clients = {"client-1": retained_client}  # noqa: SLF001
    server._client_urls = {"client-1": url}  # noqa: SLF001
    server._mdns_client_urls = {"service._sendspin._tcp.local.": url}  # noqa: SLF001
    server.remove_client = AsyncMock()  # type: ignore[method-assign]

    server._handle_service_removed("service._sendspin._tcp.local.")  # noqa: SLF001
    await asyncio.sleep(0)

    server.remove_client.assert_not_awaited()


@pytest.mark.asyncio
async def test_mdns_removal_stops_retrying_for_persistent_client() -> None:
    """A removed mDNS service stops the retry task but keeps the persistent client's URL."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    persistent_client = MagicMock()
    persistent_client.is_connected = False
    persistent_client.cleanup_on_mdns_removal = False

    server.connect_to_client(url)
    task = server._connection_tasks.get(url)  # noqa: SLF001
    assert task is not None

    server._clients = {"client-1": persistent_client}  # noqa: SLF001
    server._client_urls = {"client-1": url}  # noqa: SLF001
    server._mdns_client_urls = {"service._sendspin._tcp.local.": url}  # noqa: SLF001

    server._handle_service_removed("service._sendspin._tcp.local.")  # noqa: SLF001
    await asyncio.sleep(0)

    assert url not in server._connection_tasks  # noqa: SLF001
    assert task.cancelling() > 0
    assert server._client_urls.get("client-1") == url  # noqa: SLF001


class _ControlledConnection:
    """Connection double that stays open until the test ends it."""

    goodbye_reason = None
    _closing = False

    def __init__(
        self, _server: SendspinServer, *, pairing_attempt: object = None, **_kwargs: object
    ) -> None:
        self._dial_pairing_attempt = pairing_attempt
        self._disconnecting = False
        self.should_retry_server_initiated_connection = True
        self.ended = asyncio.Event()

    async def handle_client(self) -> None:
        await self.ended.wait()

    def end(self, *, retry: bool) -> None:
        self._disconnecting = True
        self.should_retry_server_initiated_connection = retry
        self.ended.set()

    async def disconnect(self, *, retry_connection: bool = True) -> None:
        self.end(retry=retry_connection)


def _patch_controlled_connections(monkeypatch: pytest.MonkeyPatch) -> list[_ControlledConnection]:
    created: list[_ControlledConnection] = []

    def make(server: SendspinServer, **kwargs: object) -> _ControlledConnection:
        conn = _ControlledConnection(server, **kwargs)
        created.append(conn)
        return conn

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", make)
    return created


async def _wait_for_dials(created: list[_ControlledConnection], count: int) -> None:
    async with asyncio.timeout(5):
        while len(created) < count:  # noqa: ASYNC110
            await asyncio.sleep(0)


def _known_disconnected_client(server: SendspinServer, url: str) -> PairingAttempt:
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", url)
    return PairingAttempt(
        method=PairMethod.STATIC_PAIRING_CODE, pairing_code_provider=AsyncMock(return_value="1")
    )


@pytest.mark.asyncio
async def test_mdns_removal_keeps_live_connection_but_stops_redial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection outlives its mDNS removal, and its dial task ends when it closes."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    service_name = "service._sendspin._tcp.local."
    created = _patch_controlled_connections(monkeypatch)
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", url)
    server._mdns_client_urls[service_name] = url  # noqa: SLF001

    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    server._handle_service_removed(service_name)  # noqa: SLF001
    task = server._connection_tasks.get(url)  # noqa: SLF001
    assert task is not None
    assert task.cancelling() == 0

    created[0].end(retry=True)
    await _wait_for_connection_task_cleanup(server, url)
    assert url not in server._connection_tasks  # noqa: SLF001
    assert session.calls == 1


@pytest.mark.asyncio
async def test_mdns_removal_stops_retrying_after_a_failed_handshake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection whose handshake fails after its mDNS removal isn't retried."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    service_name = "service._sendspin._tcp.local."
    created: list[_ControlledConnection] = []

    class _FailingHandshake(_ControlledConnection):
        async def handle_client(self) -> None:
            await self.ended.wait()
            raise TimeoutError

    def make(server: SendspinServer, **kwargs: object) -> _ControlledConnection:
        conn = _FailingHandshake(server, **kwargs)
        created.append(conn)
        return conn

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", make)
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", url)
    server._mdns_client_urls[service_name] = url  # noqa: SLF001

    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    server._handle_service_removed(service_name)  # noqa: SLF001
    created[0].ended.set()
    await _wait_for_connection_task_cleanup(server, url)

    assert url not in server._connection_tasks  # noqa: SLF001


@pytest.mark.asyncio
async def test_no_reconnect_goodbye_after_mdns_removal_blocks_the_re_add(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``user_request`` goodbye after the client's mDNS removal still blocks the re-add."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://10.0.0.2:9999/sendspin"
    service_name = "service._sendspin._tcp.local."
    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    created = _patch_controlled_connections(monkeypatch)
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", url)
    server._mdns_client_urls[service_name] = url  # noqa: SLF001

    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    server._handle_service_removed(service_name)  # noqa: SLF001
    created[0].goodbye_reason = GoodbyeReason.USER_REQUEST
    created[0].end(retry=False)
    await _wait_for_connection_task_cleanup(server, url)
    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), "_sendspin._tcp.local.", service_name
    )

    assert url not in server._connection_tasks  # noqa: SLF001
    assert len(created) == 1


@pytest.mark.asyncio
async def test_kept_connection_reconnects_after_service_returns_at_same_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection kept through a brief mDNS removal is redialed once its service is back."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://10.0.0.2:9999/sendspin"
    service_name = "service._sendspin._tcp.local."

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    created = _patch_controlled_connections(monkeypatch)
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", url)
    server._mdns_client_urls[service_name] = url  # noqa: SLF001

    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    server._handle_service_removed(service_name)  # noqa: SLF001
    await server._handle_service_added(MagicMock(), "_sendspin._tcp.local.", service_name)  # noqa: SLF001
    created[0].end(retry=True)
    await _wait_for_dials(created, 2)

    server.disconnect_from_client(url)
    await _wait_for_connection_task_cleanup(server, url)


class _SwitchableSession:
    """Client session whose connects succeed until ``failing`` is set."""

    def __init__(self) -> None:
        self.closed = False
        self.failing = False

    def ws_connect(self, *_args: object, **_kwargs: object) -> _SuccessfulConnectContext:
        if self.failing:
            raise ClientConnectionError("offline")
        return _SuccessfulConnectContext()

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_pairing_on_an_unreachable_reconnecting_client_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing carried by a running reconnect fails with its dial error, and the loop goes on."""
    session = _SwitchableSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    attempt = _known_disconnected_client(server, url)
    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    session.failing = True
    created[0].end(retry=True)

    async with asyncio.timeout(5):
        with pytest.raises(PairingDialError):
            await server.initiate_pairing("client-1", attempt)
    assert url in server._connection_tasks  # noqa: SLF001
    server.disconnect_from_client(url)


class _FailNextSession(_PersistentSuccessfulSession):
    """Client session whose next connect fails once ``fail_next`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next = False

    def ws_connect(self, *args: object, **kwargs: object) -> _SuccessfulConnectContext:
        if self.fail_next:
            self.fail_next = False
            raise ClientConnectionError("offline")
        return super().ws_connect(*args, **kwargs)


@pytest.mark.asyncio
async def test_queued_pairing_intent_survives_a_failed_reconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing intent queued without a waiting caller rides the next successful reconnect."""
    monkeypatch.setattr("aiosendspin.server.server.MAX_RECONNECT_BACKOFF_S", 0.01)
    session = _FailNextSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    attempt = PairingAttempt(
        method=PairMethod.STATIC_PAIRING_CODE, pairing_code_provider=AsyncMock(return_value="1")
    )
    server.connect_to_client(url, pairing_attempt=attempt)
    session.fail_next = True
    created[0].end(retry=True)

    await _wait_for_dials(created, 2)
    assert created[1]._dial_pairing_attempt is attempt  # noqa: SLF001
    server.disconnect_from_client(url)


@pytest.mark.asyncio
async def test_cancelled_pairing_keeps_a_running_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling a pairing carried by a reconnect that was already running redials without it."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    attempt = _known_disconnected_client(server, url)
    server.connect_to_client(url)
    await _wait_for_dials(created, 1)

    pairing = asyncio.create_task(server.initiate_pairing("client-1", attempt))
    await asyncio.sleep(0)
    created[0].end(retry=True)
    await _wait_for_dials(created, 2)
    assert created[1]._dial_pairing_attempt is attempt  # noqa: SLF001
    pairing.cancel()
    with suppress(asyncio.CancelledError):
        await pairing

    await _wait_for_dials(created, 3)
    assert created[2]._dial_pairing_attempt is None  # noqa: SLF001
    server.disconnect_from_client(url)


@pytest.mark.asyncio
async def test_cancelled_pairing_stops_the_closing_dial_it_restarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a pairing queued on a dial that was closing for good dials nothing more."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    attempt = _known_disconnected_client(server, url)
    server.connect_to_client(url)
    await _wait_for_dials(created, 1)
    dial_task = server._connection_tasks[url]  # noqa: SLF001
    created[0]._disconnecting = True  # noqa: SLF001
    created[0].should_retry_server_initiated_connection = False

    pairing = asyncio.create_task(server.initiate_pairing("client-1", attempt))
    await asyncio.sleep(0)
    pairing.cancel()
    with suppress(asyncio.CancelledError):
        await pairing
    created[0].ended.set()
    with suppress(asyncio.CancelledError):
        await dial_task

    assert len(created) == 1
    assert url not in server._connection_tasks  # noqa: SLF001


@pytest.mark.asyncio
async def test_cancelled_pairing_keeps_a_pairing_queued_on_its_dial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing queued on a cancelled pairing's dial moves to a dial it owns."""
    session = _GatedSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    first = _known_disconnected_client(server, url)
    second = PairingAttempt(
        method=PairMethod.STATIC_PAIRING_CODE, pairing_code_provider=AsyncMock(return_value="1")
    )

    first_pairing = asyncio.create_task(server.initiate_pairing("client-1", first))
    await asyncio.sleep(0)
    second_pairing = asyncio.create_task(server.initiate_pairing("client-1", second))
    await asyncio.sleep(0)
    first_pairing.cancel()
    with suppress(asyncio.CancelledError):
        await first_pairing
    session.gate.set()

    await _wait_for_dials(created, 1)
    assert created[0]._dial_pairing_attempt is second  # noqa: SLF001
    assert not second_pairing.done()
    second_pairing.cancel()
    with suppress(asyncio.CancelledError):
        await second_pairing
    async with asyncio.timeout(5):
        while url in server._connection_tasks:  # noqa: ASYNC110, SLF001
            await asyncio.sleep(0)
    assert len(created) == 1


@pytest.mark.asyncio
async def test_pairing_queued_on_a_connected_dial_takes_it_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing queued on a connected dial owns it once the pairing that started it cancels."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    first = _known_disconnected_client(server, url)
    second = PairingAttempt(
        method=PairMethod.STATIC_PAIRING_CODE, pairing_code_provider=AsyncMock(return_value="1")
    )

    first_pairing = asyncio.create_task(server.initiate_pairing("client-1", first))
    await _wait_for_dials(created, 1)
    second_pairing = asyncio.create_task(server.initiate_pairing("client-1", second))
    await asyncio.sleep(0)
    first_pairing.cancel()
    with suppress(asyncio.CancelledError):
        await first_pairing
    await _wait_for_dials(created, 2)
    assert created[1]._dial_pairing_attempt is second  # noqa: SLF001

    second_pairing.cancel()
    with suppress(asyncio.CancelledError):
        await second_pairing
    async with asyncio.timeout(5):
        while url in server._connection_tasks:  # noqa: ASYNC110, SLF001
            await asyncio.sleep(0)
    assert len(created) == 2


@pytest.mark.asyncio
async def test_pairing_fails_when_its_dial_is_stopped_before_it_runs() -> None:
    """A pairing whose dial is stopped before the dial task runs fails."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    attempt = _known_disconnected_client(server, url)

    pairing = asyncio.create_task(server.initiate_pairing("client-1", attempt))
    await asyncio.sleep(0)
    server.disconnect_from_client(url)

    async with asyncio.timeout(5):
        with pytest.raises(PairingError, match="dial ended"):
            await pairing


@pytest.mark.asyncio
async def test_pairing_queued_on_a_stopped_dial_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pairing queued behind an open session fails when the dial is stopped."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"
    created = _patch_controlled_connections(monkeypatch)
    attempt = _known_disconnected_client(server, url)
    server.connect_to_client(url)
    await _wait_for_dials(created, 1)

    pairing = asyncio.create_task(server.initiate_pairing("client-1", attempt))
    await asyncio.sleep(0)
    server.disconnect_from_client(url)

    async with asyncio.timeout(5):
        with pytest.raises(PairingError, match="dial ended"):
            await pairing


@pytest.mark.asyncio
async def test_stopped_dial_keeps_the_state_of_a_dial_started_right_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dial task stopped without awaiting it leaves a newer dial for the same URL intact."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://127.0.0.1:9999/sendspin"

    class _HangingConnection:
        goodbye_reason = None
        should_retry_server_initiated_connection = True
        _disconnecting = False

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            await asyncio.Event().wait()

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _HangingConnection)

    server.connect_to_client(url)
    old_task = server._connection_tasks[url]  # noqa: SLF001
    while url not in server._dial_connections:  # noqa: ASYNC110, SLF001
        await asyncio.sleep(0)
    server.disconnect_from_client(url)
    server.connect_to_client(url)
    new_task = server._connection_tasks[url]  # noqa: SLF001
    with suppress(asyncio.CancelledError):
        await old_task

    assert server._connection_tasks.get(url) is new_task  # noqa: SLF001
    assert url in server._retry_events  # noqa: SLF001
    new_task.cancel()
    with suppress(asyncio.CancelledError):
        await new_task


@pytest.mark.asyncio
async def test_mdns_removal_cancels_connection_when_no_persistent_client() -> None:
    """With no persistent client (or only an ANOTHER_SERVER retainer), tear the retry task down."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    retained_client = MagicMock()
    retained_client.is_connected = False
    retained_client.cleanup_on_mdns_removal = True

    server.connect_to_client(url)
    task = server._connection_tasks.get(url)  # noqa: SLF001
    assert task is not None

    server._clients = {"client-1": retained_client}  # noqa: SLF001
    server._client_urls = {"client-1": url}  # noqa: SLF001
    server._mdns_client_urls = {"service._sendspin._tcp.local.": url}  # noqa: SLF001
    server.remove_client = AsyncMock()  # type: ignore[method-assign]

    server._handle_service_removed("service._sendspin._tcp.local.")  # noqa: SLF001
    await asyncio.sleep(0)

    assert url not in server._connection_tasks  # noqa: SLF001
    assert task.cancelling() > 0
    assert "client-1" not in server._client_urls  # noqa: SLF001


@pytest.mark.parametrize(
    ("addresses", "port", "path", "has_task", "connected", "expected_url", "expect_reconnect"),
    [
        # Address reorder, old IP still advertised, task alive -> keep existing.
        (
            ["10.0.0.3", "10.0.0.2"],
            9999,
            "/sendspin",
            True,
            False,
            "ws://10.0.0.2:9999/sendspin",
            False,
        ),
        # Partial list without the old IP while connected -> keep existing.
        (["10.0.0.3"], 9999, "/sendspin", True, True, "ws://10.0.0.2:9999/sendspin", False),
        # Same IP, port/path changed -> reconnect.
        (["10.0.0.2"], 10000, "/other", True, True, "ws://10.0.0.2:10000/other", True),
        # Old IP gone from advertised set -> reconnect.
        (["10.0.0.5"], 9999, "/sendspin", True, False, "ws://10.0.0.5:9999/sendspin", True),
        # URL changed but no active task -> reconnect.
        (["10.0.0.3"], 9999, "/sendspin", False, False, "ws://10.0.0.3:9999/sendspin", True),
        # IPv6-only client -> bracketed literal.
        (["fd00::3"], 9999, "/sendspin", False, False, "ws://[fd00::3]:9999/sendspin", True),
    ],
)
@pytest.mark.asyncio
async def test_mdns_update_reconnect_decision(
    monkeypatch: pytest.MonkeyPatch,
    addresses: list[str],
    port: int,
    path: str,
    has_task: bool,  # noqa: FBT001
    connected: bool,  # noqa: FBT001
    expected_url: str,
    expect_reconnect: bool,  # noqa: FBT001
) -> None:
    """Reconnect only when old endpoint no longer matches an active connection."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    old_url = "ws://10.0.0.2:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = addresses
    _FakeAsyncServiceInfo.port = port
    _FakeAsyncServiceInfo.properties = {b"path": path.encode()}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    server._mdns_client_urls[service_name] = old_url  # noqa: SLF001
    connection_task: asyncio.Task[None] | None = None
    if has_task:
        connection_task = asyncio.create_task(asyncio.sleep(3600))
        server._connection_tasks[old_url] = connection_task  # noqa: SLF001
        server._dial_connections[old_url] = MagicMock(_disconnecting=not connected)  # noqa: SLF001
    server._dial = MagicMock()  # type: ignore[method-assign]  # noqa: SLF001

    try:
        await server._handle_service_added(  # noqa: SLF001
            MagicMock(), "_sendspin._tcp.local.", service_name
        )
    finally:
        if connection_task is not None:
            connection_task.cancel()
            with suppress(asyncio.CancelledError):
                await connection_task

    assert server._mdns_client_urls[service_name] == expected_url  # noqa: SLF001
    if expect_reconnect:
        server._dial.assert_called_once_with(expected_url, for_playback=False)  # noqa: SLF001
    else:
        server._dial.assert_not_called()  # noqa: SLF001


@pytest.mark.parametrize(
    ("goodbye_reason", "redial_after_removal"),
    [
        (GoodbyeReason.USER_REQUEST, False),
        (GoodbyeReason.CONCURRENT_ATTEMPT, True),
        # A non-playback session that dropped without goodbye.
        (None, True),
    ],
)
@pytest.mark.asyncio
async def test_mdns_update_does_not_redial_after_no_reconnect_goodbye(
    monkeypatch: pytest.MonkeyPatch,
    goodbye_reason: GoodbyeReason | None,
    redial_after_removal: bool,  # noqa: FBT001
) -> None:
    """Block mDNS redials after a session ends without one, and keep no-reconnect ones on re-add."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    url = "ws://10.0.0.2:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    class _EndedSessionConnection:
        """Connection double whose client ends the session without asking for a reconnect."""

        should_retry_server_initiated_connection = False
        _closing = False
        _client_info = object()

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            self.goodbye_reason = goodbye_reason

        async def handle_client(self) -> None:
            return

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _EndedSessionConnection)

    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    await _wait_for_connection_task_cleanup(server, url)

    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    assert url not in server._connection_tasks  # noqa: SLF001

    server._handle_service_removed(service_name)  # noqa: SLF001
    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    assert (url in server._connection_tasks) is redial_after_removal  # noqa: SLF001
    await _wait_for_connection_task_cleanup(server, url)


@pytest.mark.asyncio
async def test_mdns_removal_while_goodbye_closes_keeps_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service removed while its ``user_request`` session closes still blocks the re-add."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    url = "ws://10.0.0.2:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    class _RemovedWhileClosingConnection:
        should_retry_server_initiated_connection = False
        goodbye_reason = GoodbyeReason.USER_REQUEST
        _closing = True
        _disconnecting = True

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            server._handle_service_removed(service_name)  # noqa: SLF001

    monkeypatch.setattr(
        "aiosendspin.server.server.SendspinConnection", _RemovedWhileClosingConnection
    )

    await server._handle_service_added(MagicMock(), service_type, service_name)  # noqa: SLF001
    await _wait_for_connection_task_cleanup(server, url)
    await server._handle_service_added(MagicMock(), service_type, service_name)  # noqa: SLF001

    assert url not in server._connection_tasks  # noqa: SLF001


@pytest.mark.asyncio
async def test_kept_connection_is_not_redialed_after_service_returns_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A connection kept through its service's removal is not redialed once the service moved."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    old_url = "ws://10.0.0.2:9999/sendspin"
    new_url = "ws://10.0.0.7:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.7"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    created = _patch_controlled_connections(monkeypatch)
    server.get_or_create_client("client-1")
    server.register_client_url("client-1", old_url)
    server._mdns_client_urls[service_name] = old_url  # noqa: SLF001

    server.connect_to_client(old_url)
    await _wait_for_dials(created, 1)
    server._handle_service_removed(service_name)  # noqa: SLF001
    await server._handle_service_added(MagicMock(), service_type, service_name)  # noqa: SLF001
    await _wait_for_dials(created, 2)
    created[0].end(retry=True)
    await _wait_for_connection_task_cleanup(server, old_url)

    assert old_url not in server._connection_tasks  # noqa: SLF001
    server.disconnect_from_client(new_url)
    await _wait_for_connection_task_cleanup(server, new_url)


def test_concurrent_attempt_before_hello_leaves_redial_to_mdns() -> None:
    """A client that rejected a dial before its hello is redialed on the next mDNS update."""
    conn = MagicMock(goodbye_reason=GoodbyeReason.CONCURRENT_ATTEMPT, _client_info=None)
    assert not _ended_without_redial(conn)


@pytest.mark.parametrize(("via_mdns_update", "expected_dials"), [(False, 2), (True, 1)])
@pytest.mark.asyncio
async def test_dial_while_connection_closes_after_goodbye(
    monkeypatch: pytest.MonkeyPatch,
    via_mdns_update: bool,  # noqa: FBT001
    expected_dials: int,
) -> None:
    """An explicit dial while the connection closes redials, an mDNS update does not."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    url = "ws://10.0.0.2:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    class _ClosingConnection:
        """Connection double that is dialed again while it closes after its goodbye."""

        goodbye_reason = GoodbyeReason.ANOTHER_SERVER
        should_retry_server_initiated_connection = False
        _closing = True
        _disconnecting = True

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            if session.calls > 1:
                return
            if via_mdns_update:
                await server._handle_service_added(  # noqa: SLF001
                    MagicMock(), service_type, service_name
                )
            else:
                server.connect_to_client(url, for_playback=True)

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _ClosingConnection)

    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    await _wait_for_connection_task_cleanup(server, url)

    assert url not in server._connection_tasks  # noqa: SLF001
    assert session.calls == expected_dials


@pytest.mark.parametrize(
    ("goodbye_reason", "expect_dial"),
    [
        (GoodbyeReason.USER_REQUEST, False),
        # A playback session that dropped without goodbye.
        (None, True),
    ],
)
@pytest.mark.asyncio
async def test_mdns_address_change_while_connection_closes(
    monkeypatch: pytest.MonkeyPatch,
    goodbye_reason: GoodbyeReason | None,
    expect_dial: bool,  # noqa: FBT001
) -> None:
    """A new mDNS address seen while the connection closes is dialed unless a goodbye forbids it."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    old_url = "ws://10.0.0.2:9999/sendspin"
    new_url = "ws://10.0.0.7:9999/sendspin"
    dialed: list[bool] = []

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    class _ClosingConnection:
        """Connection double whose address changes while it closes."""

        should_retry_server_initiated_connection = goodbye_reason is None
        _closing = goodbye_reason is not None
        _disconnecting = True

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            self.goodbye_reason = goodbye_reason

        async def handle_client(self) -> None:
            if session.calls > 1:
                return
            _FakeAsyncServiceInfo.addresses = ["10.0.0.7"]
            await server._handle_service_added(  # noqa: SLF001
                MagicMock(), service_type, service_name
            )
            dialed.append(new_url in server._connection_tasks)  # noqa: SLF001

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _ClosingConnection)

    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    for _ in range(50):
        if dialed:
            break
        await asyncio.sleep(0)

    assert dialed == [expect_dial]
    blocked = server._mdns_goodbye_blocks.get(service_name)  # noqa: SLF001
    assert (blocked is not None and blocked.url == new_url) is not expect_dial
    for url in (old_url, new_url):
        server.disconnect_from_client(url)
        await _wait_for_connection_task_cleanup(server, url)


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [False, True])
async def test_reconnect_follows_mdns_address_that_expired_without_update(
    monkeypatch: pytest.MonkeyPatch,
    configured: bool,  # noqa: FBT001
) -> None:
    """Reconnects follow each address left after the dialed one expired, until one connects."""
    first_url = "ws://10.0.0.2:9999/sendspin"
    unreachable_url = "ws://10.0.0.7:9999/sendspin"
    final_url = "ws://10.0.0.9:9999/sendspin"
    dialed_urls: list[str] = []

    class _RecordingSession(_PersistentSuccessfulSession):
        def ws_connect(self, url: str, *_args: object, **_kwargs: object) -> object:
            dialed_urls.append(url)
            if url == unreachable_url:
                _FakeAsyncServiceInfo.addresses = ["10.0.0.9"]
                raise ClientConnectionError("unreachable")
            return super().ws_connect()

    server = _make_server(_RecordingSession())
    server._zc = MagicMock()  # noqa: SLF001
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    monkeypatch.setattr("aiosendspin.server.server.MAX_RECONNECT_BACKOFF_S", 0.01)
    monkeypatch.setattr("aiosendspin.server.server.MAX_CONFIGURED_RECONNECT_BACKOFF_S", 0.01)

    class _DroppedConnection:
        """Connection double whose socket drops after the client moved to a new address."""

        goodbye_reason = None
        should_retry_server_initiated_connection = True
        _closing = False
        _disconnecting = False

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            if dialed_urls[-1] == final_url:
                await asyncio.Event().wait()
            _FakeAsyncServiceInfo.addresses = ["10.0.0.7", "10.0.0.2"]
            await server._handle_service_added(  # noqa: SLF001
                MagicMock(), service_type, service_name
            )
            _FakeAsyncServiceInfo.addresses = ["10.0.0.7"]

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _DroppedConnection)
    server.register_client_url("moving-client", first_url)
    server.register_client_url("stale-client", final_url)
    if configured:
        server.connect_to_client(first_url, retry_initial_connection=True)

    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    for _ in range(50):
        if final_url in dialed_urls:
            break
        await asyncio.sleep(0.01)

    assert dialed_urls == [first_url, unreachable_url, final_url]
    assert server.get_client_id_for_url(final_url) == "moving-client"
    for url in (first_url, unreachable_url, final_url):
        server.disconnect_from_client(url)
        await _wait_for_connection_task_cleanup(server, url)


@pytest.mark.asyncio
async def test_failed_redial_while_connection_closes_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redial requested while the connection closes fails like a new initial dial."""
    session = _ConnectOnceSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    redials: list[asyncio.Task[None]] = []

    class _ClosingConnection:
        """Connection double that is dialed again while it closes after its goodbye."""

        goodbye_reason = GoodbyeReason.ANOTHER_SERVER
        should_retry_server_initiated_connection = False
        _closing = True
        _disconnecting = True

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            redials.append(asyncio.create_task(server.connect_to_client_and_wait(url)))
            await asyncio.sleep(0)

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _ClosingConnection)

    server.connect_to_client(url)
    for _ in range(50):
        if redials:
            break
        await asyncio.sleep(0)

    with pytest.raises(ClientConnectionError):
        await asyncio.wait_for(redials[0], timeout=1)
    await _wait_for_connection_task_cleanup(server, url)
    assert url not in server._connection_tasks  # noqa: SLF001
    assert session.calls == 2


@pytest.mark.asyncio
async def test_dial_while_restarting_connection_closes_keeps_reconnecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dial while a restarting client's connection closes keeps reconnecting after a failure."""
    session = _ConnectOnceSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"

    class _RestartingConnection:
        """Connection double that is dialed again while it closes after a ``restart`` goodbye."""

        goodbye_reason = GoodbyeReason.RESTART
        should_retry_server_initiated_connection = True
        _closing = False
        _disconnecting = True

        def __init__(self, _server: SendspinServer, **_kwargs: object) -> None:
            pass

        async def handle_client(self) -> None:
            server.connect_to_client(url)

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _RestartingConnection)

    server.connect_to_client(url)
    task = server._connection_tasks[url]  # noqa: SLF001
    for _ in range(50):
        if session.calls >= 2:
            break
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)

    assert session.calls == 2
    assert not task.done()
    server.disconnect_from_client(url)
    with suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_mdns_update_after_goodbye_tracks_new_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skipped mDNS update still moves the client to its new address for a later reclaim."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    old_url = "ws://10.0.0.2:9999/sendspin"
    new_url = "ws://10.0.0.7:9999/sendspin"

    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    server._mdns_client_urls[service_name] = old_url  # noqa: SLF001
    server._mdns_goodbye_blocks[service_name] = _MdnsGoodbyeBlock(old_url, survives_removal=True)  # noqa: SLF001
    server.register_client_url("speaker", old_url)

    _FakeAsyncServiceInfo.addresses = ["10.0.0.7"]
    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )
    assert new_url not in server._connection_tasks  # noqa: SLF001

    assert server.reclaim_client_for_playback("speaker", timeout_s=0)
    assert new_url in server._connection_tasks  # noqa: SLF001
    server.disconnect_from_client(new_url)


@pytest.mark.asyncio
async def test_blocked_client_stays_listed_across_mdns_reboot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client that left for another server survives a reboot, and only a reclaim dials it."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    service_type = "_sendspin._tcp.local."
    old_url = "ws://10.0.0.2:9999/sendspin"
    new_url = "ws://10.0.0.7:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.7"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)
    client = server.get_or_create_client("speaker")
    server.register_client_url("speaker", old_url)
    client.detach_connection(GoodbyeReason.ANOTHER_SERVER)
    server._mdns_client_urls[service_name] = old_url  # noqa: SLF001
    server._mdns_goodbye_blocks[service_name] = _MdnsGoodbyeBlock(old_url, survives_removal=True)  # noqa: SLF001

    server._handle_service_removed(service_name)  # noqa: SLF001
    await asyncio.sleep(0)
    await server._handle_service_added(  # noqa: SLF001
        MagicMock(), service_type, service_name
    )

    assert server.get_client("speaker") is client
    assert new_url not in server._connection_tasks  # noqa: SLF001
    assert server.reclaim_client_for_playback("speaker", timeout_s=0)
    assert new_url in server._connection_tasks  # noqa: SLF001
    server.disconnect_from_client(new_url)
    server._cancel_reclaim_timeout("speaker")  # noqa: SLF001


@pytest.mark.asyncio
async def test_playback_request_skips_client_that_required_pairing() -> None:
    """A playback request does not redial a client whose last goodbye was ``pairing_required``."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://10.0.0.2:9999/sendspin"
    client = server.get_or_create_client("speaker")
    server.register_client_url("speaker", url)
    client.detach_connection(GoodbyeReason.PAIRING_REQUIRED)

    assert not server.request_client_playback_connection("speaker")
    assert url not in server._connection_tasks  # noqa: SLF001
    client._cancel_cleanup()  # noqa: SLF001


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", [GoodbyeReason.ANOTHER_SERVER, GoodbyeReason.UNPAIRED])
async def test_playback_request_redials_retained_client(reason: GoodbyeReason) -> None:
    """A playback request redials a client after an ``another_server`` or ``unpaired`` goodbye."""
    server = _make_server(_PersistentSuccessfulSession())
    url = "ws://10.0.0.2:9999/sendspin"
    client = server.get_or_create_client("speaker")
    server.register_client_url("speaker", url)
    client.detach_connection(reason)

    assert server.request_client_playback_connection("speaker")
    assert url in server._playback_dials  # noqa: SLF001
    server.disconnect_from_client(url)
    server._cancel_reclaim_timeout("speaker")  # noqa: SLF001


@pytest.mark.asyncio
async def test_mdns_reannounce_keeps_pending_playback_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An mDNS re-announce before the reclaim dial activates keeps its playback reason."""
    server = _make_server(_PersistentSuccessfulSession())
    service_name = "service._sendspin._tcp.local."
    url = "ws://10.0.0.2:9999/sendspin"

    _FakeAsyncServiceInfo.addresses = ["10.0.0.2"]
    _FakeAsyncServiceInfo.port = 9999
    _FakeAsyncServiceInfo.properties = {b"path": b"/sendspin"}
    monkeypatch.setattr("aiosendspin.server.server.AsyncServiceInfo", _FakeAsyncServiceInfo)

    connection_task = asyncio.create_task(asyncio.sleep(3600))
    server._connection_tasks[url] = connection_task  # noqa: SLF001
    server.register_client_url("speaker", url)

    try:
        assert server.reclaim_client_for_playback("speaker", timeout_s=0)
        await server._handle_service_added(  # noqa: SLF001
            MagicMock(), "_sendspin._tcp.local.", service_name
        )
        assert url in server._playback_dials  # noqa: SLF001
    finally:
        connection_task.cancel()
        with suppress(asyncio.CancelledError):
            await connection_task


@pytest.mark.asyncio
async def test_pairing_attempt_queued_for_existing_dial_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pairing_attempt passed while a dial task exists rides that task's next dial."""
    session = _PersistentSuccessfulSession()
    server = _make_server(session)
    url = "ws://127.0.0.1:9999/sendspin"
    attempt = PairingAttempt(
        method=PairMethod.PAIRING_PSK, pairing_psk=generate_psk(), client_id="client-A"
    )
    received: list[object] = []

    class _FakeConnection:
        """Connection double recording the pairing_attempt of each dial."""

        closing = False
        goodbye_reason = None
        _disconnecting = False

        def __init__(
            self,
            _server: SendspinServer,
            *,
            wsock_client: object,  # noqa: ARG002
            url: str | None = None,  # noqa: ARG002
            expected_client_id: str | None = None,  # noqa: ARG002
            pairing_attempt: object | None = None,
        ) -> None:
            received.append(pairing_attempt)

        async def handle_client(self) -> None:
            return

        @property
        def should_retry_server_initiated_connection(self) -> bool:
            return len(received) < 2

    monkeypatch.setattr("aiosendspin.server.server.SendspinConnection", _FakeConnection)

    server.connect_to_client(url)
    for _ in range(50):
        if received:
            break
        await asyncio.sleep(0)
    assert received == [None]

    server.connect_to_client(url, pairing_attempt=attempt)
    await _wait_for_connection_task_cleanup(server, url)

    assert received == [None, attempt]
