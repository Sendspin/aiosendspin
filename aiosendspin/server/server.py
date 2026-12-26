"""Sendspin Server implementation to connect to and manage many Sendspin clients."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from ipaddress import IPv4Address, ip_address
from urllib.parse import urlsplit

from aiohttp import (
    ClientConnectionError,
    ClientResponseError,
    ClientTimeout,
    ClientWSTimeout,
    web,
)
from aiohttp.client import ClientSession
from zeroconf import (
    InterfaceChoice,
    IPVersion,
    NonUniqueNameException,
    ServiceStateChange,
    Zeroconf,
    current_time_millis,
)
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

from aiosendspin.clock import Clock, RawMonotonicClock
from aiosendspin.models.core import ClientHelloPayload
from aiosendspin.models.types import GoodbyeReason, PairMethod
from aiosendspin.noise.driver import HandshakeAbortedError
from aiosendspin.noise.keys import X25519_KEY_SIZE, Identity, b64url_decode, b64url_encode
from aiosendspin.noise.pairing import (
    InvalidPairingCodeError,
    PairingAbortError,
    PairingAttempt,
    PairingDialError,
    PairingError,
    PairingTimeoutError,
)
from aiosendspin.noise.trust_store import ServerPairingStore, UnpairedApproval
from aiosendspin.util import FRIENDLY_NAME_MAX_BYTES, create_task, get_local_ip, truncate_utf8

from .client import SendspinClient
from .connection import SendspinConnection
from .group import SendspinGroup

logger = logging.getLogger(__name__)


# Ceiling for the exponential backoff between reconnection attempts
MAX_RECONNECT_BACKOFF_S = 300.0
# Lower ceiling for URLs the caller configured itself: they are redialed without mDNS, so
# a device that powers back on is reached this quickly.
MAX_CONFIGURED_RECONNECT_BACKOFF_S = 30.0
# Only consider a connection stable if it lasts at least this long, otherwise
# a successful but broken session may cause a reconnection every second.
STABLE_SERVER_INITIATED_SESSION_S = 10.0
_CLIENT_SERVICE_TYPE = "_sendspin._tcp.local."
# Continued mDNS querying while no client is known or a wanted client is missing, doubling up
# to RFC 6762's 60 minute cap.
_MDNS_REQUERY_FIRST_S = 30.0
_MDNS_REQUERY_MAX_S = 3600.0
_NO_REDIAL_GOODBYE_REASONS: frozenset[GoodbyeReason] = frozenset(
    {
        GoodbyeReason.ANOTHER_SERVER,
        GoodbyeReason.USER_REQUEST,
        GoodbyeReason.UNAUTHORIZED,
        GoodbyeReason.PAIRING_REQUIRED,
        GoodbyeReason.UNPAIRED,
    }
)
_NO_PLAYBACK_RECLAIM_GOODBYE_REASONS: frozenset[GoodbyeReason] = frozenset(
    {
        GoodbyeReason.UNAUTHORIZED,
        GoodbyeReason.PAIRING_REQUIRED,
    }
)


@dataclass(frozen=True, slots=True)
class _MdnsGoodbyeBlock:
    """Stops mDNS from redialing a client after a goodbye without a reconnect request."""

    url: str
    survives_removal: bool


@dataclass(frozen=True, slots=True)
class _ServerInitiatedConnectionOptions:
    """Retry policy for a server-initiated client URL."""

    retry_initial_connection: bool = False


class SendspinEvent:
    """Base event type used by SendspinServer.add_event_listener()."""


@dataclass
class ClientAddedEvent(SendspinEvent):
    """A new persistent client/device was added."""

    client_id: str


@dataclass
class ClientUpdatedEvent(SendspinEvent):
    """A client's hello payload changed on reconnect."""

    client_id: str


@dataclass
class ClientRemovedEvent(SendspinEvent):
    """A persistent client/device was removed from the server."""

    client_id: str


@dataclass
class ClientCredentialMismatchEvent(SendspinEvent):
    """A client could not use the pairing record this server holds for it.

    Raised by an authenticated signal during the handshake, so it identifies the
    real device rather than an impostor. The record is kept and the session admitted
    on the Sentinel PSK, but it carries no playback until the two agree again — offer
    the operator re-pairing.
    """

    client_id: str


@dataclass
class ClientConnectedEvent(SendspinEvent):
    """A client established a transport connection (first or reconnect).

    Fired on every ``attach_connection()`` — the first connection of a
    brand-new client and subsequent reconnects alike. Complementary to
    ``ClientDisconnectedEvent`` which fires when the transport goes down.

    .. note::
       This event may fire **before** ``ClientAddedEvent`` for new clients
       (the client is added to the registry later in the attach flow).
       Consumers should not assume the client is already in the registry
       when handling this event.
    """

    client_id: str


@dataclass
class ClientDisconnectedEvent(SendspinEvent):
    """A client's transport connection was lost.

    Fired on every ``detach_connection()`` regardless of goodbye reason.
    The ``goodbye_reason`` is ``None`` for an unexpected disconnect
    (e.g. WebSocket close without protocol goodbye).
    """

    client_id: str
    goodbye_reason: GoodbyeReason | None


@dataclass(frozen=True, slots=True)
class ExternalStreamStartRequest:
    """Request payload for externally managed player connection on stream start."""

    client_id: str
    server: SendspinServer


ExternalStreamStartCallback = Callable[[ExternalStreamStartRequest], None]


def _get_first_valid_ip(addresses: list[str]) -> str | None:
    """Get the first valid IP address, filtering out link-local and unspecified addresses."""
    for addr_str in addresses:
        try:
            addr = ip_address(addr_str)
        except ValueError:
            continue
        if not addr.is_link_local and not addr.is_unspecified:
            return addr_str
    return None


def _service_url(info: AsyncServiceInfo) -> str | None:
    """Return the WebSocket URL a discovered client advertises, if it advertises a usable one."""
    address = _get_first_valid_ip(info.parsed_addresses())
    if address is None:
        return None

    port = info.port
    path = None
    if info.properties:
        for k, v in info.properties.items():
            key = k.decode() if isinstance(k, bytes) else k
            if key == "path" and v is not None:
                path = v.decode() if isinstance(v, bytes) else v
                break

    if port is None:
        return None
    if path is None or not str(path).startswith("/"):
        return None

    host = f"[{address}]" if ip_address(address).version == 6 else address
    return f"ws://{host}:{port}{path}"


def _same_port_and_path(old_url: str, new_url: str) -> bool:
    old, new = urlsplit(old_url), urlsplit(new_url)
    return (old.port, old.path, old.query) == (new.port, new.path, new.query)


def _ended_without_redial(conn: SendspinConnection) -> bool:
    """Return whether a dial's session leaves redialing to an explicit call."""
    reason = conn.goodbye_reason
    if reason is GoodbyeReason.CONCURRENT_ATTEMPT:
        # A client rejected before its hello is not kept, so mDNS keeps redialing it.
        return conn._client_info is not None  # noqa: SLF001
    # With no goodbye and no server-side close, a non-playback session dropped.
    return reason in _NO_REDIAL_GOODBYE_REASONS or (
        reason is None and not conn._closing  # noqa: SLF001
    )


class SendspinServer:
    """Sendspin Server implementation to connect to and manage many Sendspin clients."""

    API_PATH = "/sendspin"  # Fixed by protocol
    _pending_connections: set[SendspinConnection]
    """Incoming connections that have not finished their handshake/message loop yet."""

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        loop: asyncio.AbstractEventLoop,
        identity: Identity,
        server_name: str,
        client_session: ClientSession | None = None,
        *,
        pairing_store: ServerPairingStore,
        allow_unencrypted: bool = False,
        allow_noncompliant_clients: bool = True,
        languages: Sequence[str] | None = None,
        clock: Clock | None = None,
        player_max_buffer_duration_ms: int = 30_000,
        artwork_max_side_px: int = 4096,
    ) -> None:
        """Initialize a Sendspin server instance.

        Args:
            loop: Event loop the server runs on.
            identity: The server's long-term Noise identity.
            server_name: Human-readable name advertised to clients, who get at most
                64 bytes of it in UTF-8.
            client_session: Shared aiohttp session, or None to create and own one.
            pairing_store: Persistent store for pairing records and config.
            allow_unencrypted: Accept legacy unencrypted clients over the non-spec
                transition-mode hello, off by default. Enable it only to bridge
                pre-encryption clients during migration. Has no effect when
                ``allow_noncompliant_clients`` is False.
            allow_noncompliant_clients: Tolerate and log deviations from clients
                built against pre-1.0 spec drafts when True, reject the client when
                False, unencrypted clients included. Tolerance is transitional and will
                be removed in a future version.
            languages: BCP 47 tags in descending operator preference, sent to clients
                in server/hello, or None to declare none.
            clock: Clock source, or None for the default monotonic clock.
            player_max_buffer_duration_ms: Maximum duration of audio, in milliseconds, the server
                buffers ahead on each player, within the player's ``buffer_capacity``.
            artwork_max_side_px: Largest width or height, in pixels, of the artwork the server
                encodes. Larger artwork channels are scaled down to fit, keeping their aspect ratio.

        Raises:
            TypeError: If ``languages`` is a single string rather than a sequence of tags.
            ValueError: If ``languages`` is empty or contains a blank tag, or if
                ``player_max_buffer_duration_ms`` is not positive, or if
                ``artwork_max_side_px`` is below the 512 pixels the spec requires.
        """
        if languages is not None:
            if isinstance(languages, str):
                msg = "languages must be a sequence of tags, not a string"
                raise TypeError(msg)
            if not languages:
                msg = "languages must not be empty"
                raise ValueError(msg)
            if not all(tag.strip() for tag in languages):
                msg = "languages must not contain a blank tag"
                raise ValueError(msg)
        if player_max_buffer_duration_ms <= 0:
            msg = (
                "player_max_buffer_duration_ms must be positive, "
                f"got {player_max_buffer_duration_ms}"
            )
            raise ValueError(msg)
        if artwork_max_side_px < 512:
            msg = f"artwork_max_side_px must be at least 512, got {artwork_max_side_px}"
            raise ValueError(msg)
        self._loop = loop
        self._identity = identity
        self._id = identity.peer_id
        self._name = server_name
        if len(server_name.encode()) > FRIENDLY_NAME_MAX_BYTES:
            logger.debug(
                "Server name is over %d bytes in UTF-8, clients get it truncated: %s",
                FRIENDLY_NAME_MAX_BYTES,
                server_name,
            )
        self._languages = tuple(languages) if languages is not None else None
        self._pairing_store = pairing_store
        self._allow_unencrypted = allow_unencrypted
        self._allow_noncompliant_clients = allow_noncompliant_clients
        self._player_max_buffer_duration_ms = player_max_buffer_duration_ms
        self._artwork_max_side_px = artwork_max_side_px
        if allow_unencrypted and not allow_noncompliant_clients:
            logger.warning(
                "allow_unencrypted has no effect: allow_noncompliant_clients=False "
                "rejects unencrypted clients"
            )
        self._clock: Clock = clock or RawMonotonicClock()

        self._clients: dict[str, SendspinClient] = {}
        self._event_cbs: list[Callable[[SendspinServer, SendspinEvent], None]] = []

        if client_session is None:
            self._client_session = ClientSession(loop=self._loop, timeout=ClientTimeout(total=30))
            self._owns_session = True
        else:
            self._client_session = client_session
            self._owns_session = False

        self._connection_tasks: dict[str, asyncio.Task[None]] = {}
        self._retry_events: dict[str, asyncio.Event] = {}
        self._initial_connect_waiters: dict[str, list[asyncio.Future[None]]] = {}
        self._initial_connect_succeeded: set[str] = set()
        self._connection_options: dict[str, _ServerInitiatedConnectionOptions] = {}
        self._playback_dials: set[str] = set()
        # Pairing intents handed to an already-running dial task, consumed on its next dial
        # or once its connection completes the handshake.
        self._pending_pairing_attempts: dict[str, PairingAttempt] = {}
        # The client each dial attempt pairs and its caller's waiter, keyed by attempt identity.
        self._pairing_waiters: dict[int, tuple[str, asyncio.Future[SendspinConnection | None]]] = {}
        # Waited-on attempts whose dial was started for them, keyed by attempt identity.
        self._dial_owners: set[int] = set()
        self._client_urls: dict[str, str] = {}  # client_id → url
        self._external_stream_start_cbs: dict[str, ExternalStreamStartCallback] = {}
        self._external_player_keys: dict[str, str] = {}  # client_id → key_id
        self._external_players_by_key: dict[str, str] = {}  # key_id → client_id
        self._external_registration_timeouts: dict[str, asyncio.Handle] = {}
        self._reclaim_timeouts: dict[str, asyncio.Handle] = {}
        # Clients whose unregister a one-shot timer deferred to an in-flight reconnect.
        self._deferred_unregister: set[str] = set()
        self._unencrypted_refused_peers: set[str] = set()
        self._pending_connections = set()

        self._mdns_client_urls: dict[str, str] = {}
        # mDNS service names whose client ended its session without asking for a reconnect.
        self._mdns_goodbye_blocks: dict[str, _MdnsGoodbyeBlock] = {}
        # Removed mDNS services (name → last URL) whose client the server still wants to reach.
        self._mdns_missing_clients: dict[str, str] = {}
        # URLs of removed mDNS services whose dial task stops once its connection closes.
        self._mdns_removed_urls: set[str] = set()
        # URLs a caller passed to connect_to_client*() with retry_initial_connection=True
        # (e.g. a manual IP): kept dialing even when mDNS stops advertising the same URL.
        self._configured_urls: set[str] = set()
        self._dial_connections: dict[str, SendspinConnection] = {}
        # URLs dialed explicitly while their dial task's connection was closing.
        self._redial_urls: set[str] = set()
        self._app: web.Application | None = None
        self._app_runner: web.AppRunner | None = None
        self._tcp_site: web.TCPSite | None = None
        self._refuse_incoming = False
        self._zc: AsyncZeroconf | None = None
        self._mdns_service: AsyncServiceInfo | None = None
        self._mdns_browser: AsyncServiceBrowser | None = None
        self._mdns_requery_handle: asyncio.TimerHandle | None = None

        logger.debug("SendspinServer initialized: id=%s, name=%s", self._id, server_name)

    def _create_web_application(self) -> web.Application:
        app = web.Application()
        app.router.add_get(self.API_PATH, self.on_client_connect)
        return app

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """Return the asyncio loop used by the server."""
        return self._loop

    @property
    def clock(self) -> Clock:
        """Time source used for timestamping."""
        return self._clock

    @property
    def id(self) -> str:
        """Return the server identifier advertised to clients."""
        return self._id

    @property
    def identity(self) -> Identity:
        """Return the server's static X25519 identity (its public key is the server_id)."""
        return self._identity

    @property
    def pairing_store(self) -> ServerPairingStore:
        """Return the trust store of long-term records the server holds for clients."""
        return self._pairing_store

    @property
    def allow_unencrypted(self) -> bool:
        """Whether transition mode is enabled (accepts legacy unencrypted clients)."""
        return self._allow_unencrypted

    @property
    def allow_noncompliant_clients(self) -> bool:
        """Whether non-spec-compliant clients are tolerated instead of rejected."""
        return self._allow_noncompliant_clients

    @property
    def player_max_buffer_duration_ms(self) -> int:
        """Maximum duration of audio, in milliseconds, the server buffers ahead on each player."""
        return self._player_max_buffer_duration_ms

    @property
    def artwork_max_side_px(self) -> int:
        """Largest width or height, in pixels, of the artwork the server encodes."""
        return self._artwork_max_side_px

    @property
    def name(self) -> str:
        """Return the human-readable server name."""
        return self._name

    async def set_name(self, name: str) -> None:
        """Rename the server in its mDNS record and in later ``server/hello`` messages.

        Connected clients keep the old name until they reconnect.
        """
        self._name = name
        if self._zc is None or self._mdns_service is None:
            return
        info = self._mdns_service_info(
            self._mdns_service.parsed_addresses(), self._mdns_service.port, self.API_PATH
        )
        self._mdns_service = info
        await (await self._zc.async_update_service(info))

    @property
    def languages(self) -> tuple[str, ...] | None:
        """Return the operator's BCP 47 language preferences, or None when undeclared."""
        return self._languages

    @property
    def clients(self) -> list[SendspinClient]:
        """All known clients (including disconnected)."""
        return list(self._clients.values())

    @property
    def connected_clients(self) -> list[SendspinClient]:
        """All currently connected clients."""
        return [c for c in self._clients.values() if c.is_connected]

    def get_client(self, client_id: str) -> SendspinClient | None:
        """Get a persistent client device by id, if known."""
        return self._clients.get(client_id)

    def get_or_create_client(self, client_id: str) -> SendspinClient:
        """Get or create a persistent client device by id."""
        client = self._clients.get(client_id)
        if client is None:
            client = SendspinClient(self, client_id=client_id)
            self._clients[client_id] = client
            SendspinGroup(self, client)
        return client

    def on_client_first_connect(self, client_id: str) -> None:
        """Fire ClientAddedEvent when a client completes its first handshake."""
        client = self._clients.get(client_id)
        if client is not None:
            self._fire_client_added_event_once(client)

    async def remove_client(self, client_id: str) -> None:
        """Remove a client from the persistent registry."""
        self._cancel_external_registration_timeout(client_id)
        self._cancel_reclaim_timeout(client_id)
        self._external_stream_start_cbs.pop(client_id, None)
        self._unbind_external_player_key(client_id)
        self._client_urls.pop(client_id, None)

        client = self._clients.pop(client_id, None)
        if client is None:
            return
        await client.group.remove_client(client)
        self._signal_event(ClientRemovedEvent(client_id))

    def register_external_player(
        self,
        hello: ClientHelloPayload,
        *,
        on_stream_start: ExternalStreamStartCallback,
        timeout_s: float = 0.0,
    ) -> SendspinClient:
        """Register an externally orchestrated client identity.

        Use this for clients that do not connect through Sendspin's standard
        discovery/reconnect mechanisms, or that require an external call to
        start their Sendspin client connection.

        Args:
            hello: Client identity/capability payload to preload while disconnected.
                This must match the hello payload sent when the client later
                connects to this server.
            on_stream_start: Callback invoked when playback needs this client to
                connect to the server through its usual external mechanism.
            timeout_s: Optional registration deadline in seconds. If > 0 and the
                client transport does not attach before the deadline, the client
                is fully unregistered from this server.
        """
        if timeout_s < 0:
            raise ValueError("timeout_s must be >= 0")
        if hello.client_id is None:
            raise ValueError("external player hello must include client_id")
        client_id = hello.client_id

        client = self.get_or_create_client(client_id)
        if client.is_connected:
            raise RuntimeError(
                f"Cannot register external player {client_id!r} while client is connected"
            )
        client.preinitialize_client_from_hello(hello)
        self._fire_client_added_event_once(client)
        self._external_stream_start_cbs[client_id] = on_stream_start
        self._cancel_reclaim_timeout(client_id)
        if timeout_s > 0:
            self._schedule_external_registration_timeout(client_id, timeout_s)
        else:
            self._cancel_external_registration_timeout(client_id)
        return client

    def _fire_client_added_event_once(self, client: SendspinClient) -> None:
        """Fire ClientAddedEvent once per persistent client lifetime."""
        if client._added_event_fired:  # noqa: SLF001
            return
        client._added_event_fired = True  # noqa: SLF001
        self._signal_event(ClientAddedEvent(client.client_id))

    def unregister_external_player(self, client_id: str) -> None:
        """Remove external stream-start callback for a registered client."""
        self._cancel_external_registration_timeout(client_id)
        self._external_stream_start_cbs.pop(client_id, None)
        self._unbind_external_player_key(client_id)

    def is_external_player(self, client_id: str) -> bool:
        """Whether this client is externally managed for playback connects."""
        return client_id in self._external_stream_start_cbs

    def bind_external_player_key(self, client_id: str, key_id: str | None) -> None:
        """Attach connections authenticated as ``key_id`` to the external player ``client_id``.

        Pairing records, staged tokens and unpaired approvals stay stored under ``key_id``.
        ``None`` removes the binding, and unregistering or removing the external player ends it.
        A key is bound to one external player at a time, so binding it again moves it. A
        connection the key has open as another client closes, so its reconnect attaches here.
        Binding a key raises ``ValueError`` when ``client_id`` is not a registered external
        player or ``key_id`` is not a client id in key form.
        """
        if key_id is not None:
            if not self.is_external_player(client_id):
                raise ValueError(f"{client_id!r} is not a registered external player")
            try:
                decoded = b64url_decode(key_id)
            except ValueError:
                decoded = b""
            if len(decoded) != X25519_KEY_SIZE or b64url_encode(decoded) != key_id:
                raise ValueError(f"{key_id!r} is not a client id in key form")
        self._unbind_external_player_key(client_id)
        if key_id is None:
            return
        if (previous := self._external_players_by_key.get(key_id)) is not None:
            self._unbind_external_player_key(previous)
        self._external_player_keys[client_id] = key_id
        self._external_players_by_key[key_id] = client_id
        for client in self._clients.values():
            connection = client.connection
            if (
                client.client_id != client_id
                and connection is not None
                and connection.is_encrypted
                and connection._client_id == key_id  # noqa: SLF001
            ):
                create_task(connection.disconnect())

    def external_player_key(self, client_id: str) -> str | None:
        """Return the key bound to the external player ``client_id``."""
        return self._external_player_keys.get(client_id)

    def _unbind_external_player_key(self, client_id: str) -> None:
        key_id = self._external_player_keys.pop(client_id, None)
        if key_id is not None:
            del self._external_players_by_key[key_id]

    def _client_id_for_key(self, key_id: str) -> str:
        """Return the client a connection authenticated as ``key_id`` attaches to."""
        return self._external_players_by_key.get(key_id, key_id)

    def _pairing_id(self, client_id: str) -> str:
        """Return the id ``client_id``'s pairing records, staged tokens and approvals are under."""
        client = self._clients.get(client_id)
        if client is not None and client.connection is not None:
            connection_id = client.connection._client_id  # noqa: SLF001
            if connection_id is not None:
                return connection_id
        return self._external_player_keys.get(client_id, client_id)

    def on_client_transport_attached(self, client_id: str) -> None:
        """Cancel pending connection-deadline timeouts once transport is attached."""
        self._cancel_external_registration_timeout(client_id)
        self._cancel_reclaim_timeout(client_id)

    def add_event_listener(
        self, callback: Callable[[SendspinServer, SendspinEvent], None]
    ) -> Callable[[], None]:
        """Register a callback for server events and return an unsubscribe callable."""
        self._event_cbs.append(callback)

        def _remove() -> None:
            with suppress(ValueError):
                self._event_cbs.remove(callback)

        return _remove

    def _signal_event(self, event: SendspinEvent) -> None:
        for cb in self._event_cbs:
            try:
                cb(self, event)
            except Exception:
                logger.exception("Error in event listener")

    def _signal_client_updated(self, client_id: str) -> None:
        """Emit a ClientUpdatedEvent (called from SendspinClient)."""
        self._signal_event(ClientUpdatedEvent(client_id))

    def _signal_credential_mismatch(self, client_id: str) -> None:
        """Emit a ClientCredentialMismatchEvent (called from SendspinConnection)."""
        self._signal_event(ClientCredentialMismatchEvent(client_id))

    def _warn_unencrypted_refused(self, peer: str) -> None:
        """Warn once per peer that an unencrypted client was refused."""
        if peer in self._unencrypted_refused_peers:
            return
        self._unencrypted_refused_peers.add(peer)
        logger.warning(
            "Refused unencrypted legacy connection from %s (transition mode is off or strict)", peer
        )

    def _signal_client_connected(self, client_id: str) -> None:
        """Emit a ClientConnectedEvent (called from SendspinClient)."""
        self._signal_event(ClientConnectedEvent(client_id))

    def _signal_client_disconnected(
        self, client_id: str, goodbye_reason: GoodbyeReason | None
    ) -> None:
        """Emit a ClientDisconnectedEvent (called from SendspinClient)."""
        client = self._clients.get(client_id)
        if client is not None and goodbye_reason is GoodbyeReason.CONCURRENT_ATTEMPT:
            # A rejected dial can close before the initial client/state.
            self._fire_client_added_event_once(client)
        self._signal_event(ClientDisconnectedEvent(client_id, goodbye_reason))

    async def on_client_connect(self, request: web.Request) -> web.StreamResponse:
        """Handle an incoming WebSocket connection from a Sendspin client."""
        logger.debug("Incoming client connection from %s", request.remote)
        if self._refuse_incoming:
            raise web.HTTPServiceUnavailable(reason="Server is closing")

        conn = SendspinConnection(self, request=request)
        self._pending_connections.add(conn)
        try:
            await conn.handle_client()
        finally:
            self._pending_connections.discard(conn)

        websocket = conn.websocket_connection
        assert isinstance(websocket, web.WebSocketResponse)
        return websocket

    def connect_to_client(
        self,
        url: str,
        *,
        for_playback: bool = False,
        retry_initial_connection: bool = False,
        pairing_attempt: PairingAttempt | None = None,
    ) -> None:
        """Start a background connection attempt to a client URL.

        By default, initial connection failures are logged and stop the background task.
        Once connected, the task reconnects with capped exponential backoff until the
        client says goodbye without asking for a reconnect, its mDNS service is removed, or the
        URL is disconnected.
        If mDNS discovery is unavailable, callers can build a full client WebSocket URL
        from a configured hostname/IP, port, and path, then pass
        retry_initial_connection=True to keep retrying until the client is reachable.
        Such a URL keeps reconnecting after its mDNS service is removed.

        ``pairing_attempt`` carries an operator-initiated pairing intent for this dial;
        when a dial task already exists it is queued for that task's next dial. When the
        attempt's client (its ``client_id``, or the client known at ``url``) is connected,
        the attempt runs on that connection instead and nothing is dialed. It is dropped when
        that connection is already in a pairing attempt.

        ``for_playback`` declares the playback activity on the next connection only. Later
        reconnects declare activities from the client's live playback state.
        """
        if self._pair_on_existing_connection(url, pairing_attempt):
            return
        self._redial_if_closing(url)
        if retry_initial_connection:
            self._configured_urls.add(url)
        self._dial(
            url,
            for_playback=for_playback,
            retry_initial_connection=retry_initial_connection,
            pairing_attempt=pairing_attempt,
        )

    def _dial(
        self,
        url: str,
        *,
        for_playback: bool,
        retry_initial_connection: bool = False,
        pairing_attempt: PairingAttempt | None = None,
    ) -> None:
        self._clear_mdns_redial_limits(url)
        self._set_connection_options(url, retry_initial_connection=retry_initial_connection)
        self._set_playback_dial(url, for_playback=for_playback)
        prev_task = self._connection_tasks.get(url)
        if prev_task is not None:
            if pairing_attempt is not None:
                self._queue_pairing_attempt(url, pairing_attempt)
            if retry_event := self._retry_events.get(url):
                retry_event.set()
            return

        self._initial_connect_succeeded.discard(url)
        self._retry_events[url] = asyncio.Event()
        self._connection_tasks[url] = self._create_dial_task(url, pairing_attempt)

    async def connect_to_client_and_wait(
        self,
        url: str,
        *,
        for_playback: bool = False,
        retry_initial_connection: bool = False,
        pairing_attempt: PairingAttempt | None = None,
    ) -> None:
        """Connect to a client and wait for the initial connection attempt.

        With ``retry_initial_connection=True`` this waits until the client is reachable or
        the call is cancelled, so callers wanting a deadline must apply their own timeout.
        ``for_playback`` applies to the next connection only, and a ``pairing_attempt``
        for a connected client runs on its connection, as in ``connect_to_client``.

        Raises:
            ClientConnectionError: If the initial connection to the client fails.
            ClientResponseError: If the client responds with an error HTTP status.
            TimeoutError: If the initial connection attempt times out.
            Exception: Other unexpected errors during the initial connection attempt.
        """
        if self._pair_on_existing_connection(url, pairing_attempt):
            return
        self._redial_if_closing(url)
        self._clear_mdns_redial_limits(url)
        if retry_initial_connection:
            self._configured_urls.add(url)
        self._set_connection_options(url, retry_initial_connection=retry_initial_connection)
        self._set_playback_dial(url, for_playback=for_playback)
        if url in self._initial_connect_succeeded:
            if pairing_attempt is not None:
                self._dial(url, for_playback=for_playback, pairing_attempt=pairing_attempt)
            return

        waiter: asyncio.Future[None] = self._loop.create_future()
        self._initial_connect_waiters.setdefault(url, []).append(waiter)

        prev_task = self._connection_tasks.get(url)
        if prev_task is not None:
            if pairing_attempt is not None:
                self._queue_pairing_attempt(url, pairing_attempt)
            if retry_event := self._retry_events.get(url):
                retry_event.set()
        else:
            self._initial_connect_succeeded.discard(url)
            self._retry_events[url] = asyncio.Event()
            self._connection_tasks[url] = self._create_dial_task(url, pairing_attempt)

        await waiter

    def _pair_on_existing_connection(self, url: str, attempt: PairingAttempt | None) -> bool:
        """Start ``attempt`` on its client's live connection, returning whether it did."""
        if attempt is None:
            return False
        client_id = attempt.client_id or self.get_client_id_for_url(url)
        client = self.get_client(client_id) if client_id is not None else None
        connection = client.connection if client is not None else None
        if connection is None or connection._disconnecting:  # noqa: SLF001
            return False
        if connection._attempt_running:  # noqa: SLF001
            logger.debug("Dropping pairing attempt: client %s is already pairing", client_id)
            return True
        create_task(self._pair_in_background(connection, attempt))
        return True

    def _create_dial_task(
        self, url: str, pairing_attempt: PairingAttempt | None
    ) -> asyncio.Task[None]:
        # The dial outlives the call that starts it and handles everything the client
        # sends, so it doesn't inherit that caller's context variables.
        task = create_task(
            self._handle_client_connection(url, pairing_attempt=pairing_attempt),
            eager_start=False,
            context=contextvars.Context(),
        )
        # A task cancelled before it runs never reaches its own cleanup.
        task.add_done_callback(partial(self._fail_unsettled_pairing, url, pairing_attempt))
        return task

    def _fail_unsettled_pairing(
        self, url: str, attempt: PairingAttempt | None, task: asyncio.Task[None]
    ) -> None:
        err = PairingError("dial ended before pairing")
        if attempt is not None:
            self._settle_pairing_attempt(attempt, err)
        if self._connection_tasks.get(url) in (None, task) and (
            queued := self._pending_pairing_attempts.pop(url, None)
        ):
            self._settle_pairing_attempt(queued, err)

    def _redial_if_closing(self, url: str) -> None:
        if self._dial_closing_for_good(url):
            self._request_redial(url)

    def _dial_closing_for_good(self, url: str) -> bool:
        conn = self._dial_connections.get(url)
        return (
            conn is not None
            and conn._disconnecting  # noqa: SLF001
            and not conn.should_retry_server_initiated_connection
        )

    def _request_redial(self, url: str) -> None:
        """Have the dial task for ``url`` dial again once its connection closes."""
        self._redial_urls.add(url)
        self._initial_connect_succeeded.discard(url)
        if retry_event := self._retry_events.get(url):
            retry_event.set()

    async def initiate_pairing(self, client_id: str, attempt: PairingAttempt) -> None:
        """Run a pairing attempt on a client, dialing it when it is not connected.

        An unpaired client keeps its playback, roles and group during the attempt; a long-term
        paired one leaves playback and its roles first.

        A pair abort, a server-side timeout or ``InvalidPairingCodeError`` raises with pairing
        already left, or with the connection closed when the abort reason closes it; other
        failures disconnect.

        A known client that is not connected is dialed at its last address with the attempt,
        which raises the same errors, plus ``PairingDialError`` when the dial cannot connect,
        ``HandshakeAbortedError`` when the client lacks the attempt's Pairing PSK, or
        ``PairingError`` when a newer attempt replaces it, the dial ends first or a different
        client answers at that address. A reconnect already running for that address carries
        the attempt on its next dial, or fails it with ``PairingDialError``. An attempt
        queued behind a session that is already connecting runs on that session once its
        handshake completes, so callers wanting a deadline must apply their own timeout.
        Raises ``ValueError`` for an unknown client or one with no known address.
        """
        client = self.get_client(client_id)
        if client is not None and client.connection is None:
            connection = await self._pair_by_dial(client_id, attempt)
            if connection is None:
                return
        else:
            connection = self._connection_for(client_id)
        await self._pair_on(connection, attempt)

    async def _pair_on(self, connection: SendspinConnection, attempt: PairingAttempt) -> None:
        try:
            await connection.initiate_pairing(attempt)
        except (PairingAbortError, PairingTimeoutError, InvalidPairingCodeError):
            raise
        except BaseException:
            await connection.disconnect(retry_connection=False)
            raise

    async def _pair_in_background(
        self, connection: SendspinConnection, attempt: PairingAttempt
    ) -> None:
        try:
            await self._pair_on(connection, attempt)
        except (PairingError, HandshakeAbortedError) as err:
            logger.debug("Pairing attempt failed: %r", err)

    async def _pair_by_dial(
        self, client_id: str, attempt: PairingAttempt
    ) -> SendspinConnection | None:
        """Dial ``client_id`` with ``attempt``, returning a connection to run it on, if any."""
        url = self._client_urls.get(client_id)
        if url is None:
            raise ValueError(f"client {client_id} is not connected and has no known address")
        if attempt.method is PairMethod.PAIRING_PSK and attempt.client_id != self._pairing_id(
            client_id
        ):
            raise InvalidPairingCodeError("pairing token is for another client")
        waiter: asyncio.Future[SendspinConnection | None] = self._loop.create_future()
        self._pairing_waiters[id(attempt)] = (client_id, waiter)
        if url not in self._connection_tasks or self._dial_closing_for_good(url):
            self._dial_owners.add(id(attempt))
        try:
            self.connect_to_client(url, pairing_attempt=attempt)
            return await waiter
        except asyncio.CancelledError:
            await self._withdraw_pairing_dial(url, attempt)
            raise
        finally:
            self._pairing_waiters.pop(id(attempt), None)
            self._dial_owners.discard(id(attempt))

    async def _withdraw_pairing_dial(self, url: str, attempt: PairingAttempt) -> None:
        """Stop a cancelled attempt's dial but keep a running reconnect and a queued attempt."""
        started_dial = id(attempt) in self._dial_owners
        if self._pending_pairing_attempts.get(url) is attempt:
            del self._pending_pairing_attempts[url]
            if started_dial:
                self.disconnect_from_client(url)
            return
        queued = self._pending_pairing_attempts.get(url)
        if started_dial and queued is not None and id(queued) in self._pairing_waiters:
            self._dial_owners.add(id(queued))
        conn = self._dial_connections.get(url)
        if conn is not None and conn._dial_pairing_attempt is attempt:  # noqa: SLF001
            if not started_dial:
                self._request_redial(url)
            await conn.disconnect(retry_connection=False)
        elif started_dial:
            self._pending_pairing_attempts.pop(url, None)
            self.disconnect_from_client(url)
            if queued is not None:
                self.connect_to_client(url, pairing_attempt=queued)

    def _queue_pairing_attempt(self, url: str, attempt: PairingAttempt) -> None:
        replaced = self._pending_pairing_attempts.get(url)
        self._pending_pairing_attempts[url] = attempt
        if replaced is not None and replaced is not attempt:
            self._settle_pairing_attempt(
                replaced, PairingError("replaced by a newer pairing attempt")
            )

    def _run_queued_pairing(self, url: str, client_id: str, connection: SendspinConnection) -> None:
        """Run the attempt queued for ``url`` on the dial connection that admitted its client."""
        attempt = self._pending_pairing_attempts.get(url)
        if attempt is None:
            return
        entry = self._pairing_waiters.get(id(attempt))
        if entry is not None and entry[0] != client_id:
            return
        del self._pending_pairing_attempts[url]
        if entry is None:
            create_task(self._pair_in_background(connection, attempt))
            return
        del self._pairing_waiters[id(attempt)]
        if not entry[1].done():
            entry[1].set_result(connection)

    def _dial_target(self, url: str, attempt: PairingAttempt | None) -> str | None:
        """Return the client a dial to ``url`` is meant to reach, preferring the attempt's."""
        entry = self._pairing_waiters.get(id(attempt)) if attempt is not None else None
        return entry[0] if entry is not None else self.get_client_id_for_url(url)

    def _fail_pending_pairing(self, url: str, err: BaseException) -> None:
        """Fail the attempt queued for ``url`` when a caller waits on it."""
        pending = self._pending_pairing_attempts.get(url)
        if pending is not None and id(pending) in self._pairing_waiters:
            del self._pending_pairing_attempts[url]
            self._settle_pairing_attempt(pending, err)

    def _settle_pairing_attempt(self, attempt: PairingAttempt, err: BaseException | None) -> None:
        """Resolve the caller awaiting ``attempt``'s outcome, if any."""
        entry = self._pairing_waiters.pop(id(attempt), None)
        if entry is None or entry[1].done():
            return
        waiter = entry[1]
        if err is None:
            waiter.set_result(None)
        else:
            waiter.set_exception(err)

    async def end_pairing(self, client_id: str) -> None:
        """End pairing on a connected client without finalizing.

        No-op if not in pairing. Aborts any in-progress attempt with ``user_cancelled``, keeping
        the connection alive. Raises if it fails to return to its pairing record, closing it.
        If an attempt has already been finalized by the client, it completes as a success instead.
        """
        await self._connection_for(client_id).end_pairing()

    async def unpair(self, client_id: str) -> None:
        """Drop the pairing with a connected client: remove our record and tell it to drop its own.

        Also unstages any Pairing PSK staged for the client.
        Raises ``ValueError`` if the client is not currently connected.
        """
        connection = self._connection_for(client_id)
        pairing_id = self._pairing_id(client_id)
        await self.pairing_store.remove_record(pairing_id)
        await self.pairing_store.unstage_pairing_psk(pairing_id)
        connection.forget_credential_mismatch()
        # A Sentinel session ignores server/unpair and stays up, so re-announce what it may
        # now do; a long-term one closes on the message and never sees the activation.
        await connection.refresh_unpaired_approval()
        connection.unpair()

    async def approve_unpaired(
        self, client_id: str, *, approved_roles: AbstractSet[str] | None = None
    ) -> None:
        """Approve ``client_id`` for unpaired playback, re-activating it if connected.

        ``approved_roles`` replaces the approved pairing-required families. ``None`` keeps them.
        """
        pairing_id = self._pairing_id(client_id)
        if approved_roles is None:
            existing = await self.pairing_store.unpaired_approval(pairing_id)
            approved_roles = existing.approved_roles if existing is not None else frozenset()
        await self.pairing_store.add_unpaired_approval(
            UnpairedApproval(client_id=pairing_id, approved_roles=frozenset(approved_roles))
        )
        await self._refresh_unpaired_approval(client_id)

    async def revoke_unpaired(self, client_id: str) -> None:
        """Revoke ``client_id``'s unpaired-playback approval, re-activating it if connected."""
        await self.pairing_store.remove_unpaired_approval(self._pairing_id(client_id))
        await self._refresh_unpaired_approval(client_id)

    async def _refresh_unpaired_approval(self, client_id: str) -> None:
        """Re-activate a connected client's roles after a trust change (no-op if offline)."""
        client = self.get_client(client_id)
        connection = client.connection if client is not None else None
        if connection is not None:
            await connection.refresh_unpaired_approval()

    def _connection_for(self, client_id: str) -> SendspinConnection:
        """Return the connected client's connection, or raise if it is not connected."""
        client = self.get_client(client_id)
        connection = client.connection if client is not None else None
        if connection is None:
            raise ValueError(f"client {client_id} is not connected")
        return connection

    def _set_connection_options(self, url: str, *, retry_initial_connection: bool) -> None:
        """Store retry options without downgrading an existing background task."""
        previous = self._connection_options.get(url)
        self._connection_options[url] = _ServerInitiatedConnectionOptions(
            retry_initial_connection=(
                retry_initial_connection
                or (previous is not None and previous.retry_initial_connection)
            ),
        )

    def _get_connection_options(self, url: str) -> _ServerInitiatedConnectionOptions:
        """Return retry options for a server-initiated client URL."""
        return self._connection_options.get(url, _ServerInitiatedConnectionOptions())

    def _set_playback_dial(self, url: str, *, for_playback: bool) -> None:
        if for_playback:
            self._playback_dials.add(url)
        else:
            self._playback_dials.discard(url)

    def _pop_playback_dial(self, url: str) -> bool:
        dialed = url in self._playback_dials
        self._playback_dials.discard(url)
        return dialed

    def register_client_url(self, client_id: str, url: str) -> None:
        """Record the URL used to connect to a client.

        If the client was previously registered with a different URL, the
        connection to that stale URL is cancelled. Any other client known at
        ``url`` loses it.
        """
        previous_url = self._client_urls.get(client_id)
        self._claim_client_url(client_id, url)
        if previous_url is not None and previous_url != url:
            self.disconnect_from_client(previous_url)

    def _claim_client_url(self, client_id: str, url: str) -> None:
        """Map ``client_id`` to ``url``, taking the URL from any other client known there."""
        for other_id in [c for c, u in self._client_urls.items() if u == url and c != client_id]:
            del self._client_urls[other_id]
            if other_id in self._deferred_unregister:
                create_task(self._full_unregister_disconnected_client(other_id))
        self._client_urls[client_id] = url

    def get_client_url(self, client_id: str) -> str | None:
        """Get the URL for a client (for reconnection)."""
        return self._client_urls.get(client_id)

    def get_client_id_for_url(self, url: str) -> str | None:
        """Return the unique ``client_id`` known at ``url``, or ``None`` if unknown/ambiguous."""
        matches = [cid for cid, known_url in self._client_urls.items() if known_url == url]
        return matches[0] if len(matches) == 1 else None

    def reclaim_client_for_playback(self, client_id: str, timeout_s: float = 30.0) -> bool:
        """Attempt to reconnect to a client for playback.

        Returns True if reconnection was initiated, False if no URL available.
        Used when starting playback to reclaim clients that disconnected with 'another_server',
        'concurrent_attempt' or 'unpaired'.

        The client must reconnect within timeout_s seconds; otherwise it is
        fully unregistered from this server.
        """
        if timeout_s < 0:
            raise ValueError("timeout_s must be >= 0")
        url = self._client_urls.get(client_id)
        if url is None:
            return False

        self.connect_to_client(url, for_playback=True)
        if timeout_s > 0:
            self._schedule_reclaim_timeout(client_id, timeout_s)
        else:
            self._cancel_reclaim_timeout(client_id)
        return True

    def request_client_playback_connection(self, client_id: str) -> bool:
        """Request that a disconnected client connect for playback."""
        external_cb = self._external_stream_start_cbs.get(client_id)
        if external_cb is None:
            client = self._clients.get(client_id)
            if (
                client is not None
                and client._last_goodbye_reason  # noqa: SLF001
                in _NO_PLAYBACK_RECLAIM_GOODBYE_REASONS
            ):
                return False
            return self.reclaim_client_for_playback(client_id)

        request = ExternalStreamStartRequest(
            client_id=client_id,
            server=self,
        )
        try:
            external_cb(request)
        except Exception:
            logger.exception(
                "External stream-start callback failed for client_id=%s",
                client_id,
            )
            return False
        return True

    def disconnect_from_client(self, url: str) -> None:
        """Disconnect a server-initiated connection previously established via connect_to_client."""
        self._configured_urls.discard(url)
        self._connection_options.pop(url, None)
        self._playback_dials.discard(url)
        self._initial_connect_succeeded.discard(url)
        connection_task = self._connection_tasks.pop(url, None)
        if connection_task is not None:
            connection_task.cancel()

    def _cancel_external_registration_timeout(self, client_id: str) -> None:
        """Cancel a pending external-registration timeout for a client."""
        handle = self._external_registration_timeouts.pop(client_id, None)
        if handle is not None:
            handle.cancel()

    def _cancel_reclaim_timeout(self, client_id: str) -> None:
        """Cancel a pending reclaim timeout for a client."""
        handle = self._reclaim_timeouts.pop(client_id, None)
        if handle is not None:
            handle.cancel()

    def _cancel_all_timers(self) -> None:
        """Disarm all pending registry timers."""
        for handle in (
            *self._external_registration_timeouts.values(),
            *self._reclaim_timeouts.values(),
        ):
            handle.cancel()
        self._external_registration_timeouts.clear()
        self._reclaim_timeouts.clear()
        for client in self._clients.values():
            client._cancel_cleanup()  # noqa: SLF001

    def _schedule_external_registration_timeout(self, client_id: str, timeout_s: float) -> None:
        """Schedule full unregister if an externally registered client never connects."""
        self._cancel_external_registration_timeout(client_id)
        self._external_registration_timeouts[client_id] = self._loop.call_later(
            timeout_s,
            lambda: create_task(self._expire_external_registration(client_id)),
        )

    def _schedule_reclaim_timeout(self, client_id: str, timeout_s: float) -> None:
        """Schedule full unregister if reclaim never reconnects the client."""
        self._cancel_reclaim_timeout(client_id)
        self._reclaim_timeouts[client_id] = self._loop.call_later(
            timeout_s,
            lambda: create_task(self._expire_reclaim(client_id)),
        )

    async def _expire_external_registration(self, client_id: str) -> None:
        """Handle external-registration timeout."""
        self._external_registration_timeouts.pop(client_id, None)
        await self._full_unregister_disconnected_client(client_id)

    async def _expire_reclaim(self, client_id: str) -> None:
        """Handle reclaim timeout."""
        self._reclaim_timeouts.pop(client_id, None)
        await self._full_unregister_disconnected_client(client_id)

    async def _full_unregister_disconnected_client(self, client_id: str) -> None:
        """Fully unregister a client if it still has no active connection."""
        client = self._clients.get(client_id)
        if client is not None and client.connection is not None:
            return
        # A reconnect mid-handshake: defer removal until the task settles so a
        # failed reconnect is still unregistered instead of lingering forever.
        url = self._client_urls.get(client_id)
        if url is not None and url in self._connection_tasks:
            self._deferred_unregister.add(client_id)
            return
        self._deferred_unregister.discard(client_id)
        self.unregister_external_player(client_id)
        await self.remove_client(client_id)

    async def _complete_deferred_unregister(
        self, url: str, *, connection_succeeded: bool, cancelled: bool
    ) -> None:
        """Finish an unregister deferred while this URL's reconnect task was in flight."""
        client_id = self.get_client_id_for_url(url)
        if client_id is None or client_id not in self._deferred_unregister:
            return
        self._deferred_unregister.discard(client_id)
        # A reconnect that attached (or a shutdown cancellation) is handled elsewhere.
        if connection_succeeded or cancelled:
            return
        await self._full_unregister_disconnected_client(client_id)

    def _resolve_initial_connect_waiters(self, url: str, err: BaseException | None = None) -> None:
        """Resolve or fail waiters for an initial connection attempt."""
        waiters = self._initial_connect_waiters.pop(url, [])
        for waiter in waiters:
            if waiter.done():
                continue
            if err is None:
                waiter.set_result(None)
            else:
                waiter.set_exception(err)

    async def _handle_client_connection(  # noqa: C901, PLR0912, PLR0915
        self, url: str, *, pairing_attempt: PairingAttempt | None = None
    ) -> None:
        """Handle a server-initiated WebSocket connection task."""
        backoff = 1.0
        first_connection_succeeded = False
        dial_error: BaseException | None = None

        try:
            while True:
                retry_event = self._retry_events.get(url)
                # A dial while this attempt connects is served by it, not a redial.
                self._dial_connections.pop(url, None)
                self._redial_urls.discard(url)
                try:
                    async with self._client_session.ws_connect(
                        url,
                        heartbeat=30,
                        timeout=ClientWSTimeout(ws_close=10, ws_receive=60),  # pyright: ignore[reportCallIssue]
                    ) as wsock:
                        if not first_connection_succeeded:
                            first_connection_succeeded = True
                            self._initial_connect_succeeded.add(url)
                            self._resolve_initial_connect_waiters(url)
                        connection_started_s = time.monotonic()
                        dial_error = None
                        if pairing_attempt is None:
                            pairing_attempt = self._pending_pairing_attempts.pop(url, None)
                        conn = SendspinConnection(
                            self,
                            wsock_client=wsock,
                            url=url,
                            expected_client_id=self._dial_target(url, pairing_attempt),
                            pairing_attempt=pairing_attempt,
                        )
                        pairing_attempt = None
                        self._dial_connections[url] = conn
                        await conn.handle_client()
                        session_duration_s = time.monotonic() - connection_started_s

                    if session_duration_s >= STABLE_SERVER_INITIATED_SESSION_S:
                        backoff = 1.0

                    if url in self._redial_urls or (
                        url in self._pending_pairing_attempts
                        and not conn.should_retry_server_initiated_connection
                    ):
                        logger.debug("Redialing %s on request after the connection closed", url)
                        # Handle the redial like the initial attempt of a new dial.
                        first_connection_succeeded = False
                    elif not conn.should_retry_server_initiated_connection:
                        reason = conn.goodbye_reason
                        names = [n for n, u in self._mdns_client_urls.items() if u == url]
                        if reason in _NO_REDIAL_GOODBYE_REASONS:
                            # A service removed before this goodbye stays blocked once it returns.
                            names += [n for n, u in self._mdns_missing_clients.items() if u == url]
                        if names and _ended_without_redial(conn):
                            for name in names:
                                self._block_mdns_redial(name, url, conn)
                        logger.debug(
                            "Not reconnecting to %s (goodbye reason: %s)",
                            url,
                            reason.value if reason is not None else "none",
                        )
                        break
                    elif url in self._mdns_removed_urls:
                        logger.debug("Not reconnecting to %s: its mDNS service was removed", url)
                        break

                    if self._client_session.closed:
                        break

                except asyncio.CancelledError:
                    if not first_connection_succeeded:
                        self._resolve_initial_connect_waiters(url, asyncio.CancelledError())
                    break
                except TimeoutError as err:
                    dial_error = PairingDialError(err)
                    self._fail_pending_pairing(url, dial_error)
                    if not first_connection_succeeded:
                        if self._get_connection_options(url).retry_initial_connection:
                            logger.debug("Initial connection to %s timed out, retrying", url)
                        else:
                            logger.debug("Initial connection to %s timed out", url)
                            self._resolve_initial_connect_waiters(url, TimeoutError())
                            return
                    else:
                        logger.debug("Connection task for %s timed out", url)
                except (ClientConnectionError, ClientResponseError) as err:
                    dial_error = PairingDialError(err)
                    self._fail_pending_pairing(url, dial_error)
                    if not first_connection_succeeded:
                        if self._get_connection_options(url).retry_initial_connection:
                            logger.debug("Initial connection to %s failed, retrying: %s", url, err)
                        else:
                            logger.debug("Initial connection to %s failed: %s", url, err)
                            self._resolve_initial_connect_waiters(url, err)
                            return
                    else:
                        logger.debug("Connection task for %s failed: %s", url, err)

                if dial_error is not None and url in self._mdns_removed_urls:
                    logger.debug("Not reconnecting to %s: its mDNS service was removed", url)
                    break

                configured = url in self._configured_urls
                sleep_s = min(
                    backoff,
                    MAX_CONFIGURED_RECONNECT_BACKOFF_S if configured else MAX_RECONNECT_BACKOFF_S,
                )
                logger.debug("Trying to reconnect to client at %s in %.1fs", url, sleep_s)
                if retry_event is not None:
                    try:
                        await asyncio.wait_for(retry_event.wait(), timeout=sleep_s)
                        retry_event.clear()
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(sleep_s)
                # Callers waiting on this URL's first connection keep the dial on it.
                if url not in self._initial_connect_waiters and self._redial_moved_mdns_client(url):
                    break
                backoff = min(backoff * 2, MAX_RECONNECT_BACKOFF_S)
        except asyncio.CancelledError:
            if not first_connection_succeeded:
                self._resolve_initial_connect_waiters(url, asyncio.CancelledError())
        except Exception as err:
            if not first_connection_succeeded:
                self._resolve_initial_connect_waiters(url, err)
            logger.exception("Unexpected error occurred")
        finally:
            unused_error = dial_error or PairingError("dial ended before pairing")
            if pairing_attempt is not None:
                self._settle_pairing_attempt(pairing_attempt, unused_error)
            current = asyncio.current_task()
            # A dial started for this URL after this task was stopped owns the URL's state.
            if self._connection_tasks.get(url) in (None, current):
                self._release_dial_state(url, unused_error)
                await self._complete_deferred_unregister(
                    url,
                    connection_succeeded=first_connection_succeeded,
                    cancelled=current is not None and current.cancelling() > 0,
                )

    def _release_dial_state(self, url: str, unused_error: BaseException) -> None:
        """Forget a finished dial's state for ``url``, failing a pairing attempt it never ran."""
        self._connection_tasks.pop(url, None)
        self._retry_events.pop(url, None)
        self._dial_connections.pop(url, None)
        self._redial_urls.discard(url)
        self._mdns_removed_urls.discard(url)
        if pending_attempt := self._pending_pairing_attempts.pop(url, None):
            self._settle_pairing_attempt(pending_attempt, unused_error)
        self._initial_connect_succeeded.discard(url)
        self._connection_options.pop(url, None)
        self._playback_dials.discard(url)

    async def start_server(  # noqa: PLR0915
        self,
        port: int = 8927,
        host: str = "0.0.0.0",
        advertise_addresses: list[str] | None = None,
        *,
        discover_clients: bool = True,
        zeroconf_interfaces: Sequence[str] | None = None,
    ) -> None:
        """Start the server HTTP listener and (optionally) mDNS discovery/advertising.

        Args:
            port: TCP port to listen on.
            host: Address to listen on, or "0.0.0.0" for all addresses.
            advertise_addresses: Addresses in the server's mDNS record, or None for
                ``host``. When ``host`` is "0.0.0.0", None means the address of the
                default route, or ``zeroconf_interfaces`` when there is no default route.
            discover_clients: Browse mDNS for clients and connect to them.
            zeroconf_interfaces: IPv4 addresses of the interfaces mDNS runs on, or None
                for ``host``, or the default interface when ``host`` is "0.0.0.0".

        Raises:
            ValueError: If ``zeroconf_interfaces`` holds anything but IPv4 addresses.
        """
        if self._app is not None:
            logger.warning("Server is already running")
            return
        if zeroconf_interfaces is not None:
            try:
                for address in zeroconf_interfaces:
                    IPv4Address(address)
            except ValueError as err:
                msg = f"zeroconf_interfaces must hold IPv4 addresses: {err}"
                raise ValueError(msg) from err

        logger.info("Starting Sendspin server on port %d", port)
        self._refuse_incoming = False
        self._app = self._create_web_application()
        self._app_runner = web.AppRunner(self._app)
        await self._app_runner.setup()

        try:
            self._tcp_site = web.TCPSite(
                self._app_runner,
                host=host if host != "0.0.0.0" else None,
                port=port,
            )
            await self._tcp_site.start()
        except OSError as e:
            logger.error("Failed to start server on %s:%d: %s", host, port, e)
            if self._app_runner:
                # cleanup() already stops/unregisters any site added to this runner.
                await self._app_runner.cleanup()
                self._app_runner = None
            self._tcp_site = None
            if self._app:
                await self._app.shutdown()
                self._app = None
            raise
        logger.info("Sendspin server started successfully on %s:%d", host, port)

        try:
            interfaces: list[str] | InterfaceChoice
            if zeroconf_interfaces is not None:
                interfaces = list(zeroconf_interfaces)
            elif host != "0.0.0.0":
                interfaces = [host]
            else:
                interfaces = InterfaceChoice.Default
            self._zc = AsyncZeroconf(ip_version=IPVersion.V4Only, interfaces=interfaces)

            if advertise_addresses is not None:
                addresses = advertise_addresses
            elif host != "0.0.0.0":
                addresses = [host]
            elif local_ip := get_local_ip():
                addresses = [local_ip]
            else:
                addresses = list(zeroconf_interfaces or [])

            if addresses:
                await self._start_mdns_advertising(
                    addresses=addresses, port=port, path=self.API_PATH
                )
            else:
                logger.warning(
                    "No IP addresses available for mDNS advertising. "
                    "Clients may not be able to discover this server. "
                    "Consider specifying addresses manually via advertise_addresses."
                )

            if discover_clients:
                await self._start_mdns_discovery()
        except OSError as e:
            logger.error("Server is running without mDNS advertising and discovery: %s", e)
            await self._stop_mdns()

    async def stop_server(self) -> None:
        """Stop the server HTTP listener and mDNS services."""
        await self._stop_listener()
        await self._stop_mdns()

        if self._app_runner:
            await self._app_runner.cleanup()
            self._app_runner = None

        if self._app:
            await self._app.shutdown()
            self._app = None

    async def close(self) -> None:
        """Close the server and disconnect all active connections."""
        # Listener first: a client that redials once it is disconnected must not get back in.
        self._refuse_incoming = True
        await self._stop_listener()
        await self._stop_mdns()

        for task in self._connection_tasks.values():
            task.cancel()

        # Close pending incoming connections so their handlers can exit promptly.
        for conn in list(self._pending_connections):
            wsock = conn.websocket_connection
            # An incoming socket not past wsock.prepare() has nothing to close.
            if wsock.closed or (isinstance(wsock, web.WebSocketResponse) and not wsock.prepared):
                continue
            logger.debug("Closing pending client connection")
            try:
                async with asyncio.timeout(1.0):
                    await wsock.close()
            except TimeoutError:
                logger.debug("Timeout while closing pending client websocket")

        disconnect_tasks: list[asyncio.Task[None]] = []
        for client in self._clients.values():
            if client.connection is None:
                continue
            disconnect_tasks.append(
                create_task(client.connection.disconnect(retry_connection=False))
            )
        if disconnect_tasks:
            await asyncio.gather(*disconnect_tasks, return_exceptions=True)

        # Disarm timers after disconnect, which re-arms per-client cleanup.
        self._cancel_all_timers()

        await self.stop_server()
        if self._owns_session and not self._client_session.closed:
            await self._client_session.close()

    async def _start_mdns_advertising(self, addresses: list[str], port: int, path: str) -> None:
        assert self._zc is not None
        if self._mdns_service is not None:
            await self._zc.async_unregister_service(self._mdns_service)

        try:
            info = self._mdns_service_info(addresses, port, path)
            await self._zc.async_register_service(info)
            self._mdns_service = info
            logger.debug("mDNS advertising server on port %d with path %s", port, path)
        except NonUniqueNameException:
            logger.error("Sendspin server with identical name present in the local network!")
        except OSError as e:
            # e.g. an advertise address that is not an IP literal; the HTTP listener
            # and client discovery are unaffected, the server just isn't announced
            logger.error(
                "Server is running but not advertised over mDNS (addresses %s): %s",
                addresses,
                e,
            )

    def _mdns_service_info(
        self, addresses: list[str], port: int | None, path: str
    ) -> AsyncServiceInfo:
        service_type = "_sendspin-server._tcp.local."
        properties: dict[str, str] = {}
        if self._name:
            properties["name"] = truncate_utf8(self._name, FRIENDLY_NAME_MAX_BYTES)
        properties["path"] = path
        return AsyncServiceInfo(
            type_=service_type,
            name=f"{self._id}.{service_type}",
            server=f"{self._id}.local.",
            parsed_addresses=addresses,
            port=port,
            properties=properties,
        )

    async def _start_mdns_discovery(self) -> None:
        assert self._zc is not None

        self._mdns_browser = AsyncServiceBrowser(
            self._zc.zeroconf,
            _CLIENT_SERVICE_TYPE,
            handlers=[self._on_mdns_service_state_change],
        )
        self._schedule_mdns_requery(_MDNS_REQUERY_FIRST_S)

    def _schedule_mdns_requery(self, delay_s: float) -> None:
        if self._mdns_requery_handle is not None:
            self._mdns_requery_handle.cancel()
        self._mdns_requery_handle = self._loop.call_later(delay_s, self._mdns_requery, delay_s)

    def _mdns_requery(self, delay_s: float) -> None:
        self._mdns_requery_handle = None
        browser = self._mdns_browser
        if browser is None or (self._mdns_client_urls and not self._mdns_missing_clients):
            return
        # python-zeroconf stops querying after its startup queries while its cache is empty.
        browser.query_scheduler.async_send_ready_queries(
            first_request=False, now_millis=current_time_millis(), ready_types=browser.types
        )
        self._schedule_mdns_requery(min(delay_s * 2, _MDNS_REQUERY_MAX_S))

    def _on_mdns_service_state_change(
        self,
        zeroconf: Zeroconf,
        service_type: str,
        name: str,
        state_change: ServiceStateChange,
    ) -> None:
        if state_change in (ServiceStateChange.Added, ServiceStateChange.Updated):

            def _schedule_add() -> None:
                create_task(self._handle_service_added(zeroconf, service_type, name))

            self._loop.call_soon_threadsafe(_schedule_add)
        elif state_change is ServiceStateChange.Removed:
            self._loop.call_soon_threadsafe(lambda: self._handle_service_removed(name))

    async def _handle_service_added(
        self,
        zeroconf: Zeroconf,
        service_type: str,
        name: str,
    ) -> None:
        info = AsyncServiceInfo(service_type, name)
        if not info.load_from_cache(zeroconf):
            await info.async_request(zeroconf, 3000)

        url = _service_url(info)
        if url is None:
            return
        old_url = self._mdns_client_urls.get(name)
        self._mdns_missing_clients.pop(name, None)
        if old_url is not None and name not in self._mdns_goodbye_blocks:
            self._block_mdns_redial_if_closing(name, old_url)
        if (block := self._mdns_goodbye_blocks.get(name)) is not None:
            logger.debug("Not redialing %s after its goodbye on an mDNS update", name)
            self._mdns_client_urls[name] = url
            if url != block.url:
                self._mdns_goodbye_blocks[name] = _MdnsGoodbyeBlock(url, block.survives_removal)
                for client_id in [c for c, u in self._client_urls.items() if u == block.url]:
                    self.register_client_url(client_id, url)
            return
        if old_url is not None and old_url != url and old_url in self._connection_tasks:
            old_conn = self._dial_connections.get(old_url)
            # mDNS updates arrive record by record, so a live address may be missing from the list.
            connected = old_conn is not None and not old_conn._disconnecting  # noqa: SLF001
            if (
                connected or urlsplit(old_url).hostname in info.parsed_addresses()
            ) and _same_port_and_path(old_url, url):
                logger.debug(
                    "mDNS preferred address changed for %s (%s -> %s) "
                    "but current address still in use, keeping existing connection",
                    name,
                    old_url,
                    url,
                )
                return
            logger.debug(
                "mDNS address changed for %s (%s -> %s), reconnecting",
                name,
                old_url,
                url,
            )
        self._mdns_client_urls[name] = url
        self._dial(url, for_playback=url in self._playback_dials)

    def _redial_moved_mdns_client(self, url: str) -> bool:
        """Dial a discovered client at its new address once ``url`` is no longer advertised."""
        name = next((n for n, u in self._mdns_client_urls.items() if u == url), None)
        if name is None or self._zc is None:
            return False
        # Zeroconf fires no update when an address record expires, so only the cache shows the move.
        info = AsyncServiceInfo(_CLIENT_SERVICE_TYPE, name)
        if not info.load_from_cache(self._zc.zeroconf):
            return False
        new_url = _service_url(info)
        if new_url is None or (
            urlsplit(url).hostname in info.parsed_addresses() and _same_port_and_path(url, new_url)
        ):
            return False
        logger.debug("mDNS address changed for %s (%s -> %s), reconnecting", name, url, new_url)
        self._mdns_client_urls[name] = new_url
        for client_id in [c for c, u in self._client_urls.items() if u == url]:
            self._claim_client_url(client_id, new_url)
        self._dial(
            new_url,
            for_playback=url in self._playback_dials,
            retry_initial_connection=True,
        )
        return True

    def _block_mdns_redial(self, name: str, url: str, conn: SendspinConnection) -> None:
        survives_removal = conn.goodbye_reason in _NO_REDIAL_GOODBYE_REASONS
        self._mdns_goodbye_blocks[name] = _MdnsGoodbyeBlock(url, survives_removal)

    def _block_mdns_redial_if_closing(self, name: str, url: str) -> None:
        """Block a client whose session is ending without a redial, before its dial task does."""
        if not self._dial_closing_for_good(url) or url in self._redial_urls:
            return
        conn = self._dial_connections[url]
        if _ended_without_redial(conn):
            self._block_mdns_redial(name, url, conn)

    def _clear_mdns_redial_limits(self, url: str) -> None:
        """Let a dial of ``url`` reconnect as if mDNS had never limited it."""
        self._mdns_goodbye_blocks = {
            n: block for n, block in self._mdns_goodbye_blocks.items() if block.url != url
        }
        self._mdns_removed_urls.discard(url)

    def _handle_service_removed(self, name: str) -> None:
        url = self._mdns_client_urls.pop(name, None)
        if url is None:
            return
        if name not in self._mdns_goodbye_blocks:
            self._block_mdns_redial_if_closing(name, url)
        block = self._mdns_goodbye_blocks.get(name)
        if block is not None and not block.survives_removal:
            del self._mdns_goodbye_blocks[name]
            block = None
        persistent = self._has_persistent_client_for_url(url)
        if persistent:
            # Re-queries find a device that announces itself only at boot.
            self._mdns_missing_clients[name] = url
        conn = self._dial_connections.get(url)
        if url in self._configured_urls:
            logger.debug("mDNS service %s removed; still dialing configured URL %s", name, url)
        elif persistent and conn is not None and not conn._disconnecting:  # noqa: SLF001
            self._mdns_removed_urls.add(url)
        else:
            self.disconnect_from_client(url)
        if not self._mdns_client_urls or persistent:
            self._schedule_mdns_requery(_MDNS_REQUERY_FIRST_S)
        if block is None:
            create_task(self._cleanup_retained_clients_for_removed_mdns_url(url))

    def _has_persistent_client_for_url(self, url: str) -> bool:
        for client_id, known_url in self._client_urls.items():
            if known_url != url:
                continue
            client = self._clients.get(client_id)
            if client is not None and not client.cleanup_on_mdns_removal:
                return True
        return False

    async def _cleanup_retained_clients_for_removed_mdns_url(self, url: str) -> None:
        """Remove clients retained after their goodbye when their mDNS URL disappears."""
        client_ids = [
            client_id for client_id, known_url in self._client_urls.items() if known_url == url
        ]
        for client_id in client_ids:
            client = self._clients.get(client_id)
            # Only forget the URL for clients we're about to remove. Persistent
            # clients keep the URL for the reconnect once their service returns.
            if client is None or client.cleanup_on_mdns_removal:
                self._client_urls.pop(client_id, None)

        for client_id in client_ids:
            client = self._clients.get(client_id)
            if client is None:
                continue

            if client.cleanup_on_mdns_removal and not client.is_connected:
                await self.remove_client(client_id)

    async def _stop_listener(self) -> None:
        """Close the listening socket, leaving established connections open."""
        if self._tcp_site is not None:
            await self._tcp_site.stop()
            self._tcp_site = None

    async def _stop_mdns(self) -> None:
        if self._zc is None:
            return
        if self._mdns_requery_handle is not None:
            self._mdns_requery_handle.cancel()
            self._mdns_requery_handle = None
        try:
            if self._mdns_browser is not None:
                await self._mdns_browser.async_cancel()
            if self._mdns_service is not None:
                await (await self._zc.async_unregister_service(self._mdns_service))
        finally:
            await self._zc.async_close()
            self._zc = None
            self._mdns_service = None
            self._mdns_browser = None
