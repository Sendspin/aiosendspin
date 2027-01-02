"""Pairing exchanges that run over the encrypted channel."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NoReturn, Protocol, cast, overload

from aiohttp import WSMsgType
from cpace import CPace, CPaceError, CPaceRole, CPaceSuite
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

from aiosendspin.models.types import PairAbortReason, PairingCodeFormat, PairMethod
from aiosendspin.util import finish_despite_cancel

from . import pairing_code as pairing_code_mod
from .constants import SENTINEL_PSK
from .keys import PSK_SIZE, b64url_decode, b64url_encode, psk_id_for
from .models import (
    ClientPairAuthMessage,
    ClientPairAuthPayload,
    ClientPairConfirmMessage,
    ClientPairConfirmPayload,
    ClientPairFinalizeMessage,
    ClientPairFinalizePayload,
    ClientPairInitMessage,
    ClientPairInitPayload,
    ClientPairPendingMessage,
    ClientPairRetryMessage,
    PairAbortMessage,
    PairAbortPayload,
    PairingMessage,
    ServerPairAuthMessage,
    ServerPairAuthPayload,
    ServerPairConfirmMessage,
    ServerPairConfirmPayload,
    ServerPairFinalizeMessage,
    ServerPairInitMessage,
    ServerPairInitPayload,
)
from .pairing_token import decode_pairing_code_token, encode_pairing_code_token
from .session import NoiseCipherSuite
from .trust_store import PAIRING_ROUND_LIMIT, ServerPairingRecord

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable
    from collections.abc import Set as AbstractSet

    from .trust_store import ClientPairingStore, ServerPairingStore
    from .wire import EncryptedWebSocket

_PAKE_SID_LABEL = b"sendspin-pair-pake-v1"
_PAKE_AD_SERVER = b"server"  # CPace ADa (initiator)
_PAKE_AD_CLIENT = b"client"  # CPace ADb (responder)
_PAKE_SUITE = CPaceSuite.X25519_SHA512
_PAKE_SHARE_SIZE = 32
_KC_TAG_SIZE = 64
_PSK_WRAP_LABEL = b"sendspin-pair-psk-wrap-v1"
_NONCE_WRAP_LABEL = b"sendspin-pair-nonce-wrap-v1"
# DEPRECATED(spec-pr-137): remove in aiosendspin <version>
_LEGACY_PIN_DERIVE_LABEL = b"sendspin-pin-derive-v1"
_WRAP_NONCE = bytes(12)  # zero nonce is safe: each wrap key is per-field and used once
_AEAD_TAG_SIZE = 16
_CLIENT_ATTEMPT_TIMEOUT_S: float = 120.0
_SERVER_FINALIZE_TIMEOUT_S: float = 30.0
# Server bounds raise PairingTimeoutError, sending no pairing message: no pair/abort reason is
# available to a server for its own timeout. They exceed the client's attempt timeout so the
# client's in-band abort wins when both sides are live.
# Public so operator UIs can mirror the enforced bounds (countdowns etc.).
SERVER_ATTEMPT_TIMEOUT_S: float = 180.0
SERVER_FIRST_MESSAGE_TIMEOUT_S: float = 60.0
SERVER_GESTURE_TIMEOUT_S: float = 360.0
# Longest client/pair-pending message in UTF-8 bytes. Longer ones are truncated.
PAIR_PENDING_MESSAGE_MAX_LEN = 200
# A client sends these only after its attempt's first message, so earlier ones are leftovers.
_LEFTOVER_ABORT_REASONS = frozenset(
    {PairAbortReason.ATTEMPT_TIMEOUT, PairAbortReason.PAIRING_CODE_MISMATCH}
)


class PairingError(Exception):
    """A pairing attempt could not complete (malformed message, early close, etc.)."""


class PairingTimeoutError(PairingError):
    """A server-side bound on waiting for a client pairing message or storing its record expired."""


class InvalidPairingCodeError(PairingError):
    """The operator-entered pairing code or token is malformed or names another client.

    Nothing was sent for it.
    """


class PairingDialError(PairingError):
    """The dial carrying a pairing attempt could not connect to the client."""

    def __init__(self, cause: Exception) -> None:
        """Record the connection error as the cause."""
        super().__init__(f"could not connect to the client: {str(cause) or type(cause).__name__}")
        self.__cause__ = cause


class PairingAbortError(PairingError):
    """A pairing attempt ended with a ``pair/abort`` carrying ``reason`` (base)."""

    def __init__(self, reason: PairAbortReason) -> None:
        """Record the abort ``reason``."""
        super().__init__(f"pairing aborted: {reason.value}")
        self.reason = reason


class LocalPairingAbortError(PairingAbortError):
    """This side aborted the pairing, sending ``pair/abort`` if the client saw the attempt."""


class RemotePairingAbortError(PairingAbortError):
    """The peer aborted the pairing; its ``pair/abort`` was received."""


class PairingCodeProvider(Protocol):
    """Supplies the pairing code the operator entered into the server."""

    def __call__(self) -> Awaitable[str]:
        """Return the operator-entered pairing code as an awaitable."""


@dataclass(frozen=True, slots=True)
class PairingAttempt:
    """Operator-initiated pairing intent attached to a server-side dial."""

    method: PairMethod
    pairing_code_provider: PairingCodeProvider | None = None
    """Required for code methods; supplies the operator-entered pairing code or token.

    Called once per dynamic-pairing-code round.
    """
    pairing_format: PairingCodeFormat | None = None
    """Emission format for the dynamic pairing code; absent for the other methods."""
    pairing_psk: bytes | None = field(default=None, repr=False)
    """Required for the Pairing PSK method; the live PSK pasted from a token."""
    client_id: str | None = None
    """Required for the Pairing PSK method; the ``client_id`` decoded from the same token.

    The attempt runs only on a connection presenting this ``client_id``.
    """
    on_pair_pending: Callable[[str | None], None] | None = None
    """Called when the client reports the attempt gesture-gated or held back.

    Receives the client's operator message, truncated to ``PAIR_PENDING_MESSAGE_MAX_LEN``
    bytes in UTF-8, or ``None`` when it sent none.
    """
    owner: str | None = None
    """Application-defined authorization id the resulting record is bound to."""

    def __post_init__(self) -> None:
        """Validate ``method`` / material agree."""
        if self.method is PairMethod.PAIRING_PSK:
            if self.pairing_psk is None:
                msg = "PAIRING_PSK requires pairing_psk"
                raise ValueError(msg)
            if len(self.pairing_psk) != PSK_SIZE:
                msg = f"pairing_psk must be {PSK_SIZE} bytes, got {len(self.pairing_psk)}"
                raise ValueError(msg)
            if self.pairing_code_provider is not None or self.pairing_format is not None:
                msg = "PAIRING_PSK does not use code pairing fields"
                raise ValueError(msg)
            if self.on_pair_pending is not None:
                msg = "PAIRING_PSK does not use on_pair_pending"
                raise ValueError(msg)
            if self.client_id is None:
                msg = "PAIRING_PSK requires client_id"
                raise ValueError(msg)
        else:  # Pairing-code methods
            if self.pairing_code_provider is None:
                msg = f"{self.method.value} requires pairing_code_provider"
                raise ValueError(msg)
            if self.pairing_psk is not None or self.client_id is not None:
                msg = f"{self.method.value} does not use pairing_psk or client_id"
                raise ValueError(msg)
            if self.method is PairMethod.DYNAMIC_PAIRING_CODE:
                if self.pairing_format is None:
                    msg = "dynamic_pairing_code requires pairing_format"
                    raise ValueError(msg)
            elif self.pairing_format is not None:
                msg = f"{self.method.value} does not use pairing_format"
                raise ValueError(msg)


if TYPE_CHECKING:
    PairingCodeEmitter = Callable[[str], Awaitable[None]]


async def run_pairing_psk_client(
    ws: EncryptedWebSocket,
    *,
    pairing_index: int,
    server_id: str,
    store: ClientPairingStore,
    on_finalize: Callable[[], None] | None = None,
    protected_psk_ids: Callable[[], AbstractSet[str]] = frozenset,
) -> None:
    """Run the client side of the Pairing PSK flow through finalize.

    ``on_finalize`` is called just before ``client/pair-finalize`` is sent.
    ``protected_psk_ids`` returns the records backing open connections, which persisting
    the new record never evicts.
    """
    async with _client_timeout(ws):
        await ws.send_str(
            ClientPairInitMessage(
                payload=ClientPairInitPayload(pairing_index=pairing_index),
            ).to_json(),
        )
        await _finalize_client(
            ws,
            server_id=server_id,
            store=store,
            on_finalize=on_finalize,
            protected_psk_ids=protected_psk_ids,
        )


async def run_pairing_psk_server(
    ws: EncryptedWebSocket,
    *,
    pairing_index: int,
    client_id: str,
    store: ServerPairingStore,
    owner: str | None = None,
    on_pair_init: Callable[[], None] | None = None,
    # DEPRECATED(spec-pr-247): remove in aiosendspin <version>
    on_legacy_finalize: Callable[[], None] | None = None,
    pairing_psk: bytes | None = None,
    on_noncompliance: Callable[[str], None] | None = None,
) -> ServerPairingRecord:
    """Run the server side of the Pairing PSK flow.

    ``on_pair_init`` is called for every ``client/pair-init`` received, whatever its index.
    ``on_noncompliance`` is called for each field that is not canonical base64url, for each
    frame discarded before ``client/pair-init`` on the first pairing activation since the
    handshake, and for each ``pairing_index`` below 1.
    A ``client/pair-finalize`` delivering ``pairing_psk`` or the Sentinel PSK raises
    ``PairingError``.
    ``client/pair-auth``, ``client/pair-confirm``, ``client/pair-finalize`` and
    ``client/pair-retry`` messages preceding the matching ``client/pair-init`` are discarded as
    leftovers, except that with ``on_legacy_finalize`` set, a finalize carrying only
    ``long_term_psk`` and arriving before any ``client/pair-init`` is accepted as this attempt's
    unless it raises.
    """
    finalize: ClientPairFinalizeMessage | None = None
    pair_init_seen = False
    on_discard = _pre_init_leftover_flagger(pairing_index, on_noncompliance)
    discard_aborts = _LEFTOVER_ABORT_REASONS if pairing_index > 1 else frozenset()
    async with _server_timeout(SERVER_FIRST_MESSAGE_TIMEOUT_S, "client/pair-init"):
        while True:
            # Pairing-code exchange messages are leftovers from a superseded attempt.
            message = await _receive_pairing(
                ws,
                (ClientPairInitMessage, ClientPairPendingMessage, ClientPairFinalizeMessage),
                discard=(ClientPairAuthMessage, ClientPairConfirmMessage, ClientPairRetryMessage),
                on_discard=on_discard,
                discard_aborts=discard_aborts,
            )
            if isinstance(message, ClientPairFinalizeMessage):
                # DEPRECATED(spec-pr-247): remove in aiosendspin <version>
                if (
                    on_legacy_finalize is not None
                    and not pair_init_seen
                    and message.payload.long_term_psk is not None
                    and message.payload.wrapped_psk is None
                ):
                    on_legacy_finalize()
                    finalize = message
                    break
                # A leftover from a cancelled attempt: discard.
                if on_discard is not None:
                    on_discard(message)
                continue
            if isinstance(message, ClientPairInitMessage):
                pair_init_seen = True
                if on_pair_init is not None:
                    on_pair_init()
            if message.payload.pairing_index > pairing_index:
                raise PairingError(
                    f"{type(message).__name__} pairing_index is ahead of the server's count"
                )
            if message.payload.pairing_index < pairing_index:
                _flag_pairing_index_below_one(message, on_noncompliance)
                # A leftover from a superseded pairing server/activate: discard it.
                continue
            if isinstance(message, ClientPairPendingMessage):
                raise PairingError("client/pair-pending is not part of the Pairing PSK flow")
            if message.payload.commit_B is not None:
                raise PairingError("client/pair-init carries commit_B for Pairing PSK")
            break
    async with _server_timeout(SERVER_ATTEMPT_TIMEOUT_S, "the rest of the attempt"):
        return await _finalize_server(
            ws,
            client_id=client_id,
            store=store,
            method=PairMethod.PAIRING_PSK,
            owner=owner,
            finalize=finalize,
            pairing_psk=pairing_psk,
            on_noncompliance=on_noncompliance,
        )


async def run_dynamic_pairing_code_client(
    ws: EncryptedWebSocket,
    *,
    handshake_hash: bytes,
    pairing_index: int,
    pairing_format: PairingCodeFormat,
    pairing_code_emitter: PairingCodeEmitter,
    server_id: str,
    store: ClientPairingStore,
    on_finalize: Callable[[], None] | None = None,
    protected_psk_ids: Callable[[], AbstractSet[str]] = frozenset,
) -> None:
    """Run the client side of the dynamic-pairing-code flow through finalize.

    ``on_finalize`` is called just before ``client/pair-finalize`` is sent.
    ``protected_psk_ids`` returns the records backing open connections, which persisting
    the new record never evicts.
    """
    nonce_b = pairing_code_mod.generate_nonce()
    async with _client_timeout(ws):
        await ws.send_str(
            ClientPairInitMessage(
                payload=ClientPairInitPayload(
                    pairing_index=pairing_index,
                    commit_B=b64url_encode(pairing_code_mod.commit(nonce_b)),
                ),
            ).to_json(),
        )

        round_number = 1
        init = await _receive_pairing(ws, ServerPairInitMessage)
        if init.payload.nonce_A is None:
            raise PairingError("first server/pair-init is missing nonce_A")
        nonce_a = _decode_field(
            init.payload.nonce_A, "nonce_A", expect_len=pairing_code_mod.NONCE_SIZE
        )
        if pairing_format is PairingCodeFormat.DIGITS:
            pairing_code = pairing_code_mod.derive_digits(handshake_hash, nonce_a, nonce_b)
            prs = pairing_code.encode("ascii")
        else:
            prs = pairing_code_mod.derive_qr_code(handshake_hash, nonce_a, nonce_b)
            pairing_code = encode_pairing_code_token(prs)
        while True:
            # The round counts once its code is being emitted, even if the attempt then ends.
            await store.record_pairing_round()
            await pairing_code_emitter(pairing_code)
            sid = _pake_sid(handshake_hash, pairing_index, round_number)
            cpace, verified = await _run_client_pake(ws, prs, sid)
            if verified:
                break
            if await store.is_pairing_round_limit_reached():
                await abort_pairing(ws, PairAbortReason.PAIRING_CODE_MISMATCH)
            await ws.send_str(ClientPairRetryMessage().to_json())
            round_number += 1
            init = await _receive_pairing(ws, ServerPairInitMessage)
            if init.payload.nonce_A is not None:
                raise PairingError("server/pair-init carries nonce_A after the first round")
        await store.reset_pairing_rounds()
        wrapped_nonce = _wrap_aead(
            ws.session.suite, _wrap_key(_NONCE_WRAP_LABEL, sid, cpace)
        ).encrypt(_WRAP_NONCE, nonce_b, None)
        await ws.send_str(
            ClientPairConfirmMessage(
                payload=ClientPairConfirmPayload(
                    client_kc=b64url_encode(cpace.tag()),
                    wrapped_nonce_B=b64url_encode(wrapped_nonce),
                ),
            ).to_json(),
        )

        await _finalize_client(
            ws,
            server_id=server_id,
            store=store,
            wrap_key=_wrap_key(_PSK_WRAP_LABEL, sid, cpace),
            on_finalize=on_finalize,
            protected_psk_ids=protected_psk_ids,
        )


async def run_dynamic_pairing_code_server(  # noqa: PLR0913
    ws: EncryptedWebSocket,
    *,
    handshake_hash: bytes,
    pairing_index: int,
    pairing_code_provider: PairingCodeProvider,
    pairing_format: PairingCodeFormat,
    client_id: str,
    store: ServerPairingStore,
    on_pair_pending: Callable[[str | None], None] | None = None,
    owner: str | None = None,
    # DEPRECATED(spec-pr-237): remove in aiosendspin <version>
    legacy_rounds: bool = False,
    # DEPRECATED(spec-pr-137): remove in aiosendspin <version>
    legacy_pin: bool = False,
    on_noncompliance: Callable[[str], None] | None = None,
) -> ServerPairingRecord:
    """Run the server side of the dynamic-pairing-code flow.

    Returns the persisted record.
    ``on_noncompliance`` is called for each retry past the round limit, for each field that
    is not canonical base64url, for each frame discarded before ``client/pair-init`` on the
    first pairing activation since the handshake, for an over-length pending message, and for
    each ``pairing_index`` below 1.
    Raises ``InvalidPairingCodeError`` for malformed operator input. ``legacy_rounds`` serves a
    client predating rounds: one round under the ``sid`` without a round number. ``legacy_pin``
    serves a dynamic PIN client predating the pairing-code rename, which reveals ``nonce_B``
    unwrapped and derives its PIN under the old label.
    """
    init = await _receive_pair_init(
        ws, pairing_index, on_pending=on_pair_pending, on_noncompliance=on_noncompliance
    )
    if init.payload.commit_B is None:
        raise PairingError("client/pair-init missing commit_B for dynamic pairing code")
    commit_b = _decode_field(
        init.payload.commit_B,
        "commit_B",
        expect_len=pairing_code_mod.COMMIT_SIZE,
        on_noncompliance=on_noncompliance,
    )
    async with _server_timeout(SERVER_ATTEMPT_TIMEOUT_S, "the rest of the attempt"):
        nonce_a = pairing_code_mod.generate_nonce()
        init_payload = ServerPairInitPayload(
            nonce_A=b64url_encode(nonce_a),
            # DEPRECATED(spec-pr-130): remove in aiosendspin <version>
            # DEPRECATED(spec-pr-137): remove in aiosendspin <version>
            pin_length=pairing_code_mod.DYNAMIC_DIGITS if legacy_pin else None,
        )
        round_number = 1
        while True:
            await ws.send_str(ServerPairInitMessage(payload=init_payload).to_json())
            prs = _entered_dynamic_prs(
                await _await_pairing_code(ws, pairing_code_provider), pairing_format
            )
            # DEPRECATED(spec-pr-237): remove in aiosendspin <version>
            sid = (
                _legacy_pake_sid(handshake_hash, pairing_index)
                if legacy_rounds
                else _pake_sid(handshake_hash, pairing_index, round_number)
            )
            cpace = await _run_server_pake(ws, prs, sid, on_noncompliance=on_noncompliance)
            # DEPRECATED(spec-pr-237): remove in aiosendspin <version>
            if legacy_rounds:
                confirm = await _receive_pairing(ws, ClientPairConfirmMessage)
                break
            reply = await _receive_pairing(ws, (ClientPairConfirmMessage, ClientPairRetryMessage))
            if isinstance(reply, ClientPairConfirmMessage):
                confirm = reply
                break
            if round_number >= PAIRING_ROUND_LIMIT and on_noncompliance is not None:
                on_noncompliance("sent client/pair-retry past the pairing round limit")
            round_number += 1
            init_payload = ServerPairInitPayload()

        if not cpace.verify(
            _decode_field(
                confirm.payload.client_kc,
                "client_kc",
                expect_len=_KC_TAG_SIZE,
                on_noncompliance=on_noncompliance,
            )
        ):
            await abort_pairing(ws, PairAbortReason.PAIRING_CODE_MISMATCH)
        # DEPRECATED(spec-pr-137): remove in aiosendspin <version>
        # DEPRECATED(spec-pr-155): remove in aiosendspin <version>
        if legacy_pin:
            if confirm.payload.nonce_B is None or confirm.payload.wrapped_nonce_B is not None:
                raise PairingError("client/pair-confirm must carry only nonce_B for dynamic PIN")
            nonce_b = _decode_field(
                confirm.payload.nonce_B,
                "nonce_B",
                expect_len=pairing_code_mod.NONCE_SIZE,
                on_noncompliance=on_noncompliance,
            )
        elif confirm.payload.wrapped_nonce_B is None:
            raise PairingError(
                "client/pair-confirm missing wrapped_nonce_B for dynamic pairing code"
            )
        else:
            wrapped_nonce = _decode_field(
                confirm.payload.wrapped_nonce_B,
                "wrapped_nonce_B",
                expect_len=pairing_code_mod.NONCE_SIZE + _AEAD_TAG_SIZE,
                on_noncompliance=on_noncompliance,
            )
            try:
                nonce_b = _wrap_aead(
                    ws.session.suite, _wrap_key(_NONCE_WRAP_LABEL, sid, cpace)
                ).decrypt(_WRAP_NONCE, wrapped_nonce, None)
            except InvalidTag as exc:
                raise PairingError("malformed wrapped_nonce_B: AEAD failure") from exc
        if not pairing_code_mod.verify_commit(nonce_b, commit_b):
            raise PairingError("revealed nonce_B does not match commit_B")
        # DEPRECATED(spec-pr-137): remove in aiosendspin <version>
        if legacy_pin:
            derived_prs = _legacy_pin_digits(handshake_hash, nonce_a, nonce_b).encode("ascii")
        elif pairing_format is PairingCodeFormat.DIGITS:
            derived_prs = pairing_code_mod.derive_digits(handshake_hash, nonce_a, nonce_b).encode(
                "ascii"
            )
        else:
            derived_prs = pairing_code_mod.derive_qr_code(handshake_hash, nonce_a, nonce_b)
        if prs != derived_prs:
            raise PairingError("entered pairing code is not bound to this connection")

        return await _finalize_server(
            ws,
            client_id=client_id,
            store=store,
            method=PairMethod.DYNAMIC_PAIRING_CODE,
            wrap_key=_wrap_key(_PSK_WRAP_LABEL, sid, cpace),
            owner=owner,
            on_noncompliance=on_noncompliance,
        )


async def run_static_pairing_code_client(
    ws: EncryptedWebSocket,
    *,
    handshake_hash: bytes,
    pairing_index: int,
    static_pairing_code: str,
    server_id: str,
    store: ClientPairingStore,
    on_finalize: Callable[[], None] | None = None,
    protected_psk_ids: Callable[[], AbstractSet[str]] = frozenset,
) -> None:
    """Run the client side of the static-pairing-code flow through finalize.

    ``on_finalize`` is called just before ``client/pair-finalize`` is sent.
    ``protected_psk_ids`` returns the records backing open connections, which persisting
    the new record never evicts.

    The caller has opened the pairing window.
    """
    sid = _pake_sid(handshake_hash, pairing_index, 1)
    async with _client_timeout(ws):
        await ws.send_str(
            ClientPairInitMessage(
                payload=ClientPairInitPayload(pairing_index=pairing_index),
            ).to_json(),
        )
        cpace, verified = await _run_client_pake(ws, static_pairing_code.encode("ascii"), sid)
        if not verified:
            await abort_pairing(ws, PairAbortReason.PAIRING_CODE_MISMATCH)
        await ws.send_str(
            ClientPairConfirmMessage(
                payload=ClientPairConfirmPayload(client_kc=b64url_encode(cpace.tag())),
            ).to_json(),
        )

        await _finalize_client(
            ws,
            server_id=server_id,
            store=store,
            wrap_key=_wrap_key(_PSK_WRAP_LABEL, sid, cpace),
            on_finalize=on_finalize,
            protected_psk_ids=protected_psk_ids,
        )


async def run_static_pairing_code_server(
    ws: EncryptedWebSocket,
    *,
    handshake_hash: bytes,
    pairing_index: int,
    pairing_code_provider: PairingCodeProvider,
    client_id: str,
    store: ServerPairingStore,
    on_pair_pending: Callable[[str | None], None] | None = None,
    owner: str | None = None,
    # DEPRECATED(spec-pr-237): remove in aiosendspin <version>
    legacy_rounds: bool = False,
    on_noncompliance: Callable[[str], None] | None = None,
) -> ServerPairingRecord:
    """Run the server side of the static-pairing-code flow.

    Returns the persisted record.
    ``on_noncompliance`` is called for each field that is not canonical base64url, for each
    frame discarded before ``client/pair-init`` on the first pairing activation since the
    handshake, for an over-length pending message, and for each ``pairing_index`` below 1.
    Raises ``InvalidPairingCodeError`` for malformed operator input. ``legacy_rounds`` serves a
    client predating rounds with the ``sid`` without a round number.
    """
    # DEPRECATED(spec-pr-237): remove in aiosendspin <version>
    sid = (
        _legacy_pake_sid(handshake_hash, pairing_index)
        if legacy_rounds
        else _pake_sid(handshake_hash, pairing_index, 1)
    )
    init = await _receive_pair_init(
        ws, pairing_index, on_pending=on_pair_pending, on_noncompliance=on_noncompliance
    )
    if init.payload.commit_B is not None:
        raise PairingError("client/pair-init carries commit_B for static pairing code")
    async with _server_timeout(SERVER_ATTEMPT_TIMEOUT_S, "the rest of the attempt"):
        pairing_code = pairing_code_mod.strip_separators(
            await _await_pairing_code(ws, pairing_code_provider)
        )
        if not pairing_code_mod.is_valid_static_pairing_code(pairing_code):
            raise InvalidPairingCodeError("static pairing code must be exactly 8 decimal digits")
        cpace = await _run_server_pake(
            ws, pairing_code.encode("ascii"), sid, on_noncompliance=on_noncompliance
        )

        confirm = await _receive_pairing(ws, ClientPairConfirmMessage)
        if confirm.payload.wrapped_nonce_B is not None:
            raise PairingError(
                "client/pair-confirm carries wrapped_nonce_B for static pairing code"
            )
        if not cpace.verify(
            _decode_field(
                confirm.payload.client_kc,
                "client_kc",
                expect_len=_KC_TAG_SIZE,
                on_noncompliance=on_noncompliance,
            )
        ):
            await abort_pairing(ws, PairAbortReason.PAIRING_CODE_MISMATCH)

        return await _finalize_server(
            ws,
            client_id=client_id,
            store=store,
            method=PairMethod.STATIC_PAIRING_CODE,
            wrap_key=_wrap_key(_PSK_WRAP_LABEL, sid, cpace),
            owner=owner,
            on_noncompliance=on_noncompliance,
        )


def _entered_dynamic_prs(entered: str, pairing_format: PairingCodeFormat) -> bytes:
    """Return the CPace ``PRS`` for an operator-entered dynamic pairing code or token."""
    if pairing_format is PairingCodeFormat.DIGITS:
        code = pairing_code_mod.strip_separators(entered)
        if not code.isascii() or not code.isdigit() or len(code) != pairing_code_mod.DYNAMIC_DIGITS:
            raise InvalidPairingCodeError("dynamic pairing code must be exactly 6 ASCII digits")
        return code.encode("ascii")
    try:
        return decode_pairing_code_token(entered)
    except ValueError as exc:
        raise InvalidPairingCodeError("malformed pairing token") from exc


async def _run_server_pake(
    ws: EncryptedWebSocket,
    prs: bytes,
    sid: bytes,
    *,
    on_noncompliance: Callable[[str], None] | None,
) -> CPace:
    """Run the server's side of a CPace exchange through ``server/pair-confirm``."""
    try:
        cpace = CPace.start(
            suite=_PAKE_SUITE, role=CPaceRole.INITIATOR, prs=prs, sid=sid, ad=_PAKE_AD_SERVER
        )
    except CPaceError as exc:
        raise PairingError("CPace initialization failed") from exc
    await ws.send_str(
        ServerPairAuthMessage(
            payload=ServerPairAuthPayload(pake_msg_1=b64url_encode(cpace.public_share)),
        ).to_json(),
    )

    auth = await _receive_pairing(ws, ClientPairAuthMessage)
    peer_share = _decode_field(
        auth.payload.pake_msg_2,
        "pake_msg_2",
        expect_len=_PAKE_SHARE_SIZE,
        on_noncompliance=on_noncompliance,
    )
    try:
        cpace.derive(peer_share, _PAKE_AD_CLIENT)
    except CPaceError as exc:
        raise PairingError("malformed pake_msg_2: invalid CPace share") from exc
    await ws.send_str(
        ServerPairConfirmMessage(
            payload=ServerPairConfirmPayload(server_kc=b64url_encode(cpace.tag())),
        ).to_json(),
    )
    return cpace


async def _run_client_pake(ws: EncryptedWebSocket, prs: bytes, sid: bytes) -> tuple[CPace, bool]:
    """Run the client's side of a CPace exchange through ``server/pair-confirm``.

    Returns the CPace state and whether ``server_kc`` verified.
    """
    try:
        cpace = CPace.start(
            suite=_PAKE_SUITE, role=CPaceRole.RESPONDER, prs=prs, sid=sid, ad=_PAKE_AD_CLIENT
        )
    except CPaceError as exc:
        raise PairingError("CPace initialization failed") from exc

    auth = await _receive_pairing(ws, ServerPairAuthMessage)
    await ws.send_str(
        ClientPairAuthMessage(
            payload=ClientPairAuthPayload(pake_msg_2=b64url_encode(cpace.public_share)),
        ).to_json(),
    )
    peer_share = _decode_field(auth.payload.pake_msg_1, "pake_msg_1", expect_len=_PAKE_SHARE_SIZE)
    try:
        cpace.derive(peer_share, _PAKE_AD_SERVER)
    except CPaceError as exc:
        raise PairingError("malformed pake_msg_1: invalid CPace share") from exc

    confirm = await _receive_pairing(ws, ServerPairConfirmMessage)
    server_kc = _decode_field(confirm.payload.server_kc, "server_kc", expect_len=_KC_TAG_SIZE)
    return cpace, cpace.verify(server_kc)


async def _finalize_client(
    ws: EncryptedWebSocket,
    *,
    server_id: str,
    store: ClientPairingStore,
    wrap_key: bytes | None = None,
    on_finalize: Callable[[], None] | None = None,
    protected_psk_ids: Callable[[], AbstractSet[str]] = frozenset,
) -> None:
    """Send ``client/pair-finalize``, wrapping the PSK when ``wrap_key`` is set.

    Pairing-code flows set ``wrap_key``. ``on_finalize`` is called just before the send, from
    which point the server may store the record. The record is persisted on the server's ack.
    """
    psk, record = await store.resolve_pairing_outcome(server_id=server_id)
    if wrap_key is None:
        payload = ClientPairFinalizePayload(long_term_psk=b64url_encode(psk))
    else:
        wrapped = _wrap_aead(ws.session.suite, wrap_key).encrypt(_WRAP_NONCE, psk, None)
        payload = ClientPairFinalizePayload(wrapped_psk=b64url_encode(wrapped))
    if on_finalize is not None:
        on_finalize()
    await ws.send_str(ClientPairFinalizeMessage(payload=payload).to_json())
    await _receive_pairing(ws, ServerPairFinalizeMessage)
    await store.replace_record_for_server_id(record, protected=protected_psk_ids())


async def _finalize_server(
    ws: EncryptedWebSocket,
    *,
    client_id: str,
    store: ServerPairingStore,
    method: PairMethod,
    wrap_key: bytes | None = None,
    owner: str | None = None,
    finalize: ClientPairFinalizeMessage | None = None,
    pairing_psk: bytes | None = None,
    on_noncompliance: Callable[[str], None] | None,
) -> ServerPairingRecord:
    """Consume ``client/pair-finalize`` and finalize the record it carries.

    A ``finalize`` already received is consumed instead of reading the next frame.
    """
    if finalize is None:
        finalize = await _receive_pairing(ws, ClientPairFinalizeMessage)
    # The client has finalized, so a cancel from here on completes the attempt.
    record, _ = await finish_despite_cancel(
        _commit_finalize(
            ws,
            finalize,
            client_id=client_id,
            store=store,
            method=method,
            wrap_key=wrap_key,
            owner=owner,
            pairing_psk=pairing_psk,
            on_noncompliance=on_noncompliance,
        )
    )
    return record


async def _commit_finalize(
    ws: EncryptedWebSocket,
    finalize: ClientPairFinalizeMessage,
    *,
    client_id: str,
    store: ServerPairingStore,
    method: PairMethod,
    wrap_key: bytes | None,
    owner: str | None,
    pairing_psk: bytes | None,
    on_noncompliance: Callable[[str], None] | None,
) -> ServerPairingRecord:
    """Store the record ``finalize`` carries and acknowledge it."""
    # Bounded here, since the caller's timeout and cancels cannot interrupt this step.
    async with _server_timeout(_SERVER_FINALIZE_TIMEOUT_S, "completion of the pairing finalize"):
        existing = await store.record_by_client_id(client_id)
        psk = _unwrap_psk(ws.session.suite, finalize.payload, wrap_key, on_noncompliance)
        if psk in (SENTINEL_PSK, pairing_psk):
            raise PairingError("client/pair-finalize reused the Sentinel or pairing PSK")
        if existing is None:
            record = ServerPairingRecord(
                psk_id=psk_id_for(psk),
                psk=psk,
                client_id=client_id,
                pair_methods=[method],
                owner=owner,
            )
        else:
            # Ownership tracks the latest authorization that minted the credential.
            record = replace(
                existing.with_method(method), psk_id=psk_id_for(psk), psk=psk, owner=owner
            )
        await store.store_record(record)  # persist before acking
    # Ack the stored record first, and never time out as PairingTimeoutError past this point:
    # the cancelling server/activate that follows one leaves the client without the record.
    try:
        async with asyncio.timeout(_SERVER_FINALIZE_TIMEOUT_S):
            await ws.send_str(ServerPairFinalizeMessage().to_json())
            # The new record supersedes the client's lesser grants.
            await store.unstage_pairing_psk(client_id)
            await store.remove_unpaired_approval(client_id)
    except TimeoutError as exc:
        raise PairingError("completing the stored pairing record timed out") from exc
    return record


def _unwrap_psk(
    suite: NoiseCipherSuite,
    payload: ClientPairFinalizePayload,
    wrap_key: bytes | None,
    on_noncompliance: Callable[[str], None] | None,
) -> bytes:
    """Extract the PSK from ``client/pair-finalize``, unwrapping when ``wrap_key`` is set."""
    if payload.long_term_psk is not None and payload.wrapped_psk is not None:
        raise PairingError("client/pair-finalize carries both long_term_psk and wrapped_psk")
    if wrap_key is None:
        if payload.long_term_psk is None:
            raise PairingError("client/pair-finalize is missing long_term_psk")
        return _decode_field(
            payload.long_term_psk,
            "long_term_psk",
            expect_len=PSK_SIZE,
            on_noncompliance=on_noncompliance,
        )
    if payload.wrapped_psk is None:
        raise PairingError("client/pair-finalize is missing wrapped_psk")
    wrapped = _decode_field(
        payload.wrapped_psk,
        "wrapped_psk",
        expect_len=PSK_SIZE + _AEAD_TAG_SIZE,
        on_noncompliance=on_noncompliance,
    )
    try:
        psk = _wrap_aead(suite, wrap_key).decrypt(_WRAP_NONCE, wrapped, None)
    except InvalidTag as exc:
        raise PairingError("malformed wrapped_psk: AEAD failure") from exc
    return psk


def _decode_field(
    value: str,
    what: str,
    *,
    expect_len: int | None = None,
    on_noncompliance: Callable[[str], None] | None = None,
) -> bytes:
    """Base64url-decode a received pairing field, raising ``PairingError`` if malformed."""
    try:
        raw = b64url_decode(value)
    except ValueError as exc:
        raise PairingError(f"malformed {what}: not valid base64url") from exc
    if expect_len is not None and len(raw) != expect_len:
        raise PairingError(f"malformed {what}: expected {expect_len} bytes, got {len(raw)}")
    if on_noncompliance is not None and b64url_encode(raw) != value:
        on_noncompliance(f"{what} is not canonical base64url")
    return raw


@asynccontextmanager
async def _client_timeout(ws: EncryptedWebSocket) -> AsyncGenerator[None]:
    """Bound a client attempt, aborting in band with ``attempt_timeout`` on expiry."""
    try:
        async with asyncio.timeout(_CLIENT_ATTEMPT_TIMEOUT_S):
            yield
    except TimeoutError:
        await abort_pairing(ws, PairAbortReason.ATTEMPT_TIMEOUT)


@asynccontextmanager
async def _server_timeout(timeout_s: float, what: str) -> AsyncGenerator[None]:
    """Bound a server-side wait for ``what``, reporting expiry as a pairing timeout."""
    try:
        async with asyncio.timeout(timeout_s):
            yield
    except TimeoutError as exc:
        raise PairingTimeoutError(f"{what} did not arrive in time") from exc


async def abort_pairing(ws: EncryptedWebSocket, reason: PairAbortReason) -> NoReturn:
    """Send ``pair/abort`` (best-effort) and raise ``LocalPairingAbortError``."""
    with suppress(Exception):
        await ws.send_str(PairAbortMessage(payload=PairAbortPayload(reason=reason)).to_json())
    raise LocalPairingAbortError(reason)


@overload
async def _receive_pairing[T: PairingMessage](
    ws: EncryptedWebSocket,
    expected: type[T],
    *,
    discard: tuple[type[PairingMessage], ...] = (),
    on_discard: Callable[[PairingMessage], None] | None = None,
    discard_aborts: AbstractSet[PairAbortReason] = frozenset(),
) -> T: ...


@overload
async def _receive_pairing[T: PairingMessage, U: PairingMessage](
    ws: EncryptedWebSocket,
    expected: tuple[type[T], type[U]],
    *,
    discard: tuple[type[PairingMessage], ...] = (),
    on_discard: Callable[[PairingMessage], None] | None = None,
    discard_aborts: AbstractSet[PairAbortReason] = frozenset(),
) -> T | U: ...


@overload
async def _receive_pairing[T: PairingMessage, U: PairingMessage, V: PairingMessage](
    ws: EncryptedWebSocket,
    expected: tuple[type[T], type[U], type[V]],
    *,
    discard: tuple[type[PairingMessage], ...] = (),
    on_discard: Callable[[PairingMessage], None] | None = None,
    discard_aborts: AbstractSet[PairAbortReason] = frozenset(),
) -> T | U | V: ...


async def _receive_pairing(
    ws: EncryptedWebSocket,
    expected: type[PairingMessage]
    | tuple[type[PairingMessage], type[PairingMessage]]
    | tuple[type[PairingMessage], type[PairingMessage], type[PairingMessage]],
    *,
    discard: tuple[type[PairingMessage], ...] = (),
    on_discard: Callable[[PairingMessage], None] | None = None,
    discard_aborts: AbstractSet[PairAbortReason] = frozenset(),
) -> PairingMessage:
    """Receive the next pairing frame not of a ``discard`` type, requiring an ``expected`` type."""
    kinds = expected if isinstance(expected, tuple) else (expected,)
    expected_names = _expected_names(expected)
    while True:
        msg = await ws.receive()
        if msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
            raise PairingError(f"connection closed while awaiting {expected_names}")
        if msg.type is not WSMsgType.TEXT:
            raise PairingError(f"expected a JSON frame ({expected_names}), got {msg.type.name}")
        try:
            message = PairingMessage.from_json(cast("str", msg.data))
        except (ValueError, LookupError) as exc:
            raise PairingError(f"malformed message awaiting {expected_names}") from exc
        if isinstance(message, PairAbortMessage):
            if message.payload.reason in discard_aborts:
                continue
            raise RemotePairingAbortError(message.payload.reason)
        if not isinstance(message, discard):
            break
        if on_discard is not None:
            on_discard(message)
    if not isinstance(message, kinds):
        raise PairingError(f"expected {expected_names}, got {type(message).__name__}")
    return message


def _expected_names(expected: type[PairingMessage] | tuple[type[PairingMessage], ...]) -> str:
    """Human-readable name(s) of the expected message type(s)."""
    kinds = expected if isinstance(expected, tuple) else (expected,)
    return " or ".join(kind.__name__ for kind in kinds)


def _pre_init_leftover_flagger(
    pairing_index: int, on_noncompliance: Callable[[str], None] | None
) -> Callable[[PairingMessage], None] | None:
    """Return a flagger for frames discarded before ``client/pair-init`` on the first activation."""
    # Only an earlier pairing server/activate since the handshake can leave frames in flight.
    if pairing_index > 1 or on_noncompliance is None:
        return None
    return lambda message: on_noncompliance(
        f"sent {message.to_dict()['type']} before client/pair-init"
    )


def _flag_pairing_index_below_one(
    message: ClientPairInitMessage | ClientPairPendingMessage,
    on_noncompliance: Callable[[str], None] | None,
) -> None:
    """Flag a ``pairing_index`` no pairing ``server/activate`` can have produced."""
    if message.payload.pairing_index < 1 and on_noncompliance is not None:
        on_noncompliance(f"sent {message.to_dict()['type']} with a pairing_index below 1")


async def receive_pairing_abort(ws: EncryptedWebSocket) -> NoReturn:
    """Await the ``pair/abort`` ending an unstarted attempt.

    Raises ``RemotePairingAbortError`` on ``pair/abort``, else ``PairingError``.
    """
    await _receive_pairing(ws, PairAbortMessage)
    raise PairingError("expected pair/abort")


async def _await_pairing_code(
    ws: EncryptedWebSocket, pairing_code_provider: PairingCodeProvider
) -> str:
    """Await the operator's pairing code, ending early on the client's ``pair/abort``."""
    code = asyncio.ensure_future(pairing_code_provider())
    abort = asyncio.create_task(receive_pairing_abort(ws))
    try:
        await asyncio.wait((code, abort), return_when=asyncio.FIRST_COMPLETED)
    finally:
        code.cancel()
        abort.cancel()
        await asyncio.wait((code, abort))
    if not abort.cancelled():
        await abort
    return code.result()


async def _receive_pair_init(
    ws: EncryptedWebSocket,
    pairing_index: int,
    *,
    on_pending: Callable[[str | None], None] | None = None,
    on_noncompliance: Callable[[str], None] | None = None,
) -> ClientPairInitMessage:
    """Receive this attempt's ``client/pair-init``.

    It allows one gesture-extending ``client/pair-pending``.
    It also discards any leftover pair-init/pair-pending/pair-auth/pair-confirm/pair-finalize/
    pair-retry from a superseded attempt, and its pair/abort with a reason in
    ``_LEFTOVER_ABORT_REASONS`` when an earlier pairing activation exists since the handshake.
    """
    on_discard = _pre_init_leftover_flagger(pairing_index, on_noncompliance)
    discard_aborts = _LEFTOVER_ABORT_REASONS if pairing_index > 1 else frozenset()
    async with _server_timeout(SERVER_FIRST_MESSAGE_TIMEOUT_S, "client/pair-init"):
        while True:
            # Messages without a pairing_index are leftovers from a superseded attempt.
            message = await _receive_pairing(
                ws,
                (ClientPairInitMessage, ClientPairPendingMessage),
                discard=(
                    ClientPairAuthMessage,
                    ClientPairConfirmMessage,
                    ClientPairFinalizeMessage,
                    ClientPairRetryMessage,
                ),
                on_discard=on_discard,
                discard_aborts=discard_aborts,
            )
            if message.payload.pairing_index > pairing_index:
                raise PairingError(
                    f"{type(message).__name__} pairing_index is ahead of the server's count"
                )
            if message.payload.pairing_index == pairing_index:
                break
            _flag_pairing_index_below_one(message, on_noncompliance)
            # A leftover from a superseded pairing server/activate: discard it.
    if isinstance(message, ClientPairInitMessage):
        return message
    pending_message = message.payload.message
    if pending_message is not None:
        encoded = pending_message.encode()
        if len(encoded) > PAIR_PENDING_MESSAGE_MAX_LEN:
            if on_noncompliance is not None:
                on_noncompliance(
                    "sent a client/pair-pending message over "
                    f"{PAIR_PENDING_MESSAGE_MAX_LEN} bytes in UTF-8"
                )
            # Drop a character the cut splits.
            pending_message = encoded[:PAIR_PENDING_MESSAGE_MAX_LEN].decode(errors="ignore")
    if on_pending is not None:
        on_pending(pending_message)
    # In-order delivery leaves no room for leftovers after the matching pair-pending:
    # the next pairing frame must be this attempt's client/pair-init.
    async with _server_timeout(SERVER_GESTURE_TIMEOUT_S, "gesture-gated client/pair-init"):
        init = await _receive_pairing(ws, ClientPairInitMessage)
    if init.payload.pairing_index != pairing_index:
        raise PairingError("client/pair-init pairing_index does not match the attempt")
    return init


def _pake_sid(handshake_hash: bytes, pairing_index: int, round_number: int) -> bytes:
    """CPace session id binding the PAKE to the Noise handshake, pairing attempt, and round."""
    return (
        _PAKE_SID_LABEL
        + handshake_hash
        + pairing_index.to_bytes(4, "big")
        + round_number.to_bytes(4, "big")
    )


# DEPRECATED(spec-pr-237): remove in aiosendspin <version>
def _legacy_pake_sid(handshake_hash: bytes, pairing_index: int) -> bytes:
    """CPace session id for a client predating rounds: no round number."""
    return _PAKE_SID_LABEL + handshake_hash + pairing_index.to_bytes(4, "big")


# DEPRECATED(spec-pr-137): remove in aiosendspin <version>
def _legacy_pin_digits(handshake_hash: bytes, nonce_a: bytes, nonce_b: bytes) -> str:
    """Derive the six-digit dynamic PIN of a client predating the pairing-code rename."""
    digest = hashlib.sha256(_LEGACY_PIN_DERIVE_LABEL + handshake_hash + nonce_a + nonce_b).digest()
    return f"{int.from_bytes(digest, 'big') % 1_000_000:06d}"


def _wrap_key(label: bytes, sid: bytes, cpace: CPace) -> bytes:
    """Derive a per-field wrap key from the CPace output."""
    return hashlib.sha256(label + sid + cpace.isk).digest()


def _wrap_aead(suite: NoiseCipherSuite, wrap_key: bytes) -> AESGCM | ChaCha20Poly1305:
    """Build the negotiated suite's AEAD, keyed for wrapping."""
    if suite is NoiseCipherSuite.AESGCM:
        return AESGCM(wrap_key)
    return ChaCha20Poly1305(wrap_key)
