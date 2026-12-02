"""Shared test fixtures for aiosendspin tests."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

import pytest

from aiosendspin.client.client import SendspinClient
from aiosendspin.noise.keys import Identity
from aiosendspin.noise.trust_store import (
    ClientPairingRecord,
    ClientPairingStore,
    InMemoryClientPairingStore,
)
from aiosendspin.server import push_stream


@pytest.fixture(autouse=True)
def _clear_resampler_hold_back() -> None:
    """Measure the resampler hold-back afresh, since some tests patch the resample graph."""
    push_stream._resampler_hold_back_us.cache_clear()  # noqa: SLF001


def make_sdk_client(
    *,
    identity: Identity | None = None,
    pairing_store: ClientPairingStore | None = None,
    **kwargs: Any,
) -> SendspinClient:
    """Build a client-SDK ``SendspinClient`` with the Noise dependencies defaulted.

    Existing client tests don't drive the Noise handshake, so this supplies a
    freshly generated identity and an empty in-memory pairing store, letting
    callers pass only their domain-relevant kwargs.
    """
    return SendspinClient(
        identity=identity or Identity.generate(),
        pairing_store=pairing_store or InMemoryClientPairingStore(),
        **kwargs,
    )


class ProbedPairingStore(InMemoryClientPairingStore):
    """
    A client pairing store whose reads of its records can be held or fail the test.

    Setting `hold` makes the next read wait for that event and sets `holding` while it waits;
    setting `fail_reads` makes every read raise.
    """

    def __init__(self) -> None:
        """Create an empty store whose reads go through."""
        super().__init__()
        self.fail_reads = False
        self.hold: asyncio.Event | None = None
        self.holding = asyncio.Event()

    async def list_records(self) -> Sequence[ClientPairingRecord]:
        """Return all stored long-term records, held or failing as configured."""
        if self.fail_reads:
            raise AssertionError("pairing store read")
        if self.hold is not None:
            hold, self.hold = self.hold, None
            self.holding.set()
            await hold.wait()
        return await super().list_records()


def sine_pcm_16bit(samples: int, *, rate: int = 48000, channels: int = 2, freq: int = 440) -> bytes:
    """Generate interleaved 16-bit sine PCM for tests."""
    out = bytearray()
    for n in range(samples):
        out += struct.pack("<h", int(30000 * math.sin(2 * math.pi * freq * n / rate))) * channels
    return bytes(out)


def flac_frame(
    blocksize: int,
    *,
    number: int = 0,
    channels: int = 2,
    rate_code: int = 0,
    bad_crc: bool = False,
) -> bytes:
    """Build a FLAC frame of silent 16-bit constant subframes."""
    header = bytes([0xFF, 0xF8, 0x70 | rate_code, (channels - 1) << 4 | 0x08, number & 0x7F])
    header += (blocksize - 1).to_bytes(2, "big")
    crc = 0
    for byte in header:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return header + bytes([crc ^ bad_crc]) + bytes(3) * channels + bytes(2)


@pytest.fixture
def mock_loop() -> MagicMock:
    """Mock event loop with time() returning 0.0."""
    loop = MagicMock()
    loop.time.return_value = 0.0
    return loop


@pytest.fixture
def pcm_44100_stereo_16bit() -> bytes:
    """25ms of silence at 44100Hz stereo 16-bit (4408 bytes).

    Calculation: 44100 Hz * 0.025s * 2 channels * 2 bytes = 4410 bytes
    Rounded to frame alignment: 4408 bytes (1102 samples * 4 bytes/frame)
    """
    # 1102 samples at 44100Hz = ~24.99ms
    sample_count = 1102
    bytes_per_sample = 2  # 16-bit
    channels = 2
    return bytes(sample_count * bytes_per_sample * channels)


@pytest.fixture
def pcm_48000_stereo_16bit() -> bytes:
    """25ms of silence at 48000Hz stereo 16-bit (4800 bytes).

    Calculation: 48000 Hz * 0.025s * 2 channels * 2 bytes = 4800 bytes
    """
    sample_count = 1200  # 1200 samples at 48000Hz = 25ms
    bytes_per_sample = 2  # 16-bit
    channels = 2
    return bytes(sample_count * bytes_per_sample * channels)
