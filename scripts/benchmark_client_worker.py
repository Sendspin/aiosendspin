"""Client process for benchmark_server.py: runs a batch of clients and reports what they received.

Reads one JSON config line on stdin, prints JSON lines on stdout, and then follows the
commands `window` (start recording) and `stop` (report and exit) from stdin.
"""

# ruff: noqa

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import resource
import sys
import time
from typing import Any

from aiohttp import ClientSession, TCPConnector

if sys.platform == "linux" and hasattr(time, "CLOCK_MONOTONIC_RAW"):

    def _now_us() -> int:
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1_000
else:

    def _now_us() -> int:
        return time.monotonic_ns() // 1_000


def _emit(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()


class _Recorder:
    """Per-client record of what arrived while the server measures."""

    def __init__(self) -> None:
        self.recording = False
        self.first_arrival_us: int | None = None
        self.audio: list[tuple[int, int, int]] = []
        self.artwork = 0
        self.artwork_bytes = 0
        self.visualizer = 0

    def on_audio(self, timestamp_us: int, payload: bytes) -> None:
        now = _now_us()
        if self.first_arrival_us is None:
            self.first_arrival_us = now
        if self.recording:
            self.audio.append((timestamp_us, now, len(payload)))

    def on_artwork(self, payload: bytes) -> None:
        if self.recording:
            self.artwork += 1
            self.artwork_bytes += len(payload)

    def on_visualizer(self, frames: list[Any]) -> None:
        if self.recording:
            self.visualizer += len(frames)


def _player_support(cfg: dict[str, Any]) -> Any:
    from aiosendspin.models.player import ClientHelloPlayerSupport, SupportedAudioFormat
    from aiosendspin.models.types import AudioCodec, PlayerCommand

    codec = AudioCodec(cfg["codec"])
    if not cfg["plain"]:
        from benchmark_clients import _allow_codec_in_sdk

        _allow_codec_in_sdk(codec)
    return ClientHelloPlayerSupport(
        supported_formats=[
            SupportedAudioFormat(
                codec=codec,
                channels=cfg["channels"],
                sample_rate=cfg["sample_rate"],
                bit_depth=cfg["bit_depth"],
            )
        ],
        buffer_capacity=cfg["buffer_capacity"],
        supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE],
    )


async def _make_encrypted_client(
    cfg: dict[str, Any], index: int, session: ClientSession, rec: _Recorder
) -> Any:
    from aiosendspin.client import SendspinClient
    from aiosendspin.models.artwork import ArtworkChannel, ArtworkStatePayload
    from aiosendspin.models.types import ArtworkSource, PictureFormat, Roles
    from aiosendspin.models.visualizer import (
        ClientHelloVisualizerSupport,
        VisualizerSpectrum,
        VisualizerStatePayload,
    )
    from aiosendspin.noise import ClientPairingRecord, InMemoryClientPairingStore, psk_id_for

    from benchmark_clients import _bench_secret, _client_identity

    store = InMemoryClientPairingStore()
    psk = _bench_secret(f"psk-0-{index}")
    await store.store_record(
        ClientPairingRecord(psk_id=psk_id_for(psk), psk=psk, server_id=cfg["server_peer_id"])
    )
    identity = _client_identity(index)
    kind = cfg["kind"]
    kwargs: dict[str, Any] = {"pairing_store": store, "session": session}
    if kind == "player":
        roles = [Roles.PLAYER]
        kwargs["player_support"] = _player_support(cfg)
    elif kind == "artwork":
        roles = [Roles.ARTWORK]
        kwargs["artwork_state"] = ArtworkStatePayload(
            channels=[
                ArtworkChannel(
                    source=ArtworkSource.ALBUM, format=PictureFormat.JPEG, width=480, height=480
                )
            ]
        )
    elif kind == "visualizer":
        roles = [Roles.VISUALIZER]
        kwargs["visualizer_support"] = ClientHelloVisualizerSupport(buffer_capacity=64 * 1024)
        kwargs["visualizer_state"] = VisualizerStatePayload(
            types=["loudness", "f_peak", "spectrum", "beat"],
            rate_max=30,
            spectrum=VisualizerSpectrum(n_disp_bins=32, scale="mel", f_min=40, f_max=16_000),
        )
    else:
        raise ValueError(f"unknown client kind {kind}")
    client = SendspinClient(identity, f"bench-{kind}-{index:05d}", roles, **kwargs)
    client.add_audio_chunk_listener(lambda ts, payload, _fmt, _ahead: rec.on_audio(ts, payload))
    client.add_artwork_listener(lambda _channel, payload: rec.on_artwork(payload))
    client.add_visualizer_listener(rec.on_visualizer)
    return client


async def _make_plain_client(
    cfg: dict[str, Any], index: int, session: ClientSession, rec: _Recorder
) -> Any:
    """Build a client of a pre-encryption aiosendspin release, which connects unencrypted."""
    from aiosendspin.client import SendspinClient
    from aiosendspin.models.types import Roles

    if cfg["kind"] != "player":
        raise ValueError("plain workers run players only")
    client = SendspinClient(
        f"bench-plain-{index:05d}",
        f"bench-plain-{index:05d}",
        [Roles.PLAYER],
        player_support=_player_support(cfg),
        session=session,
    )
    client.add_audio_chunk_listener(lambda ts, payload, *_: rec.on_audio(ts, payload))
    return client


async def _run(cfg: dict[str, Any]) -> None:
    session = ClientSession(connector=TCPConnector(limit=0, limit_per_host=0, ttl_dns_cache=0))
    recorders: dict[str, _Recorder] = {}
    clients: list[Any] = []
    failed = 0
    make = _make_plain_client if cfg["plain"] else _make_encrypted_client

    async def _connect(index: int) -> None:
        nonlocal failed
        rec = _Recorder()
        try:
            client = await make(cfg, index, session, rec)
            await asyncio.wait_for(client.connect(cfg["url"]), timeout=cfg["connect_timeout_s"])
        except Exception:
            logging.exception("Client %d failed to connect", index)
            failed += 1
            return
        recorders[str(index)] = rec
        clients.append(client)

    await asyncio.gather(*(_connect(i) for i in cfg["indices"]))
    _emit({"type": "ready", "connected": len(clients), "failed": failed})

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    cpu_start = 0.0
    while line := (await reader.readline()).decode().strip():
        if line == "window":
            usage = resource.getrusage(resource.RUSAGE_SELF)
            cpu_start = usage.ru_utime + usage.ru_stime
            for rec in recorders.values():
                rec.recording = True
        elif line == "stop":
            break

    usage = resource.getrusage(resource.RUSAGE_SELF)
    _emit(
        {
            "type": "stats",
            "cpu_s": usage.ru_utime + usage.ru_stime - cpu_start,
            "clients": {
                cid: {
                    "audio": rec.audio,
                    "first_arrival_us": rec.first_arrival_us,
                    "artwork": rec.artwork,
                    "artwork_bytes": rec.artwork_bytes,
                    "visualizer": rec.visualizer,
                }
                for cid, rec in recorders.items()
            },
        }
    )
    for client in clients:
        with contextlib.suppress(Exception):
            await client.disconnect()
    await session.close()


def main() -> None:
    cfg = json.loads(sys.stdin.readline())
    logging.basicConfig(
        level=cfg.get("log_level", "WARNING"),
        format=f"%(asctime)s %(levelname)s [{cfg['kind']}-worker] %(message)s",
        stream=sys.stderr,
    )
    asyncio.run(_run(cfg))


if __name__ == "__main__":
    main()
