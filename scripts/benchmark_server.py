"""Measure what a Sendspin server costs in one scenario and write the numbers as JSON.

The server runs in this process and the clients in separate worker processes, so the
CPU time, event loop lag and memory measured here belong to the server alone.

    python scripts/benchmark_server.py --list
    python scripts/benchmark_server.py flac-10 --out results/flac-10.json
    python scripts/benchmark_server.py flac-10 --profile --out results/flac-10-profile.json
"""

# ruff: noqa

from __future__ import annotations

import argparse
import asyncio
import contextlib
import cProfile
import io
import json
import logging
import math
import os
import platform
import pstats
import resource
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aiosendspin.clock import RawMonotonicClock
from aiosendspin.noise import InMemoryServerPairingStore, ServerPairingRecord, psk_id_for
from aiosendspin.server.audio import AudioFormat
from aiosendspin.server.channels import MAIN_CHANNEL
from aiosendspin.server.server import SendspinServer

from benchmark_clients import _bench_secret, _client_identity, _server_identity

logger = logging.getLogger("benchmark_server")
_FILL_TIMEOUT_S = 30

WORKER = Path(__file__).with_name("benchmark_client_worker.py")
# Last release before encryption, whose client connects unencrypted.
PLAIN_CLIENT_RELEASE = "aiosendspin==6.1.1"


@dataclass(frozen=True)
class Scenario:
    players: int = 0
    codec: str = "pcm"
    extra_channels: int = 0
    artwork: int = 0
    visualizer: int = 0
    plain: bool = False
    late_join: bool = False
    stream: bool = True
    source_rate: int = 48_000
    source_format: str = "s16"
    chunk_ms: int = 100


def _scenarios() -> dict[str, Scenario]:
    s: dict[str, Scenario] = {}
    for n in (0, 1, 10, 50):
        s[f"idle-{n}"] = Scenario(players=n, stream=False)
    for codec in ("pcm", "flac", "opus"):
        for n in (1, 10, 50):
            s[f"{codec}-{n}"] = Scenario(players=n, codec=codec)
    for codec in ("pcm", "flac"):
        for ch in (2, 8):
            s[f"{codec}-10-ch{ch}"] = Scenario(players=10, codec=codec, extra_channels=ch)
    s["flac-10-resample"] = Scenario(players=10, codec="flac", source_rate=44_100)
    s["artwork-10"] = Scenario(players=1, codec="flac", artwork=10)
    s["visualizer-10"] = Scenario(players=1, codec="flac", visualizer=10)
    s["latejoin-flac-10"] = Scenario(players=10, codec="flac", late_join=True)
    s["plain-flac-10"] = Scenario(players=10, codec="flac", plain=True)
    s["plain-pcm-10"] = Scenario(players=10, codec="pcm", plain=True)
    for codec in ("pcm", "flac", "opus"):
        s[f"{codec}-10-f32"] = Scenario(players=10, codec=codec, source_format="f32")
        s[f"{codec}-10-f32-20ms"] = Scenario(
            players=10, codec=codec, source_format="f32", chunk_ms=20
        )
    s["flac-10-ch8-f32"] = Scenario(players=10, codec="flac", extra_channels=8, source_format="f32")
    return s


SCENARIOS = _scenarios()


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("scenario", nargs="?", help="Scenario name, see --list")
    p.add_argument("--list", action="store_true", help="List the scenarios and exit")
    p.add_argument(
        "--table",
        type=Path,
        metavar="DIR",
        help="Print a markdown table of the result files in DIR (mean ± half range) and exit",
    )
    p.add_argument("--out", type=Path, help="JSON result file (default: print to stdout)")
    p.add_argument(
        "--warmup-s",
        type=float,
        default=8.0,
        help="Seconds between a full feeder buffer and measuring",
    )
    p.add_argument("--duration-s", type=float, default=30.0, help="Seconds measured")
    p.add_argument("--port", type=int, default=0, help="Server port (default: a free one)")
    p.add_argument("--clients-per-worker", type=int, default=10)
    p.add_argument(
        "--buffer-s",
        type=float,
        default=30.0,
        help="How far ahead of real time the feeder commits audio",
    )
    p.add_argument("--player-buffer-kb", type=int, default=512, help="Player buffer_capacity")
    p.add_argument("--artwork-interval-s", type=float, default=5.0)
    profilers = p.add_mutually_exclusive_group()
    profilers.add_argument(
        "--profile",
        action="store_true",
        help="Sample the event loop thread's stacks during the window (skews the other numbers)",
    )
    profilers.add_argument(
        "--cprofile",
        action="store_true",
        help="cProfile the window, valid only where no other thread runs Python code (skews the other numbers)",
    )
    p.add_argument(
        "--py-spy",
        metavar="PATH",
        help="py-spy binary to record the window with, where it runs without root (skews the other numbers)",
    )
    p.add_argument(
        "--plain-python",
        help=f"Python with {PLAIN_CLIENT_RELEASE} for plain clients (default: uv run --with)",
    )
    p.add_argument("--log-level", default="WARNING")
    for f in fields(Scenario):
        flag = "--" + f.name.replace("_", "-")
        if f.type == "bool":
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, type=str if f.type == "str" else int, default=None)
    return p.parse_args(argv)


def _resolve_scenario(args: argparse.Namespace) -> Scenario:
    base = SCENARIOS[args.scenario]
    overrides = {
        f.name: getattr(args, f.name) for f in fields(Scenario) if getattr(args, f.name) is not None
    }
    scenario = replace(base, **overrides)
    if scenario.extra_channels > scenario.players:
        raise SystemExit("--extra-channels needs at least as many players")
    if scenario.plain and (scenario.artwork or scenario.visualizer):
        raise SystemExit("plain clients run players only")
    if scenario.source_format not in ("s16", "f32"):
        raise SystemExit("--source-format is s16 or f32")
    return scenario


def _test_signal(rate: int, source_format: str, seconds: int = 10) -> np.ndarray:
    """Return a repeatable stereo signal: tones with a moving level over quiet noise."""
    rng = np.random.default_rng(1234)
    out = np.empty((rate * seconds, 2), dtype="<f4" if source_format == "f32" else "<i2")
    # One second at a time keeps the temporaries out of the measured peak memory.
    for second in range(seconds):
        t = np.arange(second * rate, (second + 1) * rate, dtype=np.float32) / rate
        level = 0.5 + 0.4 * np.sin(2 * np.pi * 0.2 * t)
        left = level * (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 1375 * t))
        right = level * (0.3 * np.sin(2 * np.pi * 330 * t) + 0.2 * np.sin(2 * np.pi * 2750 * t))
        block = np.stack([left, right], axis=1) + rng.normal(0, 0.03, (rate, 2))
        np.clip(block, -1, 1, out=block)
        out[second * rate : (second + 1) * rate] = (
            block if source_format == "f32" else block * 32767
        )
    return out


def _test_images() -> list[Image.Image]:
    gradient = Image.linear_gradient("L").resize((1000, 1000))
    noise = Image.effect_noise((1000, 1000), 48)
    return [
        Image.merge("RGB", (gradient, gradient.rotate(90), noise)),
        Image.merge("RGB", (noise, gradient.rotate(180), gradient)),
    ]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _maxrss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024


def _cpu_s() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


def _percentiles(values: list[float], digits: int = 2) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    q = np.percentile(arr, [1, 50, 99])
    return {
        "n": int(arr.size),
        "min": round(float(arr.min()), digits),
        "p1": round(float(q[0]), digits),
        "p50": round(float(q[1]), digits),
        "p99": round(float(q[2]), digits),
        "max": round(float(arr.max()), digits),
    }


class _LoopLagMonitor:
    """Measure how late the event loop wakes a task that sleeps 10 ms."""

    INTERVAL_S = 0.01

    def __init__(self) -> None:
        self.recording = False
        self.lags_ms: list[float] = []
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            start = time.perf_counter()
            await asyncio.sleep(self.INTERVAL_S)
            if self.recording:
                self.lags_ms.append((time.perf_counter() - start - self.INTERVAL_S) * 1000)

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()


class _StackSampler:
    """Sample the stacks of one thread from a background thread, like py-spy without root."""

    # The sampler needs the GIL, so a short switch interval lets it in during short bursts.
    SWITCH_INTERVAL_S = 0.0001

    def __init__(self, thread_id: int, interval_s: float = 0.001) -> None:
        self._thread_id = thread_id
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.stacks: Counter[str] = Counter()
        self.samples = 0
        self.idle = 0

    def start(self) -> None:
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(self.SWITCH_INTERVAL_S)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        sys.setswitchinterval(self._switch_interval)

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            frame = sys._current_frames().get(self._thread_id)
            if frame is not None and frame.f_code.co_name == "select":
                self.idle += Path(frame.f_code.co_filename).name == "selectors.py"
            names = []
            while frame is not None:
                code = frame.f_code
                names.append(
                    f"{code.co_qualname} ({Path(code.co_filename).name}:{code.co_firstlineno})"
                )
                frame = frame.f_back
            self.stacks[";".join(reversed(names))] += 1
            self.samples += 1

    def write(self, out: Path) -> dict[str, Any]:
        path = out.with_suffix(".collapsed.txt")
        path.write_text("".join(f"{stack} {n}\n" for stack, n in self.stacks.most_common()))
        self_counts: Counter[str] = Counter()
        total_counts: Counter[str] = Counter()
        for stack, n in self.stacks.items():
            names = stack.split(";")
            self_counts[names[-1]] += n
            for name in set(names):
                total_counts[name] += n
        return {
            "collapsed_stacks": str(path),
            "samples": self.samples,
            "loop_busy_pct": round(100 * (self.samples - self.idle) / self.samples, 1),
            "top_self_pct": {
                k: round(100 * v / self.samples, 1) for k, v in self_counts.most_common(25)
            },
            "top_total_pct": {
                k: round(100 * v / self.samples, 1) for k, v in total_counts.most_common(40)
            },
        }


class _CProfile:
    """cProfile of the window, exact only while no other thread runs Python code."""

    def __init__(self) -> None:
        self._profile = cProfile.Profile()

    def start(self) -> None:
        self._profile.enable()

    def stop(self) -> None:
        self._profile.disable()

    def write(self, out: Path) -> dict[str, Any]:
        path = out.with_suffix(".prof")
        self._profile.dump_stats(path)
        text = io.StringIO()
        stats = pstats.Stats(self._profile, stream=text)
        stats.sort_stats("tottime").print_stats(40)
        stats.sort_stats("cumulative").print_stats(60)
        summary = path.with_suffix(".prof.txt")
        summary.write_text(text.getvalue())
        return {"cprofile": str(path), "summary": str(summary)}


class _Worker:
    """One client worker process, talking JSON lines over its stdin and stdout."""

    def __init__(self, proc: asyncio.subprocess.Process, kind: str) -> None:
        self.proc = proc
        self.kind = kind

    @classmethod
    async def spawn(cls, cmd: list[str], cfg: dict[str, Any]) -> _Worker:
        proc = await asyncio.create_subprocess_exec(
            *cmd, str(WORKER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, limit=2**30
        )
        worker = cls(proc, cfg["kind"])
        await worker.send(json.dumps(cfg))
        return worker

    async def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line.encode() + b"\n")
        await self.proc.stdin.drain()

    async def receive(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        line = await self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.kind} worker exited with {await self.proc.wait()}")
        return json.loads(line)


def _host_info() -> dict[str, Any]:
    commit = ""
    with contextlib.suppress(OSError):
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            check=False,
        ).stdout.strip()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "aiosendspin_commit": commit or None,
    }


def _delivery_stats(clients: dict[str, dict[str, Any]], expected_us: float) -> dict[str, Any]:
    """Summarize audio arrival: lead time before play, lateness against each client's median lead."""
    lead_ms: list[float] = []
    late_ms: list[float] = []
    gaps = 0
    short = 0
    chunks = 0
    nbytes = 0
    for stats in clients.values():
        audio = sorted(stats["audio"])
        chunks += len(audio)
        nbytes += sum(size for _, _, size in audio)
        if not audio:
            short += 1
            continue
        step = audio[1][0] - audio[0][0] if len(audio) > 1 else 0
        if audio[-1][0] + step - audio[0][0] < expected_us * 0.98:
            short += 1
        gaps += sum(1 for a, b in zip(audio, audio[1:]) if b[0] - a[0] > step + 2_000)
        leads = [(ts - at) / 1000 for ts, at, _ in audio]
        median = float(np.median(leads))
        lead_ms.extend(leads)
        late_ms.extend(max(0.0, median - lead) for lead in leads)
    return {
        "clients": len(clients),
        "clients_short_of_audio": short,
        "chunks": chunks,
        "bytes": nbytes,
        "gaps": gaps,
        "lead_ms": _percentiles(lead_ms, 1),
        "send_lateness_ms": _percentiles(late_ms),
    }


async def _wait_until_available(server: SendspinServer, expected: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        connected = server.connected_clients
        available = sum(1 for c in connected if c.available)
        if available >= expected:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"only {available}/{expected} clients available after {timeout_s}s")
        await asyncio.sleep(0.05)


class _Feeder:
    """Commit audio like Music Assistant: fixed slices, kept a set time ahead of real time."""

    def __init__(
        self,
        stream: Any,
        scenario: Scenario,
        signal: np.ndarray,
        channel_ids: list[uuid.UUID],
        args: Any,
    ) -> None:
        self._stream = stream
        self._channels = [MAIN_CHANNEL, *channel_ids]
        if scenario.source_format == "f32":
            self._fmt = AudioFormat(
                sample_rate=scenario.source_rate, bit_depth=32, channels=2, sample_type="float"
            )
        else:
            self._fmt = AudioFormat(sample_rate=scenario.source_rate, bit_depth=16, channels=2)
        frames = scenario.source_rate * scenario.chunk_ms // 1000
        self._chunks = [
            signal[i : i + frames].tobytes() for i in range(0, len(signal) - frames + 1, frames)
        ]
        self._buffer_us = int(args.buffer_s * 1_000_000)
        self.commits = 0
        self.audio_s = 0.0
        self._chunk_s = scenario.chunk_ms / 1000
        self._running = True
        self.filled = asyncio.Event()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        start = loop.time()
        try:
            while self._running:
                chunk = self._chunks[self.commits % len(self._chunks)]
                for channel in self._channels:
                    self._stream.prepare_audio(chunk, self._fmt, channel_id=channel)
                await self._stream.commit_audio()
                self.commits += 1
                self.audio_s += self._chunk_s
                if self.audio_s - (loop.time() - start) >= self._buffer_us / 1_000_000 - 1:
                    self.filled.set()
                await self._stream.sleep_to_limit_buffer(self._buffer_us)
        finally:
            self.filled.set()

    def stop(self) -> None:
        self._running = False


async def _run(args: argparse.Namespace, name: str, scenario: Scenario) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    signal = _test_signal(scenario.source_rate, scenario.source_format)
    images = _test_images() if scenario.artwork else []
    rss_start_mb = _maxrss_mb()
    clock = RawMonotonicClock()
    total = scenario.players + scenario.artwork + scenario.visualizer + int(scenario.late_join)

    store = InMemoryServerPairingStore()
    for i in range(total):
        psk = _bench_secret(f"psk-0-{i}")
        await store.store_record(
            ServerPairingRecord(
                psk_id=psk_id_for(psk),
                psk=psk,
                client_id=_client_identity(i).peer_id,
                pair_methods=[],
            )
        )
    server = SendspinServer(
        loop, _server_identity(0), "bench", pairing_store=store, allow_unencrypted=scenario.plain
    )
    port = args.port or _free_port()
    await server.start_server(
        port=port, host="127.0.0.1", advertise_addresses=[], discover_clients=False
    )
    url = f"ws://127.0.0.1:{port}{server.API_PATH}"

    if scenario.plain:
        plain_cmd = (
            [args.plain_python]
            if args.plain_python
            else ["uv", "run", "--quiet", "--no-project", "--with", PLAIN_CLIENT_RELEASE, "python"]
        )
    groups: list[tuple[str, list[int]]] = []
    index = 0
    for kind, count in (
        ("player", scenario.players),
        ("artwork", scenario.artwork),
        ("visualizer", scenario.visualizer),
    ):
        ids = list(range(index, index + count))
        index += count
        for start in range(0, count, args.clients_per_worker):
            groups.append((kind, ids[start : start + args.clients_per_worker]))
    late_index = index if scenario.late_join else None
    if late_index is not None:
        groups.append(("player", [late_index]))

    base_cfg = {
        "url": url,
        "server_peer_id": server.identity.peer_id,
        "codec": scenario.codec,
        "sample_rate": 48_000,
        "channels": 2,
        "bit_depth": 16,
        "buffer_capacity": args.player_buffer_kb * 1024,
        "plain": scenario.plain,
        "connect_timeout_s": 20.0,
        "log_level": args.log_level,
    }
    workers: list[_Worker] = []
    lag = _LoopLagMonitor()
    feeder: _Feeder | None = None
    feed_task: asyncio.Task[None] | None = None
    stream = None
    result: dict[str, Any] = {}
    try:
        for kind, indices in groups:
            cmd = plain_cmd if scenario.plain else [sys.executable]
            workers.append(await _Worker.spawn(cmd, {**base_cfg, "kind": kind, "indices": indices}))
        ready = [await w.receive() for w in workers]
        failed = sum(r["failed"] for r in ready)
        if failed:
            raise RuntimeError(f"{failed} clients failed to connect")
        await _wait_until_available(server, total, 30.0)
        rss_connected_mb = _maxrss_mb()

        by_index = {
            i: server.get_client(
                f"bench-plain-{i:05d}" if scenario.plain else _client_identity(i).peer_id
            )
            for i in range(total)
        }
        group_members = [by_index[i] for i in range(total) if i != late_index]

        channel_ids = [uuid.UUID(int=i + 1) for i in range(scenario.extra_channels)]
        channel_of = {by_index[i].client_id: channel_ids[i] for i in range(scenario.extra_channels)}
        if group_members:
            group = group_members[0].group
            for client in group_members[1:]:
                await group.add_client(client)
            if scenario.stream:
                stream = group.start_stream(
                    channel_resolver=lambda player_id: channel_of.get(player_id, MAIN_CHANNEL)
                )
                feeder = _Feeder(stream, scenario, signal, channel_ids, args)
                feed_task = asyncio.create_task(feeder.run())
                try:
                    await asyncio.wait_for(feeder.filled.wait(), _FILL_TIMEOUT_S)
                except TimeoutError:
                    logger.warning(
                        "Feeder buffer not full after %d s, measuring at full load",
                        _FILL_TIMEOUT_S,
                    )

        lag.start()
        await asyncio.sleep(args.warmup_s)

        profiler: _StackSampler | _CProfile | None = None
        if args.profile:
            profiler = _StackSampler(threading.get_ident())
        elif args.cprofile:
            profiler = _CProfile()
        for w in workers:
            await w.send("window")
        py_spy = None
        if args.py_spy:
            py_spy_out = (args.out or Path(name)).with_suffix(".speedscope.json")
            py_spy = await asyncio.create_subprocess_exec(
                args.py_spy,
                "record",
                "--pid",
                str(os.getpid()),
                "--duration",
                str(math.ceil(args.duration_s)),
                "--format",
                "speedscope",
                "--output",
                str(py_spy_out),
                "--native",
                stdout=subprocess.DEVNULL,
            )
        if profiler is not None:
            profiler.start()
        lag.recording = True
        user0, sys0 = _cpu_s()
        loop_cpu0 = time.thread_time()
        audio0 = feeder.audio_s if feeder else 0.0
        wall0 = time.monotonic()
        load0 = os.getloadavg()[0]

        join: dict[str, Any] | None = None
        artwork_sets = 0
        artwork_ms: list[float] = []
        while (elapsed := time.monotonic() - wall0) < args.duration_s:
            if late_index is not None and join is None and elapsed >= args.duration_s / 2:
                late = by_index[late_index]
                lags_before = len(lag.lags_ms)
                cpu_before = sum(_cpu_s())
                join = {"at_us": clock.now_us(), "lag_index": lags_before}
                await group_members[0].group.add_client(late)
                join["add_client_ms"] = round((clock.now_us() - join["at_us"]) / 1000, 2)
                await asyncio.sleep(3.0)
                join["cpu_s_3s_after"] = round(sum(_cpu_s()) - cpu_before, 3)
                join["lag_end"] = len(lag.lags_ms)
                continue
            if images and elapsed >= artwork_sets * args.artwork_interval_s:
                start = time.perf_counter()
                await (
                    group_members[0]
                    .group.group_role("artwork")
                    .set_album_artwork(images[artwork_sets % 2])
                )
                artwork_ms.append((time.perf_counter() - start) * 1000)
                artwork_sets += 1
            await asyncio.sleep(0.05)

        wall = time.monotonic() - wall0
        if feed_task is not None and feed_task.done():
            feed_task.result()
        user1, sys1 = _cpu_s()
        loop_cpu_s = time.thread_time() - loop_cpu0
        audio_s = (feeder.audio_s if feeder else 0.0) - audio0
        lag.recording = False
        profile = None
        if profiler is not None:
            profiler.stop()
            profile = profiler.write(args.out or Path(f"{name}.json"))
        rss_peak_mb = _maxrss_mb()

        for w in workers:
            await w.send("stop")
        stats = [await w.receive() for w in workers]
        clients: dict[str, dict[str, Any]] = {}
        players: dict[str, dict[str, Any]] = {}
        for w, s in zip(workers, stats, strict=True):
            clients.update(s["clients"])
            if w.kind == "player":
                players.update({k: v for k, v in s["clients"].items() if int(k) != late_index})

        cpu_s = (user1 - user0) + (sys1 - sys0)
        result = {
            "scenario": name,
            "params": asdict(scenario),
            "settings": {
                "chunk_ms": scenario.chunk_ms,
            }
            | {
                k: getattr(args, k)
                for k in (
                    "warmup_s",
                    "duration_s",
                    "buffer_s",
                    "player_buffer_kb",
                    "artwork_interval_s",
                    "clients_per_worker",
                    "profile",
                    "cprofile",
                    "py_spy",
                )
            },
            "host": _host_info(),
            "window_s": round(wall, 2),
            "server": {
                "cpu_pct": round(100 * cpu_s / wall, 2),
                "cpu_user_s": round(user1 - user0, 3),
                "cpu_sys_s": round(sys1 - sys0, 3),
                "loop_thread_cpu_pct": round(100 * loop_cpu_s / wall, 2),
                "cpu_ms_per_audio_s": round(1000 * cpu_s / audio_s, 2) if audio_s else None,
                "audio_committed_s": round(audio_s, 2),
                "loop_lag_ms": _percentiles(lag.lags_ms),
                "rss_peak_mb": round(rss_peak_mb, 1),
                "rss_peak_before_clients_mb": round(rss_start_mb, 1),
                "rss_peak_after_connect_mb": round(rss_connected_mb, 1),
            },
            "client_workers": {
                "count": len(workers),
                "max_cpu_pct": round(max((100 * s["cpu_s"] / wall for s in stats), default=0), 1),
            },
            "load_avg_1m": [round(load0, 2), round(os.getloadavg()[0], 2)],
        }
        if scenario.stream and players:
            result["delivery"] = _delivery_stats(players, audio_s * 1_000_000)
        if scenario.artwork:
            art = [c for c in clients.values() if c["artwork"]]
            result["artwork"] = {
                "sets": artwork_sets,
                "set_album_artwork_ms": _percentiles(artwork_ms),
                "clients_received": len(art),
                "images_received": sum(c["artwork"] for c in clients.values()),
                "bytes_received": sum(c["artwork_bytes"] for c in clients.values()),
            }
        if scenario.visualizer:
            result["visualizer"] = {
                "frames_received": sum(c["visualizer"] for c in clients.values()),
            }
        if join is not None:
            late_stats = clients[str(late_index)]
            first = late_stats["first_arrival_us"]
            lags_after = lag.lags_ms[join["lag_index"] : join["lag_end"]]
            result["late_join"] = {
                "add_client_ms": join["add_client_ms"],
                "first_audio_after_ms": round((first - join["at_us"]) / 1000, 1) if first else None,
                "cpu_s_3s_after": join["cpu_s_3s_after"],
                "loop_lag_ms_3s_after": _percentiles(lags_after),
            }
        if profile is not None:
            result["profile"] = profile
        if py_spy is not None:
            await py_spy.wait()
            result["py_spy"] = {"speedscope": str(py_spy_out), "exit_code": py_spy.returncode}
    finally:
        lag.stop()
        if feeder is not None:
            feeder.stop()
        if feed_task is not None:
            feed_task.cancel()
            with contextlib.suppress(BaseException):
                await feed_task
        if stream is not None:
            stream.stop()
        for w in workers:
            if w.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    w.proc.terminate()
                await w.proc.wait()
        await server.close()
    return result


def _mean_spread(values: list[float | None], digits: int) -> str:
    present = [v for v in values if v is not None]
    if not present:
        return "-"
    mean = sum(present) / len(present)
    if len(present) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ±{(max(present) - min(present)) / 2:.{digits}f}"


def _print_table(folder: Path) -> None:
    default_settings = vars(_parse_args([]))
    runs: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(folder.glob("*.json")):
        result = json.loads(path.read_text())
        settings = result.get("settings") if isinstance(result, dict) else None
        if settings is None or any(settings.get(k) for k in ("profile", "cprofile", "py_spy")):
            continue
        name = result["scenario"]
        changed = {k: v for k, v in result["params"].items() if v != asdict(SCENARIOS[name]).get(k)}
        changed |= {
            k: v for k, v in settings.items() if k != "chunk_ms" and v != default_settings[k]
        }
        if changed:
            name += " " + " ".join(f"{k}={v}" for k, v in changed.items())
        runs.setdefault(name, []).append(result)
    columns: list[tuple[str, Any, int]] = [
        ("CPU % of one core", lambda r: r["server"]["cpu_pct"], 2),
        ("CPU ms per audio s", lambda r: r["server"]["cpu_ms_per_audio_s"], 1),
        ("Loop lag p99 ms", lambda r: r["server"]["loop_lag_ms"]["p99"], 2),
        ("Loop lag max ms", lambda r: r["server"]["loop_lag_ms"]["max"], 1),
        ("Peak RSS MB", lambda r: r["server"]["rss_peak_mb"], 0),
        ("Lead min ms", lambda r: ((r.get("delivery") or {}).get("lead_ms") or {}).get("min"), 0),
        (
            "Lateness p99 ms",
            lambda r: ((r.get("delivery") or {}).get("send_lateness_ms") or {}).get("p99"),
            1,
        ),
        ("Client worker max CPU %", lambda r: r["client_workers"]["max_cpu_pct"], 1),
    ]
    print("| Scenario | Runs | " + " | ".join(name for name, _, _ in columns) + " |")
    print("|---" * (len(columns) + 2) + "|")
    for name in [*SCENARIOS, *sorted(set(runs) - set(SCENARIOS))]:
        if name not in runs:
            continue
        cells = [_mean_spread([get(r) for r in runs[name]], digits) for _, get, digits in columns]
        print(f"| {name} | {len(runs[name])} | " + " | ".join(cells) + " |")


def main() -> None:
    args = _parse_args(sys.argv[1:])
    if args.table:
        _print_table(args.table)
        return
    if args.list or not args.scenario:
        for name, scenario in SCENARIOS.items():
            changed = {
                f.name: getattr(scenario, f.name)
                for f in fields(Scenario)
                if getattr(scenario, f.name) != f.default
            }
            print(f"{name:20} {changed}")
        return
    if args.scenario not in SCENARIOS:
        raise SystemExit(f"unknown scenario {args.scenario}, see --list")
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(message)s")
    scenario = _resolve_scenario(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(_run(args, args.scenario, scenario))
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
