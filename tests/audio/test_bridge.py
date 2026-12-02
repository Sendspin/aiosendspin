"""SourceBridge behaviour: latency priming, gap policy, drift correction, formats."""

from __future__ import annotations

import logging
import struct

import pytest

from aiosendspin.audio.format import AudioFormat
from aiosendspin.audio.source_bridge import AsrcSourceBridge, SourceBridge

FMT = AudioFormat(sample_rate=48000, bit_depth=16, channels=2)
STRIDE = 4


def _pattern(frames: int) -> bytes:
    """Non-silent PCM whose content survives a passthrough conversion bit-exact."""
    return (b"\x01\x02\x03\x04" * frames)[: frames * STRIDE]


def _indexed(frames: int, start: int = 0) -> bytes:
    """PCM whose frames encode their index, to track positions through the bridge."""
    return b"".join(struct.pack(">I", start + i) for i in range(frames))


def _silence(frames: int) -> bytes:
    return bytes(frames * STRIDE)


def _bridge(target_ms: int = 100, max_ms: int = 300) -> SourceBridge:
    return SourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=target_ms, max_latency_ms=max_ms
    )


def test_max_latency_must_exceed_target() -> None:
    """A max latency at or below target is rejected."""
    with pytest.raises(ValueError, match="max_latency_ms"):
        _bridge(target_ms=100, max_ms=100)


def test_read_returns_silence_until_target_reached() -> None:
    """read() serves silence while the buffer is still priming to the target."""
    bridge = _bridge()
    bridge.feed(_pattern(2400), 0)  # 50ms of the 100ms target
    assert bridge.read(480) == _silence(480)


def test_read_serves_audio_once_target_reached() -> None:
    """read() switches from silence to buffered audio when the target is reached."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)  # exactly the 100ms target
    assert bridge.read(480) == _pattern(480)


def test_prime_trims_startup_surplus_to_target() -> None:
    """Surplus accumulated before the first read is dropped inaudibly at priming."""
    bridge = _bridge(target_ms=100, max_ms=500)
    bridge.feed(_indexed(12000), 0)  # 250ms accumulates before the consumer's first read
    out = bridge.read(480)
    # The oldest 150ms (7200 frames) were trimmed; playback starts at the target.
    assert out[:4] == struct.pack(">I", 7200)
    assert bridge.occupancy_us == 90_000


def test_playout_timestamp_is_none_while_priming() -> None:
    """Before priming the bridge serves silence, which has no capture time."""
    bridge = _bridge()
    assert bridge.playout_timestamp_us is None
    bridge.feed(_pattern(2400), 5_000_000)
    bridge.read(480)
    assert bridge.playout_timestamp_us is None


def test_playout_timestamp_follows_priming_trim_and_reads() -> None:
    """The next read starts with the capture time of the oldest audio still buffered."""
    bridge = _bridge(target_ms=100, max_ms=500)
    bridge.feed(_indexed(12000), 5_000_000)  # 250ms, of which 150ms are trimmed at priming
    bridge.read(480)
    # Frame 7200 + 480 is next: 160ms after the first capture.
    assert bridge.playout_timestamp_us == 5_160_000
    bridge.feed(_indexed(480, start=12000), 5_250_000)
    bridge.read(960)
    assert bridge.playout_timestamp_us == 5_180_000


def test_playout_timestamp_skips_a_capture_gap() -> None:
    """Audio after a capture gap plays out at its own capture time."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)
    bridge.read(4800)
    bridge.feed(_pattern(480), 120_000)  # 20ms after the expected continuation point
    bridge.read(960)  # the inserted silence
    assert bridge.playout_timestamp_us == 120_000


def test_asrc_playout_timestamp_tracks_capture_time() -> None:
    """With continuous correction the read position stays close to the capture time."""
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=300
    )
    for i in range(400):
        bridge.feed(_pattern(240), 1_000_000 + i * 5_000)
        bridge.read(240)
    playout = bridge.playout_timestamp_us
    assert playout is not None
    # 400 chunks fed through 2_995_000 + 5ms; about the 100ms target is still buffered.
    assert abs(playout - (3_000_000 - 100_000)) < 10_000


def test_steady_state_passthrough_is_bit_exact() -> None:
    """Identical input and output formats pass audio through unmodified."""
    bridge = _bridge()
    data = _pattern(4800)
    bridge.feed(data, 0)
    assert bridge.read(4800) == data


def test_forward_gap_becomes_silence() -> None:
    """A capture-timestamp gap is served as silence so latency holds."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(4800) == _pattern(4800)
    # Next chunk arrives 20ms after the expected 100_000us continuation point.
    bridge.feed(_pattern(480), 120_000)
    out = bridge.read(960 + 480)
    assert out[: 960 * STRIDE] == _silence(960)
    assert out[960 * STRIDE :] == _pattern(480)


def test_late_chunk_is_kept() -> None:
    """A chunk stamped behind the sample-derived position is still buffered."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)
    bridge.feed(_pattern(480), 50_000)
    assert bridge.occupancy_us == 110_000


def test_timestamp_jitter_delivers_every_sample() -> None:
    """Jittered timestamps with small backward steps pass through bit-exact."""
    bridge = _bridge()
    fed = [_indexed(4800)]
    bridge.feed(fed[0], 0)  # exactly the target, primes without a trim
    out = [bridge.read(240)]
    # 5ms chunks with up to 5ms of jitter; a +5ms then -1ms pair steps back 1ms.
    jitter_us = [0, 3_000, -2_000, 5_000, -1_000, 4_000, -5_000, 1_000, 5_000, -1_000]
    for i in range(400):
        chunk = _indexed(240, start=4800 + i * 240)
        fed.append(chunk)
        bridge.feed(chunk, 100_000 + i * 5_000 + jitter_us[i % len(jitter_us)])
        out.append(bridge.read(240))
    out.append(bridge.read(bridge.occupancy_us * 48 // 1000))
    assert b"".join(out) == b"".join(fed)


def test_hole_inserts_matching_silence() -> None:
    """A 200ms capture hole is filled with exactly 200ms of silence, once."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(4800) == _pattern(4800)
    bridge.feed(_pattern(480), 300_000)
    bridge.feed(_pattern(480), 310_000)
    out = bridge.read(9600 + 960)
    assert out[: 9600 * STRIDE] == _silence(9600)
    assert out[9600 * STRIDE :] == _pattern(960)
    assert bridge.occupancy_us == 0


def test_slow_timestamp_clock_inserts_no_silence() -> None:
    """Timestamps running 0.1% ahead of the sample count never trigger gap silence."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    ts = 100_000.0
    for _ in range(3500):  # several correction windows, 35ms of accumulated skew
        bridge.feed(_pattern(480), round(ts))
        assert bridge.read(480) == _pattern(480)
        ts += 10_000 * 1.001


def test_jump_beyond_max_resets_and_reprimes() -> None:
    """A timestamp jump larger than max latency resets the buffer and re-primes."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)
    assert bridge.read(480) == _pattern(480)  # primed
    bridge.feed(_pattern(480), 10_000_000)
    assert bridge.read(480) == _silence(480)


def test_timestamp_reset_discards_resampler_tail() -> None:
    """A timestamp reset clears audio retained by the old resampler."""
    input_format = AudioFormat(sample_rate=44100, bit_depth=16, channels=1)
    output_format = AudioFormat(sample_rate=48000, bit_depth=16, channels=1)
    bridge = SourceBridge(
        input_format=input_format,
        output_format=output_format,
        target_latency_ms=5,
        max_latency_ms=20,
    )
    bridge.feed(struct.pack("<441h", *([32767] * 441)), 0)

    bridge.feed(bytes(441 * 2), 1_000_000)

    assert bridge.read(240) == bytes(240 * 2)


def test_underrun_pads_with_silence() -> None:
    """A drained buffer keeps serving exact-length silence instead of blocking."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)
    bridge.read(4800)
    assert bridge.read(480) == _silence(480)


def test_overflow_beyond_max_drops_oldest() -> None:
    """Occupancy above max latency sheds the oldest audio, keeping the newest."""
    bridge = _bridge()
    bridge.feed(_silence(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(480) == _silence(480)
    # The source keeps feeding with no reads until the 300ms cap forces a drop.
    bridge.feed(_silence(9600), 100_000)
    bridge.feed(_pattern(4800), 300_000)
    assert bridge.occupancy_us == 300_000
    out = bridge.read(14400)
    # The newest fed audio is intact at the tail of the buffered region.
    assert out[9600 * STRIDE :] == _pattern(4800)


def test_persistent_surplus_is_trimmed_to_target() -> None:
    """Occupancy sitting above target for a full window is corrected back down."""
    bridge = SourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(480) == _pattern(480)
    bridge.feed(_pattern(9600), 100_000)  # 200ms surplus forms after priming
    ts = 300_000
    # Balanced feed/read holds the surplus. The first window's minimum still spans
    # the pre-surplus read, so the correction fires when the second window closes.
    for _ in range(2100):
        bridge.feed(_pattern(480), ts)
        bridge.read(480)
        ts += 10_000
    assert abs(bridge.occupancy_us - 100_000) <= 50_000


def test_subwatermark_surplus_converges_after_persisting() -> None:
    """A surplus below the watermark is still trimmed once it persists across windows."""
    bridge = SourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(480) == _pattern(480)
    bridge.feed(_pattern(1920), 100_000)  # 40ms surplus, below the 50ms watermark
    ts = 140_000
    # Balanced feed/read across more than the persistence window count.
    for _ in range(4300):
        bridge.feed(_pattern(480), ts)
        bridge.read(480)
        ts += 10_000
    assert bridge.occupancy_us - 100_000 <= 15_000


def test_subwatermark_surplus_untouched_before_persistence() -> None:
    """A sub-watermark surplus is left alone until it proves persistent."""
    bridge = SourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(480) == _pattern(480)
    bridge.feed(_pattern(1920), 100_000)  # 40ms surplus, below the 50ms watermark
    ts = 140_000
    for _ in range(2000):  # only two windows close, under the persistence count
        bridge.feed(_pattern(480), ts)
        bridge.read(480)
        ts += 10_000
    assert bridge.occupancy_us >= 120_000


def test_consumer_stall_bulge_is_served_intact() -> None:
    """A transient consumer stall is not trimmed; catch-up reads get the real audio."""
    bridge = _bridge(target_ms=100, max_ms=500)
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    assert bridge.read(480) == _pattern(480)
    ts = 100_000
    # A 200ms consumer stall while the source keeps feeding.
    for _ in range(20):
        bridge.feed(_pattern(480), ts)
        ts += 10_000
    # Catch-up read: the leftover 90ms and the whole bulge, nothing trimmed.
    assert bridge.read(4320 + 9600) == _pattern(4320 + 9600)


def test_rate_conversion_preserves_duration() -> None:
    """Resampling 44100 to 48000 keeps the buffered duration intact."""
    fmt_in = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    bridge = SourceBridge(input_format=fmt_in, output_format=FMT, target_latency_ms=2000)
    bridge.feed(b"\x01\x02\x03\x04" * 44100, 0)  # 1s at the input rate
    assert abs(bridge.occupancy_us - 1_000_000) <= 10_000


def test_bit_depth_conversion_to_24bit_output() -> None:
    """A 16-bit input is served as packed 24-bit output frames."""
    fmt_out = AudioFormat(sample_rate=48000, bit_depth=24, channels=2)
    bridge = SourceBridge(input_format=FMT, output_format=fmt_out, target_latency_ms=50)
    bridge.feed(_pattern(4800), 0)
    out = bridge.read(480)
    assert len(out) == 480 * 6
    assert out != bytes(480 * 6)


def test_unnamed_channel_layout_converts_at_the_same_channel_count() -> None:
    """A source without a named channel layout still converts rate and depth."""
    channels = 9
    bridge = SourceBridge(
        input_format=AudioFormat(sample_rate=48000, bit_depth=24, channels=channels),
        output_format=AudioFormat(sample_rate=44100, bit_depth=16, channels=channels),
        target_latency_ms=100,
        max_latency_ms=300,
    )
    bridge.feed(bytes(4800 * 3 * channels), 0)
    bridge.flush()
    assert len(bridge.read(4410)) == 4410 * 2 * channels


def test_remix_needs_a_layout_pyav_can_map() -> None:
    """Remixing a channel count PyAV has no layout for fails when the bridge is built."""
    with pytest.raises(ValueError, match="Cannot remix 9 channels to 2 channels"):
        SourceBridge(
            input_format=AudioFormat(sample_rate=48000, bit_depth=16, channels=9),
            output_format=FMT,
        )
    SourceBridge(
        input_format=AudioFormat(sample_rate=48000, bit_depth=16, channels=12),
        output_format=FMT,
    )


def test_asrc_bridge_preserves_duration() -> None:
    """The ASRC path converts rate without changing the buffered duration."""
    pytest.importorskip("soxr")
    fmt_in = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    bridge = AsrcSourceBridge(input_format=fmt_in, output_format=FMT, target_latency_ms=2000)
    bridge.feed(b"\x01\x02\x03\x04" * 44100, 0)
    assert abs(bridge.occupancy_us - 1_000_000) <= 20_000


def test_asrc_ratio_pulls_surplus_toward_target() -> None:
    """The variable-rate loop drains a persistent surplus without drop events."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    bridge.read(480)
    bridge.feed(_pattern(9600), 100_000)  # 200ms surplus forms after priming
    start = bridge.occupancy_us
    ts = 300_000
    # 20s of balanced feed/read: at the 0.1% ratio cap this trims ~20ms.
    for _ in range(2000):
        bridge.feed(_pattern(480), ts)
        bridge.read(480)
        ts += 10_000
    assert start - bridge.occupancy_us >= 10_000


def test_asrc_tracks_fast_source_rate() -> None:
    """A percent-level fast source converges to a rate match with occupancy near target."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    bridge.read(480)
    ts = 100_000
    # The source supplies 2% more audio than the consumer pulls (fast capture clock);
    # capture timestamps advance at the true pace, like a real fast ADC.
    for _ in range(5500):
        bridge.feed(_pattern(612), ts)
        bridge.read(600)
        ts += 12_500
    # The estimator locked onto the ~2% skew and occupancy is recovering off the
    # 500ms rail toward target (the remaining tail decays at the slow trim rate).
    assert 0.015 <= bridge._rate_estimate <= 0.025  # noqa: SLF001
    assert bridge.occupancy_us <= 300_000


def test_asrc_converges_on_slightly_fast_source() -> None:
    """A 0.1% fast source locks the rate estimate with no overflow and no gap silence."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # soxr holds back a few ms, so the first loop read primes
    ts = 100_000.0
    peak_us = 0
    # The source supplies 1001 frames per 1000 pulled; timestamps advance at the true pace.
    for _ in range(3000):
        bridge.feed(_pattern(1001), round(ts))
        out = bridge.read(1000)
        assert all(out[i : i + STRIDE] != _silence(1) for i in range(0, len(out), STRIDE))
        peak_us = max(peak_us, bridge.occupancy_us)
        ts += 1000 * 1_000_000 / 48000
    assert abs(bridge._rate_estimate - 0.001) <= 0.0002  # noqa: SLF001
    assert peak_us <= 150_000
    assert abs(bridge.occupancy_us - 100_000) <= 30_000


def test_asrc_relocks_after_skew_flip() -> None:
    """A skew flip re-locks once the new rate holds across most of the recent windows."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(4800), 0)  # exactly the target, primes without a trim
    bridge.read(480)
    ts = 100_000
    for _ in range(1700):  # lock onto a 2% fast source first
        bridge.feed(_pattern(612), ts)
        bridge.read(600)
        ts += 12_500
    for _ in range(4000):  # the source flips to 2% slow
        bridge.feed(_pattern(588), ts)
        bridge.read(600)
        ts += 12_500
    assert bridge._rate_estimate <= -0.015  # noqa: SLF001


def test_asrc_ignores_delivery_stall() -> None:
    """Network stalls, consumer pauses and block-sized pulls keep a +300 ppm source's ratio."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    period_us = 20_000 / 1.0003
    # One stall per window, and the first delays the 1500th chunk, which completes a window.
    stalls = [(29_800_000 + k * 10_000_000, 30_250_000 + k * 10_000_000) for k in range(4)]
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(4000):
        produced_us = i * period_us
        sent_us = next((end for start, end in stalls if start <= produced_us < end), produced_us)
        # After a stall the link catches up at 1.3 times real time.
        arrival_us = max(sent_us + 5_000, arrival_us + period_us / 1.3)
        events.append((arrival_us, round(produced_us)))
    for k in range(3200):
        pull_us = k * 25_000
        # The consumer pauses for 300ms while audio keeps arriving, then catches up.
        if 66_000_000 <= pull_us < 66_300_000:
            pull_us = 66_300_000
        events.append((float(pull_us), -1))
    estimates = []
    ratios = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            estimates.append(bridge._rate_estimate)  # noqa: SLF001
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    # Skip the first three windows while the estimate converges.
    assert all(abs(e - 0.0003) <= 0.0002 for e in estimates[1500:])
    assert all(abs(r - 0.0003) <= 0.0006 for r in ratios[1500:])


@pytest.mark.parametrize("catch_up", [1.0, 1.1, 1.2, 1.5])
def test_asrc_recovers_from_a_stall_that_empties_the_buffer(catch_up: float) -> None:
    """After stalls empty the buffer, a +300 ppm source resumes at target latency and pitch."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    period_us = 20_000 / 1.0003
    stalls = [(30_000_000, 32_000_000), (65_000_000, 67_000_000)]
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(5000):
        produced_us = i * period_us
        sent_us = next((end for start, end in stalls if start <= produced_us < end), produced_us)
        # The link delivers the stalled backlog at catch_up times real time, or never catches up.
        arrival_us = max(sent_us + 5_000, arrival_us + period_us / catch_up)
        events.append((arrival_us, round(produced_us)))
    events += [(k * 25_000.0, -1) for k in range(int(arrival_us // 25_000))]
    silent_frames = 0
    ratios = []
    overflowed = False
    for at_us, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            out = bridge.read(1200)
            if at_us >= 10_000_000:
                silent_frames += out.count(_silence(1))
        else:
            bridge.feed(_pattern(960), capture_us)
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
            overflowed |= bridge._window_overflow_us > 0  # noqa: SLF001
    # Each stall's own 1.5s of silence, plus refilling the buffer when the link stays late.
    assert silent_frames <= 48 * 4_200
    assert all(abs(r - 0.0003) <= 0.0006 for r in ratios[1000:])
    assert abs(bridge.occupancy_us - 500_000) <= 50_000
    # A slow catch-up skips its surplus in one cut instead of trimming every chunk at the cap.
    assert not overflowed


def test_asrc_waits_out_a_slow_catch_up() -> None:
    """A backlog delivered just above real time is played as it arrives, not refilled."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(7500):
        produced_us = i * 20_000
        # Delivery stalls for 2s at 30s, then catches up at 1.02 times real time.
        sent_us = 32_000_000 if 30_000_000 <= produced_us < 32_000_000 else produced_us
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / 1.02)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(int(arrival_us // 25_000))]
    ratios = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    assert all(abs(r) <= 0.0005 for r in ratios)
    assert abs(bridge.occupancy_us - 500_000) <= 50_000


def test_asrc_starved_buffer_keeps_steady_arrivals() -> None:
    """Audio arriving at its usual cadence into a starved buffer is not taken for a stall."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=100)
    # 20ms chunks arrive five at a time from a source 3% slower than the 25ms pulls.
    events = [(i // 5 * 103_000, i) for i in range(1500)] + [(k * 25_000, -1) for k in range(1236)]
    for _, index in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if index < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), index * 20_000)
    assert bridge._rate_estimate <= -0.02  # noqa: SLF001


@pytest.mark.parametrize("bunched", ["pulls", "arrivals"])
def test_asrc_holds_pitch_when_timing_bunches(bunched: str) -> None:
    """Pulls or arrivals that start bunching shift latency once instead of reading as drift."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    period_us = 20_000 / 1.0003
    events: list[tuple[float, int]] = []
    for i in range(4500):
        arrival_us = i * period_us + 5_000
        # From 40s the bunched side moves in bunches every 400ms at the same average rate.
        if bunched == "arrivals" and arrival_us > 40_000_000:
            arrival_us = (arrival_us // 400_000 + 1) * 400_000
        events.append((arrival_us, round(i * period_us)))
    for k in range(3580):
        pull_us = k * 25_000
        if bunched == "pulls" and pull_us > 40_000_000:
            pull_us = (pull_us // 400_000 + 1) * 400_000
        events.append((float(pull_us), -1))
    estimates = []
    ratios = []
    late_occupancy = []
    for at_us, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            estimates.append(bridge._rate_estimate)  # noqa: SLF001
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
            if at_us > 70_000_000:
                late_occupancy.append(bridge.occupancy_us)
    assert all(abs(e - 0.0003) <= 0.0005 for e in estimates[1500:])
    assert all(abs(r - 0.0003) <= 0.0011 for r in ratios[1500:])
    assert abs(sum(late_occupancy) / len(late_occupancy) - 500_000) <= 60_000


def test_asrc_holds_pitch_when_arrivals_come_a_second_apart() -> None:
    """Audio arriving in one bunch per second keeps the pitch on a +300 ppm source."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=1500, max_latency_ms=3000
    )
    period_us = 20_000 / 1.0003
    events: list[tuple[float, int]] = [
        ((i * period_us + 5_000) // 1_000_000 * 1_000_000 + 1_000_000, i * 20_000)
        for i in range(6000)
    ]
    events += [(float(k * 25_000), -1) for k in range(4800)]
    ratios = []
    for at_us, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            if at_us > 30_000_000:
                ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    assert all(abs(r - 0.0003) <= 0.0011 for r in ratios)


def test_asrc_long_target_primes_without_silence() -> None:
    """A target longer than a correction window is not filled with silence while priming."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=20_000)
    for i in range(750):
        bridge.feed(_pattern(960), i * 20_000)
    assert bridge.occupancy_us <= 15_000_000


def test_asrc_fills_no_silence_after_overflow(caplog: pytest.LogCaptureFixture) -> None:
    """A consumer pause that overflowed the buffer is not followed by a silence fill."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = [(i * 20_000 + 5_000.0, i * 20_000) for i in range(6000)]
    # The consumer pauses for 2s at 45s and then resumes without catching up.
    events += [(float(k * 25_000), -1) for k in range(4800) if not 1800 <= k < 1880]
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
            if capture_us < 0:
                bridge.read(1200)
            else:
                bridge.feed(_pattern(960), capture_us)
    fills = [r.getMessage() for r in caplog.records if "under target" in r.getMessage()]
    assert all(m.endswith("filled 0 us") for m in fills)


@pytest.mark.parametrize(("delay_start_s", "delay_end_s"), [(45, 48), (41, 55)])
def test_asrc_cleared_delivery_delay_needs_no_latency_step(
    caplog: pytest.LogCaptureFixture, delay_start_s: int, delay_end_s: int
) -> None:
    """A delivery delay that clears again is neither filled nor cut afterwards."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(6000):
        produced_us = i * 20_000
        late = delay_start_s * 1_000_000 <= produced_us < delay_end_s * 1_000_000
        sent_us = produced_us + (300_000 if late else 0)
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / 1.3)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(4800)]
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
            if capture_us < 0:
                bridge.read(1200)
            else:
                bridge.feed(_pattern(960), capture_us)
    steps = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Latency held")]
    assert all(m.endswith(" 0 us") for m in steps)


def test_asrc_holds_pitch_after_a_delivery_delay_clears() -> None:
    """A delay that outlasts a correction window and then clears is not read as early audio."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(6000):
        produced_us = i * 20_000
        sent_us = produced_us + (300_000 if 35_000_000 <= produced_us < 49_000_000 else 0)
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / 1.3)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(4800)]
    ratios = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    assert all(abs(r) <= 0.0005 for r in ratios)


def test_asrc_holds_pitch_after_a_consumer_pause() -> None:
    """A consumer pause followed by back-to-back pulls leaves the pitch alone."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = [(i * 20_000 + 5_000.0, i * 20_000) for i in range(6000)]
    # The consumer pauses for 2s at 45s, then pulls what it missed at once.
    events += [(47_000_000.0 if 1800 <= k < 1880 else float(k * 25_000), -1) for k in range(4800)]
    ratios = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    assert all(abs(r) <= 0.0005 for r in ratios)


def test_asrc_catch_up_skips_no_latency_step(caplog: pytest.LogCaptureFixture) -> None:
    """A stall in a window that held a latency step leaves the cut to the catch-up."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(6000):
        produced_us = i * 20_000
        # Delivery runs 300ms late from 45s to 53s, then stalls for 2s at 64s.
        sent_us = produced_us + (300_000 if 45_000_000 <= produced_us < 53_000_000 else 0)
        if 64_000_000 <= produced_us < 66_000_000:
            sent_us = 66_000_000
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / 1.3)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(4800)]
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
            if capture_us < 0:
                bridge.read(1200)
            else:
                bridge.feed(_pattern(960), capture_us)
    messages = [r.getMessage() for r in caplog.records]
    stalled = next(i for i, m in enumerate(messages) if m.startswith("Delivery stalled"))
    caught_up = next(i for i, m in enumerate(messages) if m.startswith("Caught up"))
    assert not any(m.startswith("Latency held") for m in messages[stalled:caught_up])


@pytest.mark.parametrize(
    ("delay_us", "start_us", "end_us"),
    [
        (300_000, 12_000_000, None),
        (200_000, 0, 12_000_000),
        (60_000, 8_000_000, None),
        (300_000, 15_000_000, 25_000_000),
    ],
)
def test_asrc_early_delivery_step_is_not_drift(
    delay_us: int, start_us: int, end_us: int | None
) -> None:
    """A delivery delay that starts or clears before the rate history fills is not drift."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(4000):
        produced_us = i * 20_000
        delayed = start_us <= produced_us and (end_us is None or produced_us < end_us)
        sent_us = produced_us + (delay_us if delayed else 0)
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / 1.3)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(3200)]
    estimates = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            estimates.append(bridge._rate_estimate)  # noqa: SLF001
    assert all(abs(e) <= 0.001 for e in estimates)


@pytest.mark.parametrize(
    ("stall_us", "stall_len_us", "catch_up"),
    [(5_000_000, 450_000, 1.05), (3_000_000, 300_000, 1.02), (8_000_000, 400_000, 1.02)],
)
def test_asrc_holds_pitch_through_a_stall_in_the_first_window(
    stall_us: int, stall_len_us: int, catch_up: float
) -> None:
    """A stall before the first correction window ends counts as late audio, not surplus."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(input_format=FMT, output_format=FMT, target_latency_ms=500)
    events: list[tuple[float, int]] = []
    arrival_us = 0.0
    for i in range(4000):
        produced_us = i * 20_000
        # Delivery stalls early, then catches up a little faster than real time.
        stalled = stall_us <= produced_us < stall_us + stall_len_us
        sent_us = stall_us + stall_len_us if stalled else produced_us
        arrival_us = max(sent_us + 5_000, arrival_us + 20_000 / catch_up)
        events.append((arrival_us, produced_us))
    events += [(float(k * 25_000), -1) for k in range(3200)]
    ratios = []
    for _, capture_us in sorted(events, key=lambda e: (e[0], e[1] < 0)):
        if capture_us < 0:
            bridge.read(1200)
        else:
            bridge.feed(_pattern(960), capture_us)
            ratios.append(bridge._last_ratio_adjust)  # noqa: SLF001
    assert all(abs(r) <= 0.0005 for r in ratios)


def test_asrc_rate_estimate_skips_implausible_window() -> None:
    """A stalled or slow consumer must not corrupt the measured rate estimate."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=2000
    )
    bridge.feed(_pattern(9600), 0)  # above target, since soxr holds back a few ms
    bridge.read(480)
    ts = 200_000
    for _ in range(1100):  # a full window of supply with (almost) no consumption
        bridge.feed(_pattern(480), ts)
        ts += 10_000
    for _ in range(3100):  # consumption resumes at well under the supply rate
        bridge.feed(_pattern(480), ts)
        bridge.read(300)
        ts += 10_000
    assert bridge._rate_estimate == 0.0  # noqa: SLF001


def test_underrun_logs_once_while_starved(caplog: pytest.LogCaptureFixture) -> None:
    """Only a window's first underrun logs; the rest aggregate into the heartbeat."""
    bridge = _bridge()
    bridge.feed(_pattern(4800), 0)
    bridge.read(4800)  # drains the buffer
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        bridge.read(480)
        bridge.read(480)
    assert sum("Underrun" in r.message for r in caplog.records) == 1


def test_drift_heartbeat_reports_occupancy_over_window(caplog: pytest.LogCaptureFixture) -> None:
    """A periodic heartbeat summarises occupancy against target for evaluation."""
    bridge = _bridge(target_ms=100, max_ms=500)
    bridge.feed(_pattern(9600), 0)
    ts = 200_000
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        for _ in range(1100):  # crosses the 10s correction window
            bridge.feed(_pattern(480), ts)
            bridge.read(480)
            ts += 10_000
    assert any("occupancy over last window" in r.message for r in caplog.records)


def test_asrc_heartbeat_reports_resample_ratio(caplog: pytest.LogCaptureFixture) -> None:
    """The ASRC heartbeat surfaces the ppm the variable-rate loop is applying."""
    pytest.importorskip("soxr")
    bridge = AsrcSourceBridge(
        input_format=FMT, output_format=FMT, target_latency_ms=100, max_latency_ms=500
    )
    bridge.feed(_pattern(9600), 0)
    ts = 200_000
    with caplog.at_level(logging.DEBUG, logger="aiosendspin.audio.source_bridge"):
        for _ in range(1100):
            bridge.feed(_pattern(480), ts)
            bridge.read(480)
            ts += 10_000
    assert any("ppm" in r.message for r in caplog.records if "occupancy" in r.message)


def test_flush_preserves_resampler_tail() -> None:
    """A rate-converting bridge gains occupancy when its PyAV tail is flushed."""
    fmt_in = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    bridge = SourceBridge(
        input_format=fmt_in, output_format=FMT, target_latency_ms=5, max_latency_ms=20_000
    )
    bridge.feed(b"\x01\x02\x03\x04" * 44100, 0)
    before = bridge.occupancy_us
    bridge.flush()
    assert bridge.occupancy_us > before


def test_asrc_flush_preserves_soxr_tail() -> None:
    """An ASRC bridge gains occupancy when its PyAV and soxr tails are flushed."""
    pytest.importorskip("soxr")
    fmt_in = AudioFormat(sample_rate=44100, bit_depth=16, channels=2)
    bridge = AsrcSourceBridge(
        input_format=fmt_in, output_format=FMT, target_latency_ms=5, max_latency_ms=20_000
    )
    bridge.feed(b"\x01\x02\x03\x04" * 44100, 0)
    before = bridge.occupancy_us
    bridge.flush()
    assert bridge.occupancy_us > before
