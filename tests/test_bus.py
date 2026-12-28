"""Bus tests with a synthetic producer; no camera."""

from __future__ import annotations

import itertools
import threading
import time

import numpy as np
import pytest

from articulate.bus import BusClosed, FrameBus, LatestFrame, LatestState, RingBuffer
from articulate.frame import LANDMARK_COUNT, Handedness, HandObservation, LandmarkFrame

FLOOD_FRAMES = 5000
SLOW_CONSUMER_S = 0.005
# One frame at 30 fps: a publish slower than this would cost the camera an image.
PUBLISH_BOUND_S = 1 / 30
ALLOWED_SLOW_PUBLISHES = 5
JOIN_TIMEOUT_S = 10


def frame(seq: int, *hands: Handedness) -> LandmarkFrame:
    def points() -> np.ndarray:
        return np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)

    return LandmarkFrame(
        seq=seq,
        capture_ts_ns=seq,
        inference_ts_ns=seq,
        source_size=(64, 48),
        mirrored=False,
        hands=tuple(HandObservation(h, 1.0, points(), points()) for h in hands),
    )


def flood(bus: FrameBus, count: int = FLOOD_FRAMES) -> list[float]:
    """Publish with no pacing; return the seconds each publish took."""
    durations = []
    for seq in range(count):
        item = frame(seq)
        start = time.perf_counter()
        bus.publish(item)
        durations.append(time.perf_counter() - start)
    return durations


def test_backpressure_never_reaches_the_producer() -> None:
    bus = FrameBus()
    latest = bus.subscribe(LatestFrame())
    ring = bus.subscribe(RingBuffer(capacity=50))
    state = bus.subscribe(LatestState())
    stalled = [bus.subscribe(q) for q in (LatestFrame(), RingBuffer(50), LatestState())]
    seen: list[int] = []
    ring_seen: list[LandmarkFrame] = []
    states: list[int] = []
    skipped: list[int] = []

    def slow_latest() -> None:
        for item in latest:
            seen.append(item.seq)
            time.sleep(SLOW_CONSUMER_S)

    def slow_ring() -> None:
        for item in ring:
            ring_seen.append(item)
            time.sleep(SLOW_CONSUMER_S)

    def slow_state() -> None:
        for update in state:
            states.append(update.frame.seq)
            skipped.append(update.skipped)
            time.sleep(SLOW_CONSUMER_S)

    threads = [threading.Thread(target=t) for t in (slow_latest, slow_ring, slow_state)]
    for thread in threads:
        thread.start()
    durations = flood(bus)
    bus.close()
    for thread in threads:
        thread.join(JOIN_TIMEOUT_S)
        assert not thread.is_alive()

    # A busy machine can pause any thread, so a few slow publishes are allowed.
    # A bus that waits for its consumers is slow on nearly every one.
    assert sum(d >= PUBLISH_BOUND_S for d in durations) <= ALLOWED_SLOW_PUBLISHES
    last = FLOOD_FRAMES - 1
    for seqs in (seen, states, [f.seq for f in ring_seen]):
        assert len(seqs) < FLOOD_FRAMES, "consumer was not slow enough to test this"
        assert seqs == sorted(set(seqs))
        assert seqs[-1] == last
    # Every frame is either delivered or accounted for.
    assert len(states) + sum(skipped) == FLOOD_FRAMES
    gaps = sum(b.gap_since(a) for a, b in itertools.pairwise(ring_seen))
    assert ring_seen[0].seq + len(ring_seen) + gaps == FLOOD_FRAMES
    # Consumers that never read hold only their bound, and the newest frame.
    assert stalled[0].get(timeout=0).seq == last
    assert [f.seq for f in stalled[1]] == list(range(FLOOD_FRAMES - 50, FLOOD_FRAMES))
    assert stalled[2].get(timeout=0).skipped == last


def test_latest_returns_newest_then_waits_for_a_new_one() -> None:
    latest = LatestFrame()
    latest.put(frame(0))
    latest.put(frame(1))
    assert latest.get(timeout=0).seq == 1
    with pytest.raises(TimeoutError):
        latest.get(timeout=0.01)


def test_ring_within_capacity_is_contiguous() -> None:
    ring = RingBuffer(capacity=3)
    for seq in range(3):
        ring.put(frame(seq))
    assert [ring.get(timeout=0).seq for _ in range(3)] == [0, 1, 2]


def test_ring_overflow_is_visible_through_gap_since() -> None:
    ring = RingBuffer(capacity=2)
    ring.put(frame(0))
    before = ring.get(timeout=0)
    for seq in range(1, 6):
        ring.put(frame(seq))
    after = ring.get(timeout=0)
    assert (after.seq, after.gap_since(before)) == (4, 3)


def test_ring_rejects_zero_capacity() -> None:
    with pytest.raises(ValueError, match="capacity"):
        RingBuffer(capacity=0)


def test_state_reports_a_hand_that_vanished_and_returned_between_reads() -> None:
    state = LatestState()
    state.put(frame(0, "left", "right"))
    assert state.get(timeout=0).absent == frozenset()
    state.put(frame(1, "left"))
    state.put(frame(2, "left", "right"))
    update = state.get(timeout=0)
    assert [h.handedness for h in update.frame.hands] == ["left", "right"]
    assert (update.skipped, update.absent) == (1, frozenset({"right"}))


def test_state_resets_after_each_read() -> None:
    state = LatestState()
    state.put(frame(0))
    state.put(frame(1))
    state.get(timeout=0)
    state.put(frame(2, "left", "right"))
    update = state.get(timeout=0)
    assert (update.skipped, update.absent) == (0, frozenset())


def test_get_wakes_when_a_frame_arrives() -> None:
    latest = LatestFrame()
    timer = threading.Timer(0.05, latest.put, [frame(7)])
    timer.start()
    assert latest.get(timeout=JOIN_TIMEOUT_S).seq == 7


def test_close_wakes_a_waiting_consumer() -> None:
    bus = FrameBus()
    ring = bus.subscribe(RingBuffer(2))
    threading.Timer(0.05, bus.close).start()
    with pytest.raises(BusClosed):
        ring.get(timeout=JOIN_TIMEOUT_S)


def test_frames_queued_before_close_are_still_delivered() -> None:
    bus = FrameBus()
    ring = bus.subscribe(RingBuffer(5))
    for seq in range(3):
        bus.publish(frame(seq))
    bus.close()
    bus.publish(frame(3))
    assert [f.seq for f in ring] == [0, 1, 2]


def test_subscribing_to_a_closed_bus_ends_immediately() -> None:
    bus = FrameBus()
    bus.close()
    assert list(bus.subscribe(LatestFrame())) == []


def test_unsubscribed_consumer_ends_and_others_continue() -> None:
    bus = FrameBus()
    gone, kept = bus.subscribe(LatestFrame()), bus.subscribe(LatestFrame())
    bus.unsubscribe(gone)
    bus.publish(frame(0))
    assert list(gone) == []
    assert kept.get(timeout=0).seq == 0
