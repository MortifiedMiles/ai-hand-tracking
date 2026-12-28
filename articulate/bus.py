"""Fan-out from one producer to consumers that run at their own pace.

`FrameBus.publish` never waits for a consumer. Each consumer owns a bounded
queue whose type is its drop policy:

  LatestFrame   newest frame only                      renderer
  RingBuffer    every frame, up to a bound             temporal classifier
  LatestState   newest frame plus what it missed       controller

Queue locks are held only to store or take a frame, never while a consumer
works on one, so a stalled consumer cannot hold up the producer.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Generic, TypeVar

from articulate.frame import Handedness, LandmarkFrame

T = TypeVar("T")
SIDES: frozenset[Handedness] = frozenset({"left", "right"})


class BusClosed(Exception):
    """No more frames will arrive and the queue is empty."""


class FrameQueue(ABC, Generic[T]):
    """One consumer's inbox. Iterate over it, or call `get` with a timeout."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._closed = False

    def put(self, frame: LandmarkFrame) -> None:
        """Store a frame, dropping by policy when full. Ignored once closed."""
        with self._changed:
            if not self._closed:
                self._store(frame)
                self._changed.notify()

    def get(self, timeout: float | None = None) -> T:
        """Wait for the next item.

        Raises TimeoutError after `timeout` seconds, or BusClosed once the
        queue is closed and everything stored in it has been taken.
        """
        with self._changed:
            if not self._changed.wait_for(
                lambda: self._ready() or self._closed, timeout
            ):
                raise TimeoutError(f"no frame within {timeout} s")
            if not self._ready():
                raise BusClosed
            return self._take()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def __iter__(self) -> Iterator[T]:
        while True:
            try:
                yield self.get()
            except BusClosed:
                return

    @abstractmethod
    def _store(self, frame: LandmarkFrame) -> None: ...

    @abstractmethod
    def _ready(self) -> bool: ...

    @abstractmethod
    def _take(self) -> T: ...


class RingBuffer(FrameQueue[LandmarkFrame]):
    """Every frame in order. When full, the oldest is dropped.

    Lossless only while the consumer stays within `capacity` frames of the
    producer. Past that, `LandmarkFrame.gap_since` reports what was lost.
    """

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        super().__init__()
        self._frames: deque[LandmarkFrame] = deque(maxlen=capacity)

    def _store(self, frame: LandmarkFrame) -> None:
        self._frames.append(frame)

    def _ready(self) -> bool:
        return bool(self._frames)

    def _take(self) -> LandmarkFrame:
        return self._frames.popleft()


class LatestFrame(RingBuffer):
    """Only the newest frame. Each frame is delivered at most once."""

    def __init__(self) -> None:
        super().__init__(capacity=1)


@dataclass(frozen=True, slots=True)
class StateUpdate:
    """The newest frame and a summary of every frame since the last read.

    absent: sides missing from at least one of those frames, `frame` included.
        A hand can vanish and return between two reads. A controller holding
        a drag needs to know that, and `frame` alone cannot say so.
    """

    frame: LandmarkFrame
    skipped: int
    absent: frozenset[Handedness]


class LatestState(FrameQueue[StateUpdate]):
    """The newest frame, plus what happened in the frames it replaced."""

    def __init__(self) -> None:
        super().__init__()
        self._pending: StateUpdate | None = None

    def _store(self, frame: LandmarkFrame) -> None:
        absent = SIDES - {hand.handedness for hand in frame.hands}
        skipped = 0
        if self._pending is not None:
            absent |= self._pending.absent
            skipped = self._pending.skipped + 1
        self._pending = StateUpdate(frame, skipped, absent)

    def _ready(self) -> bool:
        return self._pending is not None

    def _take(self) -> StateUpdate:
        update, self._pending = self._pending, None
        assert update is not None
        return update


Q = TypeVar("Q", bound=FrameQueue)


class FrameBus:
    """Pass `publish` to a Producer as its callback, and `close` when it ends."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queues: tuple[FrameQueue, ...] = ()
        self._closed = False

    def subscribe(self, queue: Q) -> Q:
        """Start delivering frames to `queue`, and return it."""
        with self._lock:
            if self._closed:
                queue.close()
            else:
                self._queues += (queue,)
        return queue

    def unsubscribe(self, queue: FrameQueue) -> None:
        """Stop delivering to `queue` and close it."""
        with self._lock:
            self._queues = tuple(q for q in self._queues if q is not queue)
        queue.close()

    def publish(self, frame: LandmarkFrame) -> None:
        """Offer `frame` to every consumer without waiting for any of them."""
        for queue in self._queues:
            queue.put(frame)

    def close(self) -> None:
        """End every consumer once it has taken what is already queued."""
        with self._lock:
            self._closed = True
            queues, self._queues = self._queues, ()
        for queue in queues:
            queue.close()
