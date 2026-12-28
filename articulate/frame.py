"""The contract every consumer reads from.

A LandmarkFrame is immutable and self-describing: it carries everything a
consumer needs to interpret its coordinates without asking the producer. That
is the whole point -- renderers, classifiers and controllers can be added
without touching capture or detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

LANDMARK_COUNT = 21
Handedness = Literal["left", "right"]


def _validate_points(points: np.ndarray, name: str) -> None:
    """Check shape and dtype, then make the array read-only.

    Freezing matters: `frozen=True` stops you rebinding the attribute but does
    nothing about the array's contents. Without this, one consumer normalizing
    in place corrupts the frame the others are reading -- an intermittent
    cross-thread bug that presents as garbage and takes a day to find.

    Note this freezes the array passed in. If the caller handed over a view of
    a larger writeable array, the base stays writeable; pass owned arrays.
    """
    if not isinstance(points, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(points).__name__}")
    if points.shape != (LANDMARK_COUNT, 3):
        raise ValueError(
            f"{name} must have shape ({LANDMARK_COUNT}, 3), got {points.shape}"
        )
    if points.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {points.dtype}")
    points.flags.writeable = False


@dataclass(frozen=True, slots=True)
class HandObservation:
    """One hand in one frame, in both spaces MediaPipe provides.

    image: (21, 3) normalized to the source image. x and y in [0, 1]; z is a
        weakly calibrated relative depth with the wrist as origin -- usable for
        ordering and occlusion hints, not for measurement.
    world: (21, 3) in metres, origin at the hand's geometric centre. Already
        translation-invariant, which is why classifiers should start here
        rather than reinventing it from the normalized coordinates.
    """

    handedness: Handedness
    handedness_score: float
    image: np.ndarray
    world: np.ndarray

    def __post_init__(self) -> None:
        if self.handedness not in ("left", "right"):
            raise ValueError(
                f"handedness must be 'left' or 'right', got {self.handedness!r}"
            )
        if not 0.0 <= self.handedness_score <= 1.0:
            raise ValueError(
                f"handedness_score must be in [0, 1], got {self.handedness_score}"
            )
        _validate_points(self.image, "image")
        _validate_points(self.world, "world")

    def __reduce__(self) -> tuple:
        """Rebuild through the constructor when unpickled.

        The default restores fields directly, and numpy does not pickle the
        read-only flag, so arrays would arrive writeable in another process.
        """
        return type(self), (
            self.handedness,
            self.handedness_score,
            self.image,
            self.world,
        )


@dataclass(frozen=True, slots=True)
class LandmarkFrame:
    """One inference result, with everything needed to interpret it.

    An empty `hands` tuple is a VALID frame, not an absence. "No hands at time
    t" is information: publishing it is what makes this a time series rather
    than a stream of events, and it is the only way a temporal consumer can
    tell "the sign ended" from "frames were dropped".
    """

    seq: int
    capture_ts_ns: int
    inference_ts_ns: int
    source_size: tuple[int, int]
    mirrored: bool
    hands: tuple[HandObservation, ...]

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError(f"seq must be non-negative, got {self.seq}")
        if not isinstance(self.hands, tuple):
            raise TypeError(
                f"hands must be a tuple so the frame is safely shareable across "
                f"threads, got {type(self.hands).__name__}"
            )
        width, height = self.source_size
        if width <= 0 or height <= 0:
            raise ValueError(f"source_size must be positive, got {self.source_size}")
        if self.inference_ts_ns < self.capture_ts_ns:
            raise ValueError(
                "inference_ts_ns precedes capture_ts_ns; both must come from the "
                "same monotonic clock (time.monotonic_ns), never the wall clock"
            )

    @property
    def latency_ns(self) -> int:
        """Capture to inference. This is the real-time budget."""
        return self.inference_ts_ns - self.capture_ts_ns

    @property
    def latency_ms(self) -> float:
        return self.latency_ns / 1_000_000

    def gap_since(self, previous: LandmarkFrame | None) -> int:
        """Frames missing between `previous` and this one; 0 means contiguous.

        Timestamps cannot answer this. A slow frame and four dropped frames
        produce similar timestamps and very different data, so a temporal
        consumer uses this to decide whether its window is still usable.
        """
        if previous is None:
            return 0
        return max(0, self.seq - previous.seq - 1)
