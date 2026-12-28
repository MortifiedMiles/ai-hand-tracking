"""Steady the landmarks for display.

This is a consumer-side choice. The producer publishes what the model reported,
so a classifier can still work from the raw values.

The output runs DELAY_FRAMES behind the input. Seeing what a finger does next is
what separates a one-frame jump from real motion, so the delay buys a steadier
hand and also less trailing. Draw each frame on its own camera image and the
delay shows only as a slightly later picture, never as dots behind the hand.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from articulate.frame import LANDMARK_COUNT, HandObservation, LandmarkFrame

NS_PER_S = 1_000_000_000
DELAY_FRAMES = 2

# One Euro filter settings. Speeds are in image heights per second.
# Lower MIN_CUTOFF_HZ steadies a still hand more; higher SPEED_GAIN trails less.
MIN_CUTOFF_HZ = 1.0
SPEED_GAIN = 8.0
SPEED_CUTOFF_HZ = 1.0

# The model shakes most where fingers overlap. Joints closer than OVERLAP_RANGE
# palm lengths to another finger are smoothed harder, down to this share of
# the usual cutoff.
OVERLAP_RANGE = 0.25
OVERLAP_CUTOFF_SHARE = 0.4

# A wrist further than this from every known hand, in image heights, is a new
# hand. Blending it with an old one would draw a hand sliding between the two.
MAX_WRIST_JUMP = 0.25

WRIST, MIDDLE_KNUCKLE = 0, 9
FINGER_OF = np.array([-1] + [finger for finger in range(5) for _ in range(4)])
DIFFERENT_FINGERS = (
    (FINGER_OF[:, None] != FINGER_OF) & (FINGER_OF[:, None] >= 0) & (FINGER_OF >= 0)
)


@dataclass
class _State:
    position: np.ndarray
    velocity: np.ndarray
    cutoff_hz: np.ndarray


@dataclass(eq=False)
class _Sample:
    """One hand in one frame, linked to the same hand in adjacent frames."""

    ts_ns: int
    measured: np.ndarray
    previous: _Sample | None = None
    next: _Sample | None = None
    state: _State | None = None


class LandmarkSmoother:
    """Median and One Euro filter (Casiez et al., 2012) on image landmarks.

    Hands are matched between frames by wrist position, because the left/right
    label can flip and the order can change when the model is unsure. World
    landmarks and labels pass through unchanged. Use one instance per consumer.
    """

    def __init__(self) -> None:
        self._pending: deque[tuple[LandmarkFrame, list[_Sample]]] = deque()

    def __call__(self, frame: LandmarkFrame) -> LandmarkFrame | None:
        """Take the newest frame; return the smoothed one from DELAY_FRAMES ago.

        Returns None until that many frames have been seen.
        """
        available = list(self._pending[-1][1]) if self._pending else []
        samples = []
        for hand in frame.hands:
            sample = _Sample(frame.capture_ts_ns, hand.image * _scale(frame))
            sample.previous = _take_nearest(available, sample)
            if sample.previous is not None:
                sample.previous.next = sample
            samples.append(sample)
        self._pending.append((frame, samples))
        if len(self._pending) <= DELAY_FRAMES:
            return None
        ready, ready_samples = self._pending.popleft()
        return replace(
            ready,
            hands=tuple(
                _with_image(hand, _smoothed(sample) / _scale(ready))
                for hand, sample in zip(ready.hands, ready_samples, strict=True)
            ),
        )


def _scale(frame: LandmarkFrame) -> np.ndarray:
    """Normalized coordinates to image heights, so distances are not skewed."""
    width, height = frame.source_size
    return np.array([width / height, 1.0, width / height])


def _with_image(hand: HandObservation, image: np.ndarray) -> HandObservation:
    return replace(hand, image=image.astype(np.float32))


def _take_nearest(samples: list[_Sample], new: _Sample) -> _Sample | None:
    def distance(sample: _Sample) -> float:
        return math.dist(sample.measured[WRIST, :2], new.measured[WRIST, :2])

    nearest = min(samples, key=distance, default=None)
    if (
        nearest is None
        or distance(nearest) > MAX_WRIST_JUMP
        or new.ts_ns <= nearest.ts_ns
    ):
        return None
    samples.remove(nearest)
    return nearest


def _smoothed(sample: _Sample) -> np.ndarray:
    """The filtered position, corrected by where the hand went next."""
    state = _filter(sample)
    if sample.next is None:
        return state.position
    ahead = _filter(sample.next).position
    dt = (sample.next.ts_ns - sample.ts_ns) / NS_PER_S
    return ahead + _blend(state.cutoff_hz, dt) * (state.position - ahead)


def _filter(sample: _Sample) -> _State:
    if sample.state is None:
        sample.state = _advance(sample)
        sample.previous = None  # no longer needed; lets old samples be freed
    return sample.state


def _advance(sample: _Sample) -> _State:
    trust = _overlap_trust(sample.measured)
    previous = sample.previous
    if previous is None:
        position = sample.measured
        return _State(position, np.zeros_like(position), MIN_CUTOFF_HZ * trust)
    old = _filter(previous)
    target = _median_with_neighbours(previous, sample)
    dt = (sample.ts_ns - previous.ts_ns) / NS_PER_S
    velocity = old.velocity + _blend(SPEED_CUTOFF_HZ, dt) * (
        (target - old.position) / dt - old.velocity
    )
    speed = np.linalg.norm(velocity[:, :2], axis=1, keepdims=True)
    cutoff_hz = (MIN_CUTOFF_HZ + SPEED_GAIN * speed) * trust
    position = old.position + _blend(cutoff_hz, dt) * (target - old.position)
    return _State(position, velocity, cutoff_hz)


def _median_with_neighbours(previous: _Sample, sample: _Sample) -> np.ndarray:
    """Removes a jump that lasts a single frame."""
    if sample.next is None:
        return sample.measured
    return np.median(
        [previous.measured, sample.measured, sample.next.measured], axis=0
    )


def _overlap_trust(points: np.ndarray) -> np.ndarray:
    """Per joint, 1 when clear of other fingers, less when close to one."""
    xy = points[:, :2]
    distances = np.linalg.norm(xy[:, None] - xy, axis=2)
    nearest = np.where(DIFFERENT_FINGERS, distances, np.inf).min(axis=1)
    palm = max(math.dist(xy[WRIST], xy[MIDDLE_KNUCKLE]), np.finfo(float).eps)
    trust = np.clip(nearest / (palm * OVERLAP_RANGE), OVERLAP_CUTOFF_SHARE, 1.0)
    return trust.reshape(LANDMARK_COUNT, 1)


def _blend(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Weight of the new sample in a low-pass filter with this cutoff."""
    ratio = 2 * math.pi * cutoff_hz * dt
    return ratio / (ratio + 1)
