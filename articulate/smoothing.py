"""Steady the landmarks for display, with little lag on a moving hand.

This is a consumer-side choice. The producer publishes what the model reported,
so a classifier can still work from the raw values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from articulate.frame import HandObservation, LandmarkFrame

NS_PER_S = 1_000_000_000

# One Euro filter settings. Speeds are in image heights per second.
# Lower MIN_CUTOFF_HZ steadies a still hand more; higher SPEED_GAIN lags less.
MIN_CUTOFF_HZ = 1.0
SPEED_GAIN = 8.0
SPEED_CUTOFF_HZ = 1.0

# A wrist further than this from every known hand, in image heights, is a new
# hand. Blending it with an old one would draw a hand sliding between the two.
MAX_WRIST_JUMP = 0.25
WRIST = 0


@dataclass
class _Track:
    position: np.ndarray
    velocity: np.ndarray
    ts_ns: int


def _blend(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
    """Weight of the new sample in a low-pass filter with this cutoff."""
    ratio = 2 * math.pi * cutoff_hz * dt
    return ratio / (ratio + 1)


class LandmarkSmoother:
    """One Euro filter (Casiez et al., 2012) over each hand's image landmarks.

    Hands are matched between frames by wrist position, because the left/right
    label can flip and the order can change when the model is unsure. World
    landmarks and labels pass through unchanged. Use one instance per consumer.
    """

    def __init__(self) -> None:
        self._tracks: list[_Track] = []

    def __call__(self, frame: LandmarkFrame) -> LandmarkFrame:
        width, height = frame.source_size
        scale = np.array([width / height, 1.0, width / height])
        available, self._tracks = self._tracks, []
        hands = []
        for hand in frame.hands:
            measured = hand.image * scale
            track = self._advance(
                _take_nearest(available, measured[WRIST]), measured, frame.capture_ts_ns
            )
            self._tracks.append(track)
            hands.append(_with_image(hand, track.position / scale))
        return replace(frame, hands=tuple(hands))

    @staticmethod
    def _advance(track: _Track | None, measured: np.ndarray, ts_ns: int) -> _Track:
        if track is None or ts_ns <= track.ts_ns:
            return _Track(measured, np.zeros_like(measured), ts_ns)
        dt = (ts_ns - track.ts_ns) / NS_PER_S
        velocity = track.velocity + _blend(SPEED_CUTOFF_HZ, dt) * (
            (measured - track.position) / dt - track.velocity
        )
        speed = np.linalg.norm(velocity[:, :2], axis=1, keepdims=True)
        weight = _blend(MIN_CUTOFF_HZ + SPEED_GAIN * speed, dt)
        position = track.position + weight * (measured - track.position)
        return _Track(position, velocity, ts_ns)


def _take_nearest(tracks: list[_Track], wrist: np.ndarray) -> _Track | None:
    def distance(track: _Track) -> float:
        return float(np.linalg.norm(track.position[WRIST, :2] - wrist[:2]))

    nearest = min(tracks, key=distance, default=None)
    if nearest is None or distance(nearest) > MAX_WRIST_JUMP:
        return None
    tracks[:] = [track for track in tracks if track is not nearest]
    return nearest


def _with_image(hand: HandObservation, image: np.ndarray) -> HandObservation:
    return replace(hand, image=image.astype(np.float32))
