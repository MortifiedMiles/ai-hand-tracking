"""Smoothing tests on synthetic motion at 30 fps."""

from __future__ import annotations

import numpy as np

from articulate.frame import LANDMARK_COUNT, HandObservation, Handedness, LandmarkFrame
from articulate.smoothing import LandmarkSmoother

SIZE = (1280, 720)
FRAME_NS = 33_333_333
SEED = 0


def hand(x: float, y: float = 0.5, side: Handedness = "left") -> HandObservation:
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    points[:, 0], points[:, 1] = x, y
    return HandObservation(side, 1.0, points, points.copy())


def frame(seq: int, *hands: HandObservation) -> LandmarkFrame:
    return LandmarkFrame(seq, seq * FRAME_NS, seq * FRAME_NS, SIZE, False, hands)


def wrist_x(f: LandmarkFrame, index: int = 0) -> float:
    return float(f.hands[index].image[0, 0])


def test_jitter_on_a_still_hand_is_cut_to_a_third() -> None:
    noise = np.random.default_rng(SEED).normal(0, 0.012, 200)
    smooth = LandmarkSmoother()
    out = [wrist_x(smooth(frame(i, hand(0.5 + n)))) for i, n in enumerate(noise)]
    assert np.abs(np.diff(out[20:])).mean() < np.abs(np.diff(noise[20:])).mean() / 3


def test_fast_motion_lags_by_less_than_two_percent_of_the_width() -> None:
    smooth = LandmarkSmoother()
    path = [0.1 + 1.5 * i / 30 for i in range(16)]  # 1.5 image widths per second
    out = [wrist_x(smooth(frame(i, hand(x)))) for i, x in enumerate(path)]
    assert abs(path[-1] - out[-1]) < 0.02


def test_first_sight_of_a_hand_is_not_altered() -> None:
    f = LandmarkSmoother()(frame(0, hand(0.3)))
    np.testing.assert_allclose(f.hands[0].image, hand(0.3).image, atol=1e-6)


def test_a_hand_that_left_does_not_pull_on_its_return() -> None:
    smooth = LandmarkSmoother()
    smooth(frame(0, hand(0.5)))
    assert smooth(frame(1)).hands == ()
    assert np.isclose(wrist_x(smooth(frame(2, hand(0.6)))), 0.6)


def test_a_distant_hand_is_treated_as_new() -> None:
    smooth = LandmarkSmoother()
    smooth(frame(0, hand(0.2)))
    assert np.isclose(wrist_x(smooth(frame(1, hand(0.8)))), 0.8)


def test_hands_keep_their_own_history_when_order_and_labels_swap() -> None:
    smooth = LandmarkSmoother()
    smooth(frame(0, hand(0.2, side="left"), hand(0.8, side="right")))
    swapped = smooth(frame(1, hand(0.82, side="left"), hand(0.22, side="right")))
    assert 0.8 < wrist_x(swapped, 0) < 0.82
    assert 0.2 < wrist_x(swapped, 1) < 0.22


def test_everything_but_image_landmarks_is_unchanged() -> None:
    smooth = LandmarkSmoother()
    smooth(frame(0, hand(0.5)))
    raw = frame(1, hand(0.52))
    before = raw.hands[0].image.copy()
    out = smooth(raw)
    assert (out.seq, out.capture_ts_ns, out.source_size) == (1, FRAME_NS, SIZE)
    assert out.hands[0].world is raw.hands[0].world
    np.testing.assert_array_equal(raw.hands[0].image, before)
    assert not out.hands[0].image.flags.writeable
