"""Smoothing tests on synthetic motion at 30 fps."""

from __future__ import annotations

import numpy as np
import pytest

from articulate.frame import LANDMARK_COUNT, Handedness, HandObservation, LandmarkFrame
from articulate.smoothing import DELAY_FRAMES, LandmarkSmoother

SIZE = (1280, 720)
FRAME_NS = 33_333_333
SEED = 0
INDEX_TIP, MIDDLE_TIP = 8, 12


def hand(x: float, y: float = 0.5, side: Handedness = "left") -> HandObservation:
    """An open hand with its wrist at (x, y) and fingers well apart."""
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    for i in range(1, LANDMARK_COUNT):
        finger, joint = divmod(i - 1, 4)
        points[i, :2] = (0.05 * (finger - 2), -0.2 - 0.05 * joint)
    points[:, :2] += (x, y)
    return HandObservation(side, 1.0, points, points.copy())


def frame(seq: int, *hands: HandObservation) -> LandmarkFrame:
    return LandmarkFrame(seq, seq * FRAME_NS, seq * FRAME_NS, SIZE, False, hands)


def smooth(*frames: tuple[HandObservation, ...]) -> list[LandmarkFrame]:
    """Smooth a whole sequence; the last frame repeats to flush the delay."""
    smoother = LandmarkSmoother()
    padded = [*frames, *[frames[-1]] * DELAY_FRAMES]
    out = [smoother(frame(i, *hands)) for i, hands in enumerate(padded)]
    assert out[:DELAY_FRAMES] == [None] * DELAY_FRAMES
    return [f for f in out if f is not None]


def wrist_x(f: LandmarkFrame, index: int = 0) -> float:
    return float(f.hands[index].image[0, 0])


def test_output_is_delayed_but_keeps_its_own_identity() -> None:
    out = smooth((hand(0.3),), (), (hand(0.3),))
    assert [(f.seq, f.capture_ts_ns, len(f.hands)) for f in out] == [
        (0, 0, 1),
        (1, FRAME_NS, 0),
        (2, 2 * FRAME_NS, 1),
    ]


def test_jitter_on_a_still_hand_is_cut_to_a_fifth() -> None:
    noise = np.random.default_rng(SEED).normal(0, 0.012, 200)
    out = [wrist_x(f) for f in smooth(*[(hand(0.5 + n),) for n in noise])]
    assert np.abs(np.diff(out[20:])).mean() < np.abs(np.diff(noise[20:])).mean() / 5


@pytest.mark.parametrize("widths_per_second", [0.3, 0.6, 1.5])
def test_moving_dots_trail_by_less_than_a_two_hundredth_of_the_width(
    widths_per_second: float,
) -> None:
    path = [0.1 + widths_per_second * i / 30 for i in range(16)]
    out = [wrist_x(f) for f in smooth(*[(hand(x),) for x in path])]
    assert abs(path[12] - out[12]) < 0.005


def test_a_one_frame_jump_is_removed() -> None:
    out = smooth(*[(hand(0.6 if i == 5 else 0.5),) for i in range(10)])
    np.testing.assert_allclose([wrist_x(f) for f in out], 0.5, atol=1e-3)


def test_overlapping_fingertips_are_steadied_more_than_clear_ones() -> None:
    noise = np.random.default_rng(SEED).normal(0, 0.005, (100, LANDMARK_COUNT))

    def jitter(overlap: bool) -> float:
        hands = []
        for n in noise:
            h = hand(0.5)
            points = h.image.copy()
            if overlap:
                points[MIDDLE_TIP] = points[INDEX_TIP]
            points[:, 0] += n.astype(np.float32)
            hands.append((HandObservation("left", 1.0, points, h.world),))
        tips = [f.hands[0].image[INDEX_TIP, 0] for f in smooth(*hands)]
        return float(np.abs(np.diff(tips[20:])).mean())

    assert jitter(overlap=True) < 0.7 * jitter(overlap=False)


def test_a_hand_that_left_does_not_pull_on_its_return() -> None:
    out = smooth((hand(0.5),), (), (hand(0.6),))
    assert np.isclose(wrist_x(out[2]), 0.6)


def test_a_distant_hand_is_treated_as_new() -> None:
    out = smooth((hand(0.2),), (hand(0.8),))
    np.testing.assert_allclose([wrist_x(f) for f in out], [0.2, 0.8], atol=1e-6)


def test_hands_keep_their_own_history_when_order_and_labels_swap() -> None:
    a, b = hand(0.2, side="left"), hand(0.8, side="right")
    swapped = hand(0.82, side="left"), hand(0.22, side="right")
    out = smooth((a, b), swapped, swapped)[1]
    assert [h.handedness for h in out.hands] == ["left", "right"]
    assert 0.8 < wrist_x(out, 0) <= 0.82
    assert 0.2 < wrist_x(out, 1) <= 0.22


def test_raw_frame_and_world_landmarks_are_untouched() -> None:
    raw = [(hand(x),) for x in (0.5, 0.52, 0.5)]
    before = [h.image.copy() for (h,) in raw]
    out = smooth(*raw)
    for (h,), old, f in zip(raw, before, out, strict=True):
        np.testing.assert_array_equal(h.image, old)
        assert f.hands[0].world is h.world
        assert not f.hands[0].image.flags.writeable
