"""Headless renderer tests: known landmarks in, exact pixels out."""

from __future__ import annotations

import numpy as np
import pytest

from articulate.frame import LANDMARK_COUNT, HandObservation, LandmarkFrame
from articulate.renderer import (
    BONES,
    CONNECTIONS,
    FINGER_COLOURS,
    LANDMARK_COLOURS,
    OUTLINE_COLOUR,
    PALM_COLOUR,
    ImageBuffer,
    draw_status,
    render,
)

# Landmark i sits at column i % 7, row i // 7 of a grid. On a 700x300 surface
# that is x = 50 + 100 * column, y = 50 + 100 * row.
SURFACE = (700, 300)
COLUMNS, ROWS, CELL = 7, 3, 100


def grid_pixel(landmark: int) -> tuple[int, int]:
    return (
        CELL // 2 + CELL * (landmark % COLUMNS),
        CELL // 2 + CELL * (landmark // COLUMNS),
    )


def grid_frame(*, mirrored: bool = False, hands: int = 1) -> LandmarkFrame:
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    for i in range(LANDMARK_COUNT):
        points[i, 0] = (i % COLUMNS + 0.5) / COLUMNS
        points[i, 1] = (i // COLUMNS + 0.5) / ROWS
    hand = HandObservation("left", 1.0, points, np.zeros_like(points))
    return LandmarkFrame(0, 0, 0, (1280, 720), mirrored, (hand,) * hands)


def black(size: tuple[int, int] = SURFACE) -> np.ndarray:
    return np.zeros((size[1], size[0], 3), dtype=np.uint8)


def colour_at(image: np.ndarray, x: int, y: int) -> tuple[int, ...]:
    return tuple(int(v) for v in image[y, x])


@pytest.mark.parametrize("landmark", range(LANDMARK_COUNT))
def test_dot_lands_on_its_pixel(landmark: int) -> None:
    image = render(grid_frame(), black(), mirror=False)
    x, y = grid_pixel(landmark)
    assert colour_at(image, x, y) == LANDMARK_COLOURS[landmark]


@pytest.mark.parametrize("landmark", range(LANDMARK_COUNT))
def test_mirrored_dot_lands_on_the_opposite_side(landmark: int) -> None:
    image = render(grid_frame(), black(), mirror=True)
    x, y = grid_pixel(landmark)
    assert colour_at(image, SURFACE[0] - x, y) == LANDMARK_COLOURS[landmark]


def test_background_and_dots_mirror_together() -> None:
    camera = black()
    camera[:, :10] = 200
    image = render(grid_frame(hands=0), camera, mirror=True)
    assert colour_at(image, 695, 5) == (200, 200, 200)
    assert colour_at(image, 5, 5) == (0, 0, 0)


def test_already_mirrored_source_is_not_flipped_again() -> None:
    image = render(grid_frame(mirrored=True), black(), mirror=True)
    assert colour_at(image, *grid_pixel(4)) == LANDMARK_COLOURS[4]


def test_dots_scale_with_the_surface() -> None:
    image = render(grid_frame(), black((1400, 600)), mirror=False)
    x, y = grid_pixel(8)
    assert colour_at(image, 2 * x, 2 * y) == LANDMARK_COLOURS[8]


def test_bone_is_drawn_between_its_landmarks() -> None:
    # Every other landmark sits in a corner, so only bone 6-7 crosses the centre.
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    points[6, :2] = (0.25, 0.5)
    points[7, :2] = (0.75, 0.5)
    hand = HandObservation("left", 1.0, points, np.zeros_like(points))
    frame = LandmarkFrame(0, 0, 0, (1280, 720), False, (hand,))
    image = render(frame, black((1280, 720)), mirror=False)
    assert colour_at(image, 640, 360) == FINGER_COLOURS["index"]


def test_nothing_is_drawn_without_hands() -> None:
    assert not render(grid_frame(hands=0), black(), mirror=True).any()


def test_the_camera_image_is_not_modified() -> None:
    camera = black()
    render(grid_frame(), camera, mirror=False)
    assert not camera.any()


def test_hand_partly_outside_the_image_is_drawn_without_error() -> None:
    points = np.full((LANDMARK_COUNT, 3), -0.5, dtype=np.float32)
    points[8] = 0.5
    hand = HandObservation("left", 1.0, points, np.zeros_like(points))
    frame = LandmarkFrame(0, 0, 0, (1280, 720), False, (hand,))
    image = render(frame, black(), mirror=False)
    assert colour_at(image, 350, 150) == LANDMARK_COLOURS[8]


def test_bones_are_exactly_mediapipes_connections() -> None:
    assert len(BONES) == len(CONNECTIONS)
    assert {(start, end) for start, end, _ in BONES} == {
        (c.start, c.end) for c in CONNECTIONS
    }


def test_fingers_and_palm_have_distinct_colours() -> None:
    assert len({*FINGER_COLOURS.values(), PALM_COLOUR}) == 6
    for tip, colour in zip((4, 8, 12, 16, 20), FINGER_COLOURS.values(), strict=True):
        assert {LANDMARK_COLOURS[i] for i in range(tip - 3, tip + 1)} == {colour}


def test_image_buffer_returns_the_image_for_that_frame() -> None:
    images = ImageBuffer(capacity=2)
    for seq in range(3):
        images.put(seq, np.full((1, 1, 3), seq, dtype=np.uint8))
    assert images.get(1)[0, 0, 0] == 1
    assert images.get(2)[0, 0, 0] == 2
    assert images.get(0) is None


def dot_width(z: float) -> int:
    """Coloured pixels across the index fingertip, at depth `z`."""
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    points[8] = (0.5, 0.5, z)
    points[7] = (0.5, 0.2, 0.0)  # keeps the bone off the measured row
    hand = HandObservation("left", 1.0, points, np.zeros_like(points))
    frame = LandmarkFrame(0, 0, 0, (1280, 720), False, (hand,))
    row = render(frame, black((1280, 720)), mirror=False)[360]
    return int((row == LANDMARK_COLOURS[8]).all(axis=1).sum())


def test_closer_joints_are_drawn_larger_within_limits() -> None:
    far, level, near, extreme = (dot_width(z) for z in (0.1, 0.0, -0.1, -9.0))
    assert far < level < near < extreme < 2 * level


def test_dots_have_a_dark_outline() -> None:
    white = np.full((720, 1280, 3), 255, dtype=np.uint8)
    points = np.zeros((LANDMARK_COUNT, 3), dtype=np.float32)
    points[8, :2] = 0.5
    hand = HandObservation("left", 1.0, points, np.zeros_like(points))
    frame = LandmarkFrame(0, 0, 0, (1280, 720), False, (hand,))
    row = render(frame, white, mirror=False)[360, 640:660].tolist()
    assert list(OUTLINE_COLOUR) in row


@pytest.mark.parametrize("mirror", [True, False])
def test_each_hand_is_labelled_with_its_own_side(monkeypatch, mirror: bool) -> None:
    labels: list[str] = []
    monkeypatch.setattr(
        "articulate.renderer._draw_label",
        lambda canvas, text, wrist: labels.append(text),
    )
    render(grid_frame(), black(), mirror=mirror)
    assert labels == ["Left"]


def test_status_is_drawn_in_the_top_left_corner() -> None:
    canvas = black((1280, 720))
    draw_status(canvas, ["30 fps", "keys"])
    assert canvas[:80, :200].any()
    canvas[:80, :200] = 0
    assert not canvas.any()
