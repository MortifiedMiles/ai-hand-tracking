"""Draw a LandmarkFrame over its camera image. No window, no camera."""

from __future__ import annotations

import threading
from collections import deque

import cv2
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarksConnections as Hand

from articulate.frame import LANDMARK_COUNT, LandmarkFrame
from articulate.transform import hand_to_pixel

Colour = tuple[int, int, int]  # BGR

CONNECTIONS = Hand.HAND_CONNECTIONS
PALM_COLOUR: Colour = (200, 200, 200)
FINGER_COLOURS: dict[str, Colour] = {
    "thumb": (60, 76, 231),
    "index": (18, 156, 243),
    "middle": (113, 204, 46),
    "ring": (219, 152, 52),
    "pinky": (182, 89, 155),
}
_FINGER_CONNECTIONS = {
    "thumb": Hand.HAND_THUMB_CONNECTIONS,
    "index": Hand.HAND_INDEX_FINGER_CONNECTIONS,
    "middle": Hand.HAND_MIDDLE_FINGER_CONNECTIONS,
    "ring": Hand.HAND_RING_FINGER_CONNECTIONS,
    "pinky": Hand.HAND_PINKY_FINGER_CONNECTIONS,
}
_BONE_COLOURS = {
    (c.start, c.end): FINGER_COLOURS[finger]
    for finger, connections in _FINGER_CONNECTIONS.items()
    for c in connections
}
BONES: list[tuple[int, int, Colour]] = [
    (c.start, c.end, _BONE_COLOURS.get((c.start, c.end), PALM_COLOUR))
    for c in CONNECTIONS
]
_FINGER_LANDMARKS = {
    landmark: colour for bone, colour in _BONE_COLOURS.items() for landmark in bone
}
LANDMARK_COLOURS: list[Colour] = [
    _FINGER_LANDMARKS.get(i, PALM_COLOUR) for i in range(LANDMARK_COUNT)
]

# Sizes at REFERENCE_HEIGHT; scaled with the surface so dots stay readable.
REFERENCE_HEIGHT = 720
DOT_RADIUS = 7
BONE_THICKNESS = 3
OUTLINE = 2
OUTLINE_COLOUR: Colour = (30, 30, 30)

# Dots grow as a joint comes closer than the wrist. z is roughly in image
# widths and negative towards the camera; it orders joints but measures nothing.
DEPTH_GAIN = 3.0
DEPTH_SCALE_RANGE = (0.7, 1.6)

TEXT_COLOUR: Colour = (255, 255, 255)
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.6
LINE_HEIGHT = 26
TEXT_MARGIN = 14
WRIST = 0


def render(frame: LandmarkFrame, image: np.ndarray, *, mirror: bool) -> np.ndarray:
    """A new BGR image: `image` with the frame's hands drawn on it.

    `image` must share the frame's own orientation (`frame.mirrored`). `mirror`
    says whether the result is a selfie view. `image` is left unmodified.
    """
    canvas = cv2.flip(image, 1) if frame.mirrored != mirror else image.copy()
    height, width = canvas.shape[:2]
    for index, hand in enumerate(frame.hands):
        pixels = hand_to_pixel(frame, index, (width, height), surface_mirrored=mirror)
        points = [(round(x), round(y)) for x, y in pixels.tolist()]
        _draw_label(canvas, hand.handedness.capitalize(), points[WRIST])
        _draw_hand(canvas, points, _dot_radii(hand.image[:, 2], height))
    return canvas


def draw_status(canvas: np.ndarray, lines: list[str]) -> None:
    """Write lines of text in the top left corner of `canvas`, in place."""
    scale = _scale(canvas)
    for row, line in enumerate(lines, start=1):
        origin = round(TEXT_MARGIN * scale), round(row * LINE_HEIGHT * scale)
        _draw_text(canvas, line, origin)


def _scale(canvas: np.ndarray) -> float:
    return canvas.shape[0] / REFERENCE_HEIGHT


def _dot_radii(depths: np.ndarray, height: int) -> list[int]:
    growth = np.clip(1.0 - DEPTH_GAIN * depths, *DEPTH_SCALE_RANGE)
    radii = growth * DOT_RADIUS * height / REFERENCE_HEIGHT
    return [max(2, round(r)) for r in radii.tolist()]


def _draw_hand(
    canvas: np.ndarray, points: list[tuple[int, int]], radii: list[int]
) -> None:
    """Outlines first, so no outline covers a colour of the same hand."""
    scale = _scale(canvas)
    thickness = max(1, round(BONE_THICKNESS * scale))
    outline = max(1, round(OUTLINE * scale))
    for extra, override in ((outline, OUTLINE_COLOUR), (0, None)):
        for start, end, colour in BONES:
            cv2.line(
                canvas,
                points[start],
                points[end],
                override or colour,
                thickness + 2 * extra,
                cv2.LINE_AA,
            )
        for point, radius, colour in zip(points, radii, LANDMARK_COLOURS, strict=True):
            cv2.circle(
                canvas,
                point,
                radius + extra,
                override or colour,
                cv2.FILLED,
                cv2.LINE_AA,
            )


def _draw_label(canvas: np.ndarray, text: str, wrist: tuple[int, int]) -> None:
    """Centre `text` just below the wrist."""
    scale = _scale(canvas)
    (width, _), _ = cv2.getTextSize(text, TEXT_FONT, TEXT_SCALE * scale, 1)
    x, y = wrist
    _draw_text(canvas, text, (x - width // 2, y + round(1.3 * LINE_HEIGHT * scale)))


def _draw_text(canvas: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    scale = _scale(canvas)
    thickness = max(1, round(scale))
    outline = thickness + 2 * max(1, round(OUTLINE * scale))
    for colour, width in ((OUTLINE_COLOUR, outline), (TEXT_COLOUR, thickness)):
        cv2.putText(
            canvas,
            text,
            origin,
            TEXT_FONT,
            TEXT_SCALE * scale,
            colour,
            width,
            cv2.LINE_AA,
        )


class ImageBuffer:
    """The last few camera images, looked up by frame `seq`.

    Landmarks are drawn only on the image they came from; on a newer one the
    dots would trail a moving hand.
    """

    def __init__(self, capacity: int = 8) -> None:
        self._lock = threading.Lock()
        self._images: deque[tuple[int, np.ndarray]] = deque(maxlen=capacity)

    def put(self, seq: int, image: np.ndarray) -> None:
        with self._lock:
            self._images.append((seq, image))

    def get(self, seq: int) -> np.ndarray | None:
        with self._lock:
            return next((image for s, image in self._images if s == seq), None)
