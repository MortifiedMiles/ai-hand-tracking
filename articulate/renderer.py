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


def render(frame: LandmarkFrame, image: np.ndarray, *, mirror: bool) -> np.ndarray:
    """A new BGR image: `image` with the frame's hands drawn on it.

    `image` must share the frame's own orientation (`frame.mirrored`). `mirror`
    says whether the result is a selfie view. `image` is left unmodified.
    """
    canvas = cv2.flip(image, 1) if frame.mirrored != mirror else image.copy()
    height, width = canvas.shape[:2]
    scale = height / REFERENCE_HEIGHT
    radius = max(2, round(DOT_RADIUS * scale))
    thickness = max(1, round(BONE_THICKNESS * scale))
    for index in range(len(frame.hands)):
        pixels = hand_to_pixel(frame, index, (width, height), surface_mirrored=mirror)
        points = [(round(x), round(y)) for x, y in pixels.tolist()]
        for start, end, colour in BONES:
            cv2.line(canvas, points[start], points[end], colour, thickness, cv2.LINE_AA)
        for point, colour in zip(points, LANDMARK_COLOURS, strict=True):
            cv2.circle(canvas, point, radius, colour, cv2.FILLED, cv2.LINE_AA)
    return canvas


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
