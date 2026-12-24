"""Coordinate conversions. Pure geometry, no policy.

Normalized coordinates are relative to the image given to the model, which is
often not the surface being drawn on -- you downscaled for speed, or letterboxed,
or mirrored for a selfie view. Multiplying normalized x by window width and
hoping is how dots land almost-but-not-quite right.
"""

from __future__ import annotations

import numpy as np

from articulate.frame import LandmarkFrame


def to_pixel(
    points: np.ndarray,
    surface_size: tuple[int, int],
    *,
    flip_x: bool = False,
) -> np.ndarray:
    """Normalized image coordinates to pixel coordinates on `surface_size`.

    Returns (21, 2) float64. Assumes the surface shows the whole source frame;
    letterboxing or cropping needs its own offset and is not handled here.
    """
    width, height = surface_size
    if width <= 0 or height <= 0:
        raise ValueError(f"surface_size must be positive, got {surface_size}")

    xy = points[:, :2].astype(np.float64, copy=True)
    if flip_x:
        xy[:, 0] = 1.0 - xy[:, 0]
    xy[:, 0] *= width
    xy[:, 1] *= height
    return xy


def hand_to_pixel(
    frame: LandmarkFrame,
    hand_index: int,
    surface_size: tuple[int, int],
    *,
    surface_mirrored: bool,
) -> np.ndarray:
    """Pixel coordinates for one hand, reconciling the two mirror conventions.

    `frame.mirrored` describes the image the model saw. `surface_mirrored`
    describes what you are drawing on. A flip is needed exactly when they
    disagree -- stating both explicitly is what stops each consumer from
    inventing its own assumption and quietly disagreeing with the others.

    For a selfie-style preview of a mirrored capture, both are True and no
    flip occurs.
    """
    hand = frame.hands[hand_index]
    return to_pixel(
        hand.image, surface_size, flip_x=frame.mirrored != surface_mirrored
    )
