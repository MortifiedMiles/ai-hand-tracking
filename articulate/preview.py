"""Live mirrored preview of the hand landmarks.

    python -m articulate.preview

Press Esc or q in the window to quit. Capture and detection run on a
worker thread because macOS allows windows only on the main thread.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from articulate.bus import BusClosed, FrameBus, LatestFrame
from articulate.producer import (
    Camera,
    Landmarker,
    Producer,
    open_camera,
    open_landmarker,
)
from articulate.renderer import ImageBuffer, render
from articulate.smoothing import LandmarkSmoother

DEFAULT_MODEL = Path("hand_landmarker.task")
TITLE = "articulate - press Esc or q to quit"
QUIT_KEYS = {27, ord("q")}  # 27 is Esc
KEY_POLL_MS = 1
# How often the window stays responsive while no frames arrive.
FRAME_WAIT_S = 0.05


class Window(Protocol):
    def show(self, image: np.ndarray) -> None: ...
    def is_open(self) -> bool: ...


class PreviewWindow:
    """A resizable OpenCV window. Use it from the main thread only.

    OpenCV's macOS windows have no close button, and a minimized one reports
    itself as not visible, so a key press is the only way to quit.
    """

    def __init__(self) -> None:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        self._shown = False

    def show(self, image: np.ndarray) -> None:
        if not self._shown:
            cv2.resizeWindow(TITLE, image.shape[1], image.shape[0])
            self._shown = True
        cv2.imshow(TITLE, image)

    def is_open(self) -> bool:
        """Process pending window events, then report whether to keep going."""
        return cv2.waitKey(KEY_POLL_MS) & 0xFF not in QUIT_KEYS


def run(camera: Camera, landmarker: Landmarker, window: Window) -> None:
    """Show frames until the user quits. Capture errors are re-raised."""
    bus = FrameBus()
    images = ImageBuffer()
    smooth = LandmarkSmoother()
    frames = bus.subscribe(LatestFrame())
    producer = Producer(camera, landmarker, bus.publish, on_image=images.put)
    with ThreadPoolExecutor(max_workers=1) as pool:
        capture = pool.submit(producer.run)
        capture.add_done_callback(lambda _: bus.close())
        try:
            while window.is_open():
                try:
                    frame = smooth(frames.get(timeout=FRAME_WAIT_S))
                except TimeoutError:
                    continue
                except BusClosed:
                    break
                if frame is None:
                    continue
                image = images.get(frame.seq)
                if image is not None:
                    window.show(render(frame, image, mirror=True))
        finally:
            producer.stop()
    capture.result()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live hand landmark preview.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    with open_camera() as camera, open_landmarker(args.model) as landmarker:
        try:
            run(camera, landmarker, PreviewWindow())
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
