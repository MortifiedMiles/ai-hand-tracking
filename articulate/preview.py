"""Live mirrored preview of the hand landmarks.

    python -m articulate.preview

Press Esc or q, or close the window, to quit. Capture and detection run on a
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

DEFAULT_MODEL = Path("hand_landmarker.task")
TITLE = "articulate"
QUIT_KEYS = {27, ord("q")}  # 27 is Esc
KEY_POLL_MS = 1
# How often the window stays responsive while no frames arrive.
FRAME_WAIT_S = 0.05


class Window(Protocol):
    def show(self, image: np.ndarray) -> None: ...
    def is_open(self) -> bool: ...


class PreviewWindow:
    """A resizable OpenCV window. Use it from the main thread only."""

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
        if cv2.waitKey(KEY_POLL_MS) & 0xFF in QUIT_KEYS:
            return False
        try:
            return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:  # raised on macOS once the window is gone
            return False


def run(camera: Camera, landmarker: Landmarker, window: Window) -> None:
    """Show frames until the window closes. Capture errors are re-raised."""
    bus = FrameBus()
    images = ImageBuffer()
    frames = bus.subscribe(LatestFrame())
    producer = Producer(camera, landmarker, bus.publish, on_image=images.put)
    with ThreadPoolExecutor(max_workers=1) as pool:
        capture = pool.submit(producer.run)
        capture.add_done_callback(lambda _: bus.close())
        try:
            while window.is_open():
                try:
                    frame = frames.get(timeout=FRAME_WAIT_S)
                except TimeoutError:
                    continue
                except BusClosed:
                    break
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
