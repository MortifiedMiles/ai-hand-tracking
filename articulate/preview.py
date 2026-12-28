"""Live mirrored preview of the hand landmarks.

    python -m articulate.preview

Keys, with the window in front:
    i         show or hide the status line
    s         turn smoothing on or off
    Esc or q  quit

Capture and detection run on a worker thread because macOS allows windows only
on the main thread.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from articulate.bus import BusClosed, FrameBus, LatestFrame
from articulate.frame import LandmarkFrame
from articulate.producer import (
    Camera,
    CameraError,
    Landmarker,
    Producer,
    open_camera,
    open_landmarker,
)
from articulate.renderer import ImageBuffer, draw_status, render
from articulate.smoothing import LandmarkSmoother

DEFAULT_MODEL = Path("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
TITLE = "articulate - press Esc or q to quit"
INFO_KEY, SMOOTHING_KEY = "i", "s"
QUIT_KEYS = {"\x1b", "q"}  # \x1b is Esc
KEY_HELP = "i: hide this   s: smoothing   Esc: quit"
KEY_POLL_MS = 1
NO_KEY = 0xFF
# How often the window stays responsive while no frames arrive.
FRAME_WAIT_S = 0.05
FPS_WINDOW = 30
NS_PER_S, NS_PER_MS = 1_000_000_000, 1_000_000


class Window(Protocol):
    def show(self, image: np.ndarray) -> None: ...

    def read_key(self) -> str:
        """Process window events; return the pressed key, or "" if none."""
        ...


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

    def read_key(self) -> str:
        code = cv2.waitKey(KEY_POLL_MS) & 0xFF
        return "" if code == NO_KEY else chr(code)


class Preview:
    """What to draw for each frame, given the keys pressed so far."""

    def __init__(self, images: ImageBuffer) -> None:
        self._images = images
        self._smoother: LandmarkSmoother | None = LandmarkSmoother()
        self._show_info = True
        self._shown_ts_ns: deque[int] = deque(maxlen=FPS_WINDOW)

    def press(self, key: str) -> None:
        if key == INFO_KEY:
            self._show_info = not self._show_info
        elif key == SMOOTHING_KEY:
            self._smoother = None if self._smoother else LandmarkSmoother()

    def draw(self, newest: LandmarkFrame) -> np.ndarray | None:
        """The next picture, or None if there is nothing to show yet."""
        frame = self._smoother(newest) if self._smoother else newest
        image = None if frame is None else self._images.get(frame.seq)
        if frame is None or image is None:
            return None
        canvas = render(frame, image, mirror=True)
        self._shown_ts_ns.append(frame.capture_ts_ns)
        if self._show_info:
            draw_status(canvas, [self._status(frame), KEY_HELP])
        return canvas

    def _status(self, frame: LandmarkFrame) -> str:
        delay_ms = (time.monotonic_ns() - frame.capture_ts_ns) / NS_PER_MS
        return (
            f"{frames_per_second(self._shown_ts_ns):.0f} fps   "
            f"detection {frame.latency_ms:.0f} ms   "
            f"total delay {delay_ms:.0f} ms   "
            f"smoothing {'on' if self._smoother else 'off'}"
        )


def frames_per_second(timestamps_ns: deque[int]) -> float:
    if len(timestamps_ns) < 2 or timestamps_ns[-1] <= timestamps_ns[0]:
        return 0.0
    elapsed_s = (timestamps_ns[-1] - timestamps_ns[0]) / NS_PER_S
    return (len(timestamps_ns) - 1) / elapsed_s


def run(
    camera: Camera,
    landmarker: Landmarker,
    window: Window,
    bus: FrameBus | None = None,
) -> None:
    """Show frames until the user quits. Capture errors are re-raised.

    Pass a `bus` to feed other consumers from the same camera. It is closed
    when the preview ends.
    """
    bus = bus or FrameBus()
    images = ImageBuffer()
    preview = Preview(images)
    frames = bus.subscribe(LatestFrame())
    producer = Producer(camera, landmarker, bus.publish, on_image=images.put)
    with ThreadPoolExecutor(max_workers=1) as pool:
        capture = pool.submit(producer.run)
        capture.add_done_callback(lambda _: bus.close())
        try:
            while (key := window.read_key()) not in QUIT_KEYS:
                preview.press(key)
                try:
                    canvas = preview.draw(frames.get(timeout=FRAME_WAIT_S))
                except TimeoutError:
                    continue
                except BusClosed:
                    break
                if canvas is not None:
                    window.show(canvas)
        finally:
            producer.stop()
    capture.result()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live hand landmark preview.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--camera", metavar="NAME", help="camera to use instead of the Mac's own"
    )
    args = parser.parse_args()
    logging.basicConfig(format="%(levelname)s: %(message)s")
    if not args.model.is_file():
        parser.error(
            f"no model at {args.model}. Download it with:\n  curl -fLO {MODEL_URL}"
        )
    try:
        with (
            open_landmarker(args.model) as landmarker,
            open_camera(args.camera) as camera,
        ):
            run(camera, landmarker, PreviewWindow())
    except CameraError as error:
        parser.exit(1, f"Camera problem: {error}\n")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
