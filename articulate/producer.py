"""Webcam to LandmarkFrame. The only module that knows about MediaPipe.

Detection is synchronous (VIDEO mode), so every captured image yields exactly
one frame. MediaPipe's LIVE_STREAM mode drops images internally without saying
so and queues results without bound when the callback is slow.

The callback runs on the capture thread: a slow one lowers the frame rate.
Hand frames to a bounded queue rather than doing work in it.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from articulate.frame import HandObservation, LandmarkFrame

# Apple names the built-in camera differently across Macs.
BUILT_IN_PREFIXES = ("FaceTime", "MacBook", "iMac")
# iPhones and iPads appear as cameras through Continuity Camera.
MOBILE_MODEL_PREFIXES = ("iPhone", "iPad")
MAX_HANDS = 2
MAX_CONSECUTIVE_READ_FAILURES = 30
NS_PER_MS = 1_000_000
WARM_UP_SIZE = (1280, 720)

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """The camera could not be found, opened, or read."""


class Camera(Protocol):
    def grab(self) -> bool: ...
    def retrieve(self) -> tuple[bool, np.ndarray]: ...


class Landmarker(Protocol):
    def detect_for_video(self, image: Any, timestamp_ms: int) -> Any: ...


def default_camera(cameras: list[dict[str, str]]) -> str:
    """The name of the Mac's own camera, or else of one attached to it.

    Never an iPhone or iPad: those come and go, and would take over the preview.
    """
    names = [
        camera["_name"]
        for camera in cameras
        if not camera.get("spcamera_model-id", "").startswith(MOBILE_MODEL_PREFIXES)
    ]
    if not names:
        found = [camera["_name"] for camera in cameras]
        raise CameraError(
            f"no built-in or attached camera; found {found}. "
            "Choose one by name to use it anyway"
        )
    built_in = [name for name in names if name.startswith(BUILT_IN_PREFIXES)]
    return (built_in or names)[0]


def camera_index(cameras: list[dict[str, str]], name: str) -> int:
    """OpenCV's index for the camera called `name`.

    OpenCV cannot select by name. Its AVFoundation backend numbers devices by
    sorted unique ID, so index 0 can be an iPhone offered through Continuity
    Camera, and the numbering changes when the phone comes and goes.
    """
    ordered = sorted(cameras, key=lambda camera: camera["spcamera_unique-id"])
    names = [camera["_name"] for camera in ordered]
    if name not in names:
        raise CameraError(f"no camera named {name!r}; found {names}")
    return names.index(name)


def _connected_cameras() -> list[dict[str, str]]:
    result = subprocess.run(
        ["/usr/sbin/system_profiler", "SPCameraDataType", "-json"],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(result.stdout).get("SPCameraDataType", [])


@contextmanager
def open_camera(name: str | None = None) -> Iterator[cv2.VideoCapture]:
    """The camera called `name`, or the Mac's own camera."""
    cameras = _connected_cameras()
    name = name or default_camera(cameras)
    index = camera_index(cameras, name)
    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    try:
        # A phone connecting or leaving mid-open renumbers the cameras.
        if camera_index(_connected_cameras(), name) != index:
            raise CameraError(f"cameras changed while opening {name!r}; try again")
        if not capture.isOpened():
            raise CameraError(
                f"{name!r} did not open. Check that the app running Python is "
                "allowed in System Settings > Privacy & Security > Camera"
            )
        yield capture
    finally:
        capture.release()


@contextmanager
def open_landmarker(model_path: Path) -> Iterator[Landmarker]:
    """A hand landmarker on the GPU, or on the CPU if the GPU is unavailable."""
    from mediapipe.tasks.python import BaseOptions

    if not model_path.is_file():
        raise FileNotFoundError(f"hand landmarker model not found: {model_path}")
    try:
        opened = _create_landmarker(model_path, BaseOptions.Delegate.GPU)
    except RuntimeError as error:
        log.warning("GPU detection is unavailable, using the CPU: %s", error)
        opened = _create_landmarker(model_path, BaseOptions.Delegate.CPU)
    with opened as landmarker:
        yield landmarker


def _create_landmarker(model_path: Path, delegate: Any) -> Any:
    """Create a landmarker and run it once, so the first real frame is not slow."""
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path), delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    width, height = WARM_UP_SIZE
    try:
        landmarker.detect_for_video(
            _model_image(np.zeros((height, width, 3), dtype=np.uint8)), 0
        )
    except RuntimeError:
        landmarker.close()
        raise
    return landmarker


def _model_image(bgr: np.ndarray) -> Any:
    import mediapipe as mp

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def _points(landmarks: list[Any]) -> np.ndarray:
    return np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)


def _observations(result: Any) -> tuple[HandObservation, ...]:
    return tuple(
        HandObservation(
            handedness=categories[0].category_name.lower(),
            handedness_score=categories[0].score,
            image=_points(image),
            world=_points(world),
        )
        for categories, image, world in zip(
            result.handedness,
            result.hand_landmarks,
            result.hand_world_landmarks,
            strict=True,
        )
    )


class Producer:
    """Emits one LandmarkFrame per captured image, hands or no hands.

    `on_image`, if given, receives each frame's `seq` and unmirrored BGR image
    just before `on_frame` receives the frame. Images stay out of the frame
    itself so that consumers which only need landmarks never carry them.
    """

    def __init__(
        self,
        camera: Camera,
        landmarker: Landmarker,
        on_frame: Callable[[LandmarkFrame], None],
        on_image: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self._camera = camera
        self._landmarker = landmarker
        self._on_frame = on_frame
        self._on_image = on_image
        self._stop = threading.Event()
        self._seq = 0
        self._last_model_ts_ms = -1

    def stop(self) -> None:
        """Ask `run` to return after the current frame. Safe from any thread.

        Permanent: a stopped producer emits nothing more. Create a new one.
        """
        self._stop.set()

    def run(self, max_frames: int | None = None) -> None:
        """Capture and emit until stopped, or until `max_frames` are emitted."""
        emitted = 0
        while not self._stop.is_set() and (max_frames is None or emitted < max_frames):
            captured = self._capture()
            if captured is None:
                return
            frame = self._detect(*captured)
            if self._on_image is not None:
                self._on_image(frame.seq, captured[0])
            self._on_frame(frame)
            emitted += 1

    def _capture(self) -> tuple[np.ndarray, int] | None:
        """The next image and its timestamp, or None if stopped while waiting."""
        for _ in range(MAX_CONSECUTIVE_READ_FAILURES):
            if self._stop.is_set():
                return None
            grabbed = self._camera.grab()
            # When the image reached this process. Sensor exposure and driver
            # delay happen earlier and are not part of latency_ms.
            capture_ts_ns = time.monotonic_ns()
            if grabbed:
                ok, bgr = self._camera.retrieve()
                if ok:
                    return bgr, capture_ts_ns
        raise CameraError(
            f"camera returned no image {MAX_CONSECUTIVE_READ_FAILURES} times in a row"
        )

    def _detect(self, bgr: np.ndarray, capture_ts_ns: int) -> LandmarkFrame:
        result = self._landmarker.detect_for_video(
            _model_image(bgr), self._model_timestamp_ms(capture_ts_ns)
        )
        height, width = bgr.shape[:2]
        frame = LandmarkFrame(
            seq=self._seq,
            capture_ts_ns=capture_ts_ns,
            inference_ts_ns=time.monotonic_ns(),
            source_size=(width, height),
            mirrored=False,
            hands=_observations(result),
        )
        self._seq += 1
        return frame

    def _model_timestamp_ms(self, capture_ts_ns: int) -> int:
        """MediaPipe rejects a timestamp that does not increase, in whole ms."""
        self._last_model_ts_ms = max(
            capture_ts_ns // NS_PER_MS, self._last_model_ts_ms + 1
        )
        return self._last_model_ts_ms
