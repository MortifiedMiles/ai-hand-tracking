"""Preview wiring, with the window replaced by a recorder."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from articulate import preview
from articulate.producer import CameraError

from tests.test_producer import FakeCamera, FakeLandmarker


class FakeWindow:
    """Closes itself after `close_after` images."""

    def __init__(self, close_after: int) -> None:
        self.close_after = close_after
        self.shown: list[np.ndarray] = []
        self.threads: set[int] = set()

    def show(self, image: np.ndarray) -> None:
        self.shown.append(image)
        self.threads.add(threading.get_ident())

    def is_open(self) -> bool:
        return len(self.shown) < self.close_after


class EndlessLandmarker(FakeLandmarker):
    def __init__(self) -> None:
        super().__init__([])

    def detect_for_video(self, image, timestamp_ms: int) -> SimpleNamespace:
        self.hand_counts = iter([1])
        return super().detect_for_video(image, timestamp_ms)


def test_closing_the_window_stops_capture() -> None:
    window = FakeWindow(close_after=5)
    preview.run(FakeCamera(), EndlessLandmarker(), window)
    assert len(window.shown) == 5
    assert threading.active_count() == 1


def test_window_is_only_touched_by_the_calling_thread() -> None:
    window = FakeWindow(close_after=3)
    preview.run(FakeCamera(), EndlessLandmarker(), window)
    assert window.threads == {threading.get_ident()}


def test_camera_failure_reaches_the_caller() -> None:
    with pytest.raises(CameraError, match="no image"):
        preview.run(FakeCamera(failures=10**9), EndlessLandmarker(), FakeWindow(1))
