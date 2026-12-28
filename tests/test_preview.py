"""Preview wiring, with the window replaced by a recorder."""

from __future__ import annotations

import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from articulate import preview
from articulate.bus import FrameBus, RingBuffer
from articulate.producer import CameraError
from articulate.renderer import ImageBuffer
from articulate.smoothing import DELAY_FRAMES
from tests.test_bus import frame
from tests.test_producer import HEIGHT, WIDTH, FakeCamera, FakeLandmarker


class FakeWindow:
    """Presses q after `close_after` images."""

    def __init__(self, close_after: int) -> None:
        self.close_after = close_after
        self.shown: list[np.ndarray] = []
        self.threads: set[int] = set()

    def show(self, image: np.ndarray) -> None:
        self.shown.append(image)
        self.threads.add(threading.get_ident())

    def read_key(self) -> str:
        return "q" if len(self.shown) >= self.close_after else ""


class EndlessLandmarker(FakeLandmarker):
    def __init__(self) -> None:
        super().__init__([])

    def detect_for_video(self, image, timestamp_ms: int) -> SimpleNamespace:
        self.hand_counts = iter([1])
        return super().detect_for_video(image, timestamp_ms)


def test_quitting_stops_capture() -> None:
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


def test_a_stalled_consumer_does_not_degrade_the_preview() -> None:
    bus = FrameBus()
    stalled = bus.subscribe(RingBuffer(capacity=5))
    window = FakeWindow(close_after=50)
    preview.run(FakeCamera(), EndlessLandmarker(), window, bus)
    assert len(window.shown) == 50
    assert len(list(stalled)) == 5


def feed(view: preview.Preview, images: ImageBuffer, seqs: range) -> list[int | None]:
    """Offer frames in order; return the seq drawn for each, None if nothing."""
    drawn: list[int | None] = []
    for seq in seqs:
        # A flat grey image whose level is its seq identifies what was drawn.
        images.put(seq, np.full((HEIGHT, WIDTH, 3), seq, dtype=np.uint8))
        canvas = view.draw(frame(seq))
        drawn.append(None if canvas is None else int(canvas[0, 0, 0]))
    return drawn


def test_smoothing_key_switches_the_delay_off_and_on() -> None:
    images = ImageBuffer()
    view = preview.Preview(images)
    view.press("i")
    assert DELAY_FRAMES == 2
    assert feed(view, images, range(0, 4)) == [None, None, 0, 1]
    view.press("s")
    assert feed(view, images, range(4, 6)) == [4, 5]
    view.press("s")
    assert feed(view, images, range(6, 9)) == [None, None, 6]


def test_info_key_hides_and_shows_the_status_line() -> None:
    images = ImageBuffer()
    view = preview.Preview(images)
    view.press("s")

    def is_blank(seq: int) -> bool:
        images.put(seq, np.zeros((720, 1280, 3), dtype=np.uint8))
        canvas = view.draw(frame(seq))
        assert canvas is not None
        return not canvas.any()

    assert not is_blank(0)
    view.press("i")
    assert is_blank(1)
    view.press("i")
    assert not is_blank(2)


def test_frames_per_second() -> None:
    assert preview.frames_per_second(deque()) == 0
    assert preview.frames_per_second(deque([5])) == 0
    assert preview.frames_per_second(deque([0, 10**8, 2 * 10**8])) == pytest.approx(10)


def test_missing_model_explains_how_to_get_it(monkeypatch, capsys, tmp_path) -> None:
    monkeypatch.setattr("sys.argv", ["preview", "--model", str(tmp_path / "none")])
    with pytest.raises(SystemExit):
        preview.main()
    assert f"curl -fLO {preview.MODEL_URL}" in capsys.readouterr().err
