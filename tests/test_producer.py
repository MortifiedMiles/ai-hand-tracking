"""Producer tests with a fake camera and landmarker; no hardware or model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from mediapipe.tasks.python import BaseOptions, vision

from articulate.frame import LANDMARK_COUNT, LandmarkFrame
from articulate.producer import (
    MAX_CONSECUTIVE_READ_FAILURES,
    CameraError,
    Producer,
    camera_index,
    default_camera,
    open_camera,
    open_landmarker,
)

WIDTH, HEIGHT = 64, 48
MAC = {
    "_name": "FaceTime HD Camera",
    "spcamera_model-id": "FaceTime HD Camera",
    "spcamera_unique-id": "EAB7",
}
USB = {
    "_name": "Desk Webcam",
    "spcamera_model-id": "UVC Camera VendorID_1 ProductID_2",
    "spcamera_unique-id": "0x1",
}
PHONE = {
    "_name": "Phone Camera",
    "spcamera_model-id": "iPhone17,3",
    "spcamera_unique-id": "02E5",
}


class FakeCamera:
    """Fails the first `failures` grabs, then always succeeds."""

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures

    def grab(self) -> bool:
        self.failures -= 1
        return self.failures < 0

    def retrieve(self) -> tuple[bool, np.ndarray]:
        blue = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        blue[..., 0] = 255
        return True, blue


class FakeLandmarker:
    """Returns the scripted hand counts in order."""

    def __init__(self, hand_counts: list[int]) -> None:
        self.hand_counts = iter(hand_counts)
        self.timestamps: list[int] = []
        self.pixels: list[list[int]] = []

    def detect_for_video(self, image, timestamp_ms: int) -> SimpleNamespace:
        self.timestamps.append(timestamp_ms)
        self.pixels.append(image.numpy_view()[0, 0].tolist())
        n = next(self.hand_counts)
        points = [SimpleNamespace(x=0.1, y=0.2, z=0.3)] * LANDMARK_COUNT
        return SimpleNamespace(
            handedness=[[SimpleNamespace(category_name="Left", score=0.2)]] * n,
            hand_landmarks=[points] * n,
            hand_world_landmarks=[points] * n,
        )


def produce(
    hand_counts: list[int], failures: int = 0
) -> tuple[list[LandmarkFrame], FakeLandmarker]:
    frames: list[LandmarkFrame] = []
    landmarker = FakeLandmarker(hand_counts)
    Producer(FakeCamera(failures), landmarker, frames.append).run(len(hand_counts))
    return frames, landmarker


def test_empty_frames_are_emitted_and_counted() -> None:
    frames, _ = produce([1, 0, 0, 2])
    assert [len(f.hands) for f in frames] == [1, 0, 0, 2]
    assert [f.seq for f in frames] == [0, 1, 2, 3]


def test_seq_continues_across_runs() -> None:
    frames: list[LandmarkFrame] = []
    producer = Producer(FakeCamera(), FakeLandmarker([0, 0]), frames.append)
    producer.run(1)
    producer.run(1)
    assert [f.seq for f in frames] == [0, 1]


def test_frame_describes_the_image_the_model_saw() -> None:
    frames, landmarker = produce([1])
    assert frames[0].source_size == (WIDTH, HEIGHT)
    assert frames[0].mirrored is False
    assert landmarker.pixels == [[0, 0, 255]]


def test_low_confidence_hand_is_passed_through() -> None:
    hand = produce([1])[0][0].hands[0]
    assert (hand.handedness, hand.handedness_score) == ("left", 0.2)
    assert not hand.image.flags.writeable


def test_model_timestamps_increase_when_frames_share_a_millisecond(monkeypatch) -> None:
    monkeypatch.setattr("articulate.producer.time.monotonic_ns", lambda: 5_000_000)
    _, landmarker = produce([0, 0, 0])
    assert landmarker.timestamps == [5, 6, 7]


def test_stop_from_the_callback_ends_the_run() -> None:
    frames: list[LandmarkFrame] = []

    def consume(frame: LandmarkFrame) -> None:
        frames.append(frame)
        producer.stop()

    producer = Producer(FakeCamera(), FakeLandmarker([0, 0]), consume)
    producer.run()
    assert len(frames) == 1


def test_brief_read_failures_do_not_consume_seq() -> None:
    frames, _ = produce([0, 0], failures=3)
    assert [f.seq for f in frames] == [0, 1]


def test_dead_camera_raises() -> None:
    with pytest.raises(CameraError, match="no image"):
        produce([0], failures=MAX_CONSECUTIVE_READ_FAILURES)


def test_stop_during_a_camera_stall_returns_without_error() -> None:
    class StallingCamera(FakeCamera):
        def grab(self) -> bool:
            producer.stop()
            return False

    frames: list[LandmarkFrame] = []
    producer = Producer(StallingCamera(), FakeLandmarker([0]), frames.append)
    producer.run()
    assert frames == []


def test_camera_list_changing_during_open_is_an_error(monkeypatch) -> None:
    capture = SimpleNamespace(isOpened=lambda: True, released=False)
    capture.release = lambda: setattr(capture, "released", True)
    listings = iter([[MAC], [MAC, PHONE]])
    monkeypatch.setattr(
        "articulate.producer._connected_cameras", lambda: next(listings)
    )
    monkeypatch.setattr("articulate.producer.cv2.VideoCapture", lambda *_: capture)
    with pytest.raises(CameraError, match="changed"), open_camera():
        pass
    assert capture.released


def test_camera_index_follows_unique_id_order_not_listing_order() -> None:
    assert camera_index([MAC, PHONE], MAC["_name"]) == 1
    assert camera_index([MAC], MAC["_name"]) == 0


@pytest.mark.parametrize(
    "name", ["FaceTime HD Camera", "MacBook Pro Camera", "MacBook Air Camera"]
)
def test_built_in_camera_is_preferred_whatever_its_name(name: str) -> None:
    built_in = MAC | {"_name": name, "spcamera_model-id": name}
    assert default_camera([PHONE, USB, built_in]) == name


def test_attached_camera_is_used_when_there_is_no_built_in_one() -> None:
    assert default_camera([PHONE, USB]) == USB["_name"]


@pytest.mark.parametrize("cameras", [[], [PHONE]])
def test_a_phone_is_never_chosen_by_default(cameras: list) -> None:
    with pytest.raises(CameraError, match="no built-in or attached camera"):
        default_camera(cameras)


@pytest.mark.parametrize(("name", "index"), [(None, 2), ("Phone Camera", 0)])
def test_open_camera_uses_the_default_or_the_requested_one(
    monkeypatch, name: str | None, index: int
) -> None:
    opened: list[int] = []

    def capture(camera: int, _backend: int) -> SimpleNamespace:
        opened.append(camera)
        return SimpleNamespace(isOpened=lambda: True, release=lambda: None)

    monkeypatch.setattr(
        "articulate.producer._connected_cameras", lambda: [MAC, PHONE, USB]
    )
    monkeypatch.setattr("articulate.producer.cv2.VideoCapture", capture)
    with open_camera(name):
        pass
    assert opened == [index]


def test_missing_camera_names_what_was_found() -> None:
    with pytest.raises(CameraError, match="Phone Camera"):
        camera_index([PHONE], MAC["_name"])


def test_image_is_offered_before_its_frame_with_the_same_seq() -> None:
    events: list[tuple[str, int]] = []
    Producer(
        FakeCamera(),
        FakeLandmarker([0, 0]),
        lambda frame: events.append(("frame", frame.seq)),
        on_image=lambda seq, image: events.append(("image", seq)),
    ).run(2)
    assert events == [("image", 0), ("frame", 0), ("image", 1), ("frame", 1)]


class FakeDetector:
    def __init__(self) -> None:
        self.calls: list[int] = []
        self.closed = False

    def detect_for_video(self, image, timestamp_ms: int) -> None:
        self.calls.append(timestamp_ms)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> FakeDetector:
        return self

    def __exit__(self, *_) -> None:
        self.close()


@pytest.fixture
def created(monkeypatch) -> SimpleNamespace:
    """Records the delegate of each landmarker; `fail` lists those that raise."""
    log = SimpleNamespace(delegates=[], fail=set(), detector=FakeDetector())

    def create(options):
        delegate = options.base_options.delegate
        log.delegates.append(delegate)
        if delegate in log.fail:
            raise RuntimeError("no GPU here")
        return log.detector

    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", create)
    return log


def test_landmarker_uses_the_gpu_and_is_warmed_up(created, tmp_path) -> None:
    model = tmp_path / "model"
    model.touch()
    with open_landmarker(model) as landmarker:
        assert landmarker.calls == [0]
    assert created.delegates == [BaseOptions.Delegate.GPU]
    assert created.detector.closed


def test_landmarker_falls_back_to_the_cpu(created, tmp_path, caplog) -> None:
    model = tmp_path / "model"
    model.touch()
    created.fail = {BaseOptions.Delegate.GPU}
    with open_landmarker(model):
        pass
    assert created.delegates == [BaseOptions.Delegate.GPU, BaseOptions.Delegate.CPU]
    assert "no GPU here" in caplog.text


def test_missing_model_is_named(tmp_path) -> None:
    with (
        pytest.raises(FileNotFoundError, match="nowhere"),
        open_landmarker(tmp_path / "nowhere"),
    ):
        pass
