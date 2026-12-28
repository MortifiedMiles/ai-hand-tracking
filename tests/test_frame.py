"""Contract tests.

These run in milliseconds with no camera and no MediaPipe. The coordinate
tests in particular catch every transform bug this project will ever have --
they are the reason the contract is built and tested before anything consumes it.
"""

import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from articulate.frame import LANDMARK_COUNT, HandObservation, LandmarkFrame
from articulate.transform import hand_to_pixel, to_pixel


def points(fill: float = 0.5) -> np.ndarray:
    return np.full((LANDMARK_COUNT, 3), fill, dtype=np.float32)


def hand(**kwargs) -> HandObservation:
    defaults = {
        "handedness": "right",
        "handedness_score": 0.99,
        "image": points(0.5),
        "world": points(0.0),
    }
    return HandObservation(**{**defaults, **kwargs})


def frame(**kwargs) -> LandmarkFrame:
    defaults = {
        "seq": 0,
        "capture_ts_ns": 1_000,
        "inference_ts_ns": 21_000,
        "source_size": (640, 480),
        "mirrored": True,
        "hands": (hand(),),
    }
    return LandmarkFrame(**{**defaults, **kwargs})


class TestCoordinateTransform:
    def test_centre_maps_to_centre(self) -> None:
        px = to_pixel(points(0.5), (640, 480))
        assert px[0] == pytest.approx([320.0, 240.0])

    def test_origin_maps_to_origin(self) -> None:
        px = to_pixel(points(0.0), (640, 480))
        assert px[0] == pytest.approx([0.0, 0.0])

    def test_far_corner_maps_to_far_corner(self) -> None:
        px = to_pixel(points(1.0), (640, 480))
        assert px[0] == pytest.approx([640.0, 480.0])

    def test_flip_x_mirrors_about_the_centre(self) -> None:
        px = to_pixel(points(0.25), (800, 600), flip_x=True)
        assert px[0] == pytest.approx([600.0, 150.0])

    def test_surface_may_differ_from_source(self) -> None:
        """Normalized coords scale to the surface, not the source image."""
        px = to_pixel(points(0.5), (1920, 1080))
        assert px[0] == pytest.approx([960.0, 540.0])

    def test_z_is_dropped(self) -> None:
        assert to_pixel(points(0.5), (640, 480)).shape == (LANDMARK_COUNT, 2)

    def test_rejects_zero_surface(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            to_pixel(points(0.5), (0, 480))


class TestMirrorReconciliation:
    def test_matching_conventions_do_not_flip(self) -> None:
        """Selfie preview of a mirrored capture: no flip."""
        f = frame(mirrored=True, hands=(hand(image=points(0.25)),))
        px = hand_to_pixel(f, 0, (800, 600), surface_mirrored=True)
        assert px[0][0] == pytest.approx(200.0)

    def test_disagreeing_conventions_flip(self) -> None:
        f = frame(mirrored=True, hands=(hand(image=points(0.25)),))
        px = hand_to_pixel(f, 0, (800, 600), surface_mirrored=False)
        assert px[0][0] == pytest.approx(600.0)

    def test_neither_mirrored_does_not_flip(self) -> None:
        f = frame(mirrored=False, hands=(hand(image=points(0.25)),))
        px = hand_to_pixel(f, 0, (800, 600), surface_mirrored=False)
        assert px[0][0] == pytest.approx(200.0)


class TestFrameValidity:
    def test_empty_hands_is_valid(self) -> None:
        """'No hands at time t' is information, not an error."""
        f = frame(hands=())
        assert f.hands == ()
        assert f.seq == 0

    def test_hands_must_be_a_tuple(self) -> None:
        with pytest.raises(TypeError, match="tuple"):
            frame(hands=[hand()])

    def test_rejects_inverted_timestamps(self) -> None:
        with pytest.raises(ValueError, match="monotonic"):
            frame(capture_ts_ns=5_000, inference_ts_ns=1_000)

    def test_rejects_negative_seq(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            frame(seq=-1)

    def test_rejects_zero_source_size(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            frame(source_size=(640, 0))


class TestImmutability:
    def test_landmark_arrays_are_read_only(self) -> None:
        """Without this, one consumer's in-place work corrupts the others."""
        h = hand()
        with pytest.raises(ValueError):
            h.image[0, 0] = 1.0

    def test_cannot_rebind_fields(self) -> None:
        f = frame()
        with pytest.raises(FrozenInstanceError):
            f.seq = 5


class TestObservationValidation:
    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match=r"shape \(21, 3\)"):
            hand(image=np.zeros((20, 3), dtype=np.float32))

    def test_rejects_wrong_dtype(self) -> None:
        with pytest.raises(ValueError, match="float32"):
            hand(image=np.zeros((LANDMARK_COUNT, 3), dtype=np.float64))

    def test_rejects_non_array(self) -> None:
        with pytest.raises(TypeError, match="numpy array"):
            hand(image=[[0.0, 0.0, 0.0]] * LANDMARK_COUNT)

    def test_rejects_unknown_handedness(self) -> None:
        with pytest.raises(ValueError, match=r"left.*right"):
            hand(handedness="ambidextrous")

    def test_rejects_score_out_of_range(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            hand(handedness_score=1.5)


class TestLatencyAndGaps:
    def test_latency(self) -> None:
        f = frame(capture_ts_ns=1_000_000, inference_ts_ns=22_000_000)
        assert f.latency_ns == 21_000_000
        assert f.latency_ms == pytest.approx(21.0)

    def test_contiguous_frames_have_no_gap(self) -> None:
        assert frame(seq=8).gap_since(frame(seq=7)) == 0

    def test_dropped_frames_are_counted(self) -> None:
        assert frame(seq=12).gap_since(frame(seq=7)) == 4

    def test_first_frame_has_no_gap(self) -> None:
        assert frame(seq=0).gap_since(None) == 0

    def test_out_of_order_does_not_report_negative(self) -> None:
        assert frame(seq=3).gap_since(frame(seq=9)) == 0


class TestSerialization:
    def test_pickled_frame_keeps_its_values(self) -> None:
        original = frame(hands=(hand(),))
        copy = pickle.loads(pickle.dumps(original))
        assert (copy.seq, copy.source_size) == (original.seq, original.source_size)
        assert copy.hands[0].handedness == original.hands[0].handedness
        np.testing.assert_array_equal(copy.hands[0].image, original.hands[0].image)

    def test_pickled_landmarks_stay_read_only(self) -> None:
        copy = pickle.loads(pickle.dumps(frame(hands=(hand(),))))
        for points in (copy.hands[0].image, copy.hands[0].world):
            with pytest.raises(ValueError, match="read-only"):
                points[0, 0] = 1.0
