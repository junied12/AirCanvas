"""Unit tests for landmark gesture detection, debouncing, smoothing, and coordinate mapping."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aircanvas.config import GestureConfig, HandTrackerConfig
from aircanvas.gesture_controller import (
    GestureController,
    GestureMode,
    classify_gesture,
    detect_finger_states,
)
from aircanvas.hand_tracker import HandTracker, HandTrackerError, normalized_to_pixel


def make_hand_landmarks(
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
) -> list[tuple[float, float]]:
    """Build a synthetic 21-point normalized hand pose with controllable finger extension."""
    points = [(0.5, 0.85)] * 21  # Wrist at index 0

    def set_finger(mcp: int, pip: int, dip: int, tip: int, x: float, extended: bool) -> None:
        points[mcp] = (x, 0.62)
        points[pip] = (x, 0.50)
        if extended:
            points[dip] = (x, 0.36)
            points[tip] = (x, 0.22)
        else:
            points[dip] = (x, 0.62)
            points[tip] = (x, 0.70)

    # Thumb (ignored by classifier, still populated realistically)
    points[1], points[2], points[3], points[4] = (0.42, 0.76), (0.37, 0.68), (0.33, 0.60), (0.30, 0.54)
    set_finger(5, 6, 7, 8, 0.44, index_up)
    set_finger(9, 10, 11, 12, 0.50, middle_up)
    set_finger(13, 14, 15, 16, 0.56, ring_up)
    set_finger(17, 18, 19, 20, 0.62, pinky_up)
    return points


class TestFingerAndGestureClassification(unittest.TestCase):
    def test_draw_gesture_index_only(self) -> None:
        fingers = detect_finger_states(make_hand_landmarks(index_up=True))
        self.assertTrue(fingers.index)
        self.assertFalse(fingers.middle)
        self.assertFalse(fingers.ring)
        self.assertFalse(fingers.pinky)
        self.assertEqual(classify_gesture(fingers), GestureMode.DRAW)

    def test_eraser_gesture_open_palm(self) -> None:
        fingers = detect_finger_states(
            make_hand_landmarks(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        )
        self.assertEqual(classify_gesture(fingers), GestureMode.ERASER)

    def test_tool_selection_two_fingers(self) -> None:
        fingers = detect_finger_states(make_hand_landmarks(index_up=True, middle_up=True))
        self.assertEqual(classify_gesture(fingers), GestureMode.TOOL_SELECTION)

    def test_pause_closed_fist(self) -> None:
        fingers = detect_finger_states(make_hand_landmarks())
        self.assertEqual(classify_gesture(fingers), GestureMode.PAUSE)

    def test_ambiguous_pose_defaults_to_pause(self) -> None:
        fingers = detect_finger_states(make_hand_landmarks(pinky_up=True))
        self.assertEqual(classify_gesture(fingers), GestureMode.PAUSE)

    def test_insufficient_landmarks_raises(self) -> None:
        with self.assertRaises(ValueError):
            detect_finger_states([(0.5, 0.5)] * 10)


class TestGestureControllerDebouncingAndDwell(unittest.TestCase):
    def setUp(self) -> None:
        self.config = GestureConfig(
            debounce_frames=3,
            no_hand_reset_frames=2,
            hover_dwell_seconds=0.8,
            selection_cooldown_seconds=0.5,
        )
        self.controller = GestureController(self.config)

    def _feed(self, pose: list[tuple[float, float]], count: int, tip: tuple[int, int] = (200, 200)):
        result = None
        for _ in range(count):
            result = self.controller.update(pose, tip)
        assert result is not None
        return result

    def test_debouncing_prevents_rapid_switching(self) -> None:
        draw_pose = make_hand_landmarks(index_up=True)
        fist_pose = make_hand_landmarks()

        # First 2 frames should not yet switch from NO_HAND
        r1 = self._feed(draw_pose, 2)
        self.assertEqual(r1.mode, GestureMode.NO_HAND)

        # 3rd frame confirms DRAW
        r2 = self.controller.update(draw_pose, (200, 200))
        self.assertEqual(r2.mode, GestureMode.DRAW)
        self.assertTrue(r2.stroke_should_reset)

        # Single stray fist frame does not interrupt DRAW
        r3 = self.controller.update(fist_pose, (210, 210))
        self.assertEqual(r3.mode, GestureMode.DRAW)
        self.assertFalse(r3.stroke_should_reset)

    def test_hand_disappearance_resets_stroke(self) -> None:
        draw_pose = make_hand_landmarks(index_up=True)
        self._feed(draw_pose, 3)
        lost = self.controller.update(None, None)
        self.assertTrue(lost.stroke_should_reset)
        self.assertIsNone(lost.pointer)

        lost_again = self.controller.update(None, None)
        self.assertEqual(lost_again.mode, GestureMode.NO_HAND)

    def test_manual_eraser_override_keeps_continuous_stroke(self) -> None:
        draw_pose = make_hand_landmarks(index_up=True)
        first = None
        for _ in range(3):
            first = self.controller.update(
                draw_pose, (100, 100), manual_mode_override=GestureMode.ERASER
            )
        assert first is not None
        self.assertEqual(first.mode, GestureMode.ERASER)
        self.assertTrue(first.stroke_should_reset)

        second = self.controller.update(
            draw_pose, (112, 105), manual_mode_override=GestureMode.ERASER
        )
        self.assertEqual(second.mode, GestureMode.ERASER)
        self.assertFalse(second.stroke_should_reset)

    def test_dwell_selection_fires_once_per_hover(self) -> None:
        select_pose = make_hand_landmarks(index_up=True, middle_up=True)
        self._feed(select_pose, 3, (40, 120))

        triggered, progress = self.controller.update_hover("color:Red", now=10.0)
        self.assertIsNone(triggered)
        self.assertEqual(progress, 0.0)

        triggered, progress = self.controller.update_hover("color:Red", now=10.4)
        self.assertIsNone(triggered)
        self.assertAlmostEqual(progress, 0.5, places=2)

        triggered, progress = self.controller.update_hover("color:Red", now=10.85)
        self.assertEqual(triggered, "color:Red")
        self.assertEqual(progress, 1.0)

        # Staying on the same button must not re-fire
        triggered, _ = self.controller.update_hover("color:Red", now=12.0)
        self.assertIsNone(triggered)


class TestCoordinateAndModelValidation(unittest.TestCase):
    def test_normalized_to_pixel_clamps_to_bounds(self) -> None:
        self.assertEqual(normalized_to_pixel(-0.2, 1.5, 1280, 720), (0, 719))
        self.assertEqual(normalized_to_pixel(0.5, 0.5, 101, 201), (50, 100))

    def test_normalized_to_pixel_invalid_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            normalized_to_pixel(0.5, 0.5, 0, 720)

    def test_missing_model_raises_explicit_error(self) -> None:
        with TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "does_not_exist.task"
            with self.assertRaises(HandTrackerError) as ctx:
                HandTracker(HandTrackerConfig(model_path=missing_path))
            self.assertIn("not found", str(ctx.exception).lower())

    def test_empty_model_file_raises_explicit_error(self) -> None:
        with TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.task"
            empty_path.write_bytes(b"")
            with self.assertRaises(HandTrackerError) as ctx:
                HandTracker(HandTrackerConfig(model_path=empty_path))
            self.assertIn("empty", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
