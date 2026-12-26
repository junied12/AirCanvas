"""Unit tests for DrawingEngine strokes, bounds, erasing, undo, clear, and PNG export."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from aircanvas.config import DrawingConfig
from aircanvas.drawing_engine import DrawingEngine


class TestDrawingEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DrawingConfig(
            default_brush_size=8,
            min_brush_size=2,
            max_brush_size=40,
            default_eraser_size=30,
            max_history=5,
            max_jump_distance_px=150.0,
        )
        self.engine = DrawingEngine(320, 240, self.config)

    def test_brush_thickness_boundaries(self) -> None:
        self.assertEqual(self.engine.set_brush_size(0), 2)
        self.assertEqual(self.engine.set_brush_size(999), 40)
        self.assertEqual(self.engine.set_brush_size(12), 12)
        self.assertEqual(self.engine.increase_brush_size(), 14)
        self.assertEqual(self.engine.decrease_brush_size(), 12)

    def test_line_creation_and_color_accuracy(self) -> None:
        red = self.engine.set_color("Red")
        self.assertTrue(self.engine.add_point((20, 40), smooth=False))
        self.assertTrue(self.engine.add_point((80, 40), smooth=False))
        self.engine.reset_stroke()

        self.assertTrue(self.engine.has_content)
        self.assertEqual(self.engine.history_count, 1)
        pixel = self.engine.canvas[40, 50]
        self.assertEqual(int(pixel[3]), 255)
        self.assertEqual((int(pixel[0]), int(pixel[1]), int(pixel[2])), red.bgr)

    def test_invalid_coordinates_are_rejected(self) -> None:
        self.assertFalse(self.engine.add_point(None))
        self.assertFalse(self.engine.add_point((-10, 20)))
        self.assertFalse(self.engine.add_point((400, 20)))
        self.assertFalse(self.engine.add_point((float("nan"), 20)))
        self.assertFalse(self.engine.add_point((20, float("inf"))))
        self.assertFalse(self.engine.has_content)

    def test_jump_breaks_stroke_continuity(self) -> None:
        self.engine.add_point((10, 10), smooth=False)
        self.engine.add_point((250, 200), smooth=False)
        self.engine.reset_stroke()

        self.assertEqual(self.engine.history_count, 2)
        # Midpoint between (10,10) and (250,200) must remain empty
        self.assertEqual(int(self.engine.canvas[105, 130, 3]), 0)

    def test_eraser_clears_under_cursor_without_damaging_background(self) -> None:
        self.engine.set_color("Blue")
        self.engine.add_point((50, 100), smooth=False)
        self.engine.add_point((150, 100), smooth=False)
        self.engine.reset_stroke()

        # Erase directly over midpoint
        self.engine.add_point((100, 100), is_eraser=True, smooth=False)
        self.engine.reset_stroke()
        self.assertEqual(int(self.engine.canvas[100, 100, 3]), 0)

        # Camera background remains intact where erased
        bg = np.full((240, 320, 3), (45, 90, 135), dtype=np.uint8)
        composited = self.engine.composite_onto(bg)
        self.assertEqual(tuple(int(c) for c in composited[100, 100]), (45, 90, 135))

    def test_undo_and_clear(self) -> None:
        self.engine.add_point((30, 30), smooth=False)
        self.engine.add_point((90, 30), smooth=False)
        self.engine.reset_stroke()

        self.engine.add_point((30, 90), smooth=False)
        self.engine.add_point((90, 90), smooth=False)
        self.engine.reset_stroke()
        self.assertEqual(self.engine.history_count, 2)

        self.assertTrue(self.engine.undo())
        self.assertEqual(self.engine.history_count, 1)
        self.assertEqual(int(self.engine.canvas[90, 60, 3]), 0)
        self.assertEqual(int(self.engine.canvas[30, 60, 3]), 255)

        self.assertTrue(self.engine.clear())
        self.assertFalse(self.engine.has_content)
        self.assertEqual(self.engine.history_count, 0)
        self.assertFalse(self.engine.undo())

    def test_history_respects_max_limit(self) -> None:
        for idx in range(8):
            self.engine.add_point((20 + idx * 15, 50), smooth=False)
            self.engine.reset_stroke()
        self.assertEqual(self.engine.history_count, 5)

    def test_png_export_has_white_background_and_exact_dimensions(self) -> None:
        self.engine.set_color("Green")
        self.engine.add_point((40, 120), smooth=False)
        self.engine.add_point((120, 120), smooth=False)
        self.engine.reset_stroke()

        with TemporaryDirectory() as tmpdir:
            saved_path = self.engine.save(output_dir=Path(tmpdir))
            self.assertTrue(saved_path.exists())
            self.assertRegex(saved_path.name, r"^aircanvas_\d{8}_\d{6}\.png$")

            loaded = cv2.imread(str(saved_path))
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.shape, (240, 320, 3))
            # Untouched corner must be pure white
            self.assertEqual(tuple(int(c) for c in loaded[0, 0]), (255, 255, 255))
            # Drawn line center must be green (not white)
            self.assertNotEqual(tuple(int(c) for c in loaded[120, 80]), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
