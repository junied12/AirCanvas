"""Independent drawing engine with stroke history, undo, alpha erasing, and PNG export."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import PALETTE, ColorOption, ColorTuple, DrawingConfig


class DrawingExportError(RuntimeError):
    """Raised when saving the drawing canvas to disk fails."""


@dataclass
class Stroke:
    """Represents a single continuous drawing or erasing stroke."""

    points: list[tuple[int, int]] = field(default_factory=list)
    color_bgr: ColorTuple = (212, 188, 26)
    thickness: int = 8
    is_eraser: bool = False


class DrawingEngine:
    """Maintains a persistent BGRA drawing layer independent of camera and UI code."""

    def __init__(
        self,
        width: int,
        height: int,
        config: DrawingConfig,
        palette: tuple[ColorOption, ...] = PALETTE,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Canvas dimensions must be positive, got {width}x{height}.")

        self._config: DrawingConfig = config
        self._palette: tuple[ColorOption, ...] = palette
        self._width: int = int(width)
        self._height: int = int(height)

        default_color = self._find_color(config.default_color_name) or palette[0]
        self._color: ColorOption = default_color
        self._brush_size: int = self._clamp_brush(config.default_brush_size)
        self._eraser_size: int = self._clamp_eraser(config.default_eraser_size)

        # BGRA canvas: alpha 0 is transparent so erasing never damages the camera frame.
        self._canvas: np.ndarray = np.zeros((self._height, self._width, 4), dtype=np.uint8)
        self._history: list[Stroke] = []
        self._active_stroke: Optional[Stroke] = None
        self._last_point: Optional[tuple[float, float]] = None

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def canvas(self) -> np.ndarray:
        """Return the internal BGRA drawing layer."""
        return self._canvas

    @property
    def color(self) -> ColorOption:
        return self._color

    @property
    def brush_size(self) -> int:
        return self._brush_size

    @property
    def eraser_size(self) -> int:
        return self._eraser_size

    @property
    def history_count(self) -> int:
        return len(self._history)

    @property
    def has_content(self) -> bool:
        return bool(np.any(self._canvas[:, :, 3] > 0))

    def _find_color(self, name: str) -> Optional[ColorOption]:
        target = name.strip().lower()
        for option in self._palette:
            if option.name.lower() == target:
                return option
        return None

    def _clamp_brush(self, size: int) -> int:
        return max(self._config.min_brush_size, min(self._config.max_brush_size, int(size)))

    def _clamp_eraser(self, size: int) -> int:
        return max(self._config.min_eraser_size, min(self._config.max_eraser_size, int(size)))

    def _is_valid_point(self, point: Optional[tuple[float, float]]) -> bool:
        """Reject None, non-finite coordinates, and out-of-bounds coordinates."""
        if point is None or len(point) != 2:
            return False
        x, y = point
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        return 0 <= x < self._width and 0 <= y < self._height

    def set_color(self, color: ColorOption | str) -> ColorOption:
        """Set the active brush color by ColorOption or palette name."""
        if isinstance(color, str):
            found = self._find_color(color)
            if found is None:
                raise ValueError(f"Unknown palette color: {color!r}")
            self._color = found
        else:
            self._color = color
        self.reset_stroke()
        return self._color

    def set_brush_size(self, size: int) -> int:
        """Set brush thickness clamped within configured min/max bounds."""
        self._brush_size = self._clamp_brush(size)
        return self._brush_size

    def increase_brush_size(self) -> int:
        """Increase brush thickness by the configured step."""
        return self.set_brush_size(self._brush_size + self._config.brush_step)

    def decrease_brush_size(self) -> int:
        """Decrease brush thickness by the configured step."""
        return self.set_brush_size(self._brush_size - self._config.brush_step)

    def set_eraser_size(self, size: int) -> int:
        """Set eraser diameter clamped within configured min/max bounds."""
        self._eraser_size = self._clamp_eraser(size)
        return self._eraser_size

    def reset_stroke(self) -> None:
        """Finalize any active stroke and clear continuity so distant points never connect."""
        if self._active_stroke is not None and self._active_stroke.points:
            self._history.append(self._active_stroke)
            if len(self._history) > self._config.max_history:
                self._history = self._history[-self._config.max_history :]
        self._active_stroke = None
        self._last_point = None

    def _draw_segment(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        color_bgr: ColorTuple,
        thickness: int,
        is_eraser: bool,
    ) -> None:
        """Rasterize a single stroke segment onto the BGRA canvas."""
        bgra = (0, 0, 0, 0) if is_eraser else (color_bgr[0], color_bgr[1], color_bgr[2], 255)
        if start == end:
            cv2.circle(self._canvas, end, max(1, thickness // 2), bgra, -1, cv2.LINE_AA)
        else:
            cv2.line(self._canvas, start, end, bgra, thickness, cv2.LINE_AA)

    def _rebuild_canvas(self) -> None:
        """Redraw the entire canvas from stroke history (used after undo or resize)."""
        self._canvas.fill(0)
        for stroke in self._history:
            if not stroke.points:
                continue
            prev = stroke.points[0]
            self._draw_segment(prev, prev, stroke.color_bgr, stroke.thickness, stroke.is_eraser)
            for point in stroke.points[1:]:
                self._draw_segment(prev, point, stroke.color_bgr, stroke.thickness, stroke.is_eraser)
                prev = point

    def add_point(
        self,
        point: Optional[tuple[float, float]],
        is_eraser: bool = False,
        smooth: bool = True,
    ) -> bool:
        """Append a coordinate to the active stroke. Returns True if a mark was drawn."""
        if not self._is_valid_point(point):
            self.reset_stroke()
            return False

        assert point is not None
        raw_x, raw_y = float(point[0]), float(point[1])

        if self._last_point is not None:
            jump = math.hypot(raw_x - self._last_point[0], raw_y - self._last_point[1])
            if jump > self._config.max_jump_distance_px:
                self.reset_stroke()

        if self._active_stroke is not None and self._active_stroke.is_eraser != is_eraser:
            self.reset_stroke()

        if smooth and self._last_point is not None:
            alpha = min(1.0, max(0.05, self._config.point_smoothing_alpha))
            sx = alpha * raw_x + (1.0 - alpha) * self._last_point[0]
            sy = alpha * raw_y + (1.0 - alpha) * self._last_point[1]
        else:
            sx, sy = raw_x, raw_y

        sx = min(float(self._width - 1), max(0.0, sx))
        sy = min(float(self._height - 1), max(0.0, sy))
        pixel = (int(round(sx)), int(round(sy)))

        if self._active_stroke is None:
            self._active_stroke = Stroke(
                points=[pixel],
                color_bgr=self._color.bgr,
                thickness=self._eraser_size if is_eraser else self._brush_size,
                is_eraser=is_eraser,
            )
            self._draw_segment(
                pixel,
                pixel,
                self._active_stroke.color_bgr,
                self._active_stroke.thickness,
                is_eraser,
            )
        else:
            prev_pixel = self._active_stroke.points[-1]
            self._active_stroke.points.append(pixel)
            self._draw_segment(
                prev_pixel,
                pixel,
                self._active_stroke.color_bgr,
                self._active_stroke.thickness,
                is_eraser,
            )

        self._last_point = (sx, sy)
        return True

    def undo(self) -> bool:
        """Remove the most recent completed (or active) stroke and rebuild the canvas."""
        if self._active_stroke is not None and self._active_stroke.points:
            self._active_stroke = None
            self._last_point = None
            self._rebuild_canvas()
            return True

        if not self._history:
            return False

        self._history.pop()
        self._last_point = None
        self._rebuild_canvas()
        return True

    def clear(self) -> bool:
        """Erase the entire canvas and clear stroke history."""
        had_content = self.has_content or bool(self._history) or self._active_stroke is not None
        self._history.clear()
        self._active_stroke = None
        self._last_point = None
        self._canvas.fill(0)
        return had_content

    def resize(self, width: int, height: int) -> None:
        """Resize the canvas cleanly while preserving scaled stroke history."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Canvas dimensions must be positive, got {width}x{height}.")
        if width == self._width and height == self._height:
            return

        self.reset_stroke()
        scale_x = width / self._width
        scale_y = height / self._height
        for stroke in self._history:
            stroke.points = [
                (
                    min(width - 1, max(0, int(round(px * scale_x)))),
                    min(height - 1, max(0, int(round(py * scale_y)))),
                )
                for px, py in stroke.points
            ]
        self._width = int(width)
        self._height = int(height)
        self._canvas = np.zeros((self._height, self._width, 4), dtype=np.uint8)
        self._rebuild_canvas()

    def composite_onto(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Blend the transparent BGRA drawing layer onto a BGR camera frame."""
        if frame_bgr.shape[:2] != (self._height, self._width):
            raise ValueError(
                f"Frame shape {frame_bgr.shape[:2]} does not match canvas "
                f"shape {(self._height, self._width)}."
            )
        output = frame_bgr.copy()
        alpha = self._canvas[:, :, 3]
        mask = alpha > 0
        if np.any(mask):
            output[mask] = self._canvas[mask, :3]
        return output

    def export_image(self) -> np.ndarray:
        """Render the artwork onto a clean white BGR background."""
        white_bg = np.full((self._height, self._width, 3), 255, dtype=np.uint8)
        alpha = self._canvas[:, :, 3:4].astype(np.float32) / 255.0
        foreground = self._canvas[:, :, :3].astype(np.float32)
        composited = foreground * alpha + white_bg.astype(np.float32) * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)

    def save(
        self,
        output_dir: Optional[Path] = None,
        filename: Optional[str] = None,
    ) -> Path:
        """Save the white-background artwork as PNG and verify the file was written."""
        target_dir = Path(output_dir) if output_dir is not None else self._config.output_dir
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DrawingExportError(
                f"Failed to create output directory '{target_dir}': {exc}"
            ) from exc

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"aircanvas_{timestamp}.png"

        target_path = target_dir / filename
        artwork = self.export_image()
        ok = cv2.imwrite(str(target_path), artwork)
        if not ok or not target_path.exists() or target_path.stat().st_size == 0:
            raise DrawingExportError(f"Failed to write artwork image to '{target_path}'.")
        return target_path
