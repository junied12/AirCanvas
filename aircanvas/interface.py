"""Modern dark-charcoal OpenCV desktop interface with mouse and dwell-gesture controls."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import ColorOption, ColorTuple, InterfaceConfig
from .gesture_controller import GestureMode

# UI theme palette (BGR order for OpenCV — cool slate charcoal).
BG_DARK: ColorTuple = (29, 24, 21)
PANEL_BG: ColorTuple = (38, 31, 27)
PANEL_ELEVATED: ColorTuple = (52, 42, 36)
BORDER_SUBTLE: ColorTuple = (74, 60, 52)
BORDER_ACTIVE: ColorTuple = (212, 188, 26)
TEXT_PRIMARY: ColorTuple = (246, 242, 238)
TEXT_MUTED: ColorTuple = (170, 156, 146)
ACCENT_CYAN: ColorTuple = (212, 188, 26)
ACCENT_GREEN: ColorTuple = (113, 204, 46)
ACCENT_AMBER: ColorTuple = (15, 196, 241)
ACCENT_RED: ColorTuple = (52, 64, 235)
ACCENT_PURPLE: ColorTuple = (182, 89, 155)


MODE_COLORS: dict[GestureMode, ColorTuple] = {
    GestureMode.DRAW: ACCENT_CYAN,
    GestureMode.ERASER: ACCENT_PURPLE,
    GestureMode.TOOL_SELECTION: ACCENT_AMBER,
    GestureMode.PAUSE: (110, 118, 134),
    GestureMode.NO_HAND: (78, 84, 98),
}


@dataclass(frozen=True)
class UIButton:
    """Clickable and gesture-hoverable toolbar control."""

    control_id: str
    kind: str  # "color" | "action"
    label: str
    rect: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    color_option: Optional[ColorOption] = None

    def contains(self, x: int, y: int) -> bool:
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass(frozen=True)
class RenderContext:
    """Per-frame state passed from the application loop to the UI renderer."""

    composited_frame: np.ndarray
    mode: GestureMode
    active_color: ColorOption
    brush_size: int
    eraser_size: int
    fps: float
    hand_count: int
    camera_status: str
    pointer_frame: Optional[tuple[int, int]]
    pointer_screen: Optional[tuple[int, int]]
    hovered_control: Optional[str]
    dwell_progress: float
    history_count: int
    manual_eraser: bool


def _draw_rounded_rect(
    img: np.ndarray,
    rect: tuple[int, int, int, int],
    color: ColorTuple,
    radius: int = 8,
    thickness: int = -1,
) -> None:
    """Draw a clean rounded rectangle using OpenCV primitives."""
    x1, y1, x2, y2 = rect
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return
    r = max(1, min(radius, w // 2, h // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in (
            (x1 + r, y1 + r),
            (x2 - r, y1 + r),
            (x1 + r, y2 - r),
            (x2 - r, y2 - r),
        ):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


class AirCanvasInterface:
    """Renders the AirCanvas desktop layout and handles toolbar hit-testing."""

    def __init__(
        self,
        config: InterfaceConfig,
        palette: tuple[ColorOption, ...],
    ) -> None:
        self._config: InterfaceConfig = config
        self._palette: tuple[ColorOption, ...] = palette
        self._width: int = config.target_width
        self._height: int = config.target_height
        self._canvas_buffer: np.ndarray = np.full(
            (self._height, self._width, 3), BG_DARK, dtype=np.uint8
        )
        self._buttons: list[UIButton] = self._build_buttons()
        self._view_rect: tuple[int, int, int, int] = self._compute_view_area()
        self._fitted_rect: tuple[int, int, int, int] = self._view_rect

        self._toast_message: str = ""
        self._toast_color: ColorTuple = ACCENT_CYAN
        self._toast_expires_at: float = 0.0

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def window_name(self) -> str:
        return self._config.window_name

    def _compute_view_area(self) -> tuple[int, int, int, int]:
        x1 = self._config.toolbar_width + 10
        y1 = self._config.header_height + 10
        x2 = self._width - 10
        y2 = self._height - self._config.footer_height - 10
        return (x1, y1, x2, y2)

    def _build_buttons(self) -> list[UIButton]:
        buttons: list[UIButton] = []
        tb_w = self._config.toolbar_width
        y_cursor = self._config.header_height + 34

        # 3x3 Color palette grid
        cols = 3
        cell_gap = 7
        margin_x = 12
        cell_size = (tb_w - margin_x * 2 - cell_gap * (cols - 1)) // cols
        for idx, color in enumerate(self._palette):
            row = idx // cols
            col = idx % cols
            x1 = margin_x + col * (cell_size + cell_gap)
            y1 = y_cursor + row * (cell_size + cell_gap)
            buttons.append(
                UIButton(
                    control_id=f"color:{color.name}",
                    kind="color",
                    label=color.name,
                    rect=(x1, y1, x1 + cell_size, y1 + cell_size),
                    color_option=color,
                )
            )

        rows = (len(self._palette) + cols - 1) // cols
        y_cursor += rows * (cell_size + cell_gap) + 34

        # Brush size [-] and [+] buttons
        btn_h = 34
        half_w = (tb_w - margin_x * 2 - 8) // 2
        buttons.append(
            UIButton("action:brush_minus", "action", "-", (margin_x, y_cursor, margin_x + half_w, y_cursor + btn_h))
        )
        buttons.append(
            UIButton(
                "action:brush_plus",
                "action",
                "+",
                (margin_x + half_w + 8, y_cursor, tb_w - margin_x, y_cursor + btn_h),
            )
        )
        y_cursor += btn_h + 98

        # Tool action buttons
        actions = (
            ("action:draw", "Draw"),
            ("action:eraser", "Eraser"),
            ("action:undo", "Undo"),
            ("action:clear", "Clear"),
            ("action:save", "Save PNG"),
        )
        action_h = 42
        action_gap = 10
        available_h = (self._height - self._config.footer_height - 16) - y_cursor
        needed_h = len(actions) * action_h + (len(actions) - 1) * action_gap
        if needed_h > available_h and available_h > 100:
            action_h = max(30, (available_h - (len(actions) - 1) * action_gap) // len(actions))

        for control_id, label in actions:
            buttons.append(
                UIButton(control_id, "action", label, (margin_x, y_cursor, tb_w - margin_x, y_cursor + action_h))
            )
            y_cursor += action_h + action_gap

        return buttons

    def show_toast(self, message: str, color: ColorTuple = ACCENT_CYAN) -> None:
        """Display a brief non-blocking status notification inside the main view."""
        self._toast_message = message
        self._toast_color = color
        self._toast_expires_at = time.monotonic() + self._config.toast_duration_seconds

    def hit_test(self, screen_x: int, screen_y: int) -> Optional[str]:
        """Return the control_id under screen coordinates (sx, sy), or None."""
        for button in self._buttons:
            if button.contains(screen_x, screen_y):
                return button.control_id
        return None

    def map_frame_to_screen_full(
        self,
        frame_point: tuple[int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int]:
        """Map a normalized camera pointer across the whole UI window for tool selection."""
        if frame_width <= 1 or frame_height <= 1:
            return (0, 0)
        sx = int(round((frame_point[0] / (frame_width - 1)) * (self._width - 1)))
        sy = int(round((frame_point[1] / (frame_height - 1)) * (self._height - 1)))
        return (
            min(self._width - 1, max(0, sx)),
            min(self._height - 1, max(0, sy)),
        )

    def map_frame_to_view(
        self,
        frame_point: tuple[int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int]:
        """Map camera frame coordinates onto the aspect-fitted viewport rectangle."""
        fx1, fy1, fx2, fy2 = self._fitted_rect
        fw = max(1, fx2 - fx1)
        fh = max(1, fy2 - fy1)
        sx = fx1 + int(round((frame_point[0] / max(1, frame_width - 1)) * fw))
        sy = fy1 + int(round((frame_point[1] / max(1, frame_height - 1)) * fh))
        return (sx, sy)

    def _fit_frame_into_view(self, frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
        vx1, vy1, vx2, vy2 = self._view_rect
        view_w = max(1, vx2 - vx1)
        view_h = max(1, vy2 - vy1)
        fh, fw = frame_bgr.shape[:2]

        scale = min(view_w / max(1, fw), view_h / max(1, fh))
        draw_w = max(1, int(round(fw * scale)))
        draw_h = max(1, int(round(fh * scale)))
        ox = vx1 + (view_w - draw_w) // 2
        oy = vy1 + (view_h - draw_h) // 2

        resized = cv2.resize(frame_bgr, (draw_w, draw_h), interpolation=cv2.INTER_LINEAR)
        self._canvas_buffer[vy1:vy2, vx1:vx2] = (14, 16, 20)
        self._canvas_buffer[oy : oy + draw_h, ox : ox + draw_w] = resized
        cv2.rectangle(
            self._canvas_buffer,
            (ox - 1, oy - 1),
            (ox + draw_w, oy + draw_h),
            BORDER_SUBTLE,
            1,
        )
        self._fitted_rect = (ox, oy, ox + draw_w, oy + draw_h)
        return self._fitted_rect

    def _render_header(self, ctx: RenderContext) -> None:
        h = self._config.header_height
        img = self._canvas_buffer
        img[0:h, 0 : self._width] = BG_DARK
        cv2.line(img, (0, h - 1), (self._width, h - 1), BORDER_SUBTLE, 1)

        # Brand mark + title
        _draw_rounded_rect(img, (16, 13, 46, 43), ACCENT_CYAN, radius=7)
        cv2.line(img, (24, 35), (38, 21), BG_DARK, 3, cv2.LINE_AA)
        cv2.circle(img, (38, 21), 2, BG_DARK, -1, cv2.LINE_AA)

        cv2.putText(img, "AirCanvas", (56, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(
            img,
            "AI Virtual Drawing Board",
            (56, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        # Center active mode badge
        mode_text = ctx.mode.value
        if ctx.manual_eraser and ctx.mode == GestureMode.DRAW:
            mode_text = "ERASER (MANUAL)"
        mode_color = ACCENT_PURPLE if (ctx.manual_eraser and ctx.mode == GestureMode.DRAW) else MODE_COLORS[ctx.mode]
        text_w, text_h = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        content_w = 10 + 10 + text_w  # dot + gap + label
        badge_w = max(172, content_w + 40)
        bx1 = (self._width - badge_w) // 2
        bx2 = bx1 + badge_w
        _draw_rounded_rect(img, (bx1, 12, bx2, 46), PANEL_ELEVATED, radius=17)
        _draw_rounded_rect(img, (bx1, 12, bx2, 46), mode_color, radius=17, thickness=1)
        group_x = bx1 + (badge_w - content_w) // 2
        cv2.circle(img, (group_x + 5, 29), 5, mode_color, -1, cv2.LINE_AA)
        cv2.putText(
            img,
            mode_text,
            (group_x + 20, 29 + text_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

        # Right status chips: Brush, Hands, FPS
        chip_y1, chip_y2 = 13, 45
        fps_text = f"FPS {ctx.fps:4.1f}"
        _draw_rounded_rect(img, (self._width - 118, chip_y1, self._width - 16, chip_y2), PANEL_ELEVATED, radius=7)
        cv2.putText(
            img,
            fps_text,
            (self._width - 104, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            ACCENT_GREEN if ctx.fps >= 20 else ACCENT_AMBER,
            1,
            cv2.LINE_AA,
        )

        hand_text = f"Hands: {ctx.hand_count}"
        _draw_rounded_rect(img, (self._width - 224, chip_y1, self._width - 128, chip_y2), PANEL_ELEVATED, radius=7)
        cv2.putText(
            img,
            hand_text,
            (self._width - 212, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            TEXT_PRIMARY if ctx.hand_count > 0 else TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )

        _draw_rounded_rect(img, (self._width - 332, chip_y1, self._width - 234, chip_y2), PANEL_ELEVATED, radius=7)
        dot_r = max(3, min(11, ctx.brush_size // 2))
        cv2.circle(img, (self._width - 314, 29), dot_r, ctx.active_color.bgr, -1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"{ctx.brush_size}px",
            (self._width - 294, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            TEXT_PRIMARY,
            1,
            cv2.LINE_AA,
        )

    def _render_toolbar(self, ctx: RenderContext) -> None:
        img = self._canvas_buffer
        tb_w = self._config.toolbar_width
        top = self._config.header_height
        bottom = self._height - self._config.footer_height
        img[top:bottom, 0:tb_w] = PANEL_BG
        cv2.line(img, (tb_w, top), (tb_w, bottom), BORDER_SUBTLE, 1)

        cv2.putText(img, "COLORS", (14, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        color_buttons = [b for b in self._buttons if b.kind == "color"]
        if color_buttons:
            brush_label_y = color_buttons[-1].rect[3] + 24
            cv2.putText(
                img,
                "BRUSH SIZE",
                (14, brush_label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

        minus_btn = next((b for b in self._buttons if b.control_id == "action:brush_minus"), None)
        if minus_btn is not None:
            preview_y = minus_btn.rect[3] + 26
            preview_r = max(2, min(19, ctx.brush_size // 2))
            cv2.circle(img, (tb_w // 2, preview_y), preview_r, ctx.active_color.bgr, -1, cv2.LINE_AA)
            cv2.circle(img, (tb_w // 2, preview_y), preview_r + 1, BORDER_SUBTLE, 1, cv2.LINE_AA)
            size_label = f"{ctx.brush_size} px"
            text_size = cv2.getTextSize(size_label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
            cv2.putText(
                img,
                size_label,
                ((tb_w - text_size[0]) // 2, preview_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                "TOOLS",
                (14, preview_y + 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                TEXT_MUTED,
                1,
                cv2.LINE_AA,
            )

        for button in self._buttons:
            x1, y1, x2, y2 = button.rect
            is_hovered = ctx.hovered_control == button.control_id

            if button.kind == "color" and button.color_option is not None:
                is_selected = button.color_option.name == ctx.active_color.name
                _draw_rounded_rect(img, button.rect, button.color_option.bgr, radius=7)
                if is_selected:
                    _draw_rounded_rect(img, (x1 - 2, y1 - 2, x2 + 2, y2 + 2), TEXT_PRIMARY, radius=9, thickness=2)
                elif is_hovered:
                    _draw_rounded_rect(img, (x1 - 2, y1 - 2, x2 + 2, y2 + 2), ACCENT_AMBER, radius=9, thickness=2)
                else:
                    _draw_rounded_rect(img, button.rect, BORDER_SUBTLE, radius=7, thickness=1)
            else:
                is_active = (
                    (button.control_id == "action:eraser" and (ctx.mode == GestureMode.ERASER or ctx.manual_eraser))
                    or (button.control_id == "action:draw" and ctx.mode == GestureMode.DRAW and not ctx.manual_eraser)
                )
                if button.control_id == "action:save":
                    bg = (52, 86, 62) if not is_hovered else (66, 114, 78)
                    border = ACCENT_GREEN
                elif button.control_id == "action:clear":
                    bg = PANEL_ELEVATED if not is_hovered else (58, 42, 48)
                    border = ACCENT_RED if is_hovered else BORDER_SUBTLE
                elif is_active:
                    bg = (56, 62, 78)
                    border = ACCENT_PURPLE if button.control_id == "action:eraser" else ACCENT_CYAN
                else:
                    bg = PANEL_ELEVATED if not is_hovered else (52, 58, 72)
                    border = ACCENT_AMBER if is_hovered else BORDER_SUBTLE

                _draw_rounded_rect(img, button.rect, bg, radius=8)
                _draw_rounded_rect(img, button.rect, border, radius=8, thickness=1 if not is_active else 2)

                # Dwell progress bar across bottom edge of hovered button
                if is_hovered and ctx.dwell_progress > 0.0:
                    fill_w = int(round((x2 - x1 - 4) * min(1.0, ctx.dwell_progress)))
                    if fill_w > 0:
                        cv2.rectangle(img, (x1 + 2, y2 - 4), (x1 + 2 + fill_w, y2 - 1), ACCENT_AMBER, -1)

                label = button.label
                if button.control_id == "action:undo" and ctx.history_count > 0:
                    label = f"Undo ({ctx.history_count})"
                text_w, text_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
                tx = x1 + ((x2 - x1) - text_w) // 2
                ty = y1 + ((y2 - y1) + text_h) // 2
                cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)

    def _render_footer(self, ctx: RenderContext) -> None:
        img = self._canvas_buffer
        y1 = self._height - self._config.footer_height
        img[y1 : self._height, 0 : self._width] = BG_DARK
        cv2.line(img, (0, y1), (self._width, y1), BORDER_SUBTLE, 1)

        shortcuts = "Q/Esc Exit  |  D Draw  |  E Eraser  |  Z Undo  |  C Clear  |  S Save  |  +/- Brush Size"
        cv2.putText(img, shortcuts, (16, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)

        status = f"{ctx.camera_status}  |  1F Draw  2F Select  Palm Erase  Fist Pause"
        text_w = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
        cv2.putText(
            img,
            status,
            (self._width - text_w - 16, y1 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            ACCENT_CYAN,
            1,
            cv2.LINE_AA,
        )

    def _render_cursors(self, ctx: RenderContext) -> None:
        img = self._canvas_buffer
        fh, fw = ctx.composited_frame.shape[:2]

        if ctx.mode == GestureMode.TOOL_SELECTION and ctx.pointer_screen is not None:
            sx, sy = ctx.pointer_screen
            cv2.circle(img, (sx, sy), 12, (20, 22, 26), 4, cv2.LINE_AA)
            cv2.circle(img, (sx, sy), 12, ACCENT_AMBER, 2, cv2.LINE_AA)
            cv2.circle(img, (sx, sy), 3, TEXT_PRIMARY, -1, cv2.LINE_AA)
            if ctx.dwell_progress > 0.0:
                end_angle = int(round(360 * min(1.0, ctx.dwell_progress)))
                cv2.ellipse(img, (sx, sy), (19, 19), -90, 0, end_angle, ACCENT_AMBER, 3, cv2.LINE_AA)
            return

        if ctx.pointer_frame is None:
            return

        px, py = self.map_frame_to_view(ctx.pointer_frame, fw, fh)
        fx1, fy1, fx2, fy2 = self._fitted_rect
        scale = (fx2 - fx1) / max(1, fw)

        if ctx.mode == GestureMode.ERASER or (ctx.manual_eraser and ctx.mode == GestureMode.DRAW):
            radius = max(8, int(round((ctx.eraser_size / 2) * scale)))
            cv2.circle(img, (px, py), radius, (20, 22, 26), 3, cv2.LINE_AA)
            cv2.circle(img, (px, py), radius, TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.circle(img, (px, py), 3, ACCENT_PURPLE, -1, cv2.LINE_AA)
        elif ctx.mode == GestureMode.DRAW:
            radius = max(4, int(round((ctx.brush_size / 2) * scale)))
            cv2.circle(img, (px, py), radius + 2, (20, 22, 26), 2, cv2.LINE_AA)
            cv2.circle(img, (px, py), radius, ctx.active_color.bgr, 2, cv2.LINE_AA)
            cv2.circle(img, (px, py), 2, TEXT_PRIMARY, -1, cv2.LINE_AA)
        elif ctx.mode == GestureMode.PAUSE:
            cv2.circle(img, (px, py), 10, (120, 128, 142), 2, cv2.LINE_AA)

    def _render_toast(self) -> None:
        if not self._toast_message or time.monotonic() >= self._toast_expires_at:
            return

        img = self._canvas_buffer
        text = self._toast_message
        tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)[0]
        box_w = tw + 44
        box_h = th + 24
        vx1, vy1, vx2, _ = self._view_rect
        x1 = vx1 + ((vx2 - vx1) - box_w) // 2
        y1 = vy1 + 16
        _draw_rounded_rect(img, (x1, y1, x1 + box_w, y1 + box_h), PANEL_ELEVATED, radius=10)
        _draw_rounded_rect(img, (x1, y1, x1 + box_w, y1 + box_h), BORDER_SUBTLE, radius=10, thickness=1)
        cv2.rectangle(img, (x1 + 10, y1 + 8), (x1 + 14, y1 + box_h - 8), self._toast_color, -1)
        cv2.putText(img, text, (x1 + 24, y1 + box_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, TEXT_PRIMARY, 1, cv2.LINE_AA)

    def render(self, ctx: RenderContext) -> np.ndarray:
        """Render the complete application UI frame and return the display buffer."""
        self._canvas_buffer.fill(0)
        self._canvas_buffer[:] = BG_DARK
        self._fit_frame_into_view(ctx.composited_frame)
        self._render_header(ctx)
        self._render_toolbar(ctx)
        self._render_footer(ctx)
        self._render_cursors(ctx)
        self._render_toast()
        return self._canvas_buffer
