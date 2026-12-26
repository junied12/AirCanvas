"""AirCanvas application entry point integrating camera, tracking, drawing, and UI."""

from __future__ import annotations

import sys
import time
from typing import Optional

import cv2

from aircanvas.camera import CameraError, WebcamCapture
from aircanvas.config import AppConfig
from aircanvas.drawing_engine import DrawingEngine, DrawingExportError
from aircanvas.gesture_controller import GestureController, GestureMode
from aircanvas.hand_tracker import HandTracker, HandTrackerError
from aircanvas.interface import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    ACCENT_RED,
    AirCanvasInterface,
    RenderContext,
)


class AirCanvasApp:
    """Coordinates all AirCanvas subsystems within a single clean frame loop."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config: AppConfig = config or AppConfig()
        self._camera: WebcamCapture = WebcamCapture(self._config.camera)
        self._tracker: Optional[HandTracker] = None
        self._gestures: GestureController = GestureController(self._config.gesture)
        self._engine: Optional[DrawingEngine] = None
        self._ui: AirCanvasInterface = AirCanvasInterface(
            self._config.interface,
            self._config.palette,
        )
        self._manual_eraser: bool = False
        self._pending_control_action: Optional[str] = None
        self._fps: float = 0.0
        self._prev_frame_time: float = 0.0

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Handle mouse fallback clicks for all toolbar controls."""
        if event == cv2.EVENT_LBUTTONDOWN:  
            control_id = self._ui.hit_test(x, y)
            if control_id is not None:
                self._pending_control_action = control_id

    def _execute_control(self, control_id: str) -> None:
        """Execute a toolbar action triggered by mouse click or gesture hover dwell."""
        if self._engine is None:
            return

        if control_id.startswith("color:"):
            color_name = control_id.split(":", 1)[1]
            try:
                chosen = self._engine.set_color(color_name)
                self._manual_eraser = False
                self._ui.show_toast(f"Color: {chosen.name}", chosen.bgr)
            except ValueError as exc:
                self._ui.show_toast(str(exc), ACCENT_RED)
            return

        if control_id == "action:draw":
            self._manual_eraser = False
            self._engine.reset_stroke()
            self._ui.show_toast("Drawing mode active", ACCENT_CYAN)
        elif control_id == "action:eraser":
            self._manual_eraser = True
            self._engine.reset_stroke()
            self._ui.show_toast("Eraser active (index finger or open palm)", ACCENT_PURPLE)
        elif control_id == "action:brush_plus":
            size = self._engine.increase_brush_size()
            self._ui.show_toast(f"Brush size: {size} px", ACCENT_CYAN)
        elif control_id == "action:brush_minus":
            size = self._engine.decrease_brush_size()
            self._ui.show_toast(f"Brush size: {size} px", ACCENT_CYAN)
        elif control_id == "action:undo":
            if self._engine.undo():
                self._ui.show_toast("Undid last stroke", ACCENT_AMBER)
            else:
                self._ui.show_toast("Nothing to undo", ACCENT_AMBER)
        elif control_id == "action:clear":
            self._engine.clear()
            self._ui.show_toast("Canvas cleared", ACCENT_RED)
        elif control_id == "action:save":
            self._save_canvas()

    def _save_canvas(self) -> None:
        """Export current artwork as PNG and notify user."""
        if self._engine is None:
            return
        try:
            saved_path = self._engine.save()
            self._ui.show_toast(f"Saved: {saved_path.name}", ACCENT_GREEN)
            print(f"Artwork saved to: {saved_path}")
        except DrawingExportError as exc:
            self._ui.show_toast("Save failed — check console", ACCENT_RED)
            print(f"Export error: {exc}", file=sys.stderr)

    def _handle_key(self, key: int) -> bool:
        """Process keyboard shortcuts. Returns False when the app should exit."""
        if key in (ord("q"), ord("Q"), 27):  # Q or Escape
            return False
        if key in (ord("c"), ord("C")):
            self._execute_control("action:clear")
        elif key in (ord("z"), ord("Z")):
            self._execute_control("action:undo")
        elif key in (ord("s"), ord("S")):
            self._execute_control("action:save")
        elif key in (ord("e"), ord("E")):
            self._execute_control("action:eraser")
        elif key in (ord("d"), ord("D")):
            self._execute_control("action:draw")
        elif key in (ord("+"), ord("=")):
            self._execute_control("action:brush_plus")
        elif key in (ord("-"), ord("_")):
            self._execute_control("action:brush_minus")
        return True

    def _update_fps(self) -> None:
        now = time.perf_counter()
        if self._prev_frame_time > 0:
            dt = now - self._prev_frame_time
            if dt > 0:
                instant = 1.0 / dt
                self._fps = instant if self._fps == 0.0 else (0.9 * self._fps + 0.1 * instant)
        self._prev_frame_time = now

    def run(self) -> int:
        """Initialize resources once, run main loop, and always release cleanly."""
        try:
            self._tracker = HandTracker(self._config.tracker)
            width, height = self._camera.open()
            self._engine = DrawingEngine(
                width,
                height,
                self._config.drawing,
                self._config.palette,
            )

            cv2.namedWindow(self._ui.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self._ui.window_name, self._ui.width, self._ui.height)
            cv2.setMouseCallback(self._ui.window_name, self._on_mouse)

            camera_status = f"{width}x{height} LIVE"
            print(
                f"AirCanvas started ({width}x{height} via {self._camera.backend_name}). "
                "Press Q or Escape to exit."
            )

            while True:
                # Exit cleanly if the user closed the native window directly.
                if cv2.getWindowProperty(self._ui.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                try:
                    frame = self._camera.read()
                except CameraError as exc:
                    print(f"Camera error: {exc}", file=sys.stderr)
                    if "disconnected" in str(exc).lower():
                        break
                    continue

                fh, fw = frame.shape[:2]
                if fh != self._engine.height or fw != self._engine.width:
                    self._engine.resize(fw, fh)
                    camera_status = f"{fw}x{fh} LIVE"

                detections = self._tracker.detect(frame)
                primary = detections[0] if detections else None

                gesture = self._gestures.update(
                    normalized_landmarks=primary.normalized_landmarks if primary else None,
                    index_tip_pixel=primary.index_tip if primary else None,
                    manual_mode_override=GestureMode.ERASER if self._manual_eraser else None,
                )

                pointer_screen: Optional[tuple[int, int]] = None
                hovered_control: Optional[str] = None
                dwell_progress = 0.0

                if gesture.mode == GestureMode.TOOL_SELECTION and gesture.pointer is not None:
                    self._engine.reset_stroke()
                    pointer_screen = self._ui.map_frame_to_screen_full(gesture.pointer, fw, fh)
                    hovered_control = self._ui.hit_test(*pointer_screen)
                    triggered, dwell_progress = self._gestures.update_hover(hovered_control)
                    if triggered is not None:
                        self._execute_control(triggered)
                elif gesture.mode == GestureMode.DRAW and gesture.pointer is not None:
                    self._gestures.reset_hover()
                    if gesture.stroke_should_reset:
                        self._engine.reset_stroke()
                    self._engine.add_point(gesture.pointer, is_eraser=False)
                elif gesture.mode == GestureMode.ERASER and gesture.pointer is not None:
                    self._gestures.reset_hover()
                    if gesture.stroke_should_reset:
                        self._engine.reset_stroke()
                    self._engine.add_point(gesture.pointer, is_eraser=True)
                else:
                    self._gestures.reset_hover()
                    self._engine.reset_stroke()

                # Execute any mouse click queued during cv2.waitKey.
                if self._pending_control_action is not None:
                    action = self._pending_control_action
                    self._pending_control_action = None
                    self._execute_control(action)

                self._tracker.draw_landmarks(frame, detections, show_index_highlight=True)
                composited = self._engine.composite_onto(frame)
                self._update_fps()

                display = self._ui.render(
                    RenderContext(
                        composited_frame=composited,
                        mode=gesture.mode,
                        active_color=self._engine.color,
                        brush_size=self._engine.brush_size,
                        eraser_size=self._engine.eraser_size,
                        fps=self._fps,
                        hand_count=len(detections),
                        camera_status=camera_status,
                        pointer_frame=gesture.pointer,
                        pointer_screen=pointer_screen,
                        hovered_control=hovered_control,
                        dwell_progress=dwell_progress,
                        history_count=self._engine.history_count,
                        manual_eraser=self._manual_eraser,
                    )
                )

                cv2.imshow(self._ui.window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key(key):
                    break

            return 0

        except HandTrackerError as exc:
            print(f"\n[Model / Hand Tracking Error]\n{exc}", file=sys.stderr)
            return 1
        except CameraError as exc:
            print(f"\n[Camera Error]\n{exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nAirCanvas interrupted by user.")
            return 0
        except Exception as exc:
            print(f"\n[Unexpected Error]\n{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            self._camera.release()
            if self._tracker is not None:
                self._tracker.close()
            cv2.destroyAllWindows()


def main() -> int:
    """CLI entry point for AirCanvas."""
    app = AirCanvasApp()
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
