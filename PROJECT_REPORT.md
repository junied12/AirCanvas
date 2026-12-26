# AirCanvas — College Mini Project Report

## 1. Title
**AirCanvas: AI Virtual Air Drawing Board Using Python, OpenCV and MediaPipe**

## 2. Abstract
AirCanvas is a real-time, touchless virtual drawing desktop application developed in Python using OpenCV and Google's MediaPipe Tasks Hand Landmarker API. Using a standard webcam and CPU-based inference, the system extracts 21 hand landmarks per frame, classifies intuitive hand gestures with temporal debouncing, and allows users to draw, erase, pick colors, resize brushes, undo strokes, clear the canvas, and save clean white-background PNG artwork without any external drawing hardware.

## 3. Problem Statement
Conventional digital drawing requires dedicated hardware such as a mouse, graphic tablet, or capacitive touchscreen. These devices limit natural mid-air interaction, require physical contact, and add cost. There is a need for an accessible, reliable, and low-resource software solution that enables expressive virtual drawing using only a standard laptop webcam.

## 4. Objectives
1. Implement real-time single-hand tracking on CPU using the modern MediaPipe Tasks API.
2. Recognize four core gestures (Draw, Eraser, Tool Selection, Pause) reliably with debouncing and smoothing.
3. Build a modular drawing engine supporting 9 colors, adjustable brush thickness (2–40 px), alpha erasing, bounded undo history, clear, and PNG export.
4. Provide a clean, dark-slate desktop interface with hover/dwell gesture controls, mouse clicks, and keyboard shortcuts.
5. Verify core logic through automated `unittest` suites and clean resource lifecycle management.

## 5. System Architecture

```text
Webcam (DirectShow 1280x720)
        │
        ▼
WebcamCapture (aircanvas/camera.py)
        │  mirrored BGR frame
        ▼
HandTracker (aircanvas/hand_tracker.py)
        │  21 normalized & clamped pixel landmarks (VIDEO mode, CPU)
        ▼
GestureController (aircanvas/gesture_controller.py)
        │  debounced mode + smoothed index pointer + dwell timer
        ▼
DrawingEngine (aircanvas/drawing_engine.py)
        │  persistent BGRA layer + stroke history + PNG export
        ▼
AirCanvasInterface (aircanvas/interface.py)
        │  header, 3x3 palette, brush controls, tools, footer, toast
        ▼
Desktop Window (cv2.imshow) + Mouse / Keyboard Input (main.py)
```

## 6. Module Responsibilities

| Module | Responsibility |
|---|---|
| `aircanvas/config.py` | Centralized dataclasses for camera, tracker, gesture, drawing, UI, and RGB/BGR palette definitions. |
| `aircanvas/camera.py` | Opens a single webcam stream with Windows backend fallback, resolution negotiation, mirroring, error handling, and clean release. |
| `aircanvas/hand_tracker.py` | Loads the official `hand_landmarker.task` bundle once in `VIDEO` mode (CPU delegate), manages monotonic timestamps, extracts 21 landmarks, and renders optional skeleton overlays. |
| `aircanvas/gesture_controller.py` | Computes wrist-relative finger extension states, classifies gestures, debounces state transitions, smooths pointer motion, and manages hover-dwell selection. |
| `aircanvas/drawing_engine.py` | Maintains a transparent BGRA NumPy canvas, validates coordinates, breaks unintended jumps, stores bounded `Stroke` history, supports undo/clear/alpha erase, and exports white-background PNGs. |
| `aircanvas/interface.py` | Renders the 1280×800 dark-slate OpenCV desktop interface, handles hit-testing, maps frame/screen coordinates, draws cursors and dwell rings, and displays feedback toasts. |
| `main.py` | Orchestrates initialization, main loop, keyboard shortcuts, mouse callbacks, error reporting, and guaranteed cleanup. |

## 7. Key Algorithms & Engineering Choices
- **Modern MediaPipe Tasks API:** Uses `mediapipe.tasks.python.vision.HandLandmarker` (no deprecated `mp.solutions.hands`) with the official float16 Full model.
- **Rotation-Tolerant Finger Detection:** Compares Euclidean distances from wrist (`0`) to tip (`8, 12, 16, 20`) against PIP (`6, 10, 14, 18`) and MCP (`5, 9, 13, 17`) joints instead of fragile raw Y-axis comparisons.
- **Debouncing & Continuity Safety:** Requires consecutive matching gesture frames before switching modes and immediately resets the active stroke on mode transitions, hand loss, or sudden coordinate jumps (`> 200 px`).
- **BGRA Layer Design:** Storing artwork with an explicit alpha channel keeps camera pixels completely separate from ink, allows exact erasing of any color (including black), supports accurate undo via stroke replay, and composites seamlessly onto pure white for PNG export.
- **Single OpenCV Package:** Uses `opencv-contrib-python==4.13.0.92` exclusively to satisfy `mediapipe==1.5.0` without duplicate `cv2` installations.

## 8. Testing Summary
- **Environment Check:** Python 3.14.11 (64-bit) isolated `.venv`, `pip check` passed with zero broken requirements.
- **Syntax Check:** `python -m compileall main.py aircanvas tests` passed cleanly.
- **Automated Unit Tests (`unittest`):** 22 tests covering finger extension, gesture classification, debouncing, manual eraser continuity, dwell selection deduplication, coordinate clamping, missing/empty model handling, brush bounds, stroke colors, invalid coordinates, jump protection, alpha erasing, undo, clear, history cap, and white-background PNG export.
- **Hardware Smoke Tests:** Verified live `1280x720` webcam capture via DirectShow (`CAP_DSHOW`) and real `HandLandmarker` initialization/inference on the official model bundle.
- **Manual Demo Checklist:** Live hand detection, index drawing, open-palm erasing, two-finger toolbar selection, fist pause, color switching, brush resizing, undo, clear, and save PNG.

## 9. Limitations & Future Scope
- Currently tracks one hand at a time; future work can add multi-hand or two-hand pinch-to-zoom support.
- Performance and tracking reliability depend on ambient lighting and webcam quality.
- Future enhancements could add geometric shape tools (line, rectangle, circle), text stamping, and customizable canvas backgrounds.

## 10. Conclusion
AirCanvas demonstrates how classical computer vision (OpenCV + NumPy) and modern on-device deep learning (MediaPipe Tasks Hand Landmarker) can be combined in a clean, modular, thoroughly tested Python application suitable for live academic demonstration and evaluation.
