# AirCanvas — AI Virtual Air Drawing Board

A local, CPU-first desktop computer-vision application built with **Python**, **OpenCV**, and the modern **MediaPipe Tasks Hand Landmarker API**. Draw, erase, switch colors, adjust brush thickness, undo, clear, and export clean PNG artwork directly in the air using your webcam.

---

## Problem Statement

Traditional digital drawing relies on physical peripherals such as a mouse, stylus, or touch screen. AirCanvas provides a touchless, affordable alternative using only a standard laptop or USB webcam and real-time hand landmark tracking.

## Project Objectives

- Track a single hand accurately in real time on CPU using the MediaPipe Tasks API.
- Recognize intuitive hand gestures with debouncing and smoothing to prevent accidental strokes.
- Maintain a persistent, transparent drawing layer with full stroke history, undo, alpha erasing, and clean white-background PNG export.
- Present a polished dark-slate desktop interface supporting both hover/dwell gesture selection and mouse/keyboard fallbacks.

## Technologies Used

- **Python 3.14.11 (64-bit)** (compatible with Python 3.9–3.14)
- **MediaPipe Tasks API (`mediapipe==1.5.0`)** — `HandLandmarker` in `VIDEO` mode (CPU delegate)
- **OpenCV (`opencv-contrib-python==4.13.0.92`)** — single OpenCV package providing webcam capture, drawing primitives, UI rendering, and PNG export
- **NumPy (`numpy==2.5.5`)** — efficient BGRA canvas compositing and image operations
- **unittest** — built-in Python unit testing framework

> **Note on OpenCV packaging:** `mediapipe==1.5.0` requires `opencv-contrib-python` directly. Using `opencv-contrib-python==4.13.0.92` alone avoids installing two conflicting OpenCV variants (`opencv-python` and `opencv-contrib-python`) into the same `cv2` namespace.

---

## System Requirements

- Windows 10 or Windows 11 (64-bit)
- Built-in or USB webcam
- Python 3.9–3.14 (64-bit); tested on Python 3.14.11
- Visual C++ Redistributable (x64)
- No dedicated GPU required (runs on CPU)

## Project Structure

```text
AirCanvas/
├── main.py                  # Application entry point and frame loop
├── requirements.txt         # Fully pinned resolved dependencies
├── README.md                # User and technical documentation
├── PROJECT_REPORT.md        # College mini project report material
├── .gitignore
├── aircanvas/
│   ├── __init__.py
│   ├── config.py            # Typed configuration, palette, thresholds, paths
│   ├── camera.py            # Safe webcam capture and error handling
│   ├── hand_tracker.py      # MediaPipe Tasks HandLandmarker wrapper
│   ├── gesture_controller.py# Finger extension, gestures, debounce, dwell
│   ├── drawing_engine.py    # BGRA canvas, strokes, undo, eraser, PNG export
│   └── interface.py         # Dark-slate OpenCV desktop UI and hit-testing
├── models/
│   └── hand_landmarker.task # Official Google MediaPipe Full float16 model
├── output/
│   └── .gitkeep             # Saved PNG artwork destination
└── tests/
    ├── test_gestures.py
    └── test_drawing_engine.py
```

---

## Installation Instructions

Open PowerShell in the `AirCanvas/` folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

If `models/hand_landmarker.task` is ever missing, download the official MediaPipe Full float16 Hand Landmarker model from:

`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`

and place it at `models/hand_landmarker.task`.

## How to Run

```powershell
.\.venv\Scripts\python.exe main.py
```

Optional Phase 2 standalone camera test:

```powershell
.\.venv\Scripts\python.exe -m aircanvas.camera
```

---

## Hand Gestures

| Gesture | Hand Pose | Action |
|---|---|---|
| **Drawing** | Index finger extended; middle, ring, pinky curled | Draws continuous smoothed lines |
| **Eraser** | Open palm (index, middle, ring, pinky extended) | Erases strokes inside the circular eraser cursor |
| **Tool Selection** | Index and middle extended; ring and pinky curled | Moves pointer across the full window; hover ~0.85 s on any toolbar button to select |
| **Pause** | Closed fist (all four fingers curled) | Stops drawing immediately and breaks stroke continuity |

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` or `Escape` | Exit application cleanly |
| `D` | Activate drawing mode |
| `E` | Activate manual eraser override |
| `Z` | Undo last stroke |
| `C` | Clear canvas |
| `S` | Save artwork to `output/aircanvas_YYYYMMDD_HHMMSS.png` |
| `+` / `=` | Increase brush thickness (max 40 px) |
| `-` / `_` | Decrease brush thickness (min 2 px) |

All toolbar buttons (9 colors, `-`/`+` brush size, Draw, Eraser, Undo, Clear, Save PNG) are also clickable with a mouse.

---

## How It Works

### 1. Hand Landmark Detection (`aircanvas/hand_tracker.py`)
Each mirrored BGR frame is converted to RGB (`cv2.cvtColor`), wrapped in `mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)`, and passed to `vision.HandLandmarker.detect_for_video` with a strictly monotonically increasing millisecond timestamp. The model returns 21 normalized 3D landmarks; AirCanvas extracts `(x, y)` and clamps them safely into pixel boundaries `[0, width - 1]` and `[0, height - 1]`.

### 2. Gesture Recognition (`aircanvas/gesture_controller.py`)
To stay invariant to horizontal mirroring and moderate hand tilt, finger extension compares Euclidean distance from the wrist (`landmark 0`) to each fingertip (`8, 12, 16, 20`) against the corresponding PIP joint (`6, 10, 14, 18`) and MCP joint (`5, 9, 13, 17`). A frame debounce counter (`debounce_frames = 4`) prevents rapid mode flicker, and any mode change or hand loss resets stroke continuity.

### 3. Coordinate Mapping (`aircanvas/interface.py`)
- During **drawing and erasing**, the canvas matches the native camera resolution (e.g., `1280x720`) 1:1, and the viewport scales it uniformly with aspect-ratio preservation inside the main view.
- During **tool selection**, the index fingertip maps across the full `1280x800` application window so every left-sidebar control is easy to reach without leaving the camera's field of view.

### 4. Drawing Layer, Undo, Erasing, and Export (`aircanvas/drawing_engine.py`)
- Artwork lives on a 4-channel **BGRA NumPy array** (`alpha = 0` is transparent).
- Drawing writes opaque `(B, G, R, 255)` segments with anti-aliasing and jump-distance protection (`200 px` threshold).
- Erasing writes `(0, 0, 0, 0)` directly on the drawing layer, removing ink cleanly without modifying the webcam feed.
- Every completed stroke is stored as a `Stroke(points, color_bgr, thickness, is_eraser)` object inside a bounded history (`max_history = 60`). **Undo** pops the last stroke and replays the history onto a fresh transparent canvas, making undo accurate for both drawing and erasing strokes.
- **Save PNG** alpha-composites the BGRA layer onto a pure white background (`255, 255, 255`), writes `output/aircanvas_YYYYMMDD_HHMMSS.png` via `cv2.imwrite`, and verifies the file exists and is non-empty.

---

## Testing

Run package integrity, bytecode compilation, and unit tests:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m compileall main.py aircanvas tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Known Limitations

- Single-hand tracking only (`num_hands = 1`).
- Detection accuracy degrades under very low lighting, heavy backlighting, or fast motion blur.
- Hover-dwell toolbar selection requires holding the two-finger gesture steady for ~0.85 s; rapid hand tremor may reset the hover timer (mouse clicks work as an instant fallback).
- Undo history is capped at 60 strokes to keep memory usage bounded.
