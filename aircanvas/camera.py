"""Webcam capture engine with Windows backend handling and explicit errors."""

from __future__ import annotations

import platform
import time
from typing import Optional

import cv2
import numpy as np

from .config import CameraConfig


class CameraError(RuntimeError):
    """Raised when the webcam cannot be initialized or stops delivering frames."""


class WebcamCapture:
    """Manages a single OpenCV VideoCapture instance safely."""

    def __init__(self, config: CameraConfig) -> None:
        if not isinstance(config.index, int) or config.index < 0:
            raise CameraError(
                f"Invalid camera index: {config.index!r}. "
                "Please set a non-negative integer in config.py."
            )
        self._config: CameraConfig = config
        self._capture: Optional[cv2.VideoCapture] = None
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._backend_name: str = ""
        self._consecutive_failures: int = 0

    @property
    def is_open(self) -> bool:
        """Return True if the underlying camera handle is currently open."""
        return self._capture is not None and self._capture.isOpened()

    @property
    def resolution(self) -> tuple[int, int]:
        """Return the negotiated (width, height) capture resolution."""
        return (self._actual_width, self._actual_height)

    @property
    def backend_name(self) -> str:
        """Return the OpenCV backend label used to open the camera."""
        return self._backend_name

    def _candidate_backends(self) -> list[tuple[str, int]]:
        """Return ordered capture backends suited for the host OS."""
        if platform.system() == "Windows":
            return [
                ("DirectShow (CAP_DSHOW)", cv2.CAP_DSHOW),
                ("Media Foundation (CAP_MSMF)", cv2.CAP_MSMF),
                ("Default (CAP_ANY)", cv2.CAP_ANY),
            ]
        return [("Default (CAP_ANY)", cv2.CAP_ANY)]

    def open(self) -> tuple[int, int]:
        """Open the webcam once, negotiate resolution, and validate live frames."""
        if self.is_open:
            return self.resolution

        errors: list[str] = []
        for backend_name, backend_id in self._candidate_backends():
            cap = cv2.VideoCapture(self._config.index, backend_id)
            if not cap.isOpened():
                cap.release()
                errors.append(f"{backend_name}: failed to open index {self._config.index}")
                continue

            # Request target resolution; drivers automatically fall back to nearest supported size.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._config.target_width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._config.target_height))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            frame: Optional[np.ndarray] = None
            for _ in range(max(1, self._config.warmup_frames)):
                ok, candidate = cap.read()
                if ok and candidate is not None and candidate.size > 0:
                    frame = candidate

            if frame is None:
                cap.release()
                errors.append(f"{backend_name}: opened but returned empty frames")
                continue

            self._capture = cap
            self._backend_name = backend_name
            self._actual_height, self._actual_width = frame.shape[:2]
            self._consecutive_failures = 0
            return self.resolution

        detail = "; ".join(errors)
        raise CameraError(
            f"Unable to open webcam index {self._config.index}. "
            "Check that a camera is connected, not already in use by another app, "
            "and allowed under Windows Settings > Privacy & security > Camera. "
            f"Details: {detail}"
        )

    def read(self) -> np.ndarray:
        """Read a single BGR frame (mirrored if configured) or raise CameraError."""
        if not self.is_open or self._capture is None:
            raise CameraError("Camera is not open. Call open() before reading frames.")

        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._config.max_consecutive_failures:
                raise CameraError(
                    f"Webcam disconnected or stopped sending frames "
                    f"({self._consecutive_failures} consecutive read failures)."
                )
            raise CameraError("Received an empty frame from the webcam.")

        self._consecutive_failures = 0
        self._actual_height, self._actual_width = frame.shape[:2]
        if self._config.mirror:
            frame = cv2.flip(frame, 1)
        return frame

    def release(self) -> None:
        """Release the camera handle safely."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._consecutive_failures = 0

    def __enter__(self) -> WebcamCapture:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


def _run_camera_preview() -> int:
    """Interactive Phase 2 verification tool: live feed, resolution, and FPS."""
    config = CameraConfig()
    window_name = "AirCanvas - Phase 2 Camera Test (Q or Esc to exit)"
    prev_time = time.perf_counter()
    fps = 0.0

    try:
        with WebcamCapture(config) as camera:
            width, height = camera.resolution
            print(
                f"Camera ready: {width}x{height} via {camera.backend_name}. "
                "Press Q or Escape to exit."
            )
            while True:
                try:
                    frame = camera.read()
                except CameraError as exc:
                    print(f"Frame warning: {exc}")
                    if "disconnected" in str(exc).lower():
                        return 1
                    continue

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = instant_fps if fps == 0.0 else (0.9 * fps + 0.1 * instant_fps)

                fh, fw = frame.shape[:2]
                cv2.rectangle(frame, (12, 12), (340, 82), (24, 26, 32), -1)
                cv2.putText(
                    frame,
                    f"Resolution: {fw}x{fh}",
                    (24, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (230, 235, 240),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}  |  Q / Esc to exit",
                    (24, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (26, 212, 188),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    except CameraError as exc:
        print(f"Camera error: {exc}")
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(_run_camera_preview())
