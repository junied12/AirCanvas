"""MediaPipe Tasks Hand Landmarker wrapper (CPU-first, VIDEO mode)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .config import OFFICIAL_MODEL_URL, HandTrackerConfig

INDEX_TIP_INDEX = 8
REQUIRED_LANDMARK_COUNT = 21

# Cached once from the modern MediaPipe Tasks API (not deprecated mp.solutions).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end) for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


class HandTrackerError(RuntimeError):
    """Raised when the hand landmarker model is missing, invalid, or fails to run."""


@dataclass(frozen=True)
class HandDetection:
    """Extracted landmarks for a single detected hand."""

    normalized_landmarks: tuple[tuple[float, float], ...]
    pixel_landmarks: tuple[tuple[int, int], ...]
    index_tip: tuple[int, int]
    handedness: str = "Unknown"


def normalized_to_pixel(
    x_norm: float,
    y_norm: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Convert normalized [0, 1] landmark coordinates safely to image pixel bounds."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {frame_width}x{frame_height}.")
    px = int(round(min(1.0, max(0.0, float(x_norm))) * (frame_width - 1)))
    py = int(round(min(1.0, max(0.0, float(y_norm))) * (frame_height - 1)))
    return (px, py)


class HandTracker:
    """Manages a single MediaPipe Tasks HandLandmarker instance for VIDEO mode."""

    def __init__(self, config: HandTrackerConfig) -> None:
        self._config: HandTrackerConfig = config
        self._landmarker: Optional[vision.HandLandmarker] = None
        self._last_timestamp_ms: int = 0
        self._start_time_ns: int = time.monotonic_ns()
        self._initialize_landmarker()

    @property
    def model_path(self) -> Path:
        return self._config.model_path

    @property
    def is_initialized(self) -> bool:
        return self._landmarker is not None

    def _validate_model_file(self) -> Path:
        model_path = Path(self._config.model_path)
        if not model_path.exists():
            raise HandTrackerError(
                f"Hand landmarker model not found at '{model_path}'.\n"
                f"Download the official MediaPipe Full model from:\n"
                f"  {OFFICIAL_MODEL_URL}\n"
                f"and save it to '{model_path}'."
            )
        if not model_path.is_file() or model_path.stat().st_size == 0:
            raise HandTrackerError(
                f"Hand landmarker model at '{model_path}' is empty or invalid. "
                f"Please re-download it from:\n  {OFFICIAL_MODEL_URL}"
            )
        return model_path

    def _initialize_landmarker(self) -> None:
        model_path = self._validate_model_file()
        try:
            base_options = mp_python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=mp_python.BaseOptions.Delegate.CPU,
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self._config.num_hands,
                min_hand_detection_confidence=self._config.min_detection_confidence,
                min_hand_presence_confidence=self._config.min_presence_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise HandTrackerError(
                f"Failed to initialize MediaPipe HandLandmarker with '{model_path}': {exc}"
            ) from exc

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Guarantee strictly monotonically increasing timestamps for VIDEO mode."""
        if timestamp_ms is None:
            elapsed_ms = (time.monotonic_ns() - self._start_time_ns) // 1_000_000
            candidate = int(elapsed_ms)
        else:
            candidate = int(timestamp_ms)

        if candidate <= self._last_timestamp_ms:
            candidate = self._last_timestamp_ms + 1
        self._last_timestamp_ms = candidate
        return candidate

    def detect(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> list[HandDetection]:
        """Run hand landmark detection on a BGR OpenCV frame and extract all 21 landmarks."""
        if self._landmarker is None:
            raise HandTrackerError("HandTracker is closed and cannot process frames.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        frame_height, frame_width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        ts_ms = self._next_timestamp_ms(timestamp_ms)

        try:
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        except Exception as exc:
            raise HandTrackerError(f"Hand detection failed for frame at {ts_ms} ms: {exc}") from exc

        detections: list[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            if len(hand_landmarks) < REQUIRED_LANDMARK_COUNT:
                continue

            norm_points = tuple((float(lm.x), float(lm.y)) for lm in hand_landmarks)
            pixel_points = tuple(
                normalized_to_pixel(lm.x, lm.y, frame_width, frame_height)
                for lm in hand_landmarks
            )
            handedness = "Unknown"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                handedness = str(result.handedness[idx][0].category_name)

            detections.append(
                HandDetection(
                    normalized_landmarks=norm_points,
                    pixel_landmarks=pixel_points,
                    index_tip=pixel_points[INDEX_TIP_INDEX],
                    handedness=handedness,
                )
            )
        return detections

    def draw_landmarks(
        self,
        frame_bgr: np.ndarray,
        detections: list[HandDetection],
        show_index_highlight: bool = True,
    ) -> None:
        """Render configurable hand landmarks, connections, and fingertip highlight."""
        if not self._config.draw_landmarks or not detections:
            return

        for detection in detections:
            points = detection.pixel_landmarks
            if self._config.draw_connections:
                for start_idx, end_idx in HAND_CONNECTIONS:
                    if start_idx < len(points) and end_idx < len(points):
                        cv2.line(
                            frame_bgr,
                            points[start_idx],
                            points[end_idx],
                            (180, 210, 225),
                            2,
                            cv2.LINE_AA,
                        )

            for lm_idx, pt in enumerate(points):
                color = (26, 188, 212) if lm_idx in (4, 8, 12, 16, 20) else (240, 244, 248)
                radius = 4 if lm_idx in (4, 8, 12, 16, 20) else 3
                cv2.circle(frame_bgr, pt, radius, color, -1, cv2.LINE_AA)

            if show_index_highlight:
                cv2.circle(frame_bgr, detection.index_tip, 9, (255, 255, 255), 2, cv2.LINE_AA)

    def close(self) -> None:
        """Release the underlying MediaPipe task resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
