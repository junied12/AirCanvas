"""Landmark-based gesture recognition with debouncing, smoothing, and dwell selection."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Optional, Sequence

from .config import GestureConfig

# MediaPipe 21-point hand landmark indices used for gesture detection.
WRIST = 0
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

MIN_REQUIRED_LANDMARKS = 21

Point2D = tuple[float, float]
PixelPoint = tuple[int, int]


class GestureMode(StrEnum):
    """Supported AirCanvas hand gesture states."""

    NO_HAND = "NO HAND DETECTED"
    DRAW = "DRAWING"
    ERASER = "ERASER"
    TOOL_SELECTION = "TOOL SELECTION"
    PAUSE = "PAUSED"


@dataclass(frozen=True)
class FingerStates:
    """Extension state of the four non-thumb fingers."""

    index: bool
    middle: bool
    ring: bool
    pinky: bool


@dataclass(frozen=True)
class GestureResult:
    """Output produced by GestureController for a single frame."""

    mode: GestureMode
    raw_mode: GestureMode
    fingers: Optional[FingerStates]
    pointer: Optional[PixelPoint]
    stroke_should_reset: bool
    dwell_progress: float = 0.0
    triggered_control: Optional[str] = None


def _distance(a: Point2D, b: Point2D) -> float:
    """Compute Euclidean distance between two 2D points."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def detect_finger_states(
    normalized_landmarks: Sequence[Point2D],
    extension_distance_ratio: float = 1.08,
) -> FingerStates:
    """Determine extension state for index, middle, ring, and pinky fingers.

    Using wrist-to-joint distance ratios keeps recognition resilient to hand
    rotation, tilt, and horizontal camera mirroring. Thumb state is ignored.
    """
    if len(normalized_landmarks) < MIN_REQUIRED_LANDMARKS:
        raise ValueError(
            f"Expected at least {MIN_REQUIRED_LANDMARKS} landmarks, "
            f"got {len(normalized_landmarks)}."
        )

    wrist = normalized_landmarks[WRIST]

    def is_extended(mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        wrist_to_tip = _distance(wrist, normalized_landmarks[tip_idx])
        wrist_to_pip = _distance(wrist, normalized_landmarks[pip_idx])
        wrist_to_mcp = _distance(wrist, normalized_landmarks[mcp_idx])
        if wrist_to_pip <= 1e-6 or wrist_to_mcp <= 1e-6:
            return False
        return (
            wrist_to_tip > wrist_to_pip * extension_distance_ratio
            and wrist_to_tip > wrist_to_mcp * 1.15
        )

    return FingerStates(
        index=is_extended(INDEX_MCP, INDEX_PIP, INDEX_TIP),
        middle=is_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        ring=is_extended(RING_MCP, RING_PIP, RING_TIP),
        pinky=is_extended(PINKY_MCP, PINKY_PIP, PINKY_TIP),
    )


def classify_gesture(fingers: FingerStates) -> GestureMode:
    """Classify a gesture mode purely from the four non-thumb finger states."""
    if fingers.index and fingers.middle and fingers.ring and fingers.pinky:
        return GestureMode.ERASER
    if fingers.index and fingers.middle and not fingers.ring and not fingers.pinky:
        return GestureMode.TOOL_SELECTION
    if fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
        return GestureMode.DRAW
    if not fingers.index and not fingers.middle and not fingers.ring and not fingers.pinky:
        return GestureMode.PAUSE
    # Any ambiguous posture defaults safely to PAUSE to prevent accidental strokes.
    return GestureMode.PAUSE


class GestureController:
    """Tracks stable gesture modes with debouncing, pointer smoothing, and hover dwell."""

    def __init__(self, config: GestureConfig) -> None:
        self._config: GestureConfig = config
        self._active_mode: GestureMode = GestureMode.NO_HAND
        self._last_effective_mode: GestureMode = GestureMode.NO_HAND
        self._candidate_mode: Optional[GestureMode] = None
        self._candidate_streak: int = 0
        self._no_hand_streak: int = 0
        self._smoothed_pointer: Optional[tuple[float, float]] = None

        self._hover_target: Optional[str] = None
        self._hover_start_time: Optional[float] = None
        self._fired_target: Optional[str] = None
        self._last_selection_time: float = -1e9

    @property
    def active_mode(self) -> GestureMode:
        """Return the currently debounced active mode."""
        return self._active_mode

    def reset_hover(self) -> None:
        """Clear any in-progress toolbar hover state."""
        self._hover_target = None
        self._hover_start_time = None
        self._fired_target = None

    def reset(self) -> None:
        """Reset all tracking, debouncing, smoothing, and hover state."""
        self._active_mode = GestureMode.NO_HAND
        self._last_effective_mode = GestureMode.NO_HAND
        self._candidate_mode = None
        self._candidate_streak = 0
        self._no_hand_streak = 0
        self._smoothed_pointer = None
        self.reset_hover()

    def _smooth_pointer(self, raw_point: PixelPoint) -> PixelPoint:
        """Apply exponential moving average smoothing to pointer coordinates."""
        alpha = min(1.0, max(0.05, self._config.smoothing_alpha))
        if self._smoothed_pointer is None:
            self._smoothed_pointer = (float(raw_point[0]), float(raw_point[1]))
        else:
            sx = alpha * raw_point[0] + (1.0 - alpha) * self._smoothed_pointer[0]
            sy = alpha * raw_point[1] + (1.0 - alpha) * self._smoothed_pointer[1]
            self._smoothed_pointer = (sx, sy)
        return (int(round(self._smoothed_pointer[0])), int(round(self._smoothed_pointer[1])))

    def _update_debounce(self, raw_mode: GestureMode) -> bool:
        """Update debounced state and return True when the active mode changed."""
        if raw_mode == self._active_mode:
            self._candidate_mode = None
            self._candidate_streak = 0
            return False

        if raw_mode == self._candidate_mode:
            self._candidate_streak += 1
        else:
            self._candidate_mode = raw_mode
            self._candidate_streak = 1

        required = max(1, self._config.debounce_frames)
        if self._candidate_streak >= required:
            self._active_mode = raw_mode
            self._candidate_mode = None
            self._candidate_streak = 0
            return True
        return False

    def update(
        self,
        normalized_landmarks: Optional[Sequence[Point2D]],
        index_tip_pixel: Optional[PixelPoint],
        manual_mode_override: Optional[GestureMode] = None,
    ) -> GestureResult:
        """Process one frame of landmarks and return the stabilized gesture state."""
        if normalized_landmarks is None or len(normalized_landmarks) < MIN_REQUIRED_LANDMARKS:
            self._no_hand_streak += 1
            self._smoothed_pointer = None
            self._candidate_mode = None
            self._candidate_streak = 0
            self.reset_hover()

            if self._no_hand_streak >= max(1, self._config.no_hand_reset_frames):
                self._active_mode = GestureMode.NO_HAND
            self._last_effective_mode = self._active_mode

            return GestureResult(
                mode=self._active_mode,
                raw_mode=GestureMode.NO_HAND,
                fingers=None,
                pointer=None,
                stroke_should_reset=True,
            )

        self._no_hand_streak = 0
        fingers = detect_finger_states(
            normalized_landmarks,
            extension_distance_ratio=self._config.extension_distance_ratio,
        )
        raw_mode = classify_gesture(fingers)
        previous_effective = self._last_effective_mode
        mode_changed = self._update_debounce(raw_mode)

        effective_mode = (
            manual_mode_override
            if manual_mode_override is not None and self._active_mode == GestureMode.DRAW
            else self._active_mode
        )
        effective_changed = effective_mode != previous_effective
        self._last_effective_mode = effective_mode

        # Reset smoother whenever switching into an active stroke/pointer mode.
        if (mode_changed or effective_changed) and effective_mode in (
            GestureMode.DRAW,
            GestureMode.ERASER,
            GestureMode.TOOL_SELECTION,
        ):
            self._smoothed_pointer = None

        pointer = (
            self._smooth_pointer(index_tip_pixel)
            if index_tip_pixel is not None
            else None
        )

        if effective_mode != GestureMode.TOOL_SELECTION:
            self.reset_hover()

        stroke_should_reset = effective_changed or effective_mode in (
            GestureMode.PAUSE,
            GestureMode.TOOL_SELECTION,
            GestureMode.NO_HAND,
        )

        return GestureResult(
            mode=effective_mode,
            raw_mode=raw_mode,
            fingers=fingers,
            pointer=pointer,
            stroke_should_reset=stroke_should_reset,
        )

    def update_hover(
        self,
        target_id: Optional[str],
        now: Optional[float] = None,
    ) -> tuple[Optional[str], float]:
        """Update toolbar dwell selection timer and return (triggered_id, progress)."""
        timestamp = time.monotonic() if now is None else now

        if self._active_mode != GestureMode.TOOL_SELECTION or target_id is None:
            self.reset_hover()
            return (None, 0.0)

        if target_id != self._hover_target:
            self._hover_target = target_id
            self._hover_start_time = timestamp
            self._fired_target = None
            return (None, 0.0)

        if self._fired_target == target_id:
            return (None, 1.0)

        if timestamp - self._last_selection_time < self._config.selection_cooldown_seconds:
            return (None, 0.0)

        if self._hover_start_time is None:
            self._hover_start_time = timestamp
            return (None, 0.0)

        dwell = max(0.1, self._config.hover_dwell_seconds)
        elapsed = max(0.0, timestamp - self._hover_start_time)
        progress = min(1.0, elapsed / dwell)

        if progress >= 1.0:
            self._fired_target = target_id
            self._last_selection_time = timestamp
            return (target_id, 1.0)

        return (None, progress)
