"""Centralized, typed configuration for the AirCanvas application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_PATH: Path = PROJECT_ROOT / "models" / "hand_landmarker.task"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

# Official Google MediaPipe Hand Landmarker Full float16 model URL.
OFFICIAL_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

ColorTuple = tuple[int, int, int]


@dataclass(frozen=True)
class ColorOption:
    """Represents a palette color stored in RGB with an OpenCV BGR property."""

    name: str
    rgb: ColorTuple

    @property
    def bgr(self) -> ColorTuple:
        """Return color ordered as (Blue, Green, Red) for OpenCV drawing."""
        return (self.rgb[2], self.rgb[1], self.rgb[0])


PALETTE: tuple[ColorOption, ...] = (
    ColorOption("White", (255, 255, 255)),
    ColorOption("Black", (20, 20, 24)),
    ColorOption("Red", (235, 64, 52)),
    ColorOption("Green", (46, 204, 113)),
    ColorOption("Blue", (52, 152, 219)),
    ColorOption("Yellow", (241, 196, 15)),
    ColorOption("Purple", (155, 89, 182)),
    ColorOption("Cyan", (26, 188, 212)),
    ColorOption("Orange", (243, 142, 26)),
)


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture configuration."""

    index: int = 0
    target_width: int = 1280
    target_height: int = 720
    mirror: bool = True
    max_consecutive_failures: int = 15
    warmup_frames: int = 2


@dataclass(frozen=True)
class HandTrackerConfig:
    """MediaPipe Tasks Hand Landmarker configuration."""

    model_path: Path = MODEL_PATH
    num_hands: int = 1
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.5
    draw_landmarks: bool = True
    draw_connections: bool = True


@dataclass(frozen=True)
class GestureConfig:
    """Thresholds and timing for gesture classification and debouncing."""

    debounce_frames: int = 4
    smoothing_alpha: float = 0.45
    extension_distance_ratio: float = 1.08
    hover_dwell_seconds: float = 0.85
    selection_cooldown_seconds: float = 0.65
    no_hand_reset_frames: int = 2


@dataclass(frozen=True)
class DrawingConfig:
    """Canvas, brush, eraser, undo history, and export configuration."""

    default_brush_size: int = 8
    min_brush_size: int = 2
    max_brush_size: int = 40
    brush_step: int = 2
    default_eraser_size: int = 34
    min_eraser_size: int = 12
    max_eraser_size: int = 84
    default_color_name: str = "Cyan"
    max_history: int = 60
    max_jump_distance_px: float = 200.0
    output_dir: Path = OUTPUT_DIR
    point_smoothing_alpha: float = 0.55


@dataclass(frozen=True)
class InterfaceConfig:
    """Window layout, styling, and feedback settings."""

    window_name: str = "AirCanvas - AI Virtual Air Drawing Board"
    target_width: int = 1280
    target_height: int = 800
    header_height: int = 58
    toolbar_width: int = 136
    footer_height: int = 42
    toast_duration_seconds: float = 2.2
    overlay_alpha: float = 0.92


@dataclass(frozen=True)
class AppConfig:
    """Top-level aggregate application configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    drawing: DrawingConfig = field(default_factory=DrawingConfig)
    interface: InterfaceConfig = field(default_factory=InterfaceConfig)
    palette: tuple[ColorOption, ...] = PALETTE
