"""Deterministic OpenCV/RapidOCR vision layer for PvZ: Replanted on PS5.

Coordinates are pixels in the fixed 1280x720 BGR frame; grid cells and seed
slots are one-based.
"""
from .common import (
    FRAME_HEIGHT,
    FRAME_SHAPE,
    FRAME_WIDTH,
    Rect,
    hsv_mask,
    to_hsv,
    validate_frame,
)
from .hud_parser import (
    ConveyorIcon,
    HudCalibration,
    HudParser,
    HudValues,
    SlotIdentityCache,
    SlotObservation,
    SlotRecord,
    WaveInfo,
    Weather,
    fingerprint24,
    replanted_hud_calibration,
)
from .lawn_perception import (
    LawnCalibration,
    LawnPerception,
    PumpkinStatus,
    Terrain,
    Threat,
    default_lawn_calibration,
    replanted_lawn_calibration,
)
from .screen_classifier import (
    OcrToken,
    RapidOcrEngine,
    SCREEN_KEYWORDS,
    SCREEN_PRIORITY,
    Screen,
    ScreenClassifier,
    normalize_ocr_result,
)

__all__ = [
    "FRAME_HEIGHT",
    "FRAME_SHAPE",
    "FRAME_WIDTH",
    "Rect",
    "validate_frame",
    "to_hsv",
    "hsv_mask",
    "OcrToken",
    "RapidOcrEngine",
    "SCREEN_KEYWORDS",
    "SCREEN_PRIORITY",
    "Screen",
    "ScreenClassifier",
    "normalize_ocr_result",
    "ConveyorIcon",
    "HudCalibration",
    "HudParser",
    "HudValues",
    "SlotIdentityCache",
    "SlotObservation",
    "SlotRecord",
    "WaveInfo",
    "Weather",
    "fingerprint24",
    "replanted_hud_calibration",
    "LawnCalibration",
    "LawnPerception",
    "PumpkinStatus",
    "Terrain",
    "Threat",
    "default_lawn_calibration",
    "replanted_lawn_calibration",
]
