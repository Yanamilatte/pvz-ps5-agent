"""Shared frame, geometry and colour helpers for the vision layer.

All public coordinates are pixels in the fixed 1280x720 BGR frame described in
``docs/IPC_PROTOCOL.md``.  Grid coordinates exposed by :mod:`pvz_agent.vision`
are one-based ``(row, col)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_SHAPE = (FRAME_HEIGHT, FRAME_WIDTH, 3)


def validate_frame(frame: np.ndarray) -> np.ndarray:
    """Return *frame* after checking it is a 1280x720 uint8 BGR image."""
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"frame must be a numpy.ndarray, got {type(frame).__name__}")
    if frame.dtype != np.uint8:
        raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")
    if frame.shape != FRAME_SHAPE:
        raise ValueError(
            f"frame shape must be {FRAME_SHAPE} (H, W, BGR), got {frame.shape}"
        )
    return frame


def to_hsv(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


@dataclass(frozen=True)
class Rect:
    """Integer pixel rectangle ``[x, x + w) x [y, y + h)``."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"Rect dimensions must be positive: {self}")

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x2 and self.y <= y < self.y2

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y2, self.x : self.x2]

    def clamp(
        self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT
    ) -> "Rect":
        x0 = max(0, min(self.x, width - 1))
        y0 = max(0, min(self.y, height - 1))
        x1 = max(x0 + 1, min(self.x2, width))
        y1 = max(y0 + 1, min(self.y2, height))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def inset(self, dx: int, dy: int | None = None) -> "Rect":
        if dy is None:
            dy = dx
        if 2 * dx >= self.w or 2 * dy >= self.h:
            raise ValueError(f"inset ({dx}, {dy}) too large for {self}")
        return Rect(self.x + dx, self.y + dy, self.w - 2 * dx, self.h - 2 * dy)


def hsv_mask(
    hsv: np.ndarray,
    low: tuple[int, int, int],
    high: tuple[int, int, int],
) -> np.ndarray:
    """OpenCV ``inRange`` returning a boolean mask."""
    return cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8)) > 0


def contour_centroid(contour: np.ndarray) -> tuple[float, float] | None:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-6:
        return None
    return (
        float(moments["m10"] / moments["m00"]),
        float(moments["m01"] / moments["m00"]),
    )


def circularity(contour: np.ndarray, area: float | None = None) -> float:
    if area is None:
        area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))
