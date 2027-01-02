"""Lightweight ROI pixel-diff gates to skip redundant OCR on static HUD regions."""
from __future__ import annotations

import cv2
import numpy as np

from pvz_agent.automation.perception import SUN_ROI_TIGHT

SUN_OCR_ROI: tuple[int, int, int, int] = SUN_ROI_TIGHT
SUN_OCR_GATE_MAD = 2.0
TROPHY_BANNER_ROI: tuple[int, int, int, int] = (640, 0, 640, 140)
TROPHY_OCR_GATE_MAD = 2.5


class RoiDiffGate:
    """Skip expensive OCR calls when a fixed HUD ROI has not visually changed.

    Uses uint8 SIMD ``cv2.absdiff`` over the small ROI crop (~0.02 ms for the
    sun plate, ~0.15 ms for the trophy banner) so unchanged frames bypass
    RapidOCR while any digit or banner change immediately triggers OCR.
    """

    def __init__(
        self,
        roi: tuple[int, int, int, int],
        mad_threshold: float = 2.0,
    ) -> None:
        self.roi = roi
        self.mad_threshold = float(mad_threshold)
        self._last_crop: np.ndarray | None = None
        self.skipped_count = 0
        self.ran_count = 0

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        x, y, w, h = self.roi
        fh, fw = frame.shape[:2]
        x0 = max(0, min(x, fw))
        y0 = max(0, min(y, fh))
        x1 = max(x0, min(x + w, fw))
        y1 = max(y0, min(y + h, fh))
        return frame[y0:y1, x0:x1]

    def has_changed(self, frame: np.ndarray) -> bool:
        """Return ``True`` if OCR should run (no baseline yet or ROI pixels changed)."""
        crop = self._crop(frame)
        if crop.size == 0:
            return False
        if self._last_crop is None or self._last_crop.shape != crop.shape:
            return True
        mad = float(cv2.absdiff(crop, self._last_crop).mean())
        if mad < self.mad_threshold:
            self.skipped_count += 1
            return False
        return True

    def commit(self, frame: np.ndarray) -> None:
        """Snapshot the ROI crop after a completed OCR check."""
        crop = self._crop(frame)
        if crop.size > 0:
            self._last_crop = crop.copy()
            self.ran_count += 1

    def invalidate(self) -> None:
        """Clear the cached crop so the next check always runs OCR."""
        self._last_crop = None
