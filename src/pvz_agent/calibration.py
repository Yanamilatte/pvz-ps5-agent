"""Match local, user-calibrated BGR patches without shipping game assets."""
from pathlib import Path

import cv2
import numpy as np


class Patches:
    """Crops are at native scale. Cell patch keys are semantic labels.

    An active-screen anchor is mandatory even in dry runs. Using a stable
    HUD ornament instead of a menu word keeps OCR out of the watchdog.
    """

    def __init__(self, root: Path, profile: dict, centers: dict):
        self.centers = centers
        self.tolerance = float(profile.get("tolerance", 12))
        if not 0 <= self.tolerance <= 40:
            raise ValueError("tolerance must be 0..40 BGR levels")
        x, y, path = profile["anchor"]
        self.anchor = self._load(root / path, x, y)
        self.ui = {key: self._load(root / file, x, y)
                   for key, (x, y, file) in profile.get("ui", {}).items()}
        self.layers = {}
        for layer, patches in profile.get("patches", {}).items():
            self.layers[layer] = compiled = {}
            for label, spec in patches.items():
                path, dx, dy = spec
                image = self._image(root / path)
                h, w = image.shape[:2]
                compiled[label] = {
                    cell: self._window(image, cx + dx - w // 2, cy + dy - h // 2)
                    for cell, (cx, cy) in centers.items()
                }

    @staticmethod
    def _image(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 3:
            raise ValueError(f"invalid reference patch: {path}")
        return image

    @staticmethod
    def _window(image, x, y):
        h, w = image.shape[:2]
        if not (0 <= x <= 1280 - w and 0 <= y <= 720 - h):
            raise ValueError("patch outside 720p image")
        return (slice(y, y + h), slice(x, x + w)), image

    def _load(self, path, x, y):
        return self._window(self._image(path), x, y)

    def _matches(self, bgr, patch):
        window, image = patch
        return cv2.norm(bgr[window], image, cv2.NORM_L2SQR) <= self.tolerance**2 * image.size

    def active(self, bgr: np.ndarray) -> bool:
        return self._matches(bgr, self.anchor)

    def markers(self, bgr, prefix):
        return [key.removeprefix(prefix) for key, patch in self.ui.items()
                if key.startswith(prefix) and self._matches(bgr, patch)]

    def scan(self, bgr, layer):
        """Return only unambiguous cell labels (including explicit 'empty')."""
        result = {}
        for label, patches in self.layers.get(layer, {}).items():
            for cell, patch in patches.items():
                if self._matches(bgr, patch):
                    result[cell] = label if cell not in result else None
        return {cell: label for cell, label in result.items() if label is not None}

    def reticle(self, bgr):
        hits = self.scan(bgr, "reticle")
        return next(iter(hits)) if len(hits) == 1 else None
