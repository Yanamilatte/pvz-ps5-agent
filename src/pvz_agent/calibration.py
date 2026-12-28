"""Prepare and match local BGR patches without shipping game assets."""
import json
import os
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .vision import FRAME_SHAPE, HudCalibration, LawnPerception, Rect, default_lawn_calibration


def _checked_rect(rect: Rect, name: str) -> Rect:
    if any(type(value) is not int for value in rect.as_tuple()):
        raise ValueError(f"{name} coordinates and dimensions must be integers")
    if rect.clamp() != rect:
        raise ValueError(f"{name} outside 720p image: {rect.as_tuple()}")
    return rect


def _hud_regions(hud: HudCalibration) -> dict[str, Rect]:
    return {
        "sun": hud.sun_roi, "coins": hud.coin_roi, "wave": hud.wave_roi,
        "weather": hud.weather_roi, "conveyor": hud.conveyor_roi,
        **{f"S{i}": hud.slot_rect(i) for i in range(1, hud.slot_count + 1)},
    }


def profile_geometry(config: dict) -> tuple[HudCalibration, LawnPerception, dict]:
    """Build the same geometry for live observation and template-free preparation."""
    deck = config.get("deck", [])
    if not isinstance(deck, list) or not all(isinstance(name, str) for name in deck):
        raise ValueError("deck must be a list of card names")
    slots = config.get("slots", len(deck) or 10)
    if type(slots) is not int or not 1 <= slots <= 10 or len(deck) > slots:
        raise ValueError("invalid slot count")
    fields = {k: Rect(*v) if k.endswith("_roi") else v for k, v in config.get("hud", {}).items()}
    hud = HudCalibration(slot_count=slots, **fields)
    for name, rect in _hud_regions(hud).items():
        _checked_rect(rect, name)

    terrain = config.get("terrain", "day")
    base = default_lawn_calibration(terrain)
    geometry = replace(base, **config.get("lawn", {}))
    if (geometry.rows, geometry.cols) != (base.rows, base.cols):
        raise ValueError("geometry does not match terrain")
    if geometry.cell_width <= 0 or geometry.cell_height <= 0:
        raise ValueError("cell dimensions must be positive")
    for axis in (geometry.row_centers, geometry.col_centers):
        if any(a >= b for a, b in zip(axis, axis[1:])):
            raise ValueError("cell centers must be strictly increasing on each axis")
    lawn = LawnPerception(terrain, calibration=geometry)
    centers = {(r, c): lawn.cell_center(r, c)
               for r in range(1, lawn.rows + 1) for c in range(1, lawn.cols + 1)}
    for cell, (x, y) in centers.items():
        _checked_rect(Rect(x, y, 1, 1), f"cell {cell}")
    return hud, lawn, centers


def _cell_rects(centers, w, h, dx, dy):
    # A single template is scanned at every cell, not just the sampled cell.
    if type(dx) is not int or type(dy) is not int:
        raise ValueError("patch offsets must be integers")
    return {
        cell: _checked_rect(Rect(cx + dx - w // 2, cy + dy - h // 2, w, h), f"patch {cell}")
        for cell, (cx, cy) in centers.items()
    }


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
                    cell: self._window(image, rect)
                    for cell, rect in _cell_rects(centers, w, h, dx, dy).items()
                }

    @staticmethod
    def _image(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2]) < 3:
            raise ValueError(f"invalid reference patch: {path}")
        return image

    @staticmethod
    def _window(image, rect):
        # Compile slices once, outside the live scan loop.
        return (slice(rect.y, rect.y2), slice(rect.x, rect.x2)), image

    def _load(self, path, x, y):
        image = self._image(path)
        h, w = image.shape[:2]
        return self._window(image, _checked_rect(Rect(x, y, w, h), "patch"))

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


def load_frame_720p(path: str | Path) -> np.ndarray:
    """Load a local PNG/image and verify it is a 1280x720 3-channel uint8 BGR frame."""
    # IMREAD_COLOR would silently convert grayscale, alpha and 16-bit inputs.
    frame = cv2.imread(str(Path(path).expanduser()), cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise ValueError(f"failed to read image: {path}")
    if frame.shape != FRAME_SHAPE or frame.dtype != np.uint8:
        raise ValueError(
            f"expected 1280x720 uint8 BGR frame, got shape={frame.shape} dtype={frame.dtype}"
        )
    return frame


def _read_profile(source: Path) -> dict:
    config = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("profile JSON must be an object")
    if "campaign" in config:
        raise ValueError("campaign manifests are not supported; pass a level profile")
    return config


def _save_png(path: Path, image: np.ndarray) -> None:
    if path.suffix.lower() != ".png":
        raise ValueError("output must be a .png file")
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"failed to encode PNG: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:  # Never overwrite a capture or a previous template.
        stream.write(data)


def _offline_geometry(terrain, profile):
    if profile is not None:
        if terrain is not None:
            raise ValueError("choose either terrain or profile")
        return profile_geometry(_read_profile(Path(profile).expanduser()))
    return profile_geometry({"terrain": terrain or "day"})


def crop_patch(frame_path: str | Path, output: str | Path, *, rect=None, cell=None,
               offset=None, terrain=None, profile=None) -> dict:
    """Export a fixed or cell-relative patch and its matching profile spec."""
    if (rect is None) == (cell is None):
        raise ValueError("choose exactly one of rect or cell")
    path = Path(output).expanduser()
    filename = os.path.relpath(path, Path(profile).expanduser().parent) if profile else path.name
    if rect is not None:
        if offset is not None or terrain is not None:
            raise ValueError("offset and terrain require a cell")
        region = _checked_rect(Rect(*rect), "patch")
        spec = [region.x, region.y, filename]
    else:
        row, col, w, h = cell
        dx, dy = (0, 0) if offset is None else offset
        _, lawn, centers = _offline_geometry(terrain, profile)
        lawn.cell_center(row, col)  # Validate one-based coordinates before indexing.
        region = _cell_rects(centers, w, h, dx, dy)[row, col]
        spec = [filename, dx, dy]
    if min(region.w, region.h) < 3:
        raise ValueError("patch must be at least 3x3 pixels")
    _save_png(path, region.crop(load_frame_720p(frame_path)))
    return {"output": str(path), "rect": list(region.as_tuple()), "spec": spec}


def draw_overlay(frame_path: str | Path, output: str | Path, *, terrain=None, profile=None) -> dict:
    """Preview HUD, mower search areas and the actual (possibly sloped) lawn grid."""
    hud, lawn, centers = _offline_geometry(terrain, profile)
    frame = load_frame_720p(frame_path)

    def label(text, origin, color):
        for ink, thickness in (((0, 0, 0), 3), (color, 1)):
            cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, .45, ink, thickness, cv2.LINE_AA)

    regions = _hud_regions(hud)
    for row in range(1, lawn.rows + 1):
        regions[f"M{row}"] = lawn.mower_roi(row)
    for (row, col), center in centers.items():
        color = (255, 190, 50) if row in lawn.water_rows else (80, 255, 80)
        corners = np.rint(lawn.cell_polygon(row, col)).astype(np.int32)
        cv2.polylines(frame, [corners], True, color, 1)
        cv2.drawMarker(frame, center, color, cv2.MARKER_CROSS, 11)
        label(f"{row},{col}", (center[0] - 13, center[1] + 23), color)
    for name, box in regions.items():
        color = (0, 210, 255)
        cv2.rectangle(frame, box.as_tuple(), color, 2)
        label(name, (box.x + 4, box.y + 14), color)

    path = Path(output).expanduser()
    _save_png(path, frame)
    return {"output": str(path), "terrain": lawn.terrain.value, "rows": lawn.rows,
            "cols": lawn.cols, "slots": hud.slot_count}


def validate_profile(profile_path: str | Path, frame_path: str | Path | None = None) -> dict:
    """Validate a single-level profile JSON offline, optionally testing against a 720p frame.

    Does not open shared memory, TCP, or any PS5 bridge connection.
    """
    from .engine.observer import Observer

    source = Path(profile_path).expanduser()
    config = _read_profile(source)
    observer = Observer(source.parent, config)
    watch = config.get("watchdog", "off")
    if watch not in ("off", "breach", "mowers") or (
        watch != "off" and observer.mode == "i_zombie"
    ):
        raise ValueError("invalid watchdog mode")

    result: dict = {
        "valid": True,
        "profile": str(source),
        "terrain": observer.terrain,
        "rows": observer.rows,
        "cols": observer.lawn.cols,
        "mode": observer.mode,
        "macro": config.get("macro"),
        "slots": observer.slots,
        "deck": list(observer.deck),
        "conveyor_count": len(observer.belt),
        "tolerance": observer.patches.tolerance,
        "watchdog": watch,
        "ui_markers": sorted(observer.patches.ui.keys()),
        "patch_layers": {
            layer: sorted(labels.keys())
            for layer, labels in observer.patches.layers.items()
        },
    }

    if frame_path is not None:
        bgr = load_frame_720p(frame_path)
        active = observer.patches.active(bgr)
        matched_ui = observer.patches.markers(bgr, "")
        layer_hits = {
            layer: {
                f"{r},{c}": label
                for (r, c), label in sorted(observer.patches.scan(bgr, layer).items())
            }
            for layer in observer.patches.layers
        }
        reticle = observer.patches.reticle(bgr) if "reticle" in observer.patches.layers else None
        result["frame_check"] = {
            "frame": str(Path(frame_path).expanduser()),
            "shape": list(bgr.shape),
            "anchor_active": active,
            "matched_ui": sorted(matched_ui),
            "layer_hits": layer_hits,
            "reticle": list(reticle) if reticle is not None else None,
        }

    return result
