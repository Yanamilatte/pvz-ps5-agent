"""Lawn perception across the five Replanted terrains.

Provides one-based grid mapping (including piecewise-affine roof slopes),
cursor highlight localisation, HSV sun/coin centroids, row-wise zombie threat
scores, pumpkin damage and mower integrity detection.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import NamedTuple

import cv2
import numpy as np

from .common import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    Rect,
    circularity,
    contour_centroid,
    hsv_mask,
    to_hsv,
    validate_frame,
)


class Terrain(str, Enum):
    DAY = "day"
    NIGHT = "night"
    POOL = "pool"
    FOG = "fog"
    ROOF = "roof"


class Threat(NamedTuple):
    """Row-wise zombie threat; ``row`` and ``col`` are one-based."""

    row: int
    col: int
    score: float


class PumpkinStatus(NamedTuple):
    row: int
    col: int
    damage: float
    coverage: float


@dataclass(frozen=True)
class LawnCalibration:
    """Grid geometry, roof piecewise-affine slopes and colour thresholds."""

    rows: int = 5
    cols: int = 9
    col_centers: tuple[float, ...] = (
        180.0,
        292.0,
        404.0,
        516.0,
        628.0,
        740.0,
        852.0,
        964.0,
        1076.0,
    )
    row_centers: tuple[float, ...] = (
        175.0,
        275.0,
        375.0,
        475.0,
        575.0,
    )
    cell_width: float = 104.0
    cell_height: float = 86.0
    water_rows: tuple[int, ...] = ()

    # Roof: left segment columns 1..roof_break_col, right segment after it.
    # The peak sits on the boundary between roof_break_col and +1.
    roof_break_col: int = 5
    roof_base_col: int = 5
    roof_left_dy: float = -12.0
    roof_right_dy: float = 14.0

    # Cursor highlight (white or yellow rectangular outline).
    cursor_v_min: int = 190
    cursor_white_s_max: int = 85
    cursor_yellow_h_low: int = 16
    cursor_yellow_h_high: int = 40
    cursor_yellow_s_min: int = 105
    cursor_ring_px: int = 4
    cursor_min_ring_frac: float = 0.45
    cursor_max_interior_frac: float = 0.55
    cursor_bracket_v_min: int = 150
    cursor_bracket_min_corner_frac: float = 0.003
    cursor_bracket_max_interior_frac: float = 0.25

    # HSV suns and coins.
    sun_hsv_low: tuple[int, int, int] = (20, 80, 180)
    sun_hsv_high: tuple[int, int, int] = (38, 255, 255)
    sun_min_area: float = 700.0
    sun_max_area: float = 6000.0
    sun_min_circularity: float = 0.55

    coin_hsv_low: tuple[int, int, int] = (8, 90, 170)
    coin_hsv_high: tuple[int, int, int] = (32, 255, 255)
    coin_min_area: float = 40.0
    coin_max_area: float = 500.0
    coin_min_circularity: float = 0.55
    silver_coin_hsv_low: tuple[int, int, int] = (0, 0, 150)
    silver_coin_hsv_high: tuple[int, int, int] = (180, 55, 255)
    silver_coin_min_circularity: float = 0.70

    # Zombies (grey-green silhouettes contrasted against the row background).
    zombie_diff_threshold: float = 25.0
    zombie_hsv_low: tuple[int, int, int] = (15, 0, 35)
    zombie_hsv_high: tuple[int, int, int] = (120, 125, 190)
    zombie_min_area: float = 120.0
    zombie_min_height_ratio: float = 0.30
    zombie_min_width_ratio: float = 0.12

    # Pumpkins.
    pumpkin_hsv_low: tuple[int, int, int] = (6, 110, 170)
    pumpkin_hsv_high: tuple[int, int, int] = (24, 255, 255)
    pumpkin_full_coverage: float = 0.35
    pumpkin_min_coverage: float = 0.04

    # Mowers (red bodies to the left of column 1).
    mower_roi_width: float = 80.0
    mower_roi_margin: float = 8.0
    mower_hsv_low_1: tuple[int, int, int] = (0, 110, 80)
    mower_hsv_high_1: tuple[int, int, int] = (8, 255, 255)
    mower_hsv_low_2: tuple[int, int, int] = (170, 110, 80)
    mower_hsv_high_2: tuple[int, int, int] = (180, 255, 255)
    mower_min_area: float = 150.0
    mower_min_part_area: float = 10.0


_BASE_COLS: tuple[float, ...] = (
    180.0,
    292.0,
    404.0,
    516.0,
    628.0,
    740.0,
    852.0,
    964.0,
    1076.0,
)
_FIVE_ROWS: tuple[float, ...] = (175.0, 275.0, 375.0, 475.0, 575.0)
_POOL_ROWS: tuple[float, ...] = (145.0, 233.0, 321.0, 409.0, 497.0, 585.0)


def default_lawn_calibration(terrain: Terrain | str) -> LawnCalibration:
    """Return the default calibration for one of the five terrains."""
    terrain_enum = terrain if isinstance(terrain, Terrain) else Terrain(str(terrain).lower())
    base = LawnCalibration(col_centers=_BASE_COLS)
    if terrain_enum in (Terrain.POOL, Terrain.FOG):
        return replace(
            base,
            rows=6,
            row_centers=_POOL_ROWS,
            cell_height=82.0,
            water_rows=(3, 4),
        )
    if terrain_enum is Terrain.ROOF:
        return replace(
            base,
            rows=5,
            row_centers=_FIVE_ROWS,
            cell_height=86.0,
            roof_break_col=5,
            roof_base_col=5,
            roof_left_dy=-12.0,
            roof_right_dy=14.0,
        )
    return replace(
        base,
        rows=5,
        row_centers=_FIVE_ROWS,
        cell_height=86.0,
    )


# 1280x720 Replanted v1.4.1461.0 lawn coordinates verified against PC 4K
# Ground1..6 colliders (exact 1/3 scale) and live PS5 captures.
_REPLANTED_DAY_COLS: tuple[float, ...] = (
    332.0, 408.0, 484.0, 560.0, 636.0, 712.0, 788.0, 864.0, 940.0
)
_REPLANTED_DAY_ROWS: tuple[float, ...] = (232.0, 327.0, 422.0, 517.0, 612.0)
_REPLANTED_POOL_COLS: tuple[float, ...] = (
    336.0, 409.0, 482.0, 554.0, 627.0, 700.0, 772.0, 845.0, 918.0
)
_REPLANTED_POOL_ROWS: tuple[float, ...] = (237.0, 318.0, 399.0, 480.0, 560.0, 640.0)
# Roof flat right ground y_720p=[281.3, 362.3, 446.7, 515.7, 597.7] minus half cell height (~41px).
# Sloped left half (cols 1..5) sits lower by +68.3px over 4 col steps -> roof_left_dy = -17.1.
_REPLANTED_ROOF_ROWS: tuple[float, ...] = (249.0, 330.0, 414.0, 484.0, 566.0)


def replanted_lawn_calibration(terrain: Terrain | str) -> LawnCalibration:
    """Return 1280x720 Replanted calibration derived from PC 4K prefabs + PS5 captures."""
    terrain_enum = terrain if isinstance(terrain, Terrain) else Terrain(str(terrain).lower())
    if terrain_enum in (Terrain.POOL, Terrain.FOG):
        return LawnCalibration(
            rows=6,
            cols=9,
            col_centers=_REPLANTED_POOL_COLS,
            row_centers=_REPLANTED_POOL_ROWS,
            cell_width=73.0,
            cell_height=84.0,
            water_rows=(3, 4),
            roof_left_dy=0.0,
            roof_right_dy=0.0,
        )
    if terrain_enum is Terrain.ROOF:
        return LawnCalibration(
            rows=5,
            cols=9,
            col_centers=_REPLANTED_DAY_COLS,
            row_centers=_REPLANTED_ROOF_ROWS,
            cell_width=76.0,
            cell_height=82.0,
            roof_break_col=5,
            roof_base_col=5,
            roof_left_dy=-17.1,
            roof_right_dy=0.0,
        )
    return LawnCalibration(
        rows=5,
        cols=9,
        col_centers=_REPLANTED_DAY_COLS,
        row_centers=_REPLANTED_DAY_ROWS,
        cell_width=76.0,
        cell_height=95.0,
        roof_left_dy=0.0,
        roof_right_dy=0.0,
    )


class LawnPerception:
    """Deterministic lawn perception bound to one terrain and calibration."""

    def __init__(
        self,
        terrain: Terrain | str,
        *,
        calibration: LawnCalibration | None = None,
    ) -> None:
        if isinstance(terrain, Terrain):
            terrain_enum = terrain
        else:
            try:
                terrain_enum = Terrain(str(terrain).lower())
            except ValueError as exc:
                valid = ", ".join(t.value for t in Terrain)
                raise ValueError(
                    f"unsupported terrain {terrain!r}; expected one of {valid}"
                ) from exc
        self.terrain = terrain_enum
        self.calibration = calibration or default_lawn_calibration(terrain_enum)
        cal = self.calibration
        if cal.rows < 1 or cal.cols < 1:
            raise ValueError("calibration rows/cols must be positive")
        if len(cal.col_centers) != cal.cols:
            raise ValueError("col_centers length must equal cols")
        if len(cal.row_centers) != cal.rows:
            raise ValueError("row_centers length must equal rows")
        self.rows = cal.rows
        self.cols = cal.cols
        self.water_rows = cal.water_rows
        self._lawn_roi = self._compute_lawn_roi()

    # ------------------------------------------------------------ geometry
    def _validate_cell(self, row: int, col: int) -> None:
        if type(row) is not int or type(col) is not int:
            raise ValueError(f"cell coordinates must be ints, got {(row, col)!r}")
        if not (1 <= row <= self.rows and 1 <= col <= self.cols):
            raise ValueError(
                f"cell ({row}, {col}) outside {self.rows}x{self.cols} grid"
            )

    def _col_step(self, col: int) -> float:
        centers = self.calibration.col_centers
        if col <= 1:
            return centers[1] - centers[0] if len(centers) > 1 else 1.0
        if col >= len(centers):
            return centers[-1] - centers[-2] if len(centers) > 1 else 1.0
        return 0.5 * (
            (centers[col - 1] - centers[col - 2])
            + (centers[col] - centers[col - 1])
        )

    def _slope_offset(self, col_f: float) -> float:
        """Piecewise-affine roof vertical offset at fractional column ``col_f``."""
        cal = self.calibration
        if self.terrain is not Terrain.ROOF:
            return 0.0
        peak_col = cal.roof_break_col + 0.5
        left_peak_offset = (peak_col - cal.roof_base_col) * cal.roof_left_dy
        if col_f <= peak_col:
            return (col_f - cal.roof_base_col) * cal.roof_left_dy
        return left_peak_offset + (col_f - peak_col) * cal.roof_right_dy

    def cell_center(self, row: int, col: int) -> tuple[int, int]:
        """Return the screen pixel centre of a one-based cell."""
        self._validate_cell(row, col)
        cal = self.calibration
        x = cal.col_centers[col - 1]
        y = cal.row_centers[row - 1] + self._slope_offset(float(col))
        return int(round(x)), int(round(y))

    def cell_polygon(
        self, row: int, col: int
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return cell corners (TL, TR, BR, BL), slanted on roof slopes."""
        self._validate_cell(row, col)
        cal = self.calibration
        cx = cal.col_centers[col - 1]
        cy = cal.row_centers[row - 1] + self._slope_offset(float(col))
        half_w = cal.cell_width / 2.0
        half_h = cal.cell_height / 2.0
        step = self._col_step(col)
        col_left = col - half_w / step
        col_right = col + half_w / step
        offset_left = self._slope_offset(col_left)
        offset_right = self._slope_offset(col_right)
        base_y = cal.row_centers[row - 1]
        y_left = base_y + offset_left
        y_right = base_y + offset_right
        return (
            (cx - half_w, y_left - half_h),
            (cx + half_w, y_right - half_h),
            (cx + half_w, y_right + half_h),
            (cx - half_w, y_left + half_h),
        )

    def _compute_lawn_roi(self) -> Rect:
        xs: list[float] = []
        ys: list[float] = []
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                for x, y in self.cell_polygon(row, col):
                    xs.append(x)
                    ys.append(y)
        x0 = int(np.floor(min(xs)))
        y0 = int(np.floor(min(ys)))
        x1 = int(np.ceil(max(xs)))
        y1 = int(np.ceil(max(ys)))
        x0 = max(0, min(x0, FRAME_WIDTH - 1))
        y0 = max(0, min(y0, FRAME_HEIGHT - 1))
        x1 = max(x0 + 1, min(x1, FRAME_WIDTH))
        y1 = max(y0 + 1, min(y1, FRAME_HEIGHT))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    @property
    def lawn_roi(self) -> Rect:
        return self._lawn_roi

    def cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        """Map a screen pixel to the nearest one-based cell, or ``None``."""
        cal = self.calibration
        col_idx = min(
            range(self.cols),
            key=lambda idx: abs(x - cal.col_centers[idx]),
        )
        cx = cal.col_centers[col_idx]
        if abs(x - cx) > cal.cell_width * 0.65:
            return None
        col = col_idx + 1
        offset = self._slope_offset(float(col))
        row_idx = min(
            range(self.rows),
            key=lambda idx: abs(y - (cal.row_centers[idx] + offset)),
        )
        cy = cal.row_centers[row_idx] + offset
        if abs(y - cy) > cal.cell_height * 0.65:
            return None
        return row_idx + 1, col

    # -------------------------------------------------------------- cursor
    def cursor(self, frame: np.ndarray) -> tuple[int, int] | None:
        """Locate the selected-cell highlight frame and return its cell."""
        validate_frame(frame)
        cal = self.calibration
        roi = self._lawn_roi
        hsv = to_hsv(frame)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        white = (v >= cal.cursor_v_min) & (s <= cal.cursor_white_s_max)
        yellow = (
            (h >= cal.cursor_yellow_h_low)
            & (h <= cal.cursor_yellow_h_high)
            & (s >= cal.cursor_yellow_s_min)
            & (v >= cal.cursor_v_min)
        )
        mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
        mask[roi.y : roi.y2, roi.x : roi.x2] = (
            (white | yellow)[roi.y : roi.y2, roi.x : roi.x2].astype(np.uint8)
            * 255
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        ring_px = max(2, cal.cursor_ring_px)
        best_cell: tuple[int, int] | None = None
        best_score = 0.0
        for contour in contours:
            x, y, w, h_box = cv2.boundingRect(contour)
            if not (
                0.40 * cal.cell_width <= w <= 1.8 * cal.cell_width
                and 0.40 * cal.cell_height <= h_box <= 1.8 * cal.cell_height
            ):
                continue
            patch = mask[y : y + h_box, x : x + w] > 0
            if patch.size == 0 or min(w, h_box) <= 2 * ring_px:
                continue
            ring = np.ones((h_box, w), dtype=bool)
            ring[ring_px:-ring_px, ring_px:-ring_px] = False
            ring_area = int(ring.sum())
            if ring_area <= 0:
                continue
            ring_frac = float((patch & ring).sum()) / ring_area
            interior = patch[ring_px:-ring_px, ring_px:-ring_px]
            interior_frac = float(interior.mean()) if interior.size else 0.0
            if (
                ring_frac < cal.cursor_min_ring_frac
                or interior_frac > cal.cursor_max_interior_frac
            ):
                continue
            moments = cv2.moments(patch.astype(np.uint8))
            if abs(moments["m00"]) < 1e-6:
                continue
            cx = x + float(moments["m10"] / moments["m00"])
            cy = y + float(moments["m01"] / moments["m00"])
            cell = self.cell_at(cx, cy)
            if cell is None:
                continue
            score = ring_frac - 0.25 * interior_frac
            if best_cell is not None and cell != best_cell:
                return None  # Two plausible highlights: never guess a shovel target.
            if score > best_score:
                best_score = score
                best_cell = cell
        if best_cell is not None:
            return best_cell
        return self._cursor_brackets(hsv)

    def _cursor_brackets(self, hsv: np.ndarray) -> tuple[int, int] | None:
        """Detect Replanted's 4-corner yellow bracket cursor inside a cell."""
        cal = self.calibration
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        yellow = (
            (h >= cal.cursor_yellow_h_low)
            & (h <= cal.cursor_yellow_h_high)
            & (s >= cal.cursor_yellow_s_min)
            & (v >= cal.cursor_bracket_v_min)
        )
        half_w = cal.cell_width / 2.0
        half_h = cal.cell_height / 2.0
        best_cell: tuple[int, int] | None = None
        best_score = 0
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                cx, cy = self.cell_center(row, col)
                x0 = max(0, int(round(cx - half_w)))
                x1 = min(FRAME_WIDTH, int(round(cx + half_w)))
                y0 = max(0, int(round(cy - half_h)))
                y1 = min(FRAME_HEIGHT, int(round(cy + half_h)))
                patch = yellow[y0:y1, x0:x1]
                ph, pw = patch.shape
                if ph < 20 or pw < 20:
                    continue
                iy0, iy1 = ph // 4, (3 * ph) // 4
                ix0, ix1 = pw // 4, (3 * pw) // 4
                interior = patch[iy0:iy1, ix0:ix1]
                if interior.size and float(interior.mean()) > cal.cursor_bracket_max_interior_frac:
                    continue
                ring = patch.copy()
                ring[iy0:iy1, ix0:ix1] = False
                mid_y, mid_x = ph // 2, pw // 2
                corners = (
                    int(ring[:mid_y, :mid_x].sum()),
                    int(ring[:mid_y, mid_x:].sum()),
                    int(ring[mid_y:, :mid_x].sum()),
                    int(ring[mid_y:, mid_x:].sum()),
                )
                min_px = max(
                    15, int(round(cal.cursor_bracket_min_corner_frac * ph * pw))
                )
                min_corner = min(corners)
                if min_corner < min_px:
                    continue
                if best_cell is not None:
                    return None  # Two plausible highlights: never guess a shovel target.
                best_cell = (row, col)
                best_score = min_corner
        return best_cell if best_score > 0 else None

    # --------------------------------------------------------- sun / coins
    def _blob_centroids(
        self,
        hsv_crop: np.ndarray,
        mask: np.ndarray,
        *,
        min_area: float,
        max_area: float,
        min_circularity: float,
        offset: tuple[int, int],
    ) -> list[tuple[float, float]]:
        kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel3)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(
            mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        points: list[tuple[float, float]] = []
        ox, oy = offset
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not min_area <= area <= max_area:
                continue
            if circularity(contour, area) < min_circularity:
                continue
            centroid = contour_centroid(contour)
            if centroid is None:
                continue
            points.append((centroid[0] + ox, centroid[1] + oy))
        points.sort(key=lambda p: (p[1], p[0]))
        return points

    def sun_centroids(self, frame: np.ndarray) -> tuple[tuple[float, float], ...]:
        """Return HSV-detected sun centroids inside the lawn ROI."""
        validate_frame(frame)
        cal = self.calibration
        roi = self._lawn_roi
        hsv = to_hsv(roi.crop(frame))
        mask = hsv_mask(hsv, cal.sun_hsv_low, cal.sun_hsv_high)
        points = self._blob_centroids(
            hsv,
            mask,
            min_area=cal.sun_min_area,
            max_area=cal.sun_max_area,
            min_circularity=cal.sun_min_circularity,
            offset=(roi.x, roi.y),
        )
        return tuple(points)

    def coin_centroids(self, frame: np.ndarray) -> tuple[tuple[float, float], ...]:
        """Return HSV-detected gold and silver coin centroids on the lawn."""
        validate_frame(frame)
        cal = self.calibration
        roi = self._lawn_roi
        hsv = to_hsv(roi.crop(frame))
        gold_mask = hsv_mask(hsv, cal.coin_hsv_low, cal.coin_hsv_high)
        silver_mask = hsv_mask(hsv, cal.silver_coin_hsv_low, cal.silver_coin_hsv_high)
        points = self._blob_centroids(
            hsv,
            gold_mask,
            min_area=cal.coin_min_area,
            max_area=cal.coin_max_area,
            min_circularity=cal.coin_min_circularity,
            offset=(roi.x, roi.y),
        )
        points.extend(
            self._blob_centroids(
                hsv,
                silver_mask,
                min_area=cal.coin_min_area,
                max_area=cal.coin_max_area,
                min_circularity=cal.silver_coin_min_circularity,
                offset=(roi.x, roi.y),
            )
        )
        points.sort(key=lambda p: (p[1], p[0]))
        return tuple(points)

    # ------------------------------------------------------------- threats
    def _scan_threats(
        self, frame: np.ndarray, *, individual: bool = False
    ) -> tuple[tuple[Threat, ...], tuple[float, ...]]:
        validate_frame(frame)
        cal = self.calibration
        hsv_full = to_hsv(frame)
        roi = self._lawn_roi
        threats: list[Threat] = []
        scores: list[float] = []
        kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cell_area = cal.cell_width * cal.cell_height

        for row in range(1, self.rows + 1):
            base_y = cal.row_centers[row - 1]
            col_offsets = [
                self._slope_offset(float(col))
                for col in range(1, self.cols + 1)
            ]
            y0 = int(
                max(
                    0,
                    round(base_y + min(col_offsets) - cal.cell_height / 2),
                )
            )
            y1 = int(
                min(
                    FRAME_HEIGHT,
                    round(base_y + max(col_offsets) + cal.cell_height / 2),
                )
            )
            x0, x1 = roi.x, roi.x2
            if y1 <= y0 or x1 <= x0:
                scores.append(0.0)
                continue
            band = frame[y0:y1, x0:x1]
            band_hsv = hsv_full[y0:y1, x0:x1]
            background = np.median(band[::4, ::4].reshape(-1, 3), axis=0)
            diff = np.max(
                np.abs(band.astype(np.int16) - background.astype(np.int16)),
                axis=2,
            )
            prior = hsv_mask(
                band_hsv, cal.zombie_hsv_low, cal.zombie_hsv_high
            )
            mask = ((diff >= cal.zombie_diff_threshold) & prior).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            min_w = cal.cell_width * cal.zombie_min_width_ratio
            min_h = cal.cell_height * cal.zombie_min_height_ratio
            blobs: list[tuple[int, float, float]] = []
            for contour in contours:
                bx, by, bw, bh = cv2.boundingRect(contour)
                if bw < min_w or bh < min_h:
                    continue
                area = float(cv2.contourArea(contour))
                if area < cal.zombie_min_area:
                    continue
                cx = x0 + bx + bw / 2.0
                cell = self.cell_at(cx, y0 + by + bh / 2.)
                if not cell or cell[0] != row:
                    continue
                col = cell[1]
                blobs.append((col, area, cx))
            if not blobs:
                scores.append(0.0)
                continue
            leftmost_col = min(blob[0] for blob in blobs)
            total_area = sum(blob[1] for blob in blobs)
            proximity = 1.0 + (self.cols - leftmost_col) / float(self.cols)
            score = float(min(1.0, total_area / cell_area * proximity))
            score = round(score, 4)
            scores.append(score)
            if individual:
                threats.extend(Threat(row, col, min(1., area / cell_area))
                               for col, area, _ in sorted(blobs))
            elif score > 0.0:
                threats.append(Threat(row=row, col=leftmost_col, score=score))
        return tuple(threats), tuple(scores)

    def threats(self, frame: np.ndarray) -> tuple[Threat, ...]:
        """Return rows containing zombies with ``(row, col, score)``."""
        return self._scan_threats(frame)[0]

    def zombies(self, frame: np.ndarray) -> tuple[Threat, ...]:
        """Keep all separated blobs for rebound and splash geometry."""
        return self._scan_threats(frame, individual=True)[0]

    def row_threat_scores(self, frame: np.ndarray) -> tuple[float, ...]:
        """Return the threat score for every row (0.0 when clear)."""
        return self._scan_threats(frame)[1]

    # ------------------------------------------------------------ pumpkins
    def _cell_bbox(self, row: int, col: int) -> Rect:
        cal = self.calibration
        cx, cy = self.cell_center(row, col)
        half_w = cal.cell_width * 0.45
        half_h = cal.cell_height * 0.45
        x0 = int(max(0, round(cx - half_w)))
        y0 = int(max(0, round(cy - half_h)))
        x1 = int(min(FRAME_WIDTH, round(cx + half_w)))
        y1 = int(min(FRAME_HEIGHT, round(cy + half_h)))
        return Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def _pumpkin_at(
        self, frame: np.ndarray, row: int, col: int
    ) -> PumpkinStatus | None:
        cal = self.calibration
        rect = self._cell_bbox(row, col)
        hsv = to_hsv(rect.crop(frame))
        mask = hsv_mask(hsv, cal.pumpkin_hsv_low, cal.pumpkin_hsv_high)
        count = int(mask.sum())
        if count == 0:
            return None
        coverage = count / float(mask.size)
        if coverage < cal.pumpkin_min_coverage:
            return None
        ys, xs = np.nonzero(mask)
        bbox_w = int(xs.max() - xs.min() + 1)
        bbox_h = int(ys.max() - ys.min() + 1)
        if (
            bbox_w < 0.55 * cal.cell_width
            or bbox_h < 0.50 * cal.cell_height
        ):
            # Compact orange blobs (suns/coins) are not pumpkin shells.
            return None
        damage = float(
            np.clip(1.0 - coverage / cal.pumpkin_full_coverage, 0.0, 1.0)
        )
        return PumpkinStatus(
            row=row, col=col, damage=damage, coverage=coverage
        )

    def pumpkin_damage(self, frame: np.ndarray, row: int, col: int) -> float | None:
        """Return pumpkin damage in ``[0, 1]``, or ``None`` if absent."""
        validate_frame(frame)
        self._validate_cell(row, col)
        status = self._pumpkin_at(frame, row, col)
        return None if status is None else status.damage

    def pumpkins(self, frame: np.ndarray) -> tuple[PumpkinStatus, ...]:
        """Scan every cell and return detected pumpkin statuses."""
        validate_frame(frame)
        found: list[PumpkinStatus] = []
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                status = self._pumpkin_at(frame, row, col)
                if status is not None:
                    found.append(status)
        return tuple(found)

    # -------------------------------------------------------------- mowers
    def mower_roi(self, row: int) -> Rect:
        """Return the calibrated mower search rectangle for one row."""
        if type(row) is not int or not 1 <= row <= self.rows:
            raise ValueError(f"row must be in 1..{self.rows}, got {row!r}")
        cal = self.calibration
        lawn_left = cal.col_centers[0] - cal.cell_width / 2.0
        row_y = cal.row_centers[row - 1] + self._slope_offset(1.0)
        x0 = int(round(lawn_left - cal.mower_roi_width))
        x1 = int(round(lawn_left + cal.mower_roi_margin))
        y0 = int(round(row_y - cal.cell_height / 2.0))
        y1 = int(round(row_y + cal.cell_height / 2.0))
        x0 = max(0, min(x0, FRAME_WIDTH - 1))
        x1 = max(x0 + 1, min(x1, FRAME_WIDTH))
        y0 = max(0, min(y0, FRAME_HEIGHT - 1))
        y1 = max(y0 + 1, min(y1, FRAME_HEIGHT))
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def _mower_at(self, frame: np.ndarray, row: int, hsv_full: np.ndarray) -> float | None:
        cal = self.calibration
        roi = self.mower_roi(row)
        crop_hsv = hsv_full[roi.y : roi.y2, roi.x : roi.x2]
        red = hsv_mask(crop_hsv, cal.mower_hsv_low_1, cal.mower_hsv_high_1)
        red |= hsv_mask(crop_hsv, cal.mower_hsv_low_2, cal.mower_hsv_high_2)
        mask = red.astype(np.uint8) * 255
        kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        total_area = 0.0
        weighted_x = 0.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < cal.mower_min_part_area:
                continue
            centroid = contour_centroid(contour)
            if centroid is None:
                continue
            total_area += area
            weighted_x += area * (float(centroid[0]) + roi.x)
        if total_area < cal.mower_min_area:
            return None
        return weighted_x / total_area

    def mowers(self, frame: np.ndarray) -> tuple[float | None, ...]:
        """Return each row's mower centre x, or ``None`` if it is missing."""
        validate_frame(frame)
        hsv_full = to_hsv(frame)
        return tuple(
            self._mower_at(frame, row, hsv_full)
            for row in range(1, self.rows + 1)
        )

    def mower_integrity(self, frame: np.ndarray) -> tuple[bool, ...]:
        """Return per-row mower presence flags."""
        return tuple(x is not None for x in self.mowers(frame))

    def mower_intact(self, frame: np.ndarray, row: int) -> bool:
        if type(row) is not int or not 1 <= row <= self.rows:
            raise ValueError(f"row must be in 1..{self.rows}, got {row!r}")
        validate_frame(frame)
        hsv_full = to_hsv(frame)
        return self._mower_at(frame, row, hsv_full) is not None
