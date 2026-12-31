#!/Users/minazuki/.venvs/main/bin/python3
"""Self-contained Live Day-Level Auto-Player for Plants vs. Zombies: Replanted (PS5).

Uses pvz_agent's ShmReader, TcpClient, HudParser, and profile_geometry to run a
closed-loop Day-level player supporting ``clear``, ``spudow``, and ``sunny_days``
modes.  Dry-run by default; pass ``--execute`` to send PS5 controller inputs.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pvz_agent.calibration import load_frame_720p, profile_geometry
from pvz_agent.planner.cards import PLANTS, normalize_plant_name
from pvz_agent.transport.shm_reader import Frame, ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision import HudCalibration, HudParser, LawnPerception, Rect
from pvz_agent.vision.common import to_hsv, validate_frame
from pvz_agent.vision.screen_classifier import Screen, ScreenClassifier

DEFAULT_PROFILE = "~/.pvz_agent/profiles/day_1_7_calibrated.json"
DEFAULT_REF_EMPTY = "~/.pvz_agent/frames/live_019_1_7_active.png"
DEFAULT_DECK = "peashooter,sunflower,cherry_bomb,wall_nut,potato_mine,snow_pea"
FRAMES_DIR = Path("~/.pvz_agent/frames").expanduser()

# Standard Day Adventure seed costs (fallback when not found in PLANTS).
PLANT_COSTS: dict[str, int] = {
    "peashooter": 100,
    "sunflower": 50,
    "cherry_bomb": 150,
    "wall_nut": 50,
    "tall_nut": 125,
    "potato_mine": 25,
    "snow_pea": 175,
    "repeater": 200,
    "threepeater": 325,
    "squash": 50,
    "jalapeno": 125,
    "puff_shroom": 0,
    "sun_shroom": 25,
    "fume_shroom": 75,
    "grave_buster": 75,
    "hypno_shroom": 75,
    "scaredy_shroom": 25,
    "ice_shroom": 75,
    "doom_shroom": 125,
    "lily_pad": 25,
    "tangle_kelp": 25,
    "sea_shroom": 0,
    "plantern": 25,
    "cactus": 125,
    "blover": 100,
    "magnet_shroom": 100,
}

# One-shot / consumable plants excluded from "eaten by zombie" re-defense tracking.
CONSUMABLE_PLANTS: frozenset[str] = frozenset(
    {
        "cherry_bomb",
        "jalapeno",
        "potato_mine",
        "squash",
        "ice_shroom",
        "doom_shroom",
        "blover",
        "tangle_kelp",
    }
)
EATEN_REDEFENSE_WINDOW_S = 18.0
SUN_RESERVE_EMERGENCY = 150
SUN_AGGRESSIVE_SPEND_THRESHOLD = 200
SUN_ORB_PHANTOM_MAX_VISITS = 2
SUN_ORB_PHANTOM_COOLDOWN_S = 10.0

# Anchor and vision thresholds calibrated on real 1280x720 SDR PS5 captures.
ANCHOR_RMSE_MAX = 38.0
ANCHOR_LOST_SECONDS = 3.0

# Yellow corner-bracket `[ ]` cursor HSV signature (covers both dimmed pause
# V~162..199 and full-brightness active lawn V~200..255).
CURSOR_H_LOW = 18
CURSOR_H_HIGH = 38
CURSOR_S_MIN = 140
CURSOR_V_MIN = 155
CURSOR_CORNER_BOX = 20
CURSOR_MIN_CORNER_PX = 12
CURSOR_MIN_CORNERS = 3
CURSOR_MIN_TOTAL_PX = 80
CURSOR_MAX_INTERIOR_FRAC = 0.55

# Selected seed-card pop-up detection: the active card rises into the wooden
# top rail above slot_rect.y, diverging sharply from unselected slots.
SELECTED_TOP_RAIL_MAD_MIN = 15.0
SELECTED_TOP_RAIL_RATIO_MIN = 2.5
SELECTED_TOP_RAIL_MARGIN_MIN = 10.0

# Sun OCR: tightened inside the cream number plate (excluding dark wood border).
SUN_ROI_TIGHT: tuple[int, int, int, int] = (22, 86, 58, 24)
SUN_MAX_VALUE = 9990
SUN_MAX_SINGLE_JUMP = 300
SUN_OCR_INTERVAL = 3.5

# End-of-level reward seed-card / zombie-note pickup thresholds.
REWARD_MIN_ELAPSED_S = 45.0
REWARD_STATIONARY_S = 4.0
REWARD_FINAL_WAVE_STATIONARY_S = 0.8
REWARD_FINAL_WAVE_PROGRESS = 0.92
REWARD_CLICK_COOLDOWN_S = 3.0
REWARD_COLS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
REWARD_DIFF_THRESH = 32
REWARD_WHITE_V_MIN = 220
REWARD_WHITE_S_MAX = 40
REWARD_MAX_SUN_HALO_FRAC = 0.25

# Active sun-orb detection inside the lawn area (x=290..1000, y=150..670).
SUN_ORB_LAWN_X = (290, 1000)
SUN_ORB_LAWN_Y = (150, 670)
SUN_ORB_CORE_V_MIN = 242
SUN_ORB_CORE_S_MAX = 130
SUN_ORB_CORE_MIN_AREA = 45
SUN_ORB_CORE_MIN_DIM = 9
SUN_ORB_CORE_MAX_ASPECT = 1.6
SUN_ORB_HALO_RADIUS = 35
SUN_ORB_HALO_MIN_PX = 350
SUN_SWEEP_FALLBACK_INTERVAL = 5.0

# Default calibrated Day lawn centers for standalone detect_sun_orbs(frame).
DEFAULT_COL_CENTERS: tuple[float, ...] = (
    332.0, 408.0, 484.0, 560.0, 636.0, 712.0, 788.0, 864.0, 940.0
)
DEFAULT_ROW_CENTERS: tuple[float, ...] = (232.0, 327.0, 422.0, 517.0, 612.0)

_DEFAULT_OCR_ENGINE: Any = None

# Red lawn mower HSV signature inside LawnPerception.mower_roi(row).
MOWER_RED_H_LOW_MAX = 10
MOWER_RED_H_HIGH_MIN = 168
MOWER_RED_S_MIN = 100
MOWER_RED_V_MIN = 70
MOWER_MIN_RED_PX = 120

# Seed-card readiness: bright cream paper on both top header and bottom price bar.
# Calibrated on live_019_1_7_active.png:
#   Ready & affordable (S2): top_p80=242, price_p80=235
#   Unaffordable (S1, S6):   top_p80=123..126, price_p80=124..125
#   On cooldown (S3..S5):    top_p80=58..63, price_p80=59..60
CARD_READY_V_P80_MIN = 175.0

# Zombie diff detection thresholds against clean empty lawn reference.
ZOMBIE_DIFF_THRESH = 32
ZOMBIE_MIN_CELL_FRAC = 0.10
ZOMBIE_CURSOR_CELL_FRAC = 0.22
PLANT_GONE_DIFF_FRAC = 0.08
PLANT_VERIFY_DIFF_RISE = 0.05

# Victory / Game Over / Trophy OCR keywords.
VICTORY_KEYWORDS = (
    "关卡完成",
    "你赢了",
    "获得新植物",
    "胜利",
    "完美通关",
    "下一关",
    "LEVEL COMPLETE",
    "YOU WIN",
    "YOU GOT A NEW PLANT",
    "VICTORY",
    "NEXT LEVEL",
)
GAME_OVER_KEYWORDS = (
    "游戏结束",
    "僵尸吃掉了你的脑子",
    "再来一次",
    "你输了",
    "GAME OVER",
    "THE ZOMBIES ATE YOUR BRAINS",
)
TROPHY_KEYWORDS = ("赢得奖杯", "已获得奖杯", "奖杯", "TROPHY EARNED")

# Left-stick sweep pattern for collecting falling sun & coins across the lawn.
SWEEP_PATTERN: tuple[tuple[int, int, int], ...] = (
    (22000, -10000, 200),
    (22000, 12000, 200),
    (-22000, 12000, 200),
    (-22000, -10000, 200),
)


# --------------------------------------------------------------------------- #
# Offline-testable vision helpers
# --------------------------------------------------------------------------- #
def load_anchor_template(profile_path: Path, config: dict[str, Any]) -> tuple[int, int, np.ndarray]:
    """Load the anchor (x, y, bgr_template) specified in a profile JSON."""
    ax, ay, rel_path = config["anchor"]
    tmpl_path = (profile_path.parent / rel_path).resolve()
    tmpl = cv2.imread(str(tmpl_path), cv2.IMREAD_COLOR)
    if tmpl is None:
        raise ValueError(f"failed to load anchor template: {tmpl_path}")
    return int(ax), int(ay), tmpl


def anchor_rmse(frame: np.ndarray, anchor: tuple[int, int, np.ndarray]) -> float:
    """Return pixel RMSE between the frame and the calibrated active-lawn anchor."""
    validate_frame(frame)
    ax, ay, tmpl = anchor
    h, w = tmpl.shape[:2]
    crop = frame[ay : ay + h, ax : ax + w]
    diff = crop.astype(np.float32) - tmpl.astype(np.float32)
    return float(np.sqrt(np.mean(diff * diff)))


def detect_cursor(
    frame: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
) -> tuple[int, int] | None:
    """Detect the active yellow corner-bracket ``[ ]`` grid cursor cell ``(row, col)``.

    Returns ``(row, col)`` (1-based) when a single cell matches the 4-corner
    yellow bracket signature, or ``None`` if the cursor is hidden/not visible.
    """
    validate_frame(frame)
    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ymask = (
        (h >= CURSOR_H_LOW)
        & (h <= CURSOR_H_HIGH)
        & (s >= CURSOR_S_MIN)
        & (v >= CURSOR_V_MIN)
    )

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    cb = min(CURSOR_CORNER_BOX, cw // 3, ch // 3)

    best_cell: tuple[int, int] | None = None
    best_score: tuple[int, int] = (0, 0)

    for (r, c), (cx, cy) in centers.items():
        x0 = max(0, cx - cw // 2)
        y0 = max(0, cy - ch // 2)
        x1 = min(frame.shape[1], x0 + cw)
        y1 = min(frame.shape[0], y0 + ch)
        sub = ymask[y0:y1, x0:x1]
        sh, sw = sub.shape
        if sh < 2 * cb + 4 or sw < 2 * cb + 4:
            continue

        c_tl = int(sub[:cb, :cb].sum())
        c_tr = int(sub[:cb, -cb:].sum())
        c_bl = int(sub[-cb:, :cb].sum())
        c_br = int(sub[-cb:, -cb:].sum())
        corners_hit = sum(1 for k in (c_tl, c_tr, c_bl, c_br) if k >= CURSOR_MIN_CORNER_PX)
        total_corner_px = c_tl + c_tr + c_bl + c_br

        if corners_hit < CURSOR_MIN_CORNERS or total_corner_px < CURSOR_MIN_TOTAL_PX:
            continue

        # Reject solid yellow blobs (e.g. a falling sun centered on a tile).
        interior = sub[cb:-cb, cb:-cb]
        if interior.size > 0 and float(interior.mean()) > CURSOR_MAX_INTERIOR_FRAC:
            continue

        score = (corners_hit, total_corner_px)
        if score > best_score:
            best_score = score
            best_cell = (r, c)

    return best_cell


def detect_mowers(frame: np.ndarray, lawn: LawnPerception) -> list[bool]:
    """Return a list of booleans indicating whether each row's lawn mower is present."""
    validate_frame(frame)
    hsv = to_hsv(frame)
    present: list[bool] = []
    for row in range(1, lawn.rows + 1):
        roi = lawn.mower_roi(row).clamp()
        crop = roi.crop(hsv)
        h, s, v = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
        red = (
            ((h <= MOWER_RED_H_LOW_MAX) | (h >= MOWER_RED_H_HIGH_MIN))
            & (s >= MOWER_RED_S_MIN)
            & (v >= MOWER_RED_V_MIN)
        )
        present.append(int(red.sum()) >= MOWER_MIN_RED_PX)
    return present


def card_ready(frame: np.ndarray, hud_cal: HudCalibration, slot: int) -> bool:
    """Return True iff seed slot ``slot`` (1-based) is bright, off cooldown, and affordable."""
    validate_frame(frame)
    rect = hud_cal.slot_rect(slot).clamp()
    crop_bgr = rect.crop(frame)
    v = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    h, w = v.shape
    mx = min(6, max(1, w // 8))
    top_strip = v[int(h * 0.06) : int(h * 0.20), mx : w - mx]
    price_bar = v[int(h * 0.76) : int(h * 0.94), mx : w - mx]
    if top_strip.size == 0 or price_bar.size == 0:
        return False
    top_p80 = float(np.percentile(top_strip, 80))
    price_p80 = float(np.percentile(price_bar, 80))
    return top_p80 >= CARD_READY_V_P80_MIN and price_p80 >= CARD_READY_V_P80_MIN


def detect_selected_slot(
    frame: np.ndarray,
    n_slots: int | HudCalibration = 6,
) -> int | None:
    """Detect the currently selected seed slot (1-based) via its pop-up signature.

    On PS5 PvZ: Replanted, the selected seed card physically pops up above the
    normal card row into the uniform wooden top rail (``y = slot_y - 9 .. slot_y - 2``),
    regardless of whether the card is bright/affordable or dimmed/unaffordable.
    Comparing each slot's top-rail strip against the elementwise median across
    all slots isolates the popped-up card with >40x margin even when all cards
    are bright, and returns ``None`` when no card is popped up.
    """
    validate_frame(frame)
    if isinstance(n_slots, HudCalibration):
        hud_cal = n_slots
        slot_count = hud_cal.slot_count
    else:
        slot_count = int(n_slots)
        hud_cal = HudCalibration(
            slot_origin=(116, 22),
            slot_size=(59, 83),
            slot_gap=10,
            slot_count=slot_count,
        )

    if slot_count < 3:
        return None

    strips: list[np.ndarray] = []
    for slot in range(1, slot_count + 1):
        r = hud_cal.slot_rect(slot).clamp()
        y0 = max(0, r.y - 9)
        y1 = max(y0 + 1, r.y - 2)
        mx = min(6, max(1, r.w // 8))
        x0 = min(frame.shape[1] - 1, r.x + mx)
        x1 = max(x0 + 1, min(frame.shape[1], r.x + r.w - mx))
        strips.append(frame[y0:y1, x0:x1].astype(np.float32))

    # Resize guard in case edge clamping changed width on an extreme slot.
    min_h = min(st.shape[0] for st in strips)
    min_w = min(st.shape[1] for st in strips)
    if min_h <= 0 or min_w <= 0:
        return None
    aligned = np.stack([st[:min_h, :min_w] for st in strips], axis=0)
    ref_rail = np.median(aligned, axis=0)
    scores = [float(np.mean(np.abs(aligned[i] - ref_rail))) for i in range(slot_count)]

    order = sorted(range(slot_count), key=lambda i: scores[i], reverse=True)
    best_idx = order[0]
    best = scores[best_idx]
    second = scores[order[1]]
    if (
        best >= SELECTED_TOP_RAIL_MAD_MIN
        and best >= second * SELECTED_TOP_RAIL_RATIO_MIN
        and best >= second + SELECTED_TOP_RAIL_MARGIN_MIN
    ):
        return best_idx + 1
    return None


def _get_default_ocr_engine() -> Any:
    global _DEFAULT_OCR_ENGINE
    if _DEFAULT_OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _DEFAULT_OCR_ENGINE = RapidOCR()
    return _DEFAULT_OCR_ENGINE


def _parse_sun_tokens(raw_result: Any) -> int | None:
    """Extract the highest-confidence valid sun value (multiple of 25) from RapidOCR output."""
    items = raw_result[0] if isinstance(raw_result, tuple) else raw_result
    if not items:
        return None
    best_val: int | None = None
    best_conf = -1.0
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        text = str(item[1])
        conf = float(item[2]) if len(item) >= 3 else 0.0
        digits = "".join(ch for ch in text if ch.isdigit())
        if not digits:
            continue
        val = int(digits)
        if 0 <= val <= SUN_MAX_VALUE and val % 5 == 0 and conf > best_conf:
            best_conf = conf
            best_val = val
    return best_val


def read_sun(
    frame: np.ndarray,
    ocr_engine: Any = None,
    sun_roi: tuple[int, int, int, int] = SUN_ROI_TIGHT,
) -> int | None:
    """Read the sun counter from the tightened cream plate ROI using RapidOCR.

    Upscales 3x with ``INTER_CUBIC`` and pads with a clean white-cream border
    so RapidOCR reliably reads 2-4 digit sun totals; validates ``val % 25 == 0``.
    """
    validate_frame(frame)
    x, y, w, h = sun_roi
    crop = frame[y : y + h, x : x + w]
    if crop.size == 0:
        return None

    engine = ocr_engine if ocr_engine is not None else _get_default_ocr_engine()
    up3 = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    up3_pad = cv2.copyMakeBorder(
        up3, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=(240, 240, 240)
    )
    val = _parse_sun_tokens(engine(up3_pad))
    if val is not None:
        return val

    # Backup pass: Otsu binary grayscale with white border.
    gray = cv2.cvtColor(up3, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_pad = cv2.copyMakeBorder(thr, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
    return _parse_sun_tokens(engine(thr_pad))


def detect_sun_orbs(
    frame: np.ndarray,
    centers: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Detect active sun orbs on the lawn and return sorted unique ``(row, col)`` cells.

    Looks for circular bright white-yellow cores (``V >= 242, S <= 130``) surrounded
    by a strong yellow halo (``H in 18..38, S >= 100, V >= 200``) inside
    ``x=290..1000, y=150..670``.
    """
    validate_frame(frame)
    if centers is None:
        centers = {
            (r + 1, c + 1): (int(round(cx)), int(round(cy)))
            for r, cy in enumerate(DEFAULT_ROW_CENTERS)
            for c, cx in enumerate(DEFAULT_COL_CENTERS)
        }

    x0, x1 = SUN_ORB_LAWN_X
    y0, y1 = SUN_ORB_LAWN_Y
    roi = frame[y0:y1, x0:x1]
    hsv = to_hsv(roi)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    core = ((v >= SUN_ORB_CORE_V_MIN) & (s <= SUN_ORB_CORE_S_MAX)).astype(np.uint8)
    halo = (
        (h >= 18) & (h <= 38) & (s >= 100) & (v >= 200)
    ).astype(np.uint8)

    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(core)
    found: set[tuple[int, int]] = set()
    rad = SUN_ORB_HALO_RADIUS

    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < SUN_ORB_CORE_MIN_AREA:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < SUN_ORB_CORE_MIN_DIM or bh < SUN_ORB_CORE_MIN_DIM:
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > SUN_ORB_CORE_MAX_ASPECT:
            continue

        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        hx0 = max(0, int(cx) - rad)
        hx1 = min(roi.shape[1], int(cx) + rad)
        hy0 = max(0, int(cy) - rad)
        hy1 = min(roi.shape[0], int(cy) + rad)
        halo_px = int(halo[hy0:hy1, hx0:hx1].sum())
        if halo_px < SUN_ORB_HALO_MIN_PX:
            continue

        fx = cx + x0
        fy = cy + y0
        nearest_cell = min(
            centers.items(),
            key=lambda kv: (kv[1][0] - fx) ** 2 + (kv[1][1] - fy) ** 2,
        )[0]
        found.add(nearest_cell)

    return sorted(found)


def filter_sun_reading(
    raw_val: int | None,
    prev_sun: int | None,
    pending_jump: int | None,
) -> tuple[int | None, int | None]:
    """Filter a raw sun OCR reading against outliers (e.g. ``125 -> 4125``).

    Returns ``(accepted_sun, next_pending_jump)``.  Values must be multiples of
    25 in ``[0, SUN_MAX_VALUE]``.  When ``prev_sun`` is set and
    ``raw_val - prev_sun > SUN_MAX_SINGLE_JUMP``, two consecutive matching
    readings are required before accepting the jump.
    """
    if raw_val is None or raw_val < 0 or raw_val > SUN_MAX_VALUE or raw_val % 5 != 0:
        return prev_sun, None
    if prev_sun is not None and raw_val - prev_sun > SUN_MAX_SINGLE_JUMP:
        if pending_jump == raw_val:
            return raw_val, None
        return prev_sun, raw_val
    return raw_val, None


def detect_zombies(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    planted_cells: set[tuple[int, int]] | dict[tuple[int, int], str],
    *,
    min_col: int = 2,
    cursor_cell: tuple[int, int] | None = None,
) -> tuple[dict[int, bool], dict[int, int | None]]:
    """Detect zombie presence per row by diffing cols ``min_col..9`` against ``ref_empty``.

    Cells in ``planted_cells`` are masked out, as are bright yellow sun orbs,
    bright green projectiles/grass/plant previews, and low-diff cursor previews.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    diff = np.max(
        np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
    )
    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out bright yellow suns/coins, saturated green grass/peas/previews,
    # and animated cyan-blue pool water shimmer (H in 82..125, S >= 35) so
    # empty pool lanes (rows 3..4) NEVER false-trigger as zombies!
    is_sun = (
        ((h >= 18) & (h <= 40) & (s >= 90) & (v >= 175))
        | ((s < 50) & (v >= 240))
    )
    is_green = (h >= 38) & (h <= 82) & (s >= 110) & (v >= 40)
    is_water = (h >= 82) & (h <= 125) & (s >= 35) & (v >= 95)
    fg = (diff > ZOMBIE_DIFF_THRESH) & (~is_sun) & (~is_green) & (~is_water)

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    row_has_zombie: dict[int, bool] = {}
    earliest_col: dict[int, int | None] = {}

    for r in range(1, lawn.rows + 1):
        hit_cols: list[int] = []
        for c in range(min_col, lawn.cols + 1):
            if (r, c) in planted_cells:
                continue
            cx, cy = centers[(r, c)]
            # Zombies stand slightly taller than the tile center; shift box up slightly.
            x0 = max(0, cx - cw // 2 + 6)
            x1 = min(frame.shape[1], cx + cw // 2 - 6)
            y0 = max(0, cy - ch // 2 - 8)
            y1 = min(frame.shape[0], cy + ch // 2 - 6)
            sub = fg[y0:y1, x0:x1]
            if sub.size == 0:
                continue
            thresh = ZOMBIE_CURSOR_CELL_FRAC if cursor_cell == (r, c) else ZOMBIE_MIN_CELL_FRAC
            if float(sub.mean()) >= thresh:
                hit_cols.append(c)
        row_has_zombie[r] = bool(hit_cols)
        earliest_col[r] = min(hit_cols) if hit_cols else None

    return row_has_zombie, earliest_col


def cell_diff_fraction(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    row: int,
    col: int,
) -> float:
    """Fraction of pixels inside ``(row, col)`` differing significantly from ``ref_empty``."""
    cx, cy = centers[(row, col)]
    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    x0 = max(0, cx - cw // 2 + 10)
    x1 = min(frame.shape[1], cx + cw // 2 - 10)
    y0 = max(0, cy - ch // 2 + 10)
    y1 = min(frame.shape[0], cy + ch // 2 - 10)
    crop = frame[y0:y1, x0:x1].astype(np.int16)
    ref = ref_empty[y0:y1, x0:x1].astype(np.int16)
    diff = np.max(np.abs(crop - ref), axis=2)
    return float((diff > ZOMBIE_DIFF_THRESH).mean()) if diff.size else 0.0


def detect_wave_progress(frame: np.ndarray) -> float:
    """Return wave progress in ``[0.0, 1.0]`` from the bottom-right HUD bar (pure NumPy).

    Returns ``0.0`` when the wave progress bar is not yet visible (e.g. before
    the first zombie spawns).  Calibrated on 1280x720 PS5 Replanted captures
    where the bar interior spans ``x=1075..1223, y=696..700`` below a dark
    frame border at ``y=692..694``.
    """
    validate_frame(frame)
    frame_top = to_hsv(frame[692:694, 1075:1223])
    dark_top = float((frame_top[:, :, 2] < 75).mean())
    if dark_top < 0.50:
        return 0.0
    track = to_hsv(frame[696:700, 1075:1223])
    lime = (
        (track[:, :, 0] >= 28)
        & (track[:, :, 0] <= 52)
        & (track[:, :, 1] >= 120)
        & (track[:, :, 2] >= 150)
    )
    col_lime = lime.mean(axis=0) > 0.5
    return float(col_lime.mean())


def detect_reward_card(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    planted: set[tuple[int, int]] | dict[tuple[int, int], str] | None = None,
) -> tuple[int, int] | None:
    """Detect an end-of-level bright white seed card or tan zombie note on cols 2..8.

    Uses connected components on bright white card pixels (``V >= 220, S <= 40``)
    first (ignoring ``planted`` since reward cards often drop onto occupied tiles),
    then falls back to tan zombie-note parchment on unplanted cells.  Rejects
    bright yellow-halo sun orbs.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    diff = np.max(
        np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
    )
    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sun_halo = (h >= 18) & (h <= 38) & (s >= 100) & (v >= 200)

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    valid_cols = [c for c in REWARD_COLS if c <= lawn.cols]
    if not valid_cols:
        return None
    min_c, max_c = min(valid_cols), max(valid_cols)

    lx0 = max(0, centers[(1, min_c)][0] - cw // 2)
    lx1 = min(frame.shape[1], centers[(1, max_c)][0] + cw // 2)
    ly0 = max(0, centers[(1, min_c)][1] - ch)
    ly1 = min(frame.shape[0], centers[(lawn.rows, min_c)][1] + ch // 2)

    # 1. Bright white seed packet (V >= 220, S <= 40, ~68x94 px on 720p).
    white_mask = (
        (diff > REWARD_DIFF_THRESH)
        & (v >= REWARD_WHITE_V_MIN)
        & (s <= REWARD_WHITE_S_MAX)
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed_white = cv2.morphologyEx(white_mask[ly0:ly1, lx0:lx1], cv2.MORPH_CLOSE, kernel)
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(closed_white)

    best_cell: tuple[int, int] | None = None
    best_score = 0

    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 400 or not (25 <= bw <= 115) or not (35 <= bh <= 135):
            continue
        bx = int(stats[i, cv2.CC_STAT_LEFT]) + lx0
        by = int(stats[i, cv2.CC_STAT_TOP]) + ly0
        raw_white = int(white_mask[by : by + bh, bx : bx + bw].sum())
        if raw_white < 250:
            continue
        hx0, hx1 = max(0, bx - 15), min(frame.shape[1], bx + bw + 15)
        hy0, hy1 = max(0, by - 15), min(frame.shape[0], by + bh + 15)
        if float(sun_halo[hy0:hy1, hx0:hx1].mean()) > REWARD_MAX_SUN_HALO_FRAC:
            continue
        # Standing reward card rests on the tile near its lower-center.
        fx = bx + bw * 0.5
        fy = by + bh * 0.78
        cell = min(
            centers.items(),
            key=lambda kv: (kv[1][0] - fx) ** 2 + (kv[1][1] - fy) ** 2,
        )[0]
        if cell[1] not in valid_cols:
            continue
        if raw_white > best_score:
            best_score = raw_white
            best_cell = cell

    if best_cell is not None:
        return best_cell

    # 2. Tan zombie note parchment fallback (unplanted cells in cols 2..8).
    tan_mask = (
        (diff > REWARD_DIFF_THRESH)
        & (h >= 14)
        & (h <= 30)
        & (s >= 35)
        & (s <= 120)
        & (v >= 175)
        & (v <= 245)
    ).astype(np.uint8)
    closed_tan = cv2.morphologyEx(tan_mask[ly0:ly1, lx0:lx1], cv2.MORPH_CLOSE, kernel)
    n_tan, _tl, tstats, _tc = cv2.connectedComponentsWithStats(closed_tan)
    planted_set = set(planted.keys()) if isinstance(planted, dict) else (set(planted) if planted else set())

    for i in range(1, n_tan):
        area = int(tstats[i, cv2.CC_STAT_AREA])
        bw = int(tstats[i, cv2.CC_STAT_WIDTH])
        bh = int(tstats[i, cv2.CC_STAT_HEIGHT])
        if area < 500 or not (35 <= bw <= 105) or not (30 <= bh <= 95):
            continue
        bx = int(tstats[i, cv2.CC_STAT_LEFT]) + lx0
        by = int(tstats[i, cv2.CC_STAT_TOP]) + ly0
        raw_tan = int(tan_mask[by : by + bh, bx : bx + bw].sum())
        if raw_tan < 400:
            continue
        hx0, hx1 = max(0, bx - 15), min(frame.shape[1], bx + bw + 15)
        hy0, hy1 = max(0, by - 15), min(frame.shape[0], by + bh + 15)
        if float(sun_halo[hy0:hy1, hx0:hx1].mean()) > 0.15:
            continue
        fx = bx + bw * 0.5
        fy = by + bh * 0.65
        cell = min(
            centers.items(),
            key=lambda kv: (kv[1][0] - fx) ** 2 + (kv[1][1] - fy) ** 2,
        )[0]
        if cell[1] not in valid_cols or cell in planted_set:
            continue
        if raw_tan > best_score:
            best_score = raw_tan
            best_cell = cell

    return best_cell


def _save_frame(prefix: str, frame: np.ndarray) -> Path:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = FRAMES_DIR / f"{prefix}_{ts}.png"
    cv2.imwrite(str(out), frame)
    return out


# --------------------------------------------------------------------------- #
# Auto-player engine
# --------------------------------------------------------------------------- #
@dataclass
class PlayerState:
    planted: dict[tuple[int, int], str] = field(default_factory=dict)
    planted_at: dict[tuple[int, int], float] = field(default_factory=dict)
    eaten_rows: dict[int, float] = field(default_factory=dict)
    orb_visit_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    orb_cooldown_until: dict[tuple[int, int], float] = field(default_factory=dict)
    blocked_cells: dict[tuple[int, int], float] = field(default_factory=dict)
    last_sun: int = 50
    sun_initialized: bool = False
    pending_sun_jump: int | None = None
    spudow_triggered: bool = False
    spudow_mine_cell: tuple[int, int] | None = None
    actions: int = 0
    last_action: str = "init"
    trophies: list[str] = field(default_factory=list)
    last_trophy_ts: float = 0.0
    sweep_idx: int = 0
    last_sweep_ts: float = 0.0
    last_status_ts: float = 0.0
    last_trophy_check_ts: float = 0.0
    last_sun_ocr_ts: float = 0.0
    anchor_lost_since: float | None = None
    turbo_enabled: bool = False
    reward_candidate: tuple[int, int] | None = None
    reward_candidate_since: float | None = None
    last_reward_click_ts: float = 0.0


class DayAutoPlayer:
    """Closed-loop Day-level auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        deck: list[str],
        mode: str,
        seconds: float,
        execute: bool,
        turbo: bool = True,
        turbo_steps: int = 2,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        self.profile_path = profile_path.expanduser().resolve()
        self.config = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.deck = [normalize_plant_name(n) for n in deck]
        self.slot_of: dict[str, int] = {name: i + 1 for i, name in enumerate(self.deck)}
        self.mode = mode
        self.seconds = float(seconds)
        self.execute = bool(execute)
        self.turbo = bool(turbo)
        self.turbo_steps = max(0, min(2, int(turbo_steps)))

        # Sync config slots/deck with CLI deck override if needed.
        cfg = dict(self.config)
        cfg["deck"] = list(self.deck)
        cfg["slots"] = max(len(self.deck), int(cfg.get("slots", len(self.deck))))
        self.hud_cal, self.lawn, self.centers = profile_geometry(cfg)
        self.lang = cfg.get("lang", "zh_CN")
        self.classifier = ScreenClassifier(lang=self.lang)
        self.hud = HudParser(
            lang=self.lang,
            calibration=self.hud_cal,
            classifier=self.classifier,
        )
        self.anchor = load_anchor_template(self.profile_path, self.config)
        self.ref_empty = load_frame_720p(ref_empty_path)

        self.shm_path = shm_path
        self.host = host
        self.port = port
        self.state = PlayerState()
        self._stop_requested = False

    # -------------------------------------------------------------- helpers
    def _cost(self, plant_name: str) -> int:
        if plant_name in PLANT_COSTS:
            return PLANT_COSTS[plant_name]
        plant = PLANTS.get(plant_name)
        return plant.cost if plant is not None else 100

    def _read_fresh(
        self,
        shm: ShmReader,
        *,
        min_seq: int = 0,
        timeout: float = 2.0,
    ) -> Frame | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop_requested:
            try:
                frame = shm.read(copy=True)
            except Exception:
                time.sleep(0.02)
                continue
            if frame.stream_connected and not frame.paused_or_stale and frame.seq >= min_seq:
                return frame
            time.sleep(0.025)
        return None

    def _read_sun(self, frame: np.ndarray) -> int:
        raw_val = read_sun(frame, self.classifier._get_engine())
        prev = self.state.last_sun if self.state.sun_initialized else None
        accepted, pending = filter_sun_reading(raw_val, prev, self.state.pending_sun_jump)
        self.state.pending_sun_jump = pending
        if accepted is not None:
            self.state.last_sun = accepted
            self.state.sun_initialized = True
        return self.state.last_sun

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        if now - self.state.last_trophy_check_ts < 2.5:
            return
        self.state.last_trophy_check_ts = now
        if now - self.state.last_trophy_ts < 8.0:
            return
        # PS5 trophy toast appears in the top-right corner banner area.
        banner = Rect(640, 0, 640, 140)
        tokens = self.classifier.ocr(frame, banner)
        joined = " ".join(t.text for t in tokens)
        if any(kw in joined for kw in TROPHY_KEYWORDS):
            saved = _save_frame("trophy", frame)
            self.state.last_trophy_ts = now
            self.state.trophies.append(str(saved))
            print(
                json.dumps(
                    {"event": "trophy", "text": joined, "screenshot": str(saved)},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    def _classify_anchor_loss(self, frame: np.ndarray) -> tuple[str, str]:
        tokens = self.classifier.ocr(frame)
        joined = " ".join(t.text for t in tokens)
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in VICTORY_KEYWORDS):
            return "victory", joined
        if any(kw in joined or kw in upper for kw in GAME_OVER_KEYWORDS):
            return "game_over", joined
        screen = self.classifier.classify(frame)
        if screen is Screen.VICTORY:
            return "victory", joined
        if screen is Screen.GAME_OVER:
            return "game_over", joined
        return "anchor_lost", joined

    def _reconcile_planted(self, frame: np.ndarray, now: float) -> None:
        """Drop vanished plants (eaten or exploded), record eaten rows, and detect SPUDOW."""
        to_remove: list[tuple[int, int]] = []
        for cell, name in list(self.state.planted.items()):
            age = now - self.state.planted_at.get(cell, now)
            if name in ("cherry_bomb", "jalapeno", "ice_shroom", "doom_shroom", "blover") and age >= 2.5:
                to_remove.append(cell)
                continue
            if age < 4.0:
                continue
            df = cell_diff_fraction(frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1])
            if df < PLANT_GONE_DIFF_FRAC:
                to_remove.append(cell)
                if name not in CONSUMABLE_PLANTS:
                    self.state.eaten_rows[cell[0]] = now
                if name == "potato_mine" and age >= 12.0:
                    self.state.spudow_triggered = True
                    if self.state.spudow_mine_cell == cell:
                        self.state.spudow_mine_cell = None
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)

    def _filter_sun_orbs(
        self,
        orbs: list[tuple[int, int]],
        now: float,
    ) -> list[tuple[int, int]]:
        """Filter out phantom sun orbs that persist after 2 consecutive visits (10s cooldown)."""
        # Expire finished cooldowns.
        for cell, until in list(self.state.orb_cooldown_until.items()):
            if now >= until:
                self.state.orb_cooldown_until.pop(cell, None)
                self.state.orb_visit_counts.pop(cell, None)

        # Reset visit counters for cells where the orb actually disappeared.
        orb_set = set(orbs)
        for cell in list(self.state.orb_visit_counts.keys()):
            if cell not in orb_set:
                self.state.orb_visit_counts.pop(cell, None)

        filtered: list[tuple[int, int]] = []
        for cell in orbs:
            if now < self.state.orb_cooldown_until.get(cell, 0.0):
                continue
            if self.state.orb_visit_counts.get(cell, 0) >= SUN_ORB_PHANTOM_MAX_VISITS:
                self.state.orb_cooldown_until[cell] = now + SUN_ORB_PHANTOM_COOLDOWN_S
                self.state.orb_visit_counts.pop(cell, None)
                continue
            filtered.append(cell)
        return filtered

    # ------------------------------------------------------------ actuators
    def collect_sun_orbs(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        orbs: list[tuple[int, int]],
        now: float,
    ) -> int:
        """Move the grid cursor directly onto each detected sun orb cell to pick it up."""
        active_orbs: list[tuple[int, int]] = []
        for cell in orbs:
            if now < self.state.orb_cooldown_until.get(cell, 0.0):
                continue
            if self.state.orb_visit_counts.get(cell, 0) >= SUN_ORB_PHANTOM_MAX_VISITS:
                self.state.orb_cooldown_until[cell] = now + SUN_ORB_PHANTOM_COOLDOWN_S
                self.state.orb_visit_counts.pop(cell, None)
                continue
            active_orbs.append(cell)
        if not active_orbs:
            return 0
        if not self.execute:
            self.state.last_action = f"dry_collect_sun:{active_orbs}"
            return 0
        collected = 0
        for r, c in active_orbs:
            if self._stop_requested:
                break
            if self.move_cursor(shm, tcp, r, c):
                collected += 1
                self.state.orb_visit_counts[(r, c)] = (
                    self.state.orb_visit_counts.get((r, c), 0) + 1
                )
                time.sleep(0.08)
        self.state.last_sweep_ts = now
        self.state.last_action = f"collect_sun:{active_orbs}"
        return collected

    def sweep_sun(self, tcp: TcpClient, now: float) -> None:
        """Lightweight fallback left-stick sweep every 12s when no sun orbs are detected."""
        if not self.execute:
            return
        if now - self.state.last_sweep_ts < SUN_SWEEP_FALLBACK_INTERVAL:
            return
        self.state.last_sweep_ts = now
        # Execute two short legs per cycle so we sweep efficiently without stalling defense.
        for _ in range(2):
            lx, ly, dur = SWEEP_PATTERN[self.state.sweep_idx % len(SWEEP_PATTERN)]
            self.state.sweep_idx += 1
            tcp.sweep_stick(lx, ly, duration_ms=dur)
            time.sleep(0.03)
        self.state.last_action = "sweep_sun_fallback"

    def select_slot(self, shm: ShmReader, tcp: TcpClient, target_slot: int) -> bool:
        """Cycle L1/R1 until ``detect_selected_slot(img, hud_cal) == target_slot`` (max 8 attempts)."""
        n = self.hud_cal.slot_count
        for _ in range(8):
            fr = self._read_fresh(shm, timeout=1.0)
            if fr is None:
                return False
            if anchor_rmse(fr.bgr, self.anchor) >= 65.0:
                return False
            cur = detect_selected_slot(fr.bgr, self.hud_cal)
            if cur == target_slot:
                return True
            if not self.execute:
                return False
            if cur is None:
                btn = "r1"
            else:
                right_steps = (target_slot - cur) % n
                left_steps = (cur - target_slot) % n
                btn = "r1" if right_steps <= left_steps else "l1"
            tcp.pulse([btn], hold_ms=55, after_ms=180)
            time.sleep(0.06)
        fr = self._read_fresh(shm, timeout=0.5)
        return fr is not None and detect_selected_slot(fr.bgr, self.hud_cal) == target_slot

    def move_cursor(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        target_row: int,
        target_col: int,
    ) -> bool:
        """Move yellow ``[ ]`` grid cursor via D-pad (up to 3-step bursts when dist > 1)."""
        woke_attempts = 0
        for _ in range(22):
            fr = self._read_fresh(shm, timeout=1.0)
            if fr is None:
                return False
            if anchor_rmse(fr.bgr, self.anchor) >= 65.0:
                print(f'{{"event":"move_dbg","reason":"anchor_rmse","target":[{target_row},{target_col}]}}', flush=True)
                return False
            cur = detect_cursor(fr.bgr, self.lawn, self.centers)
            if cur == (target_row, target_col):
                return True
            if not self.execute:
                return False
            if cur is None:
                woke_attempts += 1
                if woke_attempts > 10:
                    print(f'{{"event":"move_dbg","reason":"cur_none","target":[{target_row},{target_col}]}}', flush=True)
                    return False
                # Pull left/up first in case the cursor drifted off the right/bottom
                # lawn edge (e.g. col 10 bush margin on Pool), where dpad_right traps it!
                wake_btn = "dpad_left" if woke_attempts <= 6 else "dpad_up"
                tcp.pulse([wake_btn], hold_ms=55, after_ms=100)
                time.sleep(0.04)
                continue
            r, c = cur
            dr = target_row - r
            dc = target_col - c
            if abs(dr) >= abs(dc) and dr != 0:
                btn = "dpad_down" if dr > 0 else "dpad_up"
                steps = min(2, abs(dr))
            else:
                btn = "dpad_right" if dc > 0 else "dpad_left"
                steps = min(2, abs(dc))
            for _ in range(steps):
                tcp.pulse([btn], hold_ms=45, after_ms=85)
            time.sleep(0.03)
        fr = self._read_fresh(shm, timeout=0.5)
        return fr is not None and detect_cursor(fr.bgr, self.lawn, self.centers) == (
            target_row,
            target_col,
        )

    def plant(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        plant_name: str,
        row: int,
        col: int,
    ) -> bool:
        """Check readiness & sun, select slot, move cursor, press cross, and track plant."""
        slot = self.slot_of.get(plant_name)
        if slot is None:
            return False
        cost = self._cost(plant_name)
        if not card_ready(frame, self.hud_cal, slot):
            return False
        if not self.execute:
            self.state.last_action = f"dry_plan:{plant_name}@({row},{col})"
            return False

        if not self.select_slot(shm, tcp, slot):
            self.state.last_action = f"select_fail:{plant_name}"
            return False
        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"move_fail:{plant_name}@({row},{col})"
            return False

        pre_fr = self._read_fresh(shm, timeout=0.8)
        pre_img = pre_fr.bgr if pre_fr is not None else frame
        if detect_selected_slot(pre_img, self.hud_cal) != slot:
            if not self.select_slot(shm, tcp, slot):
                self.state.last_action = f"select_mismatch:{plant_name}"
                return False
            pre_fr = self._read_fresh(shm, timeout=0.8)
            pre_img = pre_fr.bgr if pre_fr is not None else frame
            if detect_selected_slot(pre_img, self.hud_cal) != slot:
                self.state.last_action = f"select_mismatch:{plant_name}"
                return False
        pre_seq = pre_fr.seq if pre_fr is not None else 0
        pre_sun: int | None = None
        pre_diff = cell_diff_fraction(
            pre_img, self.ref_empty, self.lawn, self.centers, row, col
        )

        verified = False
        post_sun_val: int | None = None
        for attempt in range(2):
            tcp.pulse(["cross"], hold_ms=80, after_ms=130)
            time.sleep(0.03)
            post_fr = self._read_fresh(shm, min_seq=pre_seq + 1, timeout=1.0)
            if post_fr is None:
                break
            pre_seq = post_fr.seq
            if anchor_rmse(post_fr.bgr, self.anchor) >= ANCHOR_RMSE_MAX:
                break
            card_went_cd = not card_ready(post_fr.bgr, self.hud_cal, slot)
            post_diff = cell_diff_fraction(
                post_fr.bgr, self.ref_empty, self.lawn, self.centers, row, col
            )
            diff_rose = post_diff >= pre_diff + PLANT_VERIFY_DIFF_RISE
            if card_went_cd or diff_rose:
                verified = True
                break
            # Fallback to OCR only when fast visual checks did not confirm the plant.
            if pre_sun is None:
                pre_sun = self._read_sun(pre_img)
            raw_post_sun = read_sun(post_fr.bgr, self.classifier._get_engine())
            sun_decreased = (
                raw_post_sun is not None
                and 0 <= raw_post_sun <= SUN_MAX_VALUE
                and raw_post_sun % 5 == 0
                and raw_post_sun < pre_sun
            )
            if sun_decreased:
                verified = True
                post_sun_val = raw_post_sun
                break

        # Refresh sun OCR on the next loop tick after any plant attempt.
        self.state.last_sun_ocr_ts = 0.0

        if not verified:
            self.state.blocked_cells[(row, col)] = time.monotonic() + 30.0
            self.state.last_action = f"plant_unverified:{plant_name}@({row},{col})"
            return False

        now = time.monotonic()
        self.state.planted[(row, col)] = plant_name
        self.state.planted_at[(row, col)] = now
        base_sun = pre_sun if pre_sun is not None else self.state.last_sun
        self.state.last_sun = (
            post_sun_val if post_sun_val is not None else max(0, base_sun - cost)
        )
        self.state.sun_initialized = True
        self.state.pending_sun_jump = None
        self.state.actions += 1
        self.state.last_action = f"plant:{plant_name}@({row},{col})"
        if plant_name == "potato_mine":
            self.state.spudow_mine_cell = (row, col)
        return True

    def collect_reward_card(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        row: int,
        col: int,
        now: float,
    ) -> bool:
        """Move cursor onto the reward card / zombie note and press cross to trigger Victory."""
        self.state.last_reward_click_ts = now
        if not self.execute:
            self.state.last_action = f"dry_collect_reward:@({row},{col})"
            return False
        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"reward_move_fail:@({row},{col})"
            return False
        tcp.pulse(["cross"], hold_ms=80, after_ms=300)
        self.state.actions += 1
        self.state.last_action = f"collect_reward:@({row},{col})"
        return True

    # ------------------------------------------------------------- strategy
    def _is_ready(self, frame: np.ndarray, plant_name: str) -> bool:
        """Trust ``card_ready`` directly (checks both affordability and cooldown)."""
        slot = self.slot_of.get(plant_name)
        if slot is None:
            return False
        return card_ready(frame, self.hud_cal, slot)

    def _row_plants(self, row: int, names: set[str]) -> list[int]:
        return sorted(c for (r, c), n in self.state.planted.items() if r == row and n in names)

    def _free_cell(self, row: int, cols: tuple[int, ...]) -> tuple[int, int] | None:
        for c in cols:
            if (row, c) not in self.state.planted:
                return (row, c)
        return None

    def _emergency_cherry_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Return an emergency Cherry Bomb action if any zombie reaches col <= 2."""
        if not self._is_ready(frame, "cherry_bomb"):
            return None
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        for r in threat_rows:
            ec = earliest_col[r]
            if ec is not None and ec <= 3:
                candidates = [
                    (r, 3), (r, 2), (r, 4), (r, 1),
                    (max(1, r - 1), 2), (min(self.lawn.rows, r + 1), 2),
                    (max(1, r - 1), 3), (min(self.lawn.rows, r + 1), 3),
                ]
                for cr, cc in candidates:
                    if (cr, cc) not in self.state.planted and self._is_clear_cell(frame, cr, cc):
                        return ("cherry_bomb", cr, cc)
        return None

    def _is_spudow_hold_row(self, row: int) -> bool:
        """True while an active potato mine awaits detonation on ``row``."""
        return (
            self.mode == "spudow"
            and not self.state.spudow_triggered
            and self.state.spudow_mine_cell is not None
            and self.state.spudow_mine_cell[0] == row
        )

    def _is_clear_cell(self, frame: np.ndarray, row: int, col: int) -> bool:
        """Return True iff ``(row, col)`` is unplanted and clear of obstacles (e.g. graves)."""
        if (row, col) in self.state.planted:
            return False
        until = self.state.blocked_cells.get((row, col))
        if until is not None:
            if time.monotonic() < until:
                return False
            self.state.blocked_cells.pop((row, col), None)
        df = cell_diff_fraction(frame, self.ref_empty, self.lawn, self.centers, row, col)
        return df < 0.25

    def _recent_eaten_rows(
        self,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
        now: float | None = None,
    ) -> list[int]:
        """Return rows with a plant eaten within ``EATEN_REDEFENSE_WINDOW_S``, threatened first."""
        ts = time.monotonic() if now is None else now
        for r, eaten_ts in list(self.state.eaten_rows.items()):
            if ts - eaten_ts > EATEN_REDEFENSE_WINDOW_S:
                self.state.eaten_rows.pop(r, None)
        rows = list(self.state.eaten_rows.keys())
        rows.sort(
            key=lambda r: (
                0 if row_has_zombie.get(r, False) else 1,
                earliest_col.get(r) or 99,
                -self.state.eaten_rows.get(r, 0.0),
            )
        )
        return rows

    def _can_spend_for_expansion(
        self,
        plant_name: str,
        *,
        reserve: int = SUN_RESERVE_EMERGENCY,
    ) -> bool:
        """Allow 0-sun plants always; otherwise require sun >= 200 or keeping >= reserve."""
        cost = self._cost(plant_name)
        if cost == 0:
            return True
        if self.state.last_sun >= SUN_AGGRESSIVE_SPEND_THRESHOLD:
            return True
        return self.state.last_sun - cost >= reserve

    def _choose_night_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Strategy for Night Adventure with Puff-shroom / Sun-shroom / Fume-shroom."""
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        atk_cols: dict[str, tuple[int, ...]] = {
            "fume_shroom": (3, 4, 2),
            "scaredy_shroom": (2,),
            "repeater": (2, 3, 4),
            "snow_pea": (3, 4, 2),
            "peashooter": (2, 3, 4),
        }
        night_attackers = ("fume_shroom", "repeater", "scaredy_shroom", "peashooter", "snow_pea")
        atk_set = set(night_attackers)

        # 1. Emergency Cherry Bomb if any zombie reaches col <= 3.
        emergency = self._emergency_cherry_action(frame, row_has_zombie, earliest_col)
        if emergency is not None:
            return emergency

        # 1b. Dynamic re-defense on rows where a plant was eaten in the last 18s.
        eaten_rows = self._recent_eaten_rows(row_has_zombie, earliest_col)
        for r in eaten_rows:
            has_z = row_has_zombie.get(r, False)
            ec = earliest_col.get(r) or 5
            if has_z:
                # 1) Cheap/free intercept ahead of zombie.
                if self._is_ready(frame, "puff_shroom"):
                    stall_cols = (max(2, min(5, ec - 1)), 4, 3, 5, 2)
                    for c in stall_cols:
                        if self._is_clear_cell(frame, r, c):
                            return ("puff_shroom", r, c)
                if ec <= 5 and self._is_ready(frame, "squash"):
                    for c in (ec, max(2, ec - 1), 4, 3):
                        if self._is_clear_cell(frame, r, c):
                            return ("squash", r, c)
                if ec >= 5 and self._is_ready(frame, "potato_mine") and not self._row_plants(r, {"potato_mine"}):
                    for c in (max(2, ec - 3), 4, 3, 2):
                        if self._is_clear_cell(frame, r, c):
                            return ("potato_mine", r, c)
                if not self._row_plants(r, {"wall_nut", "tall_nut"}):
                    for nut in ("tall_nut", "wall_nut"):
                        if self._is_ready(frame, nut):
                            for c in (4, 5):
                                if c <= ec and self._is_clear_cell(frame, r, c):
                                    return (nut, r, c)
            # 2) Immediately restore firepower in col 2..4 (scaredy_shroom strictly col 2),
            #    but only after early Col-1 economy (>= 3 sun_shrooms) or if zombie is close (ec <= 4).
            early_econ = sum(
                1 for (_r, c), n in self.state.planted.items()
                if c == 1 and n in ("sun_shroom", "sunflower")
            )
            if (early_econ >= 3 or (has_z and ec <= 4)) and len(self._row_plants(r, atk_set)) < 2:
                for p in ("fume_shroom", "repeater", "snow_pea", "peashooter", "scaredy_shroom"):
                    if not self._is_ready(frame, p):
                        continue
                    for c in atk_cols[p]:
                        if self._is_clear_cell(frame, r, c):
                            return (p, r, c)

        # 1c. Hypno-shroom (e.g. Level 2-8 Dancing Zombie -> Disco is Undead trophy):
        #     Dancing Zombie spawns strictly on rows 2, 3, 4. Plant hypno_shroom
        #     in front (cols 6, 5) on threatened middle rows once basic defense is up.
        if (
            "hypno_shroom" in self.slot_of
            and len(self.state.planted) >= 8
            and self._is_ready(frame, "hypno_shroom")
        ):
            mid_threats = [r for r in threat_rows if r in (2, 3, 4)]
            for r in mid_threats + [r for r in (3, 2, 4) if r not in mid_threats]:
                if self._row_plants(r, {"hypno_shroom"}):
                    continue
                ec = earliest_col.get(r)
                pref = (6, 5, 7) if (ec is None or ec >= 6) else (max(4, ec - 1), 5, 4)
                for c in pref:
                    if 1 <= c <= self.lawn.cols and self._is_clear_cell(frame, r, c):
                        return ("hypno_shroom", r, c)

        # 2. FREE Puff-shroom (0 sun!) whenever ready:
        #    Prefer any threatened row without a puff_shroom ahead of the zombie
        #    (and acts as free Pole-Vaulter vault bait!). When sun < 200, also
        #    proactively flood col 4, 5, 3; when sun >= 200, let higher-DPS
        #    fume_shroom/repeater/wall_nut claim cols 3..5 first (puff_shroom
        #    still fills cols 4..6 in step 5).
        if self._is_ready(frame, "puff_shroom"):
            for r in threat_rows:
                ec = earliest_col[r] or 9
                has_puff = any(
                    self.state.planted.get((r, c)) == "puff_shroom" and c <= ec
                    for c in (2, 3, 4, 5)
                )
                if not has_puff:
                    pref_cols = (2, 3, 1) if ec <= 4 else (4, 5, 3)
                    for c in pref_cols:
                        if self._is_clear_cell(frame, r, c):
                            return ("puff_shroom", r, c)
            if self.state.last_sun < SUN_AGGRESSIVE_SPEND_THRESHOLD:
                for c in (4, 5, 3):
                    for r in range(1, self.lawn.rows + 1):
                        if self._is_clear_cell(frame, r, c):
                            return ("puff_shroom", r, c)

        # 3. Build economy in col 1 (up to 5) + 2 in col 2, using sun_shroom if
        #    in deck else sunflower.
        econ_plant = "sun_shroom" if "sun_shroom" in self.slot_of else "sunflower"
        econ_cells = [
            cell for cell, n in self.state.planted.items() if n in ("sun_shroom", "sunflower")
        ]
        if self._is_ready(frame, econ_plant):
            col1_econ = sum(1 for (_r, c) in econ_cells if c == 1)
            if col1_econ < self.lawn.rows:
                for r in range(1, self.lawn.rows + 1):
                    if self._is_clear_cell(frame, r, 1):
                        return (econ_plant, r, 1)
            if len(econ_cells) < self.lawn.rows + 2:
                for r in (2, 3, 4, 1, 5):
                    if r <= self.lawn.rows and self._is_clear_cell(frame, r, 2):
                        return (econ_plant, r, 2)

        # 4. Night attackers with range-aware columns:
        #    - scaredy_shroom (full-row, hides in 3x3): strictly col 2
        #    - fume_shroom (4-tile piercing, counters Screen Door): col 3 then 4
        #    - peashooter / repeater / snow_pea: col 2..4
        row_order = threat_rows + [r for r in range(1, self.lawn.rows + 1) if r not in threat_rows]

        for p in ("fume_shroom", "scaredy_shroom", "peashooter", "repeater"):
            if not self._is_ready(frame, p):
                continue
            cols = atk_cols[p]
            for r in row_order:
                if not self._row_plants(r, atk_set):
                    for c in cols:
                        if self._is_clear_cell(frame, r, c):
                            return (p, r, c)
            for c in cols[:2]:
                for r in row_order:
                    if self._is_clear_cell(frame, r, c):
                        return (p, r, c)

        if self._is_ready(frame, "snow_pea"):
            for c in (3, 4):
                for r in row_order:
                    if self._is_clear_cell(frame, r, c):
                        return ("snow_pea", r, c)

        for nut in ("tall_nut", "wall_nut"):
            if self._is_ready(frame, nut):
                for r in range(1, self.lawn.rows + 1):
                    if self._is_clear_cell(frame, r, 5):
                        return (nut, r, 5)

        # 5. Aggressive sun-spending & full-board firepower expansion:
        #    Keep >= 150 sun reserve (or spend freely when sun >= 200; puff_shroom is 0 sun).
        if self._is_ready(frame, "fume_shroom") and self._can_spend_for_expansion("fume_shroom"):
            for c in (3, 4, 5):
                for r in row_order:
                    if self._is_clear_cell(frame, r, c):
                        return ("fume_shroom", r, c)

        for p in ("repeater", "snow_pea", "peashooter"):
            if self._is_ready(frame, p) and self._can_spend_for_expansion(p):
                for c in (2, 3, 4, 5):
                    for r in row_order:
                        if self._is_clear_cell(frame, r, c):
                            return (p, r, c)

        for nut in ("tall_nut", "wall_nut"):
            if self._is_ready(frame, nut) and self._can_spend_for_expansion(nut):
                for c in (5, 6):
                    for r in row_order:
                        if self._is_clear_cell(frame, r, c):
                            return (nut, r, c)

        if self._is_ready(frame, "puff_shroom"):
            for c in (4, 5, 6):
                for r in row_order:
                    if self._is_clear_cell(frame, r, c):
                        return ("puff_shroom", r, c)

        return None

    def choose_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Choose the next ``(plant_name, row, col)`` action or ``None``.

        Modes:
        - ``clear``: proactive 5-lane economy + defense.
        - ``spudow``: guaranteed Potato Mine kill (holds fire on the mine row
          until detonation or zombie passes col <= 2) + proactive 5-lane defense.
        - ``sunny_days``: heavy sunflower economy (up to 12 in cols 1..3) with
          urgent defense on threatened rows.
        - ``last_mown``: defends normally with proactive 5-lane defense (hook
          for future end-of-wave gating on 1-1).
        - ``night``: Night Adventure with free Puff-shroom, Sun-shroom/Sunflower
          economy, and Peashooter/Fume-shroom/Scaredy-shroom defense.
        """
        if self.mode == "night":
            return self._choose_night_action(frame, row_has_zombie, earliest_col)
        attackers = {"peashooter", "snow_pea", "repeater"}
        sunflowers = [cell for cell, n in self.state.planted.items() if n == "sunflower"]
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )

        # 1. Emergency Cherry Bomb if any zombie reaches col <= 3.
        emergency = self._emergency_cherry_action(frame, row_has_zombie, earliest_col)
        if emergency is not None:
            return emergency

        # 1b. Dynamic re-defense on rows where a plant was eaten in the last 18s.
        eaten_rows = self._recent_eaten_rows(row_has_zombie, earliest_col)
        for r in eaten_rows:
            ec = earliest_col.get(r) or 6
            if self._is_spudow_hold_row(r) and ec > 2:
                continue
            if row_has_zombie.get(r, False):
                if ec <= 5 and self._is_ready(frame, "squash"):
                    cell = self._free_cell(r, (ec, max(2, ec - 1), 4, 3))
                    if cell is not None:
                        return ("squash", cell[0], cell[1])
                if ec >= 5 and self._is_ready(frame, "potato_mine") and not self._row_plants(r, {"potato_mine"}):
                    cell = self._free_cell(r, (max(2, ec - 3), 4, 3, 2))
                    if cell is not None:
                        return ("potato_mine", cell[0], cell[1])
                if not self._row_plants(r, {"wall_nut", "tall_nut"}):
                    nut_cols = tuple(c for c in (4, 5) if c <= ec) or (4, 5)
                    for nut in ("tall_nut", "wall_nut"):
                        if self._is_ready(frame, nut):
                            cell = self._free_cell(r, nut_cols)
                            if cell is not None:
                                return (nut, cell[0], cell[1])
            if len(self._row_plants(r, attackers)) < 2:
                for p in ("repeater", "snow_pea", "peashooter"):
                    if self._is_ready(frame, p):
                        cell = self._free_cell(r, (3, 2, 4))
                        if cell is not None:
                            return (p, cell[0], cell[1])

        # 2. Urgent attacker (peashooter / repeater / snow_pea) in col 2 or 3 on any
        #    threatened row that has no attacker yet.
        #    In spudow mode, skip the active mine row while earliest_col > 2
        #    so the zombie walks onto the Potato Mine and triggers SPUDOW!.
        for r in threat_rows:
            ec = earliest_col[r] or 9
            if self._is_spudow_hold_row(r) and ec > 2:
                continue

            row_atk = self._row_plants(r, attackers)
            if not row_atk:
                for p in ("peashooter", "repeater", "snow_pea"):
                    if self._is_ready(frame, p):
                        cell = self._free_cell(r, (3, 2))
                        if cell is not None:
                            return (p, cell[0], cell[1])

        # 2b. In night_no_shroom mode, use cheap 25-sun Potato Mines to kill early
        #     zombies on unattacked rows once we have >= 2 Sunflowers!
        if self.mode == "night_no_shroom" and len(sunflowers) >= 2 and self._is_ready(frame, "potato_mine"):
            for r in threat_rows:
                ec = earliest_col[r] or 9
                if ec >= 5 and not self._row_plants(r, attackers | {"potato_mine"}):
                    target_col = max(2, min(4, ec - 4))
                    cell = self._free_cell(r, (target_col, 3, 2, 4))
                    if cell is not None:
                        return ("potato_mine", cell[0], cell[1])

        # 3. Guaranteed SPUDOW Potato Mine (if not yet triggered and no mine planted):
        #    Pick a row with an incoming zombie at earliest_col >= 6 (prefer one
        #    without attackers yet), or if none yet, row 3 (fallback 2, 4, 1, 5).
        #    Plant at (r, 3), or (r, 4) if the zombie is at col 8-9.
        if (
            self.mode == "spudow"
            and not self.state.spudow_triggered
            and self.state.spudow_mine_cell is None
            and self._is_ready(frame, "potato_mine")
        ):
            far_threats = [
                r
                for r in threat_rows
                if earliest_col[r] is not None and earliest_col[r] >= 6
            ]
            far_threats.sort(
                key=lambda r: (bool(self._row_plants(r, attackers)), earliest_col[r] or 99)
            )
            for r in far_threats:
                ec = earliest_col[r] or 6
                mine_cols = (4, 3) if ec >= 8 else (3, 4, 2)
                cell = self._free_cell(r, mine_cols)
                if cell is not None:
                    return ("potato_mine", cell[0], cell[1])

            for r in (3, 2, 4, 1, 5):
                if r > self.lawn.rows:
                    continue
                if self._row_plants(r, attackers):
                    continue
                ec = earliest_col.get(r)
                if ec is None or ec >= 6:
                    mine_cols = (4, 3) if (ec is not None and ec >= 8) else (3, 4)
                    cell = self._free_cell(r, mine_cols)
                    if cell is not None:
                        return ("potato_mine", cell[0], cell[1])

        # 4. Build 5 Sunflowers in col 1 ((1,1)..(5,1)).
        #    In sunny_days mode, expand up to 12 across cols 1..3 first.
        if self.mode == "sunny_days":
            if len(sunflowers) < 12 and self._is_ready(frame, "sunflower"):
                for c in (1, 2, 3):
                    for r in range(1, self.lawn.rows + 1):
                        if (r, c) not in self.state.planted:
                            return ("sunflower", r, c)
            return None

        col1_sf = sum(1 for (r, c) in sunflowers if c == 1)
        if col1_sf < self.lawn.rows and self._is_ready(frame, "sunflower"):
            for r in range(1, self.lawn.rows + 1):
                if (r, 1) not in self.state.planted:
                    return ("sunflower", r, 1)

        # If we have < 4 sunflowers, prioritize economy over non-urgent reinforcement.
        if len(sunflowers) < 4:
            return None

        # 5. Proactively fill 1 peashooter in col 3 on ALL 5 rows ((1,3)..(5,3)),
        #    even before zombies appear (skipping the active spudow mine row).
        #    CRITICAL: if any row still lacks an attacker, SAVE sun for peashooter
        #    instead of spending 50 sun on wall_nut!
        missing_atk_rows = [
            r
            for r in range(1, self.lawn.rows + 1)
            if not self._is_spudow_hold_row(r)
            and not self._row_plants(r, attackers)
            and (r, 3) not in self.state.planted
        ]
        if missing_atk_rows:
            if self._is_ready(frame, "peashooter"):
                # Prefer a threatened missing row first, otherwise top-to-bottom.
                for r in threat_rows:
                    if r in missing_atk_rows:
                        return ("peashooter", r, 3)
                return ("peashooter", missing_atk_rows[0], 3)
            # Still build sunflowers up to 5 if ready, else save sun for peashooter.
            if len(sunflowers) < 5 and self._is_ready(frame, "sunflower"):
                for r in range(1, self.lawn.rows + 1):
                    if (r, 1) not in self.state.planted:
                        return ("sunflower", r, 1)
            return None

        # 6a. Build 2 more sunflowers in col 2 ((2,2), (3,2), (4,2) up to 7 total).
        if len(sunflowers) < 7:
            if self._is_ready(frame, "sunflower"):
                for r in (2, 3, 4, 1, 5):
                    if r <= self.lawn.rows and (r, 2) not in self.state.planted:
                        return ("sunflower", r, 2)
            return None

        # 6b. Proactively fill snow_pea (or repeater/peashooter) in col 4 on all 5 rows.
        #     Save sun for col-4 attacker before spending on wall_nut!
        missing_col4_rows = [
            r
            for r in range(1, self.lawn.rows + 1)
            if not self._is_spudow_hold_row(r) and (r, 4) not in self.state.planted
        ]
        col4_pool = [p for p in ("snow_pea", "repeater", "peashooter") if p in self.slot_of]
        if missing_col4_rows and col4_pool:
            ordered_c4 = [r for r in threat_rows if r in missing_col4_rows] + [
                r for r in missing_col4_rows if r not in threat_rows
            ]
            for p in col4_pool:
                if self._is_ready(frame, p):
                    return (p, ordered_c4[0], 4)
            return None

        # 6c. Proactively fill wall_nut / tall_nut in col 5 on all 5 rows ((1,5)..(5,5)).
        for nut in ("tall_nut", "wall_nut"):
            if self._is_ready(frame, nut):
                for r in range(1, self.lawn.rows + 1):
                    if self._is_spudow_hold_row(r):
                        continue
                    if (r, 5) not in self.state.planted:
                        return (nut, r, 5)

        # 6d. Aggressive full-board firepower expansion:
        #     Fill cols 2/3/4/5 with repeater/snow_pea/peashooter and cols 5/6 with wall_nut/tall_nut.
        row_order = threat_rows + [r for r in range(1, self.lawn.rows + 1) if r not in threat_rows]
        for p in ("repeater", "snow_pea", "peashooter"):
            if self._is_ready(frame, p) and self._can_spend_for_expansion(p):
                for c in (2, 3, 4, 5):
                    for r in row_order:
                        if self._is_spudow_hold_row(r):
                            continue
                        if (r, c) not in self.state.planted:
                            return (p, r, c)

        for nut in ("tall_nut", "wall_nut"):
            if self._is_ready(frame, nut) and self._can_spend_for_expansion(nut):
                for c in (5, 6):
                    for r in row_order:
                        if self._is_spudow_hold_row(r):
                            continue
                        if (r, c) not in self.state.planted:
                            return (nut, r, c)

        return None

    # ------------------------------------------------------------ main loop
    def _emit_status(
        self,
        elapsed: float,
        mowers: list[bool],
        earliest_col: dict[int, int | None],
        orbs: list[tuple[int, int]] | None = None,
    ) -> None:
        threats = {f"r{r}": c for r, c in earliest_col.items() if c is not None}
        payload = {
            "t": round(elapsed, 1),
            "mode": self.mode,
            "sun": self.state.last_sun,
            "orbs": orbs or [],
            "mowers": sum(mowers),
            "planted": len(self.state.planted),
            "threats": threats,
            "spudow": self.state.spudow_triggered,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the closed-loop player until victory, timeout, or anchor loss."""
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

        start = time.monotonic()
        stop_reason = "timeout"
        stop_detail = ""
        saved_stop_frame: str | None = None

        try:
            with ShmReader(self.shm_path) as shm, TcpClient(
                host=self.host, port=self.port
            ) as tcp:
                if self.execute:
                    tcp.ping()

                while not self._stop_requested:
                    now = time.monotonic()
                    elapsed = now - start
                    if elapsed >= self.seconds:
                        stop_reason = "timeout"
                        break

                    fr = self._read_fresh(shm, timeout=1.5)
                    if fr is None:
                        time.sleep(0.1)
                        continue

                    rmse = anchor_rmse(fr.bgr, self.anchor)
                    if rmse >= ANCHOR_RMSE_MAX:
                        if self.state.anchor_lost_since is None:
                            self.state.anchor_lost_since = now
                        elif now - self.state.anchor_lost_since >= ANCHOR_LOST_SECONDS:
                            stop_reason, stop_detail = self._classify_anchor_loss(fr.bgr)
                            saved_stop_frame = str(_save_frame(f"stop_{stop_reason}", fr.bgr))
                            break
                        time.sleep(0.15)
                        continue
                    self.state.anchor_lost_since = None

                    # Pulse L3 once (1.5x) or twice (2.0x) on the first verified active lawn frame.
                    if self.turbo and not self.state.turbo_enabled:
                        self.state.turbo_enabled = True
                        if self.execute and self.turbo_steps > 0:
                            for _ in range(self.turbo_steps):
                                tcp.pulse(["l3"], hold_ms=80, after_ms=220)
                            self.state.last_action = f"turbo_{self.turbo_steps}"

                    # Active lawn frame: update perceptions (throttle slow OCR to every 3.5s).
                    self._check_trophy_popup(fr.bgr, now)
                    if (
                        not self.state.sun_initialized
                        or now - self.state.last_sun_ocr_ts >= SUN_OCR_INTERVAL
                    ):
                        self._read_sun(fr.bgr)
                        self.state.last_sun_ocr_ts = now
                    self._reconcile_planted(fr.bgr, now)
                    mowers = detect_mowers(fr.bgr, self.lawn)
                    cursor_cell = detect_cursor(fr.bgr, self.lawn, self.centers)
                    row_has_zombie, earliest_col = detect_zombies(
                        fr.bgr,
                        self.ref_empty,
                        self.lawn,
                        self.centers,
                        self.state.planted,
                        cursor_cell=cursor_cell,
                    )
                    orbs = self._filter_sun_orbs(
                        detect_sun_orbs(fr.bgr, self.centers), now
                    )

                    # Auto reward-card / zombie-note pickup to trigger Victory immediately.
                    wave_prog = detect_wave_progress(fr.bgr)
                    final_wave_ready = wave_prog >= REWARD_FINAL_WAVE_PROGRESS
                    quiet_late = elapsed >= REWARD_MIN_ELAPSED_S and not any(
                        row_has_zombie.values()
                    )
                    if final_wave_ready or quiet_late:
                        rcell = detect_reward_card(
                            fr.bgr,
                            self.ref_empty,
                            self.lawn,
                            self.centers,
                            self.state.planted,
                        )
                        if rcell is not None:
                            if rcell == self.state.reward_candidate:
                                required_wait = (
                                    REWARD_FINAL_WAVE_STATIONARY_S
                                    if final_wave_ready
                                    else REWARD_STATIONARY_S
                                )
                                if (
                                    self.state.reward_candidate_since is not None
                                    and now - self.state.reward_candidate_since
                                    >= required_wait
                                    and now - self.state.last_reward_click_ts
                                    >= REWARD_CLICK_COOLDOWN_S
                                ):
                                    self.collect_reward_card(
                                        shm, tcp, rcell[0], rcell[1], now
                                    )
                            else:
                                self.state.reward_candidate = rcell
                                self.state.reward_candidate_since = now
                        else:
                            self.state.reward_candidate = None
                            self.state.reward_candidate_since = None
                    else:
                        self.state.reward_candidate = None
                        self.state.reward_candidate_since = None

                    # 1. Always execute a ready plant action first (emergency, urgent defense,
                    #    economy, or proactive 5-lane build) so sun orbs never starve planting!
                    action = self.choose_action(fr.bgr, row_has_zombie, earliest_col)
                    if action is not None:
                        plant_name, r, c = action
                        self.plant(shm, tcp, fr.bgr, plant_name, r, c)

                    # 2. Then pick up up to 2 detected sun orbs (or occasional fallback sweep).
                    if orbs:
                        self.collect_sun_orbs(shm, tcp, orbs[:2], now)
                    elif action is None:
                        self.sweep_sun(tcp, now)

                    if now - self.state.last_status_ts >= 5.0:
                        self.state.last_status_ts = now
                        self._emit_status(elapsed, mowers, earliest_col, orbs)

                    if not self.execute:
                        # Single clean dry-run observation cycle unless user wants full watch.
                        if elapsed >= min(self.seconds, 5.0):
                            stop_reason = "dry_run"
                            break

                    time.sleep(0.04)

                if self._stop_requested:
                    stop_reason = "interrupted"

                if self.execute:
                    try:
                        tcp.release_all()
                    except Exception:
                        pass
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

        summary = {
            "stop": stop_reason,
            "detail": stop_detail,
            "elapsed_s": round(time.monotonic() - start, 2),
            "mode": self.mode,
            "execute": self.execute,
            "turbo": self.turbo,
            "sun": self.state.last_sun,
            "planted": len(self.state.planted),
            "actions": self.state.actions,
            "spudow_triggered": self.state.spudow_triggered,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Day-Level Auto-Player for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Calibrated Day profile JSON (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_REF_EMPTY,
        help=f"Clean empty Day lawn 1280x720 BGR PNG (default: {DEFAULT_REF_EMPTY})",
    )
    parser.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        help=f"Comma-separated seed slot names (default: {DEFAULT_DECK})",
    )
    parser.add_argument(
        "--mode",
        choices=("clear", "spudow", "sunny_days", "last_mown", "night_no_shroom", "night"),
        default="spudow",
        help="Strategy mode (default: spudow)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=360.0,
        help="Max run duration in seconds (default: 360)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live PS5 controller inputs (dry-run if omitted)",
    )
    parser.add_argument(
        "--turbo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pulse L3 at level start for turbo speed (default: True; --no-turbo to disable)",
    )
    parser.add_argument(
        "--turbo-steps",
        type=int,
        default=2,
        choices=(0, 1, 2),
        help="Number of L3 presses at start: 1=1.5x, 2=2.0x (default: 2)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = [part.strip() for part in args.deck.split(",") if part.strip()]
    player = DayAutoPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        deck=deck,
        mode=args.mode,
        seconds=args.seconds,
        execute=args.execute,
        turbo=args.turbo,
        turbo_steps=args.turbo_steps,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
