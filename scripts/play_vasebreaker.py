#!/Users/minazuki/.venvs/main/bin/python3
"""Self-contained Vasebreaker (Level 4-5) Auto-Player for PvZ: Replanted (PS5).

Designed for Adventure Level 4-5 (3-stage Night/Fog 5x9 Vasebreaker, no sun
collection):
  1. Pure OpenCV vase detection (green plant vases vs. brown/gray pottery vases).
  2. Top seed-bar plant card detection & smart placement (Peashooter/Snow Pea
     in backline Col 1..2, Wall-nut in Col 4..5, Squash/Hypno-shroom saved for
     threatened rows 1 cell ahead of the leftmost zombie).
  3. Strict anti-wipe smash priority:
       Priority 1: Plant pending cards from the top seed bar first.
       Priority 2: Smash all green plant vases first to build backline DPS.
       Priority 3: Only after threats (zombies at col <= 5) are clear, smash
                   brown vases strictly right-to-left (col 9 -> 1), one at a
                   time, to avoid spawning overwhelming zombie waves.
  4. Periodic OCR end-of-level detection (victory / game over), PS5 trophy
     popup logging, and automatic reward card pickup.

Dry-run by default; pass ``--execute`` to send live PS5 controller inputs.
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

# Ensure sibling script directory is importable when invoked directly.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from pvz_agent.calibration import load_frame_720p, profile_geometry
from pvz_agent.transport.shm_reader import Frame, ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision import LawnPerception
from pvz_agent.vision.common import to_hsv, validate_frame
from pvz_agent.vision.screen_classifier import ScreenClassifier

from play_conveyor import (
    detect_conveyor_card_type,
    detect_reward_card,
    lawn_activity_metrics,
)
from play_day import (
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_MAX,
    DEFAULT_REF_EMPTY,
    GAME_OVER_KEYWORDS,
    PLANT_GONE_DIFF_FRAC,
    PLANT_VERIFY_DIFF_RISE,
    VICTORY_KEYWORDS,
    DayAutoPlayer,
    _save_frame,
    anchor_rmse,
    cell_diff_fraction,
    detect_cursor,
    detect_mowers,
    detect_zombies,
    load_anchor_template,
)

# Default 5x9 Night profile & clean empty night reference frame.
DEFAULT_NIGHT_PROFILE = "~/.pvz_agent/profiles/night_7slot_calibrated.json"
DEFAULT_NIGHT_REF_EMPTY = "~/.pvz_agent/frames/live_079_2_1_empty.png"

# Victory / Game Over OCR keywords specific to Level 4-5 Vasebreaker.
VASEBREAKER_VICTORY_KEYWORDS: tuple[str, ...] = VICTORY_KEYWORDS + (
    "新植物",
    "裂荚射手",
    "磁力菇",
    "花瓶",
    "砸罐子",
    "SPLIT PEA",
    "MAGNET",
    "VASEBREAKER",
)
VASEBREAKER_GAME_OVER_KEYWORDS: tuple[str, ...] = GAME_OVER_KEYWORDS + (
    "再次尝试",
    "TRY AGAIN",
)

# Loop and check timing.
DEFAULT_LOOP_INTERVAL = 0.6
SOFT_CHECK_INTERVAL = 4.0
PLANT_RECONCILE_MIN_AGE = 3.5
BROWN_SMASH_COOLDOWN_S = 2.5
REWARD_STATIONARY_SECONDS = 4.0

# Threat & placement constants.
THREAT_COL_LIMIT = 5
BACKLINE_COL_ORDER: tuple[int, ...] = (1, 2, 3)
WALL_COL_ORDER: tuple[int, ...] = (4, 5, 3, 6)
CONSUMABLE_CARD_TYPES: frozenset[str] = frozenset({"squash", "hypno_shroom"})
INSTANT_VANISH_CARD_TYPES: frozenset[str] = frozenset({"squash", "hypno_shroom"})

# Pure OpenCV vase detection thresholds (calibrated for 1280x720 5x9 Night lawn).
# Empty night grass is cool teal/blue-green (H ~ 90..115, V ~ 50..85).
GREEN_VASE_H_LOW = 38
GREEN_VASE_H_HIGH = 80
GREEN_VASE_S_MIN = 90
GREEN_VASE_V_MIN = 75
GREEN_VASE_MIN_FRAC = 0.16
GREEN_VASE_BG_DELTA = 0.10

# Brown / gray-taupe pottery vase thresholds (excluding bright yellow sun/cursor).
BROWN_VASE_H_LOW = 6
BROWN_VASE_H_HIGH = 28
BROWN_VASE_S_MIN = 35
BROWN_VASE_V_MIN = 55
BROWN_VASE_V_MAX = 215
TAUPE_VASE_H_LOW = 5
TAUPE_VASE_H_HIGH = 32
TAUPE_VASE_S_MIN = 18
TAUPE_VASE_S_MAX = 34
TAUPE_VASE_V_MIN = 75
TAUPE_VASE_V_MAX = 195
BROWN_VASE_MIN_FRAC = 0.15
BROWN_VASE_BG_DELTA = 0.08
VASE_REF_DIFF_MIN = 0.10

# Top seed/conveyor bar card presence detection (y=28..86, x=116..620).
TOP_POINTER_Y0 = 6
TOP_POINTER_Y1 = 26
TOP_POINTER_X0 = 110
TOP_POINTER_X1 = 810
TOP_POINTER_MIN_PX = 8
TOP_CARD_Y0 = 28
TOP_CARD_Y1 = 86
TOP_CARD_SLOT_X_CENTERS: tuple[int, ...] = (146, 215, 284, 353, 422, 491, 560)
TOP_CARD_HALF_W = 24
TOP_CARD_BRIGHT_FRAC_MIN = 0.22
TOP_CARD_SAT_FRAC_MIN = 0.18

# Lawn inactivity guard (lenient for Night/Fog).
LAWN_GREEN_FRAC_MIN = 0.01
LAWN_MEAN_V_MIN = 12.0
LAWN_INACTIVE_CONSEC_LIMIT = 4


# --------------------------------------------------------------------------- #
# Offline-testable vision & decision helpers
# --------------------------------------------------------------------------- #
def detect_vases(
    frame: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    *,
    ref_empty: np.ndarray | None = None,
    planted_cells: set[tuple[int, int]] | dict[tuple[int, int], str] | None = None,
    min_col: int = 1,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Detect unsmashed green plant vases and brown/gray pottery vases per cell.

    Pure OpenCV HSV analysis over each grid cell's interior (inset from the
    outer yellow ``[ ]`` cursor bracket border):
      - **Green plant vases**: high-saturation green (``H in 38..80, S >= 90,
        V >= 75``) significantly above the background grass baseline.
      - **Brown/gray pottery vases**: warm brown / taupe clay tones clearly
        distinct from empty night grass, bright yellow sun/cursor highlights,
        and green plants.

    Returns ``(green_vases, brown_vases)`` where ``green_vases`` is sorted
    deterministically by ``(row, col)`` and ``brown_vases`` is sorted
    right-to-left by ``(-col, row)``.
    """
    validate_frame(frame)
    if ref_empty is not None:
        validate_frame(ref_empty)

    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out bright yellow sun/coin/cursor highlights and white glares.
    is_yellow = (
        ((h >= 18) & (h <= 37) & (s >= 120) & (v >= 170))
        | ((s < 45) & (v >= 235))
    )
    green_px = (
        (h >= GREEN_VASE_H_LOW)
        & (h <= GREEN_VASE_H_HIGH)
        & (s >= GREEN_VASE_S_MIN)
        & (v >= GREEN_VASE_V_MIN)
        & (~is_yellow)
    )
    warm_brown = (
        (h >= BROWN_VASE_H_LOW)
        & (h <= BROWN_VASE_H_HIGH)
        & (s >= BROWN_VASE_S_MIN)
        & (v >= BROWN_VASE_V_MIN)
        & (v <= BROWN_VASE_V_MAX)
    )
    taupe_clay = (
        (h >= TAUPE_VASE_H_LOW)
        & (h <= TAUPE_VASE_H_HIGH)
        & (s >= TAUPE_VASE_S_MIN)
        & (s <= TAUPE_VASE_S_MAX)
        & (v >= TAUPE_VASE_V_MIN)
        & (v <= TAUPE_VASE_V_MAX)
    )
    brown_px = (warm_brown | taupe_clay) & (~is_yellow) & (~green_px)

    diff_mask: np.ndarray | None = None
    if ref_empty is not None:
        diff = np.max(
            np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
        )
        diff_mask = diff > 28

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    inset_x = min(12, max(6, cw // 6))
    inset_y = min(12, max(6, ch // 6))
    skip = set(planted_cells.keys()) if isinstance(planted_cells, dict) else set(planted_cells or ())

    cell_stats: dict[tuple[int, int], tuple[float, float, float]] = {}
    all_green: list[float] = []
    all_brown: list[float] = []

    for r in range(1, lawn.rows + 1):
        for c in range(min_col, lawn.cols + 1):
            cx, cy = centers[(r, c)]
            x0 = max(0, cx - cw // 2 + inset_x)
            x1 = min(frame.shape[1], cx + cw // 2 - inset_x)
            y0 = max(0, cy - ch // 2 + inset_y)
            y1 = min(frame.shape[0], cy + ch // 2 - inset_y)
            if x1 <= x0 or y1 <= y0:
                continue
            g_frac = float(green_px[y0:y1, x0:x1].mean())
            b_frac = float(brown_px[y0:y1, x0:x1].mean())
            d_frac = (
                float(diff_mask[y0:y1, x0:x1].mean())
                if diff_mask is not None
                else 1.0
            )
            cell_stats[(r, c)] = (g_frac, b_frac, d_frac)
            if (r, c) not in skip:
                all_green.append(g_frac)
                all_brown.append(b_frac)

    # Estimate grass background baseline from the 25th percentile across cells.
    bg_green = float(np.percentile(all_green, 25)) if all_green else 0.0
    bg_brown = float(np.percentile(all_brown, 25)) if all_brown else 0.0
    green_thresh = max(GREEN_VASE_MIN_FRAC, bg_green + GREEN_VASE_BG_DELTA)
    brown_thresh = max(BROWN_VASE_MIN_FRAC, bg_brown + BROWN_VASE_BG_DELTA)

    green_vases: list[tuple[int, int]] = []
    brown_vases: list[tuple[int, int]] = []

    for (r, c), (g_frac, b_frac, d_frac) in cell_stats.items():
        if (r, c) in skip:
            continue
        if ref_empty is not None and d_frac < VASE_REF_DIFF_MIN:
            continue
        if g_frac >= green_thresh and g_frac >= b_frac:
            green_vases.append((r, c))
        elif b_frac >= brown_thresh:
            brown_vases.append((r, c))

    green_vases.sort(key=lambda rc: (rc[0], rc[1]))
    brown_vases.sort(key=lambda rc: (-rc[1], rc[0]))
    return green_vases, brown_vases


def classify_vasebreaker_card(frame: np.ndarray, center_x: int | None = None) -> str:
    """Classify the selected top-bar card for Level 4-5 Vasebreaker.

    Distinguishes ``'hypno_shroom'``, ``'squash'``, ``'snow_pea'``,
    ``'wall_nut'``, ``'peashooter'``, and falls back to
    ``detect_conveyor_card_type`` / ``'default'``.
    """
    validate_frame(frame)
    if center_x is None:
        band = frame[TOP_POINTER_Y0:TOP_POINTER_Y1, TOP_POINTER_X0:TOP_POINTER_X1]
        bhsv = to_hsv(band)
        yel = (
            (bhsv[:, :, 0] >= 20)
            & (bhsv[:, :, 0] <= 36)
            & (bhsv[:, :, 1] >= 150)
            & (bhsv[:, :, 2] >= 190)
        )
        col_sum = yel.sum(axis=0)
        if int(col_sum.max()) >= 4:
            center_x = int(np.argmax(col_sum)) + TOP_POINTER_X0
        else:
            center_x = TOP_CARD_SLOT_X_CENTERS[0]

    x0 = max(0, center_x - 28)
    x1 = min(frame.shape[1], center_x + 28)
    crop = frame[TOP_CARD_Y0:TOP_CARD_Y1, x0:x1]
    if crop.size == 0:
        return "default"

    hsv = to_hsv(crop)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    pink_frac = float(((h >= 135) & (h <= 172) & (s >= 50) & (v >= 150)).mean())
    purple_frac = float(((h >= 118) & (h <= 158) & (s >= 55) & (v >= 65) & (v <= 190)).mean())
    cyan_frac = float(((h >= 88) & (h <= 118) & (s >= 75) & (v >= 125)).mean())
    lime_frac = float(((h >= 28) & (h <= 46) & (s >= 80) & (v >= 120)).mean())
    green_frac = float(((h >= 40) & (h <= 82) & (s >= 75) & (v >= 70)).mean())
    brown_frac = float(((h >= 8) & (h <= 26) & (s >= 65) & (v >= 65) & (v <= 215)).mean())
    dark_frac = float((v < 60).mean())

    # Hypno-shroom (Stage 3): vivid pink/purple cap.
    if pink_frac >= 0.10 or (purple_frac >= 0.18 and pink_frac >= 0.04):
        return "hypno_shroom"
    # Snow Pea (Stage 2 & 3): ice-blue/cyan head.
    if cyan_frac >= 0.16 and pink_frac < 0.08:
        return "snow_pea"
    # Squash (Stage 1 & 2): bright yellow-green/lime body + dark angry brow.
    if lime_frac >= 0.16 and cyan_frac < 0.08 and brown_frac < 0.12:
        return "squash"
    # Wall-nut: warm brown body with minimal green.
    if brown_frac >= 0.18 and green_frac < 0.16:
        return "wall_nut"
    # Peashooter / Repeater: saturated green shooter.
    if green_frac >= 0.18 and dark_frac < 0.45:
        return "peashooter"

    fallback = detect_conveyor_card_type(frame)
    if fallback in ("hypno_shroom", "wall_nut"):
        return fallback
    return "default"


def detect_pending_card(frame: np.ndarray) -> tuple[bool, str]:
    """Return ``(has_card, card_type)`` if a plant card is waiting in the top bar."""
    validate_frame(frame)

    # 1. Check bright yellow selection pointer above the top conveyor/seed bar.
    band = frame[TOP_POINTER_Y0:TOP_POINTER_Y1, TOP_POINTER_X0:TOP_POINTER_X1]
    bhsv = to_hsv(band)
    yel = (
        (bhsv[:, :, 0] >= 20)
        & (bhsv[:, :, 0] <= 36)
        & (bhsv[:, :, 1] >= 150)
        & (bhsv[:, :, 2] >= 190)
    )
    if int(yel.sum()) >= TOP_POINTER_MIN_PX:
        col_sum = yel.sum(axis=0)
        cx = int(np.argmax(col_sum)) + TOP_POINTER_X0
        return True, classify_vasebreaker_card(frame, center_x=cx)

    # 2. Fallback: inspect top seed slots for bright card paper or vivid plant art.
    for cx in TOP_CARD_SLOT_X_CENTERS:
        x0 = max(0, cx - TOP_CARD_HALF_W)
        x1 = min(frame.shape[1], cx + TOP_CARD_HALF_W)
        crop = frame[TOP_CARD_Y0:TOP_CARD_Y1, x0:x1]
        if crop.size == 0:
            continue
        hsv = to_hsv(crop)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        bright_paper = float(((s <= 70) & (v >= 175)).mean())
        vivid_art = float(((s >= 80) & (v >= 95)).mean())
        if bright_paper >= TOP_CARD_BRIGHT_FRAC_MIN or vivid_art >= TOP_CARD_SAT_FRAC_MIN:
            return True, classify_vasebreaker_card(frame, center_x=cx)

    return False, "none"


def choose_plant_cell(
    rows: int,
    planted: dict[tuple[int, int], str],
    row_has_zombie: dict[int, bool],
    earliest_col: dict[int, int | None],
    *,
    card_type: str = "default",
    occupied: set[tuple[int, int]] | None = None,
    blocked: set[tuple[int, int]] | None = None,
    last_row: int = 0,
) -> tuple[int, int] | None:
    """Pick the optimal empty cell ``(row, col)`` for a pending Vasebreaker card.

    - ``squash`` / ``hypno_shroom``: plant 1 cell in front of the leftmost
      zombie on the most threatened row.
    - ``wall_nut``: defensive frontline ``Col 4..5`` (fallback ``3, 6``),
      favoring threatened rows.
    - ``peashooter`` / ``snow_pea`` / ``default``: safe backline ``Col 1..2``
      (fallback ``Col 3``), balanced across all rows (favoring threatened rows
      and rows with fewer backline attackers).
    """
    skip = set(occupied or ()) | set(blocked or ())

    def _free(r: int, c: int) -> bool:
        return (
            1 <= r <= rows
            and 1 <= c <= 9
            and (r, c) not in planted
            and (r, c) not in skip
        )

    threat_rows = sorted(
        (r for r, has in row_has_zombie.items() if has and earliest_col.get(r) is not None),
        key=lambda r: earliest_col[r] or 99,
    )

    if card_type in CONSUMABLE_CARD_TYPES:
        for r in threat_rows:
            ec = earliest_col.get(r) or 5
            # Prefer 1 cell ahead of the zombie; fallback to same cell or nearby.
            pref_cols = (
                max(1, min(8, ec - 1)),
                max(1, min(9, ec)),
                max(1, min(8, ec - 2)),
                4,
                5,
                3,
            )
            for c in pref_cols:
                if _free(r, c):
                    return (r, c)
        # Fallback if no zombie rows exist and caller explicitly wants placement.
        for c in (4, 5, 3, 2, 1):
            for r in range(1, rows + 1):
                if _free(r, c):
                    return (r, c)
        return None

    if card_type in ("wall_nut", "tall_nut"):
        row_order = threat_rows + [r for r in range(1, rows + 1) if r not in threat_rows]
        for c in WALL_COL_ORDER:
            for r in row_order:
                if _free(r, c):
                    return (r, c)
        return None

    # Offensive shooters (Peashooter, Snow Pea, default): backline Col 1..2 (fallback 3).
    rr_order = [((last_row + offset) % rows) + 1 for offset in range(rows)]
    row_counts = {
        r: sum(1 for (pr, pc) in planted if pr == r and pc <= 3)
        for r in range(1, rows + 1)
    }
    # Threatened rows with fewer backline plants first, then balanced across all rows.
    ordered_rows = sorted(
        rr_order,
        key=lambda r: (
            0 if r in threat_rows and row_counts[r] < 2 else 1,
            row_counts[r],
            earliest_col.get(r) if earliest_col.get(r) is not None else 99,
            rr_order.index(r),
        ),
    )
    for c in BACKLINE_COL_ORDER:
        for r in ordered_rows:
            if _free(r, c):
                return (r, c)
    # Last resort: any empty column 4..6.
    for c in (4, 5, 6):
        for r in ordered_rows:
            if _free(r, c):
                return (r, c)
    return None


@dataclass(frozen=True)
class VasebreakerAction:
    """Single decision returned by ``choose_vasebreaker_action``."""

    kind: str  # "plant" | "smash_green" | "smash_brown" | "wait"
    target: tuple[int, int] | None = None
    card_type: str = ""
    reason: str = ""


def has_zombie_threat(
    row_has_zombie: dict[int, bool],
    earliest_col: dict[int, int | None],
    *,
    threat_col_limit: int = THREAT_COL_LIMIT,
) -> bool:
    """Return True if any active zombie poses a threat (``col <= threat_col_limit`` or 2+ lanes)."""
    active_rows = [r for r, has in row_has_zombie.items() if has]
    if not active_rows:
        return False
    if len(active_rows) >= 2:
        return True
    for r in active_rows:
        ec = earliest_col.get(r)
        if ec is None or ec <= threat_col_limit:
            return True
    return False


def choose_vasebreaker_action(
    rows: int,
    *,
    pending_card: bool,
    card_type: str,
    green_vases: list[tuple[int, int]],
    brown_vases: list[tuple[int, int]],
    planted: dict[tuple[int, int], str],
    row_has_zombie: dict[int, bool],
    earliest_col: dict[int, int | None],
    blocked: set[tuple[int, int]] | None = None,
    last_row: int = 0,
    last_brown_smash_ts: float = 0.0,
    now: float = 0.0,
    brown_smash_cooldown: float = BROWN_SMASH_COOLDOWN_S,
    threat_col_limit: int = THREAT_COL_LIMIT,
) -> VasebreakerAction:
    """Pure decision policy for Level 4-5 Vasebreaker.

    Priority 1: Plant pending card from the top seed bar (holding Squash /
                Hypno-shroom while no zombies are present and vases remain).
    Priority 2: Smash all green plant vases first to build backline firepower.
    Priority 3: Once zombie threats are clear (no zombie at ``col <= 5`` and
                cooldown elapsed), smash brown vases strictly right-to-left
                (highest ``col`` first), one at a time.
    """
    skip = set(blocked or ())
    vase_cells = set(green_vases) | set(brown_vases)
    any_zombie = any(row_has_zombie.values())

    # Priority 1: Plant pending card from top seed bar.
    if pending_card:
        if card_type in CONSUMABLE_CARD_TYPES and not any_zombie and vase_cells:
            # Hold Squash / Hypno-shroom until a zombie appears; continue to smash.
            pass
        else:
            target = choose_plant_cell(
                rows,
                planted,
                row_has_zombie,
                earliest_col,
                card_type=card_type,
                occupied=vase_cells,
                blocked=skip,
                last_row=last_row,
            )
            if target is not None:
                return VasebreakerAction(
                    kind="plant",
                    target=target,
                    card_type=card_type,
                    reason=f"plant_{card_type}",
                )

    # Priority 2: Smash all green plant vases first.
    avail_green = [cell for cell in green_vases if cell not in skip]
    if avail_green:
        avail_green.sort(key=lambda rc: (rc[0], rc[1]))
        return VasebreakerAction(
            kind="smash_green",
            target=avail_green[0],
            reason="priority_green_vase",
        )

    # Priority 3: Smash brown vases right-to-left, ONE at a time, only when safe.
    avail_brown = [cell for cell in brown_vases if cell not in skip]
    if avail_brown:
        if has_zombie_threat(row_has_zombie, earliest_col, threat_col_limit=threat_col_limit):
            return VasebreakerAction(kind="wait", reason="zombie_threat_hold")
        if any_zombie and last_brown_smash_ts > 0.0 and (now - last_brown_smash_ts) < brown_smash_cooldown:
            return VasebreakerAction(kind="wait", reason="brown_smash_cooldown")
        if last_brown_smash_ts > 0.0 and (now - last_brown_smash_ts) < brown_smash_cooldown:
            return VasebreakerAction(kind="wait", reason="brown_smash_settle")
        avail_brown.sort(key=lambda rc: (-rc[1], rc[0]))
        return VasebreakerAction(
            kind="smash_brown",
            target=avail_brown[0],
            reason="right_to_left_brown_vase",
        )

    return VasebreakerAction(kind="wait", reason="no_vases_left")


# --------------------------------------------------------------------------- #
# Closed-loop live Vasebreaker player
# --------------------------------------------------------------------------- #
@dataclass
class VasebreakerState:
    planted: dict[tuple[int, int], str] = field(default_factory=dict)
    planted_at: dict[tuple[int, int], float] = field(default_factory=dict)
    actions: int = 0
    smashed_green: int = 0
    smashed_brown: int = 0
    last_action: str = "init"
    last_row: int = 0
    last_brown_smash_ts: float = 0.0
    prev_green_count: int = 0
    trophies: list[str] = field(default_factory=list)
    last_trophy_ts: float = 0.0
    last_trophy_check_ts: float = 0.0
    last_soft_check_ts: float = 0.0
    last_status_ts: float = 0.0
    inactive_lawn_streak: int = 0
    anchor_lost_since: float | None = None
    reward_cell: tuple[int, int] | None = None
    reward_since: float | None = None
    turbo_enabled: bool = False
    blocked_cells: dict[tuple[int, int], float] = field(default_factory=dict)


class VasebreakerAutoPlayer:
    """Closed-loop Level 4-5 Vasebreaker auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        seconds: float,
        interval: float,
        execute: bool,
        turbo: bool = True,
        anchor_check: bool = False,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        self.profile_path = profile_path.expanduser().resolve()
        self.config = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.hud_cal, self.lawn, self.centers = profile_geometry(self.config)
        self.lang = self.config.get("lang", "zh_CN")
        self.classifier = ScreenClassifier(lang=self.lang)

        ref_resolved = ref_empty_path.expanduser()
        if not ref_resolved.exists():
            ref_resolved = Path(DEFAULT_REF_EMPTY).expanduser()
        self.ref_empty = load_frame_720p(ref_resolved)

        self.anchor_check = bool(anchor_check)
        self.anchor = (
            load_anchor_template(self.profile_path, self.config)
            if self.anchor_check
            else None
        )
        self.seconds = float(seconds)
        self.interval = max(0.2, float(interval))
        self.execute = bool(execute)
        self.turbo = bool(turbo)
        self.shm_path = shm_path
        self.host = host
        self.port = port
        self.state = VasebreakerState()
        self._stop_requested = False

    # -------------------------------------------------------------- helpers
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

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        DayAutoPlayer._check_trophy_popup(self, frame, now)  # type: ignore[arg-type]

    def _classify_anchor_loss(self, frame: np.ndarray) -> tuple[str, str]:
        reason, joined = DayAutoPlayer._classify_anchor_loss(self, frame)  # type: ignore[arg-type]
        if reason != "anchor_lost":
            return reason, joined
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in VASEBREAKER_VICTORY_KEYWORDS):
            return "victory", joined
        if any(kw in joined or kw in upper for kw in VASEBREAKER_GAME_OVER_KEYWORDS):
            return "game_over", joined
        return reason, joined

    def _soft_end_check(self, frame: np.ndarray, now: float) -> tuple[str | None, str]:
        """Run OCR every 4s for victory/game over + dark-screen inactivity guard."""
        if now - self.state.last_soft_check_ts < SOFT_CHECK_INTERVAL:
            return None, ""
        self.state.last_soft_check_ts = now

        reason, detail = self._classify_anchor_loss(frame)
        if reason in ("victory", "game_over"):
            return reason, detail

        green_frac, mean_v = lawn_activity_metrics(frame, self.centers, self.lawn)
        if green_frac < LAWN_GREEN_FRAC_MIN and mean_v < LAWN_MEAN_V_MIN:
            self.state.inactive_lawn_streak += 1
            if self.state.inactive_lawn_streak >= LAWN_INACTIVE_CONSEC_LIMIT:
                return (
                    "lawn_inactive",
                    f"green_frac={green_frac:.3f} mean_v={mean_v:.1f} {detail}".strip(),
                )
        else:
            self.state.inactive_lawn_streak = 0
        return None, ""

    def _reconcile_planted(
        self, frame: np.ndarray, now: float, *, force: bool = False
    ) -> int:
        """Drop vanished/eaten/triggered plants (and clear board on stage reset)."""
        to_remove: list[tuple[int, int]] = []
        for cell, planted_ts in list(self.state.planted_at.items()):
            if not force and now - planted_ts < PLANT_RECONCILE_MIN_AGE:
                continue
            card_name = self.state.planted.get(cell, "")
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC or card_name in INSTANT_VANISH_CARD_TYPES:
                to_remove.append(cell)
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)
        return len(to_remove)

    def _update_reward_candidate(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        green_vases: list[tuple[int, int]],
        brown_vases: list[tuple[int, int]],
        now: float,
    ) -> tuple[int, int] | None:
        """Detect stationary reward plant card after vases & zombies are cleared."""
        if any(row_has_zombie.values()) or green_vases or brown_vases:
            self.state.reward_cell = None
            self.state.reward_since = None
            return None

        cell = detect_reward_card(frame, self.lawn, self.centers)
        if cell is None:
            self.state.reward_cell = None
            self.state.reward_since = None
            return None

        if (
            self.state.reward_cell is not None
            and abs(self.state.reward_cell[0] - cell[0]) <= 1
            and abs(self.state.reward_cell[1] - cell[1]) <= 1
        ):
            if (
                self.state.reward_since is not None
                and now - self.state.reward_since >= REWARD_STATIONARY_SECONDS
            ):
                return cell
            return None

        self.state.reward_cell = cell
        self.state.reward_since = now
        return None

    # ------------------------------------------------------------ actuators
    def move_cursor(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        target_row: int,
        target_col: int,
    ) -> bool:
        """Move yellow ``[ ]`` grid cursor step-by-step via D-pad to target cell."""
        woke_attempts = 0
        for _ in range(22):
            fr = self._read_fresh(shm, timeout=1.0)
            if fr is None:
                return False
            if self.anchor is not None and anchor_rmse(fr.bgr, self.anchor) >= ANCHOR_RMSE_MAX:
                return False
            cur = detect_cursor(fr.bgr, self.lawn, self.centers)
            if cur == (target_row, target_col):
                return True
            if not self.execute:
                return False
            if cur is None:
                woke_attempts += 1
                if woke_attempts > 4:
                    return False
                wake_btn = "dpad_right" if woke_attempts % 2 == 1 else "dpad_left"
                tcp.pulse([wake_btn], hold_ms=40, after_ms=75)
                time.sleep(0.04)
                continue
            r, c = cur
            if r < target_row:
                btn = "dpad_down"
            elif r > target_row:
                btn = "dpad_up"
            elif c < target_col:
                btn = "dpad_right"
            else:
                btn = "dpad_left"
            tcp.pulse([btn], hold_ms=45, after_ms=85)
            time.sleep(0.025)
        fr = self._read_fresh(shm, timeout=0.5)
        return fr is not None and detect_cursor(fr.bgr, self.lawn, self.centers) == (
            target_row,
            target_col,
        )

    def smash_vase(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        row: int,
        col: int,
        *,
        is_green: bool,
    ) -> bool:
        """Move cursor onto vase at ``(row, col)`` and press ``cross`` to smash."""
        label = "green" if is_green else "brown"
        if not self.execute:
            self.state.last_action = f"dry_smash_{label}@({row},{col})"
            return False

        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"smash_move_fail@({row},{col})"
            return False

        tcp.pulse(["cross"], hold_ms=80, after_ms=180)
        time.sleep(0.12)
        now = time.monotonic()
        self.state.actions += 1
        if is_green:
            self.state.smashed_green += 1
        else:
            self.state.smashed_brown += 1
            self.state.last_brown_smash_ts = now
        self.state.last_action = f"smash_{label}@({row},{col})"
        return True

    def plant_card(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        row: int,
        col: int,
        *,
        card_type: str = "default",
    ) -> bool:
        """Move cursor to ``(row, col)``, press ``cross`` to plant, and verify."""
        if not self.execute:
            self.state.last_action = f"dry_plant_{card_type}@({row},{col})"
            return False

        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"plant_move_fail@({row},{col})"
            return False

        pre_fr = self._read_fresh(shm, timeout=0.8)
        pre_img = pre_fr.bgr if pre_fr is not None else frame
        pre_seq = pre_fr.seq if pre_fr is not None else 0
        pre_diff = cell_diff_fraction(
            pre_img, self.ref_empty, self.lawn, self.centers, row, col
        )

        tcp.pulse(["cross"], hold_ms=80, after_ms=150)
        time.sleep(0.08)

        planted = False
        post_fr = self._read_fresh(shm, min_seq=pre_seq + 1, timeout=1.0)
        if post_fr is not None:
            post_diff = cell_diff_fraction(
                post_fr.bgr, self.ref_empty, self.lawn, self.centers, row, col
            )
            if post_diff >= pre_diff + PLANT_VERIFY_DIFF_RISE:
                planted = True

        if not planted:
            self.state.blocked_cells[(row, col)] = time.monotonic() + 12.0
            tcp.pulse(["r1"], hold_ms=45, after_ms=140)
            self.state.last_action = f"plant_unverified@({row},{col}):next_card"
            return False

        now = time.monotonic()
        self.state.planted[(row, col)] = card_type
        self.state.planted_at[(row, col)] = now
        self.state.last_row = row
        self.state.actions += 1
        self.state.last_action = f"plant_{card_type}@({row},{col})"
        return True

    def collect_reward(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        cell: tuple[int, int],
    ) -> bool:
        """Move cursor onto dropped reward plant card and press ``cross``."""
        r, c = cell
        if not self.execute:
            self.state.last_action = f"dry_collect_reward@({r},{c})"
            return False
        if not self.move_cursor(shm, tcp, r, c):
            self.state.last_action = f"reward_move_fail@({r},{c})"
            return False
        tcp.pulse(["cross"], hold_ms=80, after_ms=160)
        time.sleep(0.1)
        self.state.actions += 1
        self.state.last_action = f"collect_reward@({r},{c})"
        self.state.reward_since = time.monotonic()
        return True

    # ------------------------------------------------------------ main loop
    def _emit_status(
        self,
        elapsed: float,
        mowers: list[bool],
        green_vases: list[tuple[int, int]],
        brown_vases: list[tuple[int, int]],
        earliest_col: dict[int, int | None],
        pending_card: bool,
        card_type: str,
    ) -> None:
        threats = {f"r{r}": c for r, c in earliest_col.items() if c is not None}
        payload = {
            "t": round(elapsed, 1),
            "mode": "vasebreaker",
            "mowers": sum(mowers),
            "planted": len(self.state.planted),
            "green_vases": len(green_vases),
            "brown_vases": len(brown_vases),
            "pending": card_type if pending_card else "none",
            "threats": threats,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the closed-loop Vasebreaker player until end, timeout, or interrupt."""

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
                    tick_start = time.monotonic()
                    elapsed = tick_start - start
                    if elapsed >= self.seconds:
                        stop_reason = "timeout"
                        break

                    fr = self._read_fresh(shm, timeout=1.5)
                    if fr is None:
                        time.sleep(0.1)
                        continue

                    if self.anchor is not None:
                        rmse = anchor_rmse(fr.bgr, self.anchor)
                        if rmse >= ANCHOR_RMSE_MAX:
                            if self.state.anchor_lost_since is None:
                                self.state.anchor_lost_since = tick_start
                            elif tick_start - self.state.anchor_lost_since >= ANCHOR_LOST_SECONDS:
                                stop_reason, stop_detail = self._classify_anchor_loss(fr.bgr)
                                saved_stop_frame = str(_save_frame(f"stop_{stop_reason}", fr.bgr))
                                break
                            time.sleep(0.15)
                            continue
                        self.state.anchor_lost_since = None

                    if self.turbo and not self.state.turbo_enabled:
                        self.state.turbo_enabled = True
                        if self.execute:
                            tcp.pulse(["l3"], hold_ms=80, after_ms=220)
                            tcp.pulse(["l3"], hold_ms=80, after_ms=150)
                            self.state.last_action = "turbo_2_0x"

                    soft_reason, soft_detail = self._soft_end_check(fr.bgr, tick_start)
                    if soft_reason is not None:
                        stop_reason = soft_reason
                        stop_detail = soft_detail
                        saved_stop_frame = str(_save_frame(f"stop_{stop_reason}", fr.bgr))
                        break

                    self._check_trophy_popup(fr.bgr, tick_start)
                    self._reconcile_planted(fr.bgr, tick_start)

                    mowers = detect_mowers(fr.bgr, self.lawn)
                    cursor_cell = detect_cursor(fr.bgr, self.lawn, self.centers)
                    green_vases, brown_vases = detect_vases(
                        fr.bgr,
                        self.lawn,
                        self.centers,
                        ref_empty=self.ref_empty,
                        planted_cells=self.state.planted,
                    )

                    # Detect stage reset (e.g., Stage 1 -> 2 -> 3) when new green vases spawn.
                    if self.state.prev_green_count == 0 and len(green_vases) >= 2:
                        self._reconcile_planted(fr.bgr, tick_start, force=True)
                    self.state.prev_green_count = len(green_vases)

                    # Mask unsmashed vases + planted cells so detect_zombies only sees real zombies.
                    masked_cells = set(self.state.planted.keys()) | set(green_vases) | set(brown_vases)
                    row_has_zombie, earliest_col = detect_zombies(
                        fr.bgr,
                        self.ref_empty,
                        self.lawn,
                        self.centers,
                        masked_cells,
                        min_col=1,
                        cursor_cell=cursor_cell,
                    )

                    pending_card, card_type = detect_pending_card(fr.bgr)

                    reward_cell = self._update_reward_candidate(
                        fr.bgr, row_has_zombie, green_vases, brown_vases, tick_start
                    )
                    if reward_cell is not None:
                        self.collect_reward(shm, tcp, reward_cell)
                    else:
                        active_blocked = {
                            c for c, until in list(self.state.blocked_cells.items())
                            if tick_start < until
                        }
                        action = choose_vasebreaker_action(
                            self.lawn.rows,
                            pending_card=pending_card,
                            card_type=card_type,
                            green_vases=green_vases,
                            brown_vases=brown_vases,
                            planted=self.state.planted,
                            row_has_zombie=row_has_zombie,
                            earliest_col=earliest_col,
                            blocked=active_blocked,
                            last_row=self.state.last_row,
                            last_brown_smash_ts=self.state.last_brown_smash_ts,
                            now=tick_start,
                        )
                        if action.kind == "plant" and action.target is not None:
                            self.plant_card(
                                shm,
                                tcp,
                                fr.bgr,
                                action.target[0],
                                action.target[1],
                                card_type=action.card_type,
                            )
                        elif action.kind == "smash_green" and action.target is not None:
                            self.smash_vase(
                                shm,
                                tcp,
                                action.target[0],
                                action.target[1],
                                is_green=True,
                            )
                        elif action.kind == "smash_brown" and action.target is not None:
                            self.smash_vase(
                                shm,
                                tcp,
                                action.target[0],
                                action.target[1],
                                is_green=False,
                            )
                        else:
                            self.state.last_action = f"wait:{action.reason}"

                    if tick_start - self.state.last_status_ts >= 4.0:
                        self.state.last_status_ts = tick_start
                        self._emit_status(
                            elapsed,
                            mowers,
                            green_vases,
                            brown_vases,
                            earliest_col,
                            pending_card,
                            card_type,
                        )

                    if not self.execute and elapsed >= min(self.seconds, 5.0):
                        stop_reason = "dry_run"
                        break

                    spent = time.monotonic() - tick_start
                    if spent < self.interval:
                        time.sleep(self.interval - spent)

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
            "mode": "vasebreaker",
            "execute": self.execute,
            "anchor_check": self.anchor_check,
            "planted": len(self.state.planted),
            "smashed_green": self.state.smashed_green,
            "smashed_brown": self.state.smashed_brown,
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Level 4-5 Vasebreaker Auto-Player for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_NIGHT_PROFILE,
        help=f"Calibrated 5x9 Night profile JSON (default: {DEFAULT_NIGHT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_NIGHT_REF_EMPTY,
        help=f"Clean empty Night lawn 1280x720 BGR PNG (default: {DEFAULT_NIGHT_REF_EMPTY})",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=420.0,
        help="Max run duration in seconds (default: 420)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_LOOP_INTERVAL,
        help=f"Main loop interval in seconds (default: {DEFAULT_LOOP_INTERVAL})",
    )
    parser.add_argument(
        "--anchor-check",
        action="store_true",
        help="Enable strict anchor RMSE check (off by default on 4-5)",
    )
    parser.add_argument(
        "--no-anchor",
        action="store_true",
        help="Explicitly disable anchor RMSE check (default behavior)",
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
        help="Pulse L3 twice at level start for 2.0x turbo speed (default: True)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    anchor_check = bool(args.anchor_check and not args.no_anchor)
    player = VasebreakerAutoPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        seconds=args.seconds,
        interval=args.interval,
        execute=args.execute,
        turbo=args.turbo,
        anchor_check=anchor_check,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
