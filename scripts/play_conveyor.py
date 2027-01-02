#!/usr/bin/env python3
"""Self-contained Conveyor Belt Day Auto-Player for PvZ: Replanted (PS5).

Designed for Adventure Level 1-10 (no sun counter; free plant cards slide in
from right to left along the top conveyor belt).  Reuses vision, perception,
and status helpers from ``pvz_agent.automation``.

Dry-run by default; pass ``--execute`` to send live PS5 controller inputs.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pvz_agent.calibration import load_frame_720p, profile_geometry
from pvz_agent.automation.frames import FreshFrames, ObservationExpired, current
from pvz_agent.transport.shm_reader import Frame, ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision import LawnPerception
from pvz_agent.vision.common import to_hsv, validate_frame
from pvz_agent.vision.screen_classifier import ScreenClassifier

from pvz_agent.automation.day import (
    DEFAULT_PROFILE,
    DEFAULT_REF_EMPTY,
    DayAutoPlayer,
    GAME_OVER_KEYWORDS,
    VICTORY_KEYWORDS,
    _save_frame,
)
from pvz_agent.automation.perception import (
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_ACTION_MAX,
    ANCHOR_RMSE_MAX,
    PLANT_GONE_DIFF_FRAC,
    PLANT_VERIFY_DIFF_RISE,
    anchor_rmse,
    cell_diff_fraction,
    detect_cursor,
    detect_mowers,
    detect_zombies,
    load_anchor_template,
)

# Extra Chinese/English end-of-level keywords specific to 1-10 conveyor finish.
CONVEYOR_VICTORY_KEYWORDS: tuple[str, ...] = VICTORY_KEYWORDS + ("新植物",)
CONVEYOR_GAME_OVER_KEYWORDS: tuple[str, ...] = GAME_OVER_KEYWORDS + ("再次尝试",)

# Loop and soft-check timing.
DEFAULT_LOOP_INTERVAL = 0.8
SOFT_CHECK_INTERVAL = 4.0
SOFT_OCR_INTERVAL = 10.0
TROPHY_CHECK_INTERVAL = 8.0
EMPTY_ESCAPE_INTERVAL = 0.4
EMPTY_L1_STREAK_MAX = 3
BELT_RIGHT_HALF_CX = 460
SKIP_STREAK_FLIP = 4
PLANT_RECONCILE_MIN_AGE = 3.5

# Column placement priorities.
THREAT_COL_MAX = 4
THREAT_COL_ORDER: tuple[int, ...] = (1, 2, 3, 4)
BUILD_COL_ORDER: tuple[int, ...] = (1, 2, 3, 4)

# Active green lawn sanity check (used when --anchor-check is disabled).
# Keep thresholds low enough for Night & Fog conveyor levels (2-10, 4-10).
LAWN_GREEN_FRAC_MIN = 0.04
LAWN_MEAN_V_MIN = 20.0
STORM_LAWN_GREEN_FRAC_MIN = 0.0
STORM_LAWN_MEAN_V_MIN = 3.0
LAWN_INACTIVE_CONSEC_LIMIT = 3

# Column placement priorities for lily pads on water rows.
LILY_PAD_COL_ORDER: tuple[int, ...] = (1, 2, 3, 4)
LILY_PAD_MAX_BARE_PER_ROW = 2
EXPLOSIVE_COL_ORDER: tuple[int, ...] = (5, 4, 6, 3, 7)
WALL_COL_ORDER: tuple[int, ...] = (5, 6, 4, 3)
SPIKEWEED_COL_ORDER: tuple[int, ...] = (6, 7, 5, 4, 8)
AQUATIC_CARD_TYPES: frozenset[str] = frozenset({"lily_pad", "tangle_kelp", "sea_shroom"})
INSTANT_VANISH_CARD_TYPES: frozenset[str] = frozenset({"jalapeno", "cherry_bomb", "ice_shroom"})
NON_SHOOTER_CARD_TYPES: frozenset[str] = frozenset(
    {
        "wall_nut",
        "tall_nut",
        "spikeweed",
        "lily_pad",
        "tangle_kelp",
        "jalapeno",
        "cherry_bomb",
        "doom_shroom",
        "ice_shroom",
        "hypno_shroom",
        "grave_buster",
    }
)

# Reward plant card (e.g. Puff-shroom) detection in cols 4..8.
REWARD_COLS: tuple[int, ...] = (4, 5, 6, 7, 8)
REWARD_WHITE_S_MAX = 65
REWARD_WHITE_V_MIN = 210
REWARD_MIN_AREA = 600
REWARD_MAX_AREA = 6500
REWARD_MIN_W = 24
REWARD_MAX_W = 95
REWARD_MIN_H = 30
REWARD_MAX_H = 105
REWARD_MIN_FILL = 0.55
REWARD_STATIONARY_SECONDS = 6.0


def lawn_activity_metrics(
    frame: np.ndarray,
    centers: dict[tuple[int, int], tuple[int, int]],
    lawn: LawnPerception,
) -> tuple[float, float]:
    """Return ``(green_fraction, mean_v)`` over the active lawn area."""
    validate_frame(frame)
    xs = [cx for cx, _ in centers.values()]
    ys = [cy for _, cy in centers.values()]
    half_w = int(round(lawn.calibration.cell_width * 0.5))
    half_h = int(round(lawn.calibration.cell_height * 0.5))
    x0 = max(0, min(xs) - half_w)
    x1 = min(frame.shape[1], max(xs) + half_w)
    y0 = max(0, min(ys) - half_h)
    y1 = min(frame.shape[0], max(ys) + half_h)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return 0.0, 0.0
    hsv = to_hsv(crop)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = (h >= 32) & (h <= 88) & (s >= 45) & (v >= 45)
    return float(green.mean()), float(v.mean())


def detect_reward_card(
    frame: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
) -> tuple[int, int] | None:
    """Detect a bright white reward plant card dropped in cols ``4..8``.

    Returns the nearest ``(row, col)`` cell in cols ``4..8`` when a card-shaped
    bright white rectangle is found, or ``None``.
    """
    validate_frame(frame)
    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))

    col_centers = [centers[(1, c)][0] for c in REWARD_COLS]
    row_centers = [centers[(r, REWARD_COLS[0])][1] for r in range(1, lawn.rows + 1)]
    x0 = max(0, min(col_centers) - cw // 2)
    x1 = min(frame.shape[1], max(col_centers) + cw // 2)
    y0 = max(0, min(row_centers) - ch // 2)
    y1 = min(frame.shape[0], max(row_centers) + ch // 2)

    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    hsv = to_hsv(roi)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    white = ((s <= REWARD_WHITE_S_MAX) & (v >= REWARD_WHITE_V_MIN)).astype(np.uint8)

    # Close thin dark border/icon strokes inside the dropped plant card.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)

    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
    best_cell: tuple[int, int] | None = None
    best_area = 0

    candidates = [
        ((r, c), centers[(r, c)])
        for r in range(1, lawn.rows + 1)
        for c in REWARD_COLS
    ]

    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < REWARD_MIN_AREA or area > REWARD_MAX_AREA:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if not (REWARD_MIN_W <= bw <= REWARD_MAX_W and REWARD_MIN_H <= bh <= REWARD_MAX_H):
            continue
        fill = area / max(1, bw * bh)
        if fill < REWARD_MIN_FILL:
            continue
        if area <= best_area:
            continue
        fx = float(centroids[i][0]) + x0
        fy = float(centroids[i][1]) + y0
        nearest = min(
            candidates,
            key=lambda kv: (kv[1][0] - fx) ** 2 + (kv[1][1] - fy) ** 2,
        )[0]
        best_area = area
        best_cell = nearest

    return best_cell


def detect_conveyor_card_info(frame: np.ndarray) -> tuple[str, int | None]:
    """Classify the currently selected conveyor-belt card and return ``(card_type, cx)``.

    ``card_type`` is one of: ``'doom_shroom'``, ``'hypno_shroom'``, ``'ice_shroom'``,
    ``'grave_buster'``, ``'fume_shroom'``, ``'scaredy_shroom'``, ``'lily_pad'``,
    ``'jalapeno'``, ``'cherry_bomb'``, ``'wall_nut'``, ``'spikeweed'``, ``'shovel'``,
    ``'empty'``, or ``'default'``.  ``cx`` is the horizontal center of the yellow
    selector pointer (or ``None`` when ``card_type == 'empty'``).
    """
    validate_frame(frame)
    # Locate the bright yellow pointer triangle above the selected conveyor card (y=6..26, x=110..810).
    band = frame[6:26, 110:810]
    bhsv = to_hsv(band)
    yel = (
        (bhsv[:, :, 0] >= 20)
        & (bhsv[:, :, 0] <= 36)
        & (bhsv[:, :, 1] >= 150)
        & (bhsv[:, :, 2] >= 190)
    )
    col_sum = yel.sum(axis=0)
    if int(col_sum.max()) < 4:
        # Check if the yellow pointer moved onto the Shovel icon (x=810..940).
        shovel_band = frame[6:26, 810:940]
        shsv = to_hsv(shovel_band)
        syel = (
            (shsv[:, :, 0] >= 20)
            & (shsv[:, :, 0] <= 36)
            & (shsv[:, :, 1] >= 150)
            & (shsv[:, :, 2] >= 190)
        )
        scol_sum = syel.sum(axis=0)
        if int(scol_sum.max()) >= 4:
            return "shovel", int(np.argmax(scol_sum)) + 810
        # No selected card highlight on conveyor (belt empty or transitioning).
        return "empty", None
    else:
        cx = int(np.argmax(col_sum)) + 110

    x0 = max(0, cx - 28)
    x1 = min(frame.shape[1], cx + 28)
    crop = frame[28:86, x0:x1]
    if crop.size == 0:
        return "default", cx
    hsv = to_hsv(crop)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    dark_frac = float((v < 65).mean())
    red_frac = float((((h <= 12) | (h >= 168)) & (s >= 90) & (v >= 80)).mean())
    high_red_frac = float((((h <= 10) | (h >= 170)) & (s >= 130) & (v >= 95)).mean())
    cyan_frac = float(((h >= 85) & (h <= 115) & (s >= 75) & (v >= 130)).mean())
    pink_frac = float(((h >= 135) & (h <= 172) & (s >= 50) & (v >= 165)).mean())
    purple_frac = float(((h >= 118) & (h <= 158) & (s >= 55) & (v >= 65) & (v <= 185)).mean())
    green_mask = (h >= 34) & (h <= 85) & (s >= 65) & (v >= 55)
    green_frac = float(green_mask.mean())
    half_h = max(1, green_mask.shape[0] // 2)
    top_green_frac = float(green_mask[:half_h].mean())
    bot_green_frac = float(green_mask[half_h:].mean())
    brown_frac = float(((h >= 8) & (h <= 26) & (s >= 65) & (v >= 65) & (v <= 215)).mean())
    gray_frac = float(((s <= 45) & (v >= 55) & (v <= 210)).mean())
    dark_gray_frac = float(((s <= 50) & (v >= 35) & (v <= 115)).mean())
    light_gray_frac = float(((s <= 45) & (v >= 145) & (v <= 235)).mean())

    # Calibrated on live 2-10 10-slot conveyor capture:
    #   ICE: cyan=0.48 | HYPNO: pink=0.13, red=0.047, cyan=0.08
    #   FUME: purp=0.41 | DOOM: dark=0.32..0.42, red=0.006..0.012
    #   GRAVE_BUSTER: dark=0.29..0.31, red=0.000
    if cyan_frac >= 0.20:
        return "ice_shroom", cx
    if pink_frac >= 0.10 and (red_frac >= 0.02 or cyan_frac >= 0.04):
        return "hypno_shroom", cx
    # High-saturation red explosives (Jalapeno / Cherry Bomb) checked before
    # doom_shroom (whose red eyes are only 0.006..0.012).
    if high_red_frac >= 0.12 and pink_frac < 0.10:
        return ("cherry_bomb" if high_red_frac >= 0.24 else "jalapeno"), cx
    if dark_frac >= 0.25 and red_frac >= 0.003:
        return "doom_shroom", cx
    if dark_frac >= 0.25 and red_frac < 0.003 and purple_frac < 0.05:
        return "grave_buster", cx
    if purple_frac >= 0.25:
        return "fume_shroom", cx
    if purple_frac >= 0.08:
        return "scaredy_shroom", cx

    # Pool / Fog conveyor cards (3-5, 3-10, 4-10):
    # Warm brown blocker (Wall-nut / Tall-nut).
    if brown_frac >= 0.18 and green_frac < 0.18 and red_frac < 0.08:
        return "wall_nut", cx
    # Dark-gray body + light-gray metallic spikes (Spikeweed).
    if (
        gray_frac >= 0.28
        and dark_gray_frac >= 0.08
        and light_gray_frac >= 0.06
        and green_frac < 0.15
        and brown_frac < 0.15
    ):
        return "spikeweed", cx
    # Pure green lotus leaf sitting in the lower half of the card (Lily Pad),
    # distinct from Peashooter / Threepeater whose green heads fill the upper half.
    if (
        green_frac >= 0.22
        and bot_green_frac >= top_green_frac + 0.18
        and purple_frac < 0.05
        and cyan_frac < 0.08
        and red_frac < 0.03
        and dark_frac < 0.15
        and brown_frac < 0.12
    ):
        return "lily_pad", cx
    return "default", cx


def detect_conveyor_card_type(frame: np.ndarray) -> str:
    """Classify the currently selected conveyor-belt card via its yellow pointer & HSV signature.

    Returns one of: ``'doom_shroom'``, ``'hypno_shroom'``, ``'ice_shroom'``,
    ``'grave_buster'``, ``'fume_shroom'``, ``'scaredy_shroom'``, ``'lily_pad'``,
    ``'jalapeno'``, ``'cherry_bomb'``, ``'wall_nut'``, ``'spikeweed'``, ``'shovel'``,
    ``'empty'``, or ``'default'``.
    """
    return detect_conveyor_card_info(frame)[0]


_DEFAULT_DETECT_CONVEYOR_CARD_TYPE = detect_conveyor_card_type


def choose_target_cell(
    rows: int,
    planted: dict[tuple[int, int], str],
    row_has_zombie: dict[int, bool],
    earliest_col: dict[int, int | None],
    last_row: int = 0,
    blocked: set[tuple[int, int]] | None = None,
    card_type: str = "default",
    water_rows: tuple[int, ...] = (),
    lily_pads: set[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Pick the best empty cell ``(row, col)`` for the next conveyor plant, card- & terrain-aware.

    - ``lily_pad`` (when ``water_rows`` is non-empty): empty water cells in ``water_rows``
      preferring cols ``(1, 2, 3, 4)``, capped at 2 bare pads per water row.
    - Non-aquatic cards on ``water_rows``: only allowed on cells that already have a
      ``lily_pad`` and no top plant yet.
    - ``jalapeno``: highest-threat / leftmost-zombie rows at cols ``4..6``.
    - ``cherry_bomb``: held (returns ``None``) until a threat reaches col ``<= 8``
      (or ``>= 2`` threatened rows), then targets the closest zombie cluster (preferring
      land rows over water rows and interior rows for 3x3 splash).
    - ``wall_nut`` / ``tall_nut``: defensive frontline cols ``(5, 6, 4, 3)``.
    - ``spikeweed``: land-only frontline cols ``(6, 7, 5, 4, 8)``.
    - ``doom_shroom``: strictly front-center cols ``(6, 7, 5)`` so its 180s crater
      NEVER ruins our backline cols 1..4!
    - ``hypno_shroom``: frontline cols ``(5, 6, 4)`` on threatened rows.
    - ``ice_shroom``: far cols ``(7, 6, 8, 5)`` (global freeze, saves backline space).
    - ``scaredy_shroom``: strictly backline cols ``(1, 2)`` so it never hides.
    - ``fume_shroom``: mid-front piercing cols ``(3, 4, 2)``.
    """
    skip = blocked or set()
    water_set = set(water_rows)
    pads = lily_pads if lily_pads is not None else set()

    def _can_plant(r: int, c: int, *, allow_water: bool = True) -> bool:
        if not (1 <= r <= rows and 1 <= c <= 9):
            return False
        if (r, c) in planted or (r, c) in skip:
            return False
        if r in water_set:
            if not allow_water:
                return False
            if (r, c) not in pads:
                return False
        return True

    urgent_rows = sorted(
        (
            r
            for r, has in row_has_zombie.items()
            if has and earliest_col.get(r) is not None and earliest_col[r] <= THREAT_COL_MAX
        ),
        key=lambda r: earliest_col[r] or 99,
    )
    threat_rows = sorted(
        (r for r, has in row_has_zombie.items() if has and earliest_col.get(r) is not None),
        key=lambda r: earliest_col[r] or 99,
    )

    if card_type == "lily_pad" and water_set:
        valid_water = [r for r in water_rows if 1 <= r <= rows]
        bare_counts = {
            r: sum(1 for (pr, pc) in pads if pr == r and (pr, pc) not in planted)
            for r in valid_water
        }
        eligible_water = [
            r for r in valid_water if bare_counts[r] < LILY_PAD_MAX_BARE_PER_ROW
        ]
        if not eligible_water:
            return None
        pad_counts = {
            r: sum(1 for (pr, _pc) in pads if pr == r) for r in eligible_water
        }
        # Favor threatened water rows first, then balance across water rows.
        water_threat = [r for r in threat_rows if r in eligible_water]
        water_rest = sorted(
            (r for r in eligible_water if r not in water_threat),
            key=lambda r: (pad_counts[r], valid_water.index(r)),
        )
        for c in LILY_PAD_COL_ORDER:
            for r in water_threat + water_rest:
                if (r, c) not in pads and (r, c) not in planted and (r, c) not in skip:
                    return (r, c)
        return None

    if card_type == "jalapeno":
        # Prioritize rows with leftmost/most-urgent zombies, planting in cols 4..6.
        row_order = threat_rows + [r for r in range(1, rows + 1) if r not in threat_rows]
        for r in row_order:
            for c in EXPLOSIVE_COL_ORDER:
                if _can_plant(r, c):
                    return (r, c)
        return None

    if card_type == "cherry_bomb":
        # Trigger Cherry Bomb when any threat reaches col <= 8, or >= 2 rows are threatened;
        # otherwise return None to hold it.
        close_rows = [
            r for r in threat_rows if earliest_col.get(r) is not None and earliest_col[r] <= 8
        ]
        near_rows = [
            r for r in threat_rows if earliest_col.get(r) is not None and earliest_col[r] <= 9
        ]
        if not close_rows and len(near_rows) < 2:
            return None

        # Rank center rows by urgency, multi-row 3x3 splash coverage, land-row preference
        # (avoiding water cells whose lily pads may have been eaten), and interior preference.
        scored_rows: list[tuple[tuple[int, int, int, int, int, int, int], int, int]] = []
        for r in range(1, rows + 1):
            covered = [tr for tr in near_rows if abs(tr - r) <= 1]
            if not covered:
                continue
            min_ec = min(earliest_col[tr] for tr in covered if earliest_col.get(tr) is not None)
            is_urgent = 0 if min_ec <= THREAT_COL_MAX else 1
            is_water = 1 if r in water_set else 0
            not_interior = 0 if (2 <= r <= max(2, rows - 1)) else 1
            not_direct = 0 if r in covered else 1
            score = (is_urgent, -len(covered), is_water, min_ec, not_interior, not_direct, r)
            scored_rows.append((score, r, min_ec))

        scored_rows.sort(key=lambda item: item[0])
        for _score, r, min_ec in scored_rows:
            target_col = max(2, min(7, min_ec))
            for c in (target_col, target_col - 1, target_col + 1):
                if _can_plant(r, c):
                    return (r, c)
        return None

    if card_type == "doom_shroom":
        # Plant Doom-shroom strictly in front-center (cols 6..7, fallback 5) to wipe hordes
        # without leaving a 180s crater in our backline!
        base_pref = (3, 2, 4, 1, 5) if rows <= 5 else (3, 4, 2, 5, 1, 6)
        row_pref = [r for r in base_pref if r <= rows]
        for c in (6, 7, 5):
            for r in row_pref:
                if _can_plant(r, c):
                    return (r, c)
        return None

    if card_type == "ice_shroom":
        for c in (7, 6, 8, 5):
            for r in range(1, rows + 1):
                if _can_plant(r, c):
                    return (r, c)
        return None

    if card_type == "hypno_shroom":
        for r in threat_rows + [r for r in range(1, rows + 1) if r not in threat_rows]:
            ec = earliest_col.get(r)
            cols = (max(3, min(6, (ec or 6) - 1)), 5, 6, 4)
            for c in cols:
                if _can_plant(r, c):
                    return (r, c)
        return None

    if card_type == "scaredy_shroom":
        for c in (1, 2):
            for r in urgent_rows + [r for r in range(1, rows + 1) if r not in urgent_rows]:
                if _can_plant(r, c):
                    return (r, c)

    if card_type == "fume_shroom":
        for c in (3, 4, 2):
            for r in urgent_rows + [r for r in range(1, rows + 1) if r not in urgent_rows]:
                if _can_plant(r, c):
                    return (r, c)

    if card_type in ("wall_nut", "tall_nut"):
        row_order = (
            urgent_rows
            + [r for r in threat_rows if r not in urgent_rows]
            + [r for r in range(1, rows + 1) if r not in threat_rows]
        )
        for c in WALL_COL_ORDER:
            for r in row_order:
                if _can_plant(r, c):
                    return (r, c)

    if card_type == "spikeweed":
        row_order = threat_rows + [r for r in range(1, rows + 1) if r not in threat_rows]
        for c in SPIKEWEED_COL_ORDER:
            for r in row_order:
                if _can_plant(r, c, allow_water=False):
                    return (r, c)

    # 1. Urgent threat response.
    for r in urgent_rows:
        for c in THREAT_COL_ORDER:
            if _can_plant(r, c):
                return (r, c)

    # 2. Balanced round-robin build favoring rows with fewer shooters
    #    (ignoring non-shooter blockers like Wall-nut; breaking ties toward threatened
    #    rows and then ready bare lily pads only when shooter_count_on_row is equal).
    rr_order = [((last_row + offset) % rows) + 1 for offset in range(rows)]
    shooter_counts = {
        r: sum(
            1
            for (pr, _pc), ptype in planted.items()
            if pr == r and ptype not in NON_SHOOTER_CARD_TYPES
        )
        for r in range(1, rows + 1)
    }
    threat_set = set(threat_rows)
    bare_water_rows = {
        r
        for r in water_set
        if any(
            (r, c) in pads and (r, c) not in planted and (r, c) not in skip
            for c in BUILD_COL_ORDER
        )
    }
    ordered_rows = sorted(
        rr_order,
        key=lambda r: (
            shooter_counts[r],
            0 if r in threat_set else 1,
            0 if r in bare_water_rows else 1,
            rr_order.index(r),
        ),
    )

    for r in ordered_rows:
        for c in BUILD_COL_ORDER:
            if _can_plant(r, c):
                return (r, c)
    return None


@dataclass
class ConveyorState:
    planted: dict[tuple[int, int], str] = field(default_factory=dict)
    planted_at: dict[tuple[int, int], float] = field(default_factory=dict)
    lily_pads: set[tuple[int, int]] = field(default_factory=set)
    lily_pad_at: dict[tuple[int, int], float] = field(default_factory=dict)
    actions: int = 0
    last_action: str = "init"
    last_row: int = 0
    next_cycle_btn: str = "r1"
    trophies: list[str] = field(default_factory=list)
    last_trophy_ts: float = 0.0
    last_trophy_check_ts: float = 0.0
    last_soft_check_ts: float = 0.0
    last_soft_ocr_ts: float = 0.0
    last_status_ts: float = 0.0
    empty_streak: int = 0
    empty_escape_l1_streak: int = 0
    last_empty_escape_ts: float = 0.0
    last_card_cx: int | None = None
    skip_streak: int = 0
    last_skip_btn: str | None = None
    inactive_lawn_streak: int = 0
    anchor_lost_since: float | None = None
    reward_cell: tuple[int, int] | None = None
    reward_since: float | None = None
    last_zombie_seen_ts: float = 0.0
    turbo_enabled: bool = False
    blocked_cells: dict[tuple[int, int], float] = field(default_factory=dict)


class ConveyorAutoPlayer(FreshFrames):
    """Closed-loop Conveyor Belt (Level 1-10) auto-player."""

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
        storm: bool = False,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        self.profile_path = profile_path.expanduser().resolve()
        self.config = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.hud_cal, self.lawn, self.centers = profile_geometry(self.config)
        self.lang = self.config.get("lang", "zh_CN")
        self.classifier = ScreenClassifier(lang=self.lang)
        self.ref_empty = load_frame_720p(ref_empty_path)
        self.anchor_check = bool(anchor_check)
        self.storm = bool(storm)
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
        self.state = ConveyorState()
        self._stop_requested = False

    # -------------------------------------------------------------- helpers
    def _input_allowed(self, frame: Frame) -> bool:
        return self.anchor is None or anchor_rmse(frame.bgr, self.anchor) < ANCHOR_RMSE_ACTION_MAX

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        if now - self.state.last_trophy_check_ts < TROPHY_CHECK_INTERVAL:
            return
        DayAutoPlayer._check_trophy_popup(self, frame, now)  # type: ignore[arg-type]

    def _classify_anchor_loss(self, frame: np.ndarray) -> tuple[str, str]:
        reason, joined = DayAutoPlayer._classify_anchor_loss(self, frame)  # type: ignore[arg-type]
        if reason != "anchor_lost":
            return reason, joined
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in CONVEYOR_VICTORY_KEYWORDS):
            return "victory", joined
        if any(kw in joined or kw in upper for kw in CONVEYOR_GAME_OVER_KEYWORDS):
            return "game_over", joined
        return reason, joined

    def _soft_end_check(self, frame: np.ndarray, now: float) -> tuple[str | None, str]:
        """Periodic green-lawn check + throttled OCR check for victory/game over."""
        if now - self.state.last_soft_check_ts < SOFT_CHECK_INTERVAL:
            return None, ""
        self.state.last_soft_check_ts = now

        green_frac, mean_v = lawn_activity_metrics(frame, self.centers, self.lawn)
        detail = ""
        if (
            green_frac < 0.35
            or mean_v < 110.0
            or now - self.state.last_soft_ocr_ts >= SOFT_OCR_INTERVAL
        ):
            self.state.last_soft_ocr_ts = now
            reason, detail = self._classify_anchor_loss(frame)
            if reason in ("victory", "game_over"):
                return reason, detail

        if self.storm:
            # 4-10 Stormy Night alternates between pitch-black darkness and lightning
            # flashes; relax thresholds and never false-exit on dark frames (rely on OCR).
            self.state.inactive_lawn_streak = 0
            return None, ""
        if green_frac < LAWN_GREEN_FRAC_MIN or mean_v < LAWN_MEAN_V_MIN:
            self.state.inactive_lawn_streak += 1
            if self.state.inactive_lawn_streak >= LAWN_INACTIVE_CONSEC_LIMIT:
                return (
                    "lawn_inactive",
                    f"green_frac={green_frac:.3f} mean_v={mean_v:.1f} {detail}".strip(),
                )
        else:
            self.state.inactive_lawn_streak = 0
        return None, ""

    def _reconcile_planted(self, frame: np.ndarray, now: float) -> int:
        """Drop vanished/eaten/exploded cells and bare lily pads so they can be replanted."""
        water_rows = tuple(self.lawn.water_rows)
        to_remove: list[tuple[int, int]] = []
        for cell, planted_ts in list(self.state.planted_at.items()):
            if now - planted_ts < PLANT_RECONCILE_MIN_AGE:
                continue
            card_name = self.state.planted.get(cell, "")
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                to_remove.append(cell)
                if cell[0] in water_rows:
                    self.state.lily_pads.discard(cell)
                    self.state.lily_pad_at.pop(cell, None)
            elif card_name in INSTANT_VANISH_CARD_TYPES:
                # Explosive/instant card has vanished; free the cell (keeping any surviving lily pad).
                to_remove.append(cell)
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)

        removed_pads = 0
        for cell in list(self.state.lily_pads):
            if cell in self.state.planted:
                continue
            pad_ts = self.state.lily_pad_at.get(cell, now)
            if now - pad_ts < PLANT_RECONCILE_MIN_AGE:
                continue
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                self.state.lily_pads.discard(cell)
                self.state.lily_pad_at.pop(cell, None)
                removed_pads += 1
        return len(to_remove) + removed_pads

    def _update_reward_candidate(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        now: float,
    ) -> tuple[int, int] | None:
        """Return reward card cell iff stationary in cols 4..8 for >6s with no zombies."""
        any_zombie = any(row_has_zombie.values())
        if any_zombie:
            self.state.last_zombie_seen_ts = now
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

    def _toggle_cycle_btn(self) -> str:
        btn = self.state.next_cycle_btn
        self.state.next_cycle_btn = "l1" if btn == "r1" else "r1"
        return btn

    def _choose_skip_btn(self, cx: int | None = None) -> str:
        """Choose ``l1`` or ``r1`` to cycle past a skipped card without clamping on the Shovel."""
        eff_cx = cx if cx is not None else self.state.last_card_cx
        btn = "l1" if (eff_cx is not None and eff_cx >= BELT_RIGHT_HALF_CX) else "r1"
        if self.state.last_skip_btn == btn and self.state.skip_streak >= SKIP_STREAK_FLIP:
            btn = "r1" if btn == "l1" else "l1"
            self.state.last_skip_btn = btn
            self.state.skip_streak = 1
            return btn
        if self.state.last_skip_btn == btn:
            self.state.skip_streak += 1
        else:
            self.state.last_skip_btn = btn
            self.state.skip_streak = 1
        return btn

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
        for _ in range(14):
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
                if woke_attempts > 5:
                    return False
                wake_btn = "dpad_left" if woke_attempts <= 3 else "dpad_up"
                tcp.pulse([wake_btn], hold_ms=50, after_ms=90)
                continue
            r, c = cur
            dr = target_row - r
            dc = target_col - c
            if abs(dr) >= abs(dc) and dr != 0:
                btn = "dpad_down" if dr > 0 else "dpad_up"
                steps = min(3, abs(dr))
            else:
                btn = "dpad_right" if dc > 0 else "dpad_left"
                steps = min(3, abs(dc))
            for _ in range(steps):
                tcp.pulse([btn], hold_ms=35, after_ms=65)
        fr = self._read_fresh(shm, timeout=0.5)
        return fr is not None and detect_cursor(fr.bgr, self.lawn, self.centers) == (
            target_row,
            target_col,
        )

    def collect_reward(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        cell: tuple[int, int],
    ) -> bool:
        """Move cursor onto a dropped reward plant card and press cross."""
        r, c = cell
        if not self.execute:
            self.state.last_action = f"dry_collect_reward@({r},{c})"
            return False
        if not self.move_cursor(shm, tcp, r, c):
            self.state.last_action = f"reward_move_fail@({r},{c})"
            return False
        tcp.pulse(["cross"], hold_ms=80, after_ms=150)
        time.sleep(0.1)
        self.state.actions += 1
        self.state.last_action = f"collect_reward@({r},{c})"
        self.state.reward_since = time.monotonic()
        return True

    def plant_conveyor(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        row: int,
        col: int,
        *,
        card_type: str = "default",
    ) -> bool:
        """Move cursor to ``(row, col)``, press cross, and verify the cell changed."""
        if not self.execute:
            self.state.last_action = f"dry_plant@({row},{col})"
            return False

        if not self.move_cursor(shm, tcp, row, col):
            self.state.blocked_cells[(row, col)] = time.monotonic() + 8.0
            self.state.last_action = f"move_fail@({row},{col})"
            return False

        pre_fr = self._observation
        if pre_fr is None or not current(pre_fr):
            pre_fr = self._read_fresh(shm, timeout=0.8)
        if pre_fr is None or not self._input_allowed(pre_fr):
            self.state.last_action = "plant_cancelled"
            return False
        pre_img = pre_fr.bgr
        pre_seq = pre_fr.seq
        pre_diff = cell_diff_fraction(
            pre_img, self.ref_empty, self.lawn, self.centers, row, col
        )

        used_cycle: str | None = None
        # Only attempt to plant the CURRENT card at (row, col); NEVER press r1 and
        # plant a different card (e.g. Doom-shroom!) at the old card's backline cell!
        tcp.pulse(["cross"], hold_ms=55, after_ms=110)
        post_fr = self._read_fresh(shm, min_seq=pre_seq + 1, timeout=1.0)
        if post_fr is None or not self._input_allowed(post_fr):
            self.state.last_action = "plant_feedback_lost"
            return False
        post_diff = cell_diff_fraction(
            post_fr.bgr, self.ref_empty, self.lawn, self.centers, row, col
        )
        belt_delta = float(
            np.mean(
                np.abs(
                    post_fr.bgr[26:88, 110:810].astype(np.int16)
                    - pre_img[26:88, 110:810].astype(np.int16)
                )
            )
        )
        planted = (
            post_diff >= pre_diff + 0.03
            or (belt_delta >= 4.0 and post_diff >= 0.12)
        )

        if not planted:
            if (
                card_type != "lily_pad"
                and row in self.lawn.water_rows
                and (row, col) in self.state.lily_pads
            ):
                # Phantom/eaten lily pad: evict immediately so we stop retrying non-aquatic cards on bare water.
                self.state.lily_pads.discard((row, col))
                self.state.lily_pad_at.pop((row, col), None)
            self.state.blocked_cells[(row, col)] = time.monotonic() + 5.0
            # Advance conveyor selection by 1 slot so next tick re-classifies the next card.
            btn = self._choose_skip_btn()
            tcp.pulse([btn], hold_ms=35, after_ms=100)
            self.state.last_action = f"plant_unverified@({row},{col}):next_card"
            return False

        now = time.monotonic()
        self.state.skip_streak = 0
        self.state.last_skip_btn = None
        water_rows = tuple(self.lawn.water_rows)
        if row in water_rows and (row, col) not in self.state.lily_pads:
            self.state.lily_pads.add((row, col))
            self.state.lily_pad_at[(row, col)] = now
            if card_type == "lily_pad":
                # Only record in lily_pads (not planted) so offensive plants can land on top!
                self.state.last_row = row
                self.state.actions += 1
                suffix = f":{used_cycle}" if used_cycle else ""
                self.state.last_action = f"plant_lily_pad@({row},{col}){suffix}"
                return True

        self.state.planted[(row, col)] = card_type if card_type != "default" else "conveyor"
        self.state.planted_at[(row, col)] = now
        self.state.last_row = row
        self.state.actions += 1
        suffix = f":{used_cycle}" if used_cycle else ""
        self.state.last_action = f"plant@({row},{col}){suffix}"
        return True

    # ------------------------------------------------------------ main loop
    def _emit_status(
        self,
        elapsed: float,
        mowers: list[bool],
        earliest_col: dict[int, int | None],
        green_frac: float,
        mean_v: float,
    ) -> None:
        threats = {f"r{r}": c for r, c in earliest_col.items() if c is not None}
        payload = {
            "t": round(elapsed, 1),
            "mode": "conveyor",
            "mowers": sum(mowers),
            "planted": len(self.state.planted),
            "lily_pads": len(self.state.lily_pads),
            "threats": threats,
            "green": round(green_frac, 3),
            "mean_v": round(mean_v, 1),
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the closed-loop Conveyor Belt player until end, timeout, or interrupt."""

        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

        start = time.monotonic()
        stop_reason = "timeout"
        stop_detail = ""
        saved_stop_frame: str | None = None

        try:
            with ShmReader(self.shm_path) as shm, self._controller(shm) as tcp:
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
                    if not current(fr):
                        fr = self._read_fresh(shm, timeout=0.5)
                        if fr is None:
                            continue

                    self._check_trophy_popup(fr.bgr, tick_start)
                    if not current(fr):
                        fr = self._read_fresh(shm, timeout=0.5)
                        if fr is None:
                            continue
                    self._reconcile_planted(fr.bgr, tick_start)
                    mowers = detect_mowers(fr.bgr, self.lawn)
                    cursor_cell = detect_cursor(fr.bgr, self.lawn, self.centers)
                    row_has_zombie, earliest_col = detect_zombies(
                        fr.bgr,
                        self.ref_empty,
                        self.lawn,
                        self.centers,
                        set(self.state.planted.keys()) | self.state.lily_pads,
                        cursor_cell=cursor_cell,
                    )
                    green_frac, mean_v = lawn_activity_metrics(
                        fr.bgr, self.centers, self.lawn
                    )

                    try:
                        reward_cell = self._update_reward_candidate(
                            fr.bgr, row_has_zombie, tick_start
                        )
                        if reward_cell is not None:
                            self.collect_reward(shm, tcp, reward_cell)
                        else:
                            active_blocked = {
                                c for c, until in list(self.state.blocked_cells.items())
                                if tick_start < until
                            }
                            if detect_conveyor_card_type is not _DEFAULT_DETECT_CONVEYOR_CARD_TYPE:
                                card_type, card_cx = detect_conveyor_card_type(fr.bgr), None
                            else:
                                card_type, card_cx = detect_conveyor_card_info(fr.bgr)
                            self.state.last_card_cx = card_cx
                            if card_type != "empty":
                                self.state.empty_streak = 0
                                self.state.empty_escape_l1_streak = 0
                            if card_type == "shovel":
                                if self.execute:
                                    tcp.pulse(["l1"], hold_ms=40, after_ms=110)
                                    self.state.last_action = "skip_shovel"
                                else:
                                    self.state.last_action = "dry_skip_shovel"
                            elif card_type == "empty":
                                self.state.empty_streak += 1
                                if (
                                    self.execute
                                    and self.state.empty_streak >= 2
                                    and tick_start - self.state.last_empty_escape_ts
                                    >= EMPTY_ESCAPE_INTERVAL
                                ):
                                    if self.state.empty_escape_l1_streak >= EMPTY_L1_STREAK_MAX:
                                        escape_btn = "r1"
                                        self.state.empty_escape_l1_streak = 0
                                    else:
                                        escape_btn = "l1"
                                        self.state.empty_escape_l1_streak += 1
                                    tcp.pulse([escape_btn], hold_ms=35, after_ms=100)
                                    self.state.last_empty_escape_ts = tick_start
                                    self.state.last_action = "escape_empty_belt"
                                else:
                                    self.state.last_action = "wait_conveyor_card"
                            elif (
                                card_type == "grave_buster"
                                and not self.lawn.water_rows
                                and self.execute
                            ):
                                # Cycle past Grave Buster on Night conveyor (2-10) so we don't stall on grass tiles.
                                btn = self._choose_skip_btn(card_cx)
                                tcp.pulse([btn], hold_ms=35, after_ms=100)
                                self.state.last_action = "skip_grave_buster"
                            else:
                                target = choose_target_cell(
                                    self.lawn.rows,
                                    self.state.planted,
                                    row_has_zombie,
                                    earliest_col,
                                    last_row=self.state.last_row,
                                    blocked=active_blocked,
                                    card_type=card_type,
                                    water_rows=self.lawn.water_rows,
                                    lily_pads=self.state.lily_pads,
                                )
                                if target is not None:
                                    self.plant_conveyor(
                                        shm,
                                        tcp,
                                        fr.bgr,
                                        target[0],
                                        target[1],
                                        card_type=card_type,
                                    )
                                elif (
                                    card_type == "lily_pad"
                                    and self.lawn.water_rows
                                    and self.execute
                                ):
                                    btn = self._choose_skip_btn(card_cx)
                                    tcp.pulse([btn], hold_ms=35, after_ms=100)
                                    self.state.last_action = "skip_lily_pad_full"
                                elif card_type == "cherry_bomb" and self.execute:
                                    btn = self._choose_skip_btn(card_cx)
                                    tcp.pulse([btn], hold_ms=35, after_ms=100)
                                    self.state.last_action = "skip_cherry_hold"
                    except ObservationExpired:
                        continue

                    if tick_start - self.state.last_status_ts >= 4.0:
                        self.state.last_status_ts = tick_start
                        self._emit_status(elapsed, mowers, earliest_col, green_frac, mean_v)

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
            "mode": "conveyor",
            "execute": self.execute,
            "anchor_check": self.anchor_check,
            "storm": self.storm,
            "planted": len(self.state.planted),
            "lily_pads": len(self.state.lily_pads),
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conveyor Belt Day Auto-Player for PvZ: Replanted (PS5, Level 1-10)."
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
        help="Enable strict shovel/top-bar anchor RMSE check (off by default on 1-10)",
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
    parser.add_argument(
        "--storm",
        action="store_true",
        help="Enable stormy-night dark-screen tolerance (for 4-10) so pitch-black frames do not trigger lawn_inactive exit",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    anchor_check = bool(args.anchor_check and not args.no_anchor)
    player = ConveyorAutoPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        seconds=args.seconds,
        interval=args.interval,
        execute=args.execute,
        turbo=args.turbo,
        anchor_check=anchor_check,
        storm=args.storm,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
