from __future__ import annotations

from .foreground import foreground

import cv2
import numpy as np
from pathlib import Path
from pvz_agent.vision import HudCalibration, LawnPerception
from pvz_agent.vision.common import to_hsv, validate_frame
from typing import Any


# Anchor and vision thresholds calibrated on real 1280x720 SDR PS5 captures.
ANCHOR_RMSE_MAX = 38.0
ANCHOR_RMSE_ACTION_MAX = 65.0
ANCHOR_LOST_SECONDS = 3.0

# Yellow corner-bracket `[ ]` cursor HSV signature (covers both dimmed pause
# V~162..199, bright ice trails S>=125, and full-brightness active lawn
# V~200..255; H>=24 excludes orange-brown Wall-nuts at H~19..23).
CURSOR_H_LOW = 24
CURSOR_H_HIGH = 38
CURSOR_S_MIN = 125
CURSOR_V_MIN = 155
CURSOR_CORNER_BOX = 22
CURSOR_MIN_CORNER_PX = 12
CURSOR_MIN_CORNERS = 3
CURSOR_MIN_TOTAL_PX = 68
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


def anchor_occluded_by_fx(
    frame: np.ndarray,
    anchor: tuple[int, int, np.ndarray],
) -> bool:
    """Return True iff the anchor ROI is transiently occluded by bright warm/white FX
    (e.g. a flying sun orb or snow particle) while the active gameplay top-left HUD
    (bright cream sun counter + wooden seed-bank top rail) is still intact.

    Genuine non-active screens fail this check:
    - Pause dims the HUD (sun counter V_p80 drops well below 190).
    - Victory / seed-select replace the wooden seed-bank rail.
    - Game-over / zombie-entering-house hides the shovel revealing blue/dark sky
      (no warm/white bright pixels in the anchor ROI).
    """
    validate_frame(frame)
    ax, ay, tmpl = anchor
    h, w = tmpl.shape[:2]
    crop = frame[ay : ay + h, ax : ax + w]
    if crop.size == 0:
        return False
    hsv = to_hsv(crop)
    warm_bright = float(
        (
            (hsv[:, :, 2] >= 195)
            & (crop[:, :, 2].astype(np.int16) >= crop[:, :, 0].astype(np.int16) - 10)
        ).mean()
    )
    if warm_bright < 0.10:
        return False

    sun_box = frame[86:110, 22:80]
    sb_hsv = to_hsv(sun_box)
    if (
        float(np.percentile(sb_hsv[:, :, 2], 80)) < 190.0
        or float(sb_hsv[:, :, 1].mean()) > 100.0
    ):
        return False

    rail = frame[12:18, 116:550]
    rm = rail.mean(axis=(0, 1))  # B, G, R
    return bool((rm[2] > rm[1] > rm[0]) and (50.0 <= rm[2] <= 150.0) and (rm[0] <= 70.0))


def detect_cursor(
    frame: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    *,
    hsv: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Detect the active yellow corner-bracket ``[ ]`` grid cursor cell ``(row, col)``.

    Returns ``(row, col)`` (1-based) when a single cell matches the 4-corner
    yellow bracket signature, or ``None`` if the cursor is hidden/not visible.
    """
    validate_frame(frame)
    if hsv is None:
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
    row_ys = sorted({cy for _, cy in centers.values()})
    if len(row_ys) >= 2:
        row_pitch = int(round(float(np.median(np.diff(row_ys)))))
        # On 6-row Pool (row_pitch~81, cell_height=84), Row 1 brackets sit ~4px
        # below the calibrated center; allow up to row_pitch+9 (90px) so bottom
        # corners aren't clipped when a projectile also overlaps a top corner.
        ch = max(min(ch, row_pitch + 9), min(90, row_pitch + 9))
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


def detect_mowers(
    frame: np.ndarray,
    lawn: LawnPerception,
    *,
    hsv: np.ndarray | None = None,
) -> list[bool]:
    """Return a list of booleans indicating whether each row's lawn mower is present."""
    validate_frame(frame)
    if hsv is None:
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
    """Extract the highest-confidence valid sun value (multiple of 5) from RapidOCR output."""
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
    *,
    hsv: np.ndarray | None = None,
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
    hsv_roi = to_hsv(roi) if hsv is None else hsv[y0:y1, x0:x1]

    core = cv2.inRange(
        hsv_roi, (0, 0, SUN_ORB_CORE_V_MIN), (255, SUN_ORB_CORE_S_MAX, 255)
    )
    halo = cv2.inRange(hsv_roi, (18, 100, 200), (38, 255, 255))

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
        halo_px = cv2.countNonZero(halo[hy0:hy1, hx0:hx1])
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
    5 in ``[0, SUN_MAX_VALUE]``.  When ``prev_sun`` is set and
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
    hsv: np.ndarray | None = None,
) -> tuple[dict[int, bool], dict[int, int | None]]:
    """Detect zombie presence per row by diffing cols ``min_col..9`` against ``ref_empty``.

    Cells in ``planted_cells`` are masked out, as are bright yellow sun orbs,
    bright green projectiles/grass/plant previews, and low-diff cursor previews.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    fg = foreground(frame, ref_empty, to_hsv(frame) if hsv is None else hsv, ZOMBIE_DIFF_THRESH)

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
    crop = frame[y0:y1, x0:x1]
    ref = ref_empty[y0:y1, x0:x1]
    if crop.size == 0:
        return 0.0
    b, g, r = cv2.split(cv2.absdiff(crop, ref))
    diff = cv2.max(cv2.max(b, g), r)
    return float((diff > ZOMBIE_DIFF_THRESH).mean())


def detect_wave_progress(
    frame: np.ndarray,
    *,
    hsv: np.ndarray | None = None,
) -> float:
    """Return wave progress in ``[0.0, 1.0]`` from the bottom-right HUD bar (pure NumPy).

    Returns ``0.0`` when the wave progress bar is not yet visible (e.g. before
    the first zombie spawns).  Calibrated on 1280x720 PS5 Replanted captures
    where the bar interior spans ``x=1075..1223, y=696..700`` below a dark
    frame border at ``y=692..694``.
    """
    validate_frame(frame)
    frame_top = to_hsv(frame[692:694, 1075:1223]) if hsv is None else hsv[692:694, 1075:1223]
    dark_top = float((frame_top[:, :, 2] < 75).mean())
    if dark_top < 0.50:
        return 0.0
    track = to_hsv(frame[696:700, 1075:1223]) if hsv is None else hsv[696:700, 1075:1223]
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
    *,
    hsv: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Detect an end-of-level bright white seed card or tan zombie note on cols 2..8.

    Uses connected components on bright white card pixels (``V >= 220, S <= 40``)
    first (ignoring ``planted`` since reward cards often drop onto occupied tiles),
    then falls back to tan zombie-note parchment on unplanted cells.  Rejects
    bright yellow-halo sun orbs.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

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
    if lx1 <= lx0 or ly1 <= ly0:
        return None

    # Include the 15 px sun-halo margin around the lawn search box so HSV and
    # diff never touch pixels outside the candidate region.
    rx0, rx1 = max(0, lx0 - 15), min(frame.shape[1], lx1 + 15)
    ry0, ry1 = max(0, ly0 - 15), min(frame.shape[0], ly1 + 15)
    ox, oy = lx0 - rx0, ly0 - ry0
    lw, lh = lx1 - lx0, ly1 - ly0

    db, dg, dr = cv2.split(
        cv2.absdiff(frame[ly0:ly1, lx0:lx1], ref_empty[ly0:ly1, lx0:lx1])
    )
    diff_local = cv2.max(cv2.max(db, dg), dr)
    hsv_roi = to_hsv(frame[ry0:ry1, rx0:rx1]) if hsv is None else hsv[ry0:ry1, rx0:rx1]
    h_roi, s_roi, v_roi = hsv_roi[:, :, 0], hsv_roi[:, :, 1], hsv_roi[:, :, 2]
    sun_halo_roi = (h_roi >= 18) & (h_roi <= 38) & (s_roi >= 100) & (v_roi >= 200)
    h_loc = h_roi[oy : oy + lh, ox : ox + lw]
    s_loc = s_roi[oy : oy + lh, ox : ox + lw]
    v_loc = v_roi[oy : oy + lh, ox : ox + lw]

    # 1. Bright white seed packet (V >= 220, S <= 40, ~68x94 px on 720p).
    white_local = (
        (diff_local > REWARD_DIFF_THRESH)
        & (v_loc >= REWARD_WHITE_V_MIN)
        & (s_loc <= REWARD_WHITE_S_MAX)
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed_white = cv2.morphologyEx(white_local, cv2.MORPH_CLOSE, kernel)
    n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(closed_white)

    best_cell: tuple[int, int] | None = None
    best_score = 0

    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 400 or not (25 <= bw <= 115) or not (35 <= bh <= 135):
            continue
        sx = int(stats[i, cv2.CC_STAT_LEFT])
        sy = int(stats[i, cv2.CC_STAT_TOP])
        bx = sx + lx0
        by = sy + ly0
        raw_white = int(white_local[sy : sy + bh, sx : sx + bw].sum())
        if raw_white < 250:
            continue
        hx0, hx1 = max(0, bx - 15), min(frame.shape[1], bx + bw + 15)
        hy0, hy1 = max(0, by - 15), min(frame.shape[0], by + bh + 15)
        if float(sun_halo_roi[hy0 - ry0 : hy1 - ry0, hx0 - rx0 : hx1 - rx0].mean()) > REWARD_MAX_SUN_HALO_FRAC:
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
    tan_local = (
        (diff_local > REWARD_DIFF_THRESH)
        & (h_loc >= 14)
        & (h_loc <= 30)
        & (s_loc >= 35)
        & (s_loc <= 120)
        & (v_loc >= 175)
        & (v_loc <= 245)
    ).astype(np.uint8)
    closed_tan = cv2.morphologyEx(tan_local, cv2.MORPH_CLOSE, kernel)
    n_tan, _tl, tstats, _tc = cv2.connectedComponentsWithStats(closed_tan)
    planted_set = set(planted.keys()) if isinstance(planted, dict) else (set(planted) if planted else set())

    for i in range(1, n_tan):
        area = int(tstats[i, cv2.CC_STAT_AREA])
        bw = int(tstats[i, cv2.CC_STAT_WIDTH])
        bh = int(tstats[i, cv2.CC_STAT_HEIGHT])
        if area < 500 or not (35 <= bw <= 105) or not (30 <= bh <= 95):
            continue
        sx = int(tstats[i, cv2.CC_STAT_LEFT])
        sy = int(tstats[i, cv2.CC_STAT_TOP])
        bx = sx + lx0
        by = sy + ly0
        raw_tan = int(tan_local[sy : sy + bh, sx : sx + bw].sum())
        if raw_tan < 400:
            continue
        hx0, hx1 = max(0, bx - 15), min(frame.shape[1], bx + bw + 15)
        hy0, hy1 = max(0, by - 15), min(frame.shape[0], by + bh + 15)
        if float(sun_halo_roi[hy0 - ry0 : hy1 - ry0, hx0 - rx0 : hx1 - rx0].mean()) > 0.15:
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
