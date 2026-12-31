#!/Users/minazuki/.venvs/main/bin/python3
"""Self-contained Whack-a-Zombie (Level 2-5) Auto-Player for PvZ: Replanted (PS5).

No sun/seed-bank planting: zombies pop out of graves across the 5x9 Night lawn,
and the player moves the yellow ``[ ]`` grid cursor onto any zombie/grave with
an emerging zombie and swings the mallet.  Reuses vision, perception, and
end-of-level helpers from ``play_day.py``.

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

from play_day import (
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_MAX,
    DEFAULT_PROFILE,
    DEFAULT_REF_EMPTY,
    GAME_OVER_KEYWORDS,
    VICTORY_KEYWORDS,
    ZOMBIE_DIFF_THRESH,
    DayAutoPlayer,
    _save_frame,
    anchor_rmse,
    detect_cursor,
    detect_sun_orbs,
    detect_zombies,
    load_anchor_template,
)

# Extra Chinese/English end-of-level keywords for Level 2-5 finish.
WHACK_VICTORY_KEYWORDS: tuple[str, ...] = VICTORY_KEYWORDS + ("新植物", "下一关")
WHACK_GAME_OVER_KEYWORDS: tuple[str, ...] = GAME_OVER_KEYWORDS + ("再次尝试",)

# Timing and detection defaults.
DEFAULT_LOOP_INTERVAL = 0.2
SOFT_CHECK_INTERVAL = 4.0
DEFAULT_WHACK_DIFF_THRESH = 0.14
DEFAULT_WHACK_BTN = "cross"
WHACK_HOLD_MS = 50
WHACK_AFTER_MS = 80
WHACK_SWINGS = 2

# Reward plant card (e.g. Scaredy-shroom) detection in cols 4..8.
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
REWARD_STATIONARY_SECONDS = 5.0


def compute_cell_diffs(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    *,
    diff_thresh: int = ZOMBIE_DIFF_THRESH,
) -> dict[tuple[int, int], float]:
    """Compute foreground diff fraction against ``ref_empty`` for all 45 lawn cells.

    Masks out bright yellow sun/coin/cursor highlights and saturated green
    grass/previews so only emerging or walking zombies stand out.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    diff = np.max(
        np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
    )
    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    is_sun = (
        ((h >= 18) & (h <= 40) & (s >= 90) & (v >= 175))
        | ((s < 50) & (v >= 240))
    )
    is_green = (h >= 38) & (h <= 82) & (s >= 110) & (v >= 40)
    fg = (diff > diff_thresh) & (~is_sun) & (~is_green)

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))
    scores: dict[tuple[int, int], float] = {}

    for r in range(1, lawn.rows + 1):
        for c in range(1, lawn.cols + 1):
            cx, cy = centers[(r, c)]
            x0 = max(0, cx - cw // 2 + 6)
            x1 = min(frame.shape[1], cx + cw // 2 - 6)
            y0 = max(0, cy - ch // 2 - 8)
            y1 = min(frame.shape[0], cy + ch // 2 - 6)
            sub = fg[y0:y1, x0:x1]
            scores[(r, c)] = float(sub.mean()) if sub.size > 0 else 0.0

    return scores


def choose_whack_target(
    cell_diffs: dict[tuple[int, int], float],
    *,
    threshold: float = DEFAULT_WHACK_DIFF_THRESH,
    min_col: int = 1,
) -> tuple[int, int] | None:
    """Pick the most urgent cell with ``diff >= threshold``.

    Prioritizes the **leftmost** column (smallest ``col``), breaking ties by
    highest diff fraction, then row.
    """
    candidates = [
        (cell, score)
        for cell, score in cell_diffs.items()
        if cell[1] >= min_col and score >= threshold
    ]
    if not candidates:
        return None
    best_cell, _best_score = min(
        candidates,
        key=lambda item: (item[0][1], -item[1], item[0][0]),
    )
    return best_cell


def detect_reward_card(
    frame: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
) -> tuple[int, int] | None:
    """Detect a bright white reward plant card (e.g. Scaredy-shroom) in cols 4..8."""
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
        if fill < REWARD_MIN_FILL or area <= best_area:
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


@dataclass
class WhackState:
    whacks: int = 0
    actions: int = 0
    last_action: str = "init"
    trophies: list[str] = field(default_factory=list)
    last_trophy_ts: float = 0.0
    last_trophy_check_ts: float = 0.0
    last_soft_check_ts: float = 0.0
    last_status_ts: float = 0.0
    anchor_lost_since: float | None = None
    reward_cell: tuple[int, int] | None = None
    reward_since: float | None = None
    mallet_equipped_ts: float = 0.0
    mines: set = field(default_factory=set)
    last_plant_ts: float = 0.0
    static_ignore: dict[tuple[int, int], tuple[float, float]] = field(default_factory=dict)


class WhackAutoPlayer:
    """Closed-loop Whack-a-Zombie (Level 2-5) auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        seconds: float,
        interval: float,
        diff_thresh: float,
        whack_btn: str,
        also_square: bool,
        execute: bool,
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
        self.ref_empty = load_frame_720p(ref_empty_path)
        self.anchor_check = bool(anchor_check)
        self.anchor = (
            load_anchor_template(self.profile_path, self.config)
            if self.anchor_check
            else None
        )

        self.seconds = float(seconds)
        self.interval = max(0.05, float(interval))
        self.diff_thresh = float(diff_thresh)
        self.whack_btn = str(whack_btn).strip().lower()
        self.also_square = bool(also_square)
        self.execute = bool(execute)
        self.shm_path = shm_path
        self.host = host
        self.port = port
        self.state = WhackState()
        self._stop_requested = False

    # -------------------------------------------------------------- helpers
    def _read_fresh(
        self,
        shm: ShmReader,
        *,
        min_seq: int = 0,
        timeout: float = 1.5,
    ) -> Frame | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not self._stop_requested:
            try:
                frame = shm.read(copy=True)
            except Exception:
                time.sleep(0.015)
                continue
            if frame.stream_connected and not frame.paused_or_stale and frame.seq >= min_seq:
                return frame
            time.sleep(0.02)
        return None

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        DayAutoPlayer._check_trophy_popup(self, frame, now)  # type: ignore[arg-type]

    def _classify_anchor_loss(self, frame: np.ndarray) -> tuple[str, str]:
        reason, joined = DayAutoPlayer._classify_anchor_loss(self, frame)  # type: ignore[arg-type]
        if reason != "anchor_lost":
            return reason, joined
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in WHACK_VICTORY_KEYWORDS):
            return "victory", joined
        if any(kw in joined or kw in upper for kw in WHACK_GAME_OVER_KEYWORDS):
            return "game_over", joined
        return reason, joined

    def _soft_end_check(self, frame: np.ndarray, now: float) -> tuple[str | None, str]:
        """Periodic OCR check every 4s for victory/game-over screens."""
        if now - self.state.last_soft_check_ts < SOFT_CHECK_INTERVAL:
            return None, ""
        self.state.last_soft_check_ts = now
        reason, detail = self._classify_anchor_loss(frame)
        if reason in ("victory", "game_over"):
            return reason, detail
        return None, ""

    def _update_reward_candidate(
        self,
        frame: np.ndarray,
        any_zombie: bool,
        now: float,
    ) -> tuple[int, int] | None:
        """Return reward card cell iff stationary in cols 4..8 with no zombies."""
        if any_zombie:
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
            fr = self._read_fresh(shm, timeout=0.8)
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
                tcp.pulse([wake_btn], hold_ms=40, after_ms=70)
                time.sleep(0.03)
                continue
            r, c = cur
            dr = target_row - r
            dc = target_col - c
            if dr != 0:
                vbtn = "dpad_down" if dr > 0 else "dpad_up"
                for _ in range(abs(dr)):
                    tcp.pulse([vbtn], hold_ms=45, after_ms=95)
            if dc != 0:
                hbtn = "dpad_right" if dc > 0 else "dpad_left"
                for _ in range(abs(dc)):
                    tcp.pulse([hbtn], hold_ms=45, after_ms=95)
            time.sleep(0.03)
        fr = self._read_fresh(shm, timeout=0.4)
        return fr is not None and detect_cursor(fr.bgr, self.lawn, self.centers) == (
            target_row,
            target_col,
        )

    def _ensure_mallet_equipped(self, frame: np.ndarray, tcp: TcpClient, now: float) -> None:
        """Equip the mallet via ``square`` ONLY when a seed slot (1..3) is selected.

        On PS5 Level 2-5, the mallet icon stays drawn in its top-left box even
        while equipped, so checking wood pixels toggles it off! Instead, check
        whether any of the 3 seed slots (Potato Mine / Grave Buster / Cherry Bomb)
        is popped up into the top wooden rail (``y=13..20``).  If a seed slot is
        selected, pressing ``square`` once switches back to the mallet.
        """
        if not self.execute:
            return
        if now - self.state.mallet_equipped_ts < 2.0:
            return
        # Check if the 3-slot seed bank is even visible (bright sun counter plate at x=20..80, y=85..110).
        sun_plate = frame[85:110, 20:80]
        if float(to_hsv(sun_plate)[:, :, 2].mean()) < 160.0:
            return
        from pvz_agent.vision import HudCalibration
        from play_day import detect_selected_slot

        hud3 = HudCalibration(slot_origin=(116, 22), slot_size=(59, 83), slot_gap=10, slot_count=3)
        sel = detect_selected_slot(frame, hud3)
        if sel is not None:
            tcp.pulse(["square"], hold_ms=70, after_ms=150)
            self.state.mallet_equipped_ts = now
            self.state.last_action = f"equip_mallet(from_slot={sel})"

    def plant_defense(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        cell_diffs: dict[tuple[int, int], float],
        now: float,
    ) -> bool:
        """Spend sun on Cherry Bomb (slot 3) on the densest 3x3 zombie cluster, or
        Potato Mine (slot 1) in front of a far zombie, then re-equip the mallet."""
        if not self.execute or now - self.state.last_plant_ts < 1.5:
            return False
        from pvz_agent.vision import HudCalibration
        from play_day import card_ready, detect_selected_slot

        hud3 = HudCalibration(slot_origin=(116, 22), slot_size=(59, 83), slot_gap=10, slot_count=3)
        hot = {c for c, s in cell_diffs.items() if s >= self.diff_thresh}
        choice = None
        if len(hot) >= 3 and card_ready(frame, hud3, 3):
            best, best_n = None, 0
            for r in range(1, self.lawn.rows + 1):
                for c in range(2, self.lawn.cols):
                    n = sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (r + dr, c + dc) in hot)
                    if n > best_n:
                        best, best_n = (r, c), n
            if best is not None and best_n >= 3:
                choice = (3, best[0], best[1])
        if choice is None and card_ready(frame, hud3, 1):
            cand = sorted(
                (c for c in hot if c[1] >= 3 and (c[0], 3) not in self.state.mines),
                key=lambda x: x[1],
            )
            if cand:
                choice = (1, cand[0][0], 3)
                self.state.mines.add((cand[0][0], 3))
        if choice is None:
            return False
        slot, row, col = choice
        for _ in range(4):
            fr = self._read_fresh(shm, timeout=0.6)
            if fr is None:
                return False
            if detect_selected_slot(fr.bgr, hud3) == slot:
                break
            tcp.pulse(["r1"], hold_ms=35, after_ms=130)
        else:
            return False
        ok = self.move_cursor(shm, tcp, row, col)
        if ok:
            tcp.pulse(["cross"], hold_ms=80, after_ms=150)
            self.state.actions += 1
            self.state.last_action = f"plant_slot{slot}@({row},{col})"
        tcp.pulse(["square"], hold_ms=70, after_ms=150)
        self.state.last_plant_ts = time.monotonic()
        self.state.mallet_equipped_ts = time.monotonic()
        return ok

    def whack_batch(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        diffs: dict[tuple[int, int], float],
        cursor_cell: tuple[int, int] | None,
        orbs: list[tuple[int, int]],
    ) -> int:
        """Dead-reckon the cursor across up to 4 hot cells in one frame, 1 swing each.

        Urgent cells (col <= 3) first by column, then greedy nearest-to-cursor.
        Afterwards sweep over up to 2 sun orbs (moving onto them collects).
        """
        if cursor_cell is None:
            return 0
        # Use tighter threshold (0.10) in cols 1..3 so walking zombies are caught immediately.
        hot = [
            c
            for c, s in diffs.items()
            if c != cursor_cell and s >= (0.10 if c[1] <= 3 else self.diff_thresh)
        ]
        urgent = sorted((c for c in hot if c[1] <= 4), key=lambda x: (x[1], x[0]))
        rest = [c for c in hot if c[1] > 4]
        # Keep batch small (max 2) so we always re-read fresh zombie positions!
        if urgent:
            chain = list(urgent[:2])
        else:
            chain = []
        cur = cursor_cell
        while not urgent and rest and len(chain) < 2:
            ref = chain[-1] if chain else cur
            nxt = min(rest, key=lambda x: (x[1] * 2 + abs(x[0] - ref[0]) + abs(x[1] - ref[1])))
            rest.remove(nxt)
            chain.append(nxt)
        done = 0
        whacked_scores: list[tuple[tuple[int, int], float]] = []
        for tgt in chain:
            dr, dc = tgt[0] - cur[0], tgt[1] - cur[1]
            for _ in range(abs(dr)):
                tcp.pulse(["dpad_down" if dr > 0 else "dpad_up"], hold_ms=45, after_ms=90)
            for _ in range(abs(dc)):
                tcp.pulse(["dpad_right" if dc > 0 else "dpad_left"], hold_ms=45, after_ms=90)
            time.sleep(0.03)
            fr2 = self._read_fresh(shm, timeout=0.35)
            seen = detect_cursor(fr2.bgr, self.lawn, self.centers) if fr2 is not None else None
            if seen is not None and seen != tgt:
                if not self.move_cursor(shm, tcp, tgt[0], tgt[1]):
                    continue
            # 1 crisp swing (55/75ms = 130ms): kills Regular immediately; Conehead/Buckethead
            # stays hot on the next frame 0.1s later and gets hit again right away!
            tcp.pulse([self.whack_btn], hold_ms=55, after_ms=75)
            whacked_scores.append((tgt, diffs.get(tgt, 0.0)))
            cur = tgt
            done += 1
        # Mark static newly-spawned graves whose diff didn't drop after whacking.
        if whacked_scores:
            post_fr = self._read_fresh(shm, timeout=0.35)
            if post_fr is not None:
                post_diffs = compute_cell_diffs(
                    post_fr.bgr, self.ref_empty, self.lawn, self.centers
                )
                now_ts = time.monotonic()
                for cell, pre_sc in whacked_scores:
                    # Graves only ever spawn in col >= 4; NEVER ignore cols 1..3!
                    if cell[1] <= 3:
                        continue
                    post_sc = post_diffs.get(cell, 0.0)
                    if post_sc >= pre_sc - 0.04 and post_sc >= self.diff_thresh and cell != cur:
                        self.state.static_ignore[cell] = (now_ts + 12.0, post_sc)
        self.state.whacks += done
        self.state.actions += done
        if chain:
            self.state.last_action = f"batch:{chain}"
        return done

    def whack(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        row: int,
        col: int,
        score: float,
    ) -> bool:
        """Move cursor to ``(row, col)`` and swing the mallet twice quickly."""
        if not self.execute:
            self.state.last_action = f"dry_whack@({row},{col}):{score:.2f}"
            return False
        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"move_fail@({row},{col})"
            return False
        for _ in range(WHACK_SWINGS):
            tcp.pulse([self.whack_btn], hold_ms=WHACK_HOLD_MS, after_ms=WHACK_AFTER_MS)
        if self.also_square and self.whack_btn != "square":
            tcp.pulse(["square"], hold_ms=WHACK_HOLD_MS, after_ms=WHACK_AFTER_MS)
        self.state.whacks += 1
        self.state.actions += 1
        self.state.last_action = f"whack@({row},{col}):{score:.2f}"
        # Check if this cell's diff is static (e.g. a newly spawned empty grave):
        # if diff did not drop by >= 0.04 after 2 swings, cool it down for 8s
        # unless a zombie emerges there and bumps diff by +0.08.
        post_fr = self._read_fresh(shm, timeout=0.4)
        if post_fr is not None:
            post_diffs = compute_cell_diffs(
                post_fr.bgr, self.ref_empty, self.lawn, self.centers
            )
            post_score = post_diffs.get((row, col), 0.0)
            if col >= 4 and post_score >= score - 0.04 and post_score >= self.diff_thresh:
                self.state.static_ignore[(row, col)] = (time.monotonic() + 8.0, post_score)
        return True

    def collect_reward(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        cell: tuple[int, int],
    ) -> bool:
        """Move cursor onto a dropped reward plant card and press ``cross``."""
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

    def collect_sun_or_coin(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        cell: tuple[int, int],
    ) -> bool:
        """Move cursor onto an idle sun/coin orb only when no zombies are present."""
        r, c = cell
        if not self.execute:
            self.state.last_action = f"dry_collect_orb@({r},{c})"
            return False
        if not self.move_cursor(shm, tcp, r, c):
            return False
        self.state.actions += 1
        self.state.last_action = f"collect_orb@({r},{c})"
        return True

    # ------------------------------------------------------------ main loop
    def _emit_status(
        self,
        elapsed: float,
        hot_cells: int,
        target: tuple[int, int] | None,
        orbs: list[tuple[int, int]],
    ) -> None:
        payload = {
            "t": round(elapsed, 1),
            "mode": "whack",
            "hot_cells": hot_cells,
            "target": list(target) if target is not None else None,
            "orbs": len(orbs),
            "whacks": self.state.whacks,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the fast closed-loop Whack-a-Zombie player until end or timeout."""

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

                    fr = self._read_fresh(shm, timeout=1.0)
                    if fr is None:
                        time.sleep(0.05)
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
                            time.sleep(0.1)
                            continue
                        self.state.anchor_lost_since = None

                    cursor_cell = detect_cursor(fr.bgr, self.lawn, self.centers)

                    # Only run slow OCR end-check when cursor disappears (victory/game over)
                    # or every 15s, so OCR NEVER freezes whacking during active waves!
                    if cursor_cell is None or tick_start - self.state.last_soft_check_ts >= 15.0:
                        soft_reason, soft_detail = self._soft_end_check(fr.bgr, tick_start)
                        if soft_reason is not None:
                            stop_reason = soft_reason
                            stop_detail = soft_detail
                            saved_stop_frame = str(_save_frame(f"stop_{stop_reason}", fr.bgr))
                            break

                    cell_diffs = compute_cell_diffs(
                        fr.bgr, self.ref_empty, self.lawn, self.centers
                    )
                    # Filter out static newly-spawned graves unless diff jumped (zombie emerged),
                    # and raise threshold on cursor_cell so the hovering mallet doesn't self-trigger.
                    filtered_diffs: dict[tuple[int, int], float] = {}
                    for cell, sc in cell_diffs.items():
                        if cell == cursor_cell and sc < 0.38:
                            filtered_diffs[cell] = 0.0
                            continue
                        ign = self.state.static_ignore.get(cell)
                        if ign is not None:
                            until_ts, base_sc = ign
                            if tick_start < until_ts and sc < base_sc + 0.08:
                                filtered_diffs[cell] = 0.0
                                continue
                            if tick_start >= until_ts:
                                self.state.static_ignore.pop(cell, None)
                        filtered_diffs[cell] = sc

                    hot_cells = sum(
                        1 for score in filtered_diffs.values() if score >= self.diff_thresh
                    )
                    target = choose_whack_target(
                        filtered_diffs, threshold=self.diff_thresh, min_col=1
                    )
                    any_zombie = target is not None
                    orbs: list[tuple[int, int]] = []

                    if target is not None:
                        self.state.reward_cell = None
                        self.state.reward_since = None
                        if self.whack_batch(
                            shm, tcp, fr.bgr, filtered_diffs, cursor_cell, []
                        ) == 0:
                            self.whack(shm, tcp, target[0], target[1], filtered_diffs[target])
                    else:
                        reward_cell = self._update_reward_candidate(
                            fr.bgr, any_zombie, tick_start
                        )
                        if reward_cell is not None:
                            self.collect_reward(shm, tcp, reward_cell)
                        elif not any_zombie:
                            orbs = detect_sun_orbs(fr.bgr, self.centers)
                            if orbs:
                                self.collect_sun_or_coin(shm, tcp, orbs[0])

                    if tick_start - self.state.last_status_ts >= 4.0:
                        self.state.last_status_ts = tick_start
                        self._emit_status(elapsed, hot_cells, target, orbs)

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
            "mode": "whack",
            "execute": self.execute,
            "whack_btn": self.whack_btn,
            "also_square": self.also_square,
            "diff_thresh": self.diff_thresh,
            "whacks": self.state.whacks,
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Whack-a-Zombie (Level 2-5) Auto-Player for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Calibrated lawn profile JSON (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_REF_EMPTY,
        help=f"Empty 2-5 lawn reference 1280x720 PNG captured at level start (default: {DEFAULT_REF_EMPTY})",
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
        "--diff-thresh",
        type=float,
        default=DEFAULT_WHACK_DIFF_THRESH,
        help=f"Per-cell diff fraction threshold to whack (default: {DEFAULT_WHACK_DIFF_THRESH})",
    )
    parser.add_argument(
        "--whack-btn",
        default=DEFAULT_WHACK_BTN,
        help=f"PS5 button used to swing the mallet (default: {DEFAULT_WHACK_BTN})",
    )
    parser.add_argument(
        "--also-square",
        action="store_true",
        help="Also pulse 'square' after --whack-btn in case mallet swings on square",
    )
    parser.add_argument(
        "--anchor-check",
        action="store_true",
        help="Enable strict shovel/top-bar anchor RMSE check (off by default on 2-5)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live PS5 controller inputs (dry-run if omitted)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    player = WhackAutoPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        seconds=args.seconds,
        interval=args.interval,
        diff_thresh=args.diff_thresh,
        whack_btn=args.whack_btn,
        also_square=args.also_square,
        execute=args.execute,
        anchor_check=args.anchor_check,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
