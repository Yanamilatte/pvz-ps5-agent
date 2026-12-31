#!/Users/minazuki/.venvs/main/bin/python3
"""Self-contained Live 6-Row Pool & Fog Auto-Player for PvZ: Replanted (PS5).

Subclasses ``DayAutoPlayer`` from ``play_day.py`` to handle 6-row Pool (World 3)
and Fog (World 4) geometry where rows 3 and 4 are water:
- Tracks ``self.lily_pads`` separately from top plants in ``self.state.planted``.
- Enforces the water rule both in strategy selection and as a hard guard in
  ``plant()`` (non-aquatic plants require a ``lily_pad`` on water rows 3..4;
  aquatic plants plant directly on bare water).
- Supports ``pool``, ``dont_pea`` (hard-blocks all peashooter-family plants for
  the *Don't Pea In The Pool* trophy), and ``fog`` strategy modes.
- Auto-collects end-of-level reward seed cards on cols 4..8 after >8s with no
  zombies, and watches top-right ``Rect(640, 0, 640, 140)`` for trophy toasts.

Dry-run by default; pass ``--execute`` to send PS5 controller inputs.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from play_day import (
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_MAX,
    CONSUMABLE_PLANTS,
    PLANT_GONE_DIFF_FRAC,
    PLANT_VERIFY_DIFF_RISE,
    REWARD_FINAL_WAVE_PROGRESS,
    REWARD_FINAL_WAVE_STATIONARY_S,
    SUN_MAX_VALUE,
    SUN_OCR_INTERVAL,
    DayAutoPlayer,
    _save_frame,
    anchor_rmse,
    card_ready,
    cell_diff_fraction,
    detect_cursor,
    detect_mowers,
    detect_selected_slot,
    detect_sun_orbs,
    detect_wave_progress,
    detect_zombies,
    read_sun,
)
from pvz_agent.planner.cards import PEA_PLANTS, normalize_plant_name
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision import LawnPerception, Rect
from pvz_agent.vision.common import to_hsv, validate_frame

DEFAULT_PROFILE = "~/.pvz_agent/profiles/pool_calibrated.json"
DEFAULT_REF_EMPTY = "~/.pvz_agent/frames/pool_empty.png"
DEFAULT_DECK = "sunflower,lily_pad,peashooter,snow_pea,wall_nut,cherry_bomb,squash"

# Plant family guards and terrain rules.
PEA_FAMILY: frozenset[str] = (
    frozenset(
        {
            "peashooter",
            "snow_pea",
            "repeater",
            "threepeater",
            "split_pea",
            "gatling_pea",
        }
    )
    | PEA_PLANTS
)
AQUATIC_PLANTS: frozenset[str] = frozenset({"lily_pad", "tangle_kelp", "sea_shroom"})
LAND_ONLY_PLANTS: frozenset[str] = frozenset({"potato_mine", "spikeweed", "spikerock"})
INSTANT_VANISH_PLANTS: frozenset[str] = frozenset(
    {"cherry_bomb", "jalapeno", "blover", "doom_shroom", "ice_shroom"}
)

POOL_TROPHY_KEYWORDS: tuple[str, ...] = (
    "赢得奖杯",
    "已获得奖杯",
    "奖杯",
    "TROPHY",
)

# End-of-level reward seed-card detection on cols 4..8.
REWARD_NO_ZOMBIE_SECONDS = 8.0
REWARD_STATIONARY_SECONDS = 1.0
REWARD_CLICK_COOLDOWN = 3.0
REWARD_COLS: tuple[int, ...] = (4, 5, 6, 7, 8)
REWARD_DIFF_THRESH = 35
REWARD_WHITE_V_MIN = 220
REWARD_WHITE_S_MAX = 65
REWARD_MIN_WHITE_FRAC = 0.14
REWARD_MAX_SUN_HALO_FRAC = 0.20


def detect_reward_card(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
) -> tuple[int, int] | None:
    """Detect a bright white end-of-level reward seed card sitting on cols 4..8.

    Rejects yellow-halo sun orbs and returns the best matching ``(row, col)``
    cell, or ``None`` if no reward card is visible.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    diff = np.max(
        np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
    )
    hsv = to_hsv(frame)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    white_card = (diff > REWARD_DIFF_THRESH) & (v >= REWARD_WHITE_V_MIN) & (s <= REWARD_WHITE_S_MAX)
    sun_halo = (h >= 18) & (h <= 38) & (s >= 100) & (v >= 200)

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))

    best_cell: tuple[int, int] | None = None
    best_frac = 0.0

    for r in range(1, lawn.rows + 1):
        for c in REWARD_COLS:
            if c > lawn.cols:
                continue
            cx, cy = centers[(r, c)]
            x0 = max(0, cx - cw // 2)
            x1 = min(frame.shape[1], cx + cw // 2)
            y0 = max(0, cy - ch // 2)
            y1 = min(frame.shape[0], cy + ch // 2)
            sub_white = white_card[y0:y1, x0:x1]
            if sub_white.size == 0:
                continue
            sub_halo = sun_halo[y0:y1, x0:x1]
            if float(sub_halo.mean()) > REWARD_MAX_SUN_HALO_FRAC:
                continue
            frac = float(sub_white.mean())
            if frac >= REWARD_MIN_WHITE_FRAC and frac > best_frac:
                best_frac = frac
                best_cell = (r, c)

    return best_cell


class PoolAutoPlayer(DayAutoPlayer):
    """Closed-loop 6-row Pool & Fog auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        deck: list[str],
        mode: str = "pool",
        seconds: float = 600.0,
        execute: bool = False,
        turbo: bool = True,
        turbo_steps: int = 1,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        super().__init__(
            profile_path=profile_path,
            ref_empty_path=ref_empty_path,
            deck=deck,
            mode=mode,
            seconds=seconds,
            execute=execute,
            turbo=turbo,
            turbo_steps=turbo_steps,
            shm_path=shm_path,
            host=host,
            port=port,
        )
        self.water_rows: tuple[int, ...] = tuple(self.lawn.water_rows) or (3, 4)
        self.land_rows: tuple[int, ...] = tuple(
            r for r in range(1, self.lawn.rows + 1) if r not in self.water_rows
        )
        self.lily_pads: set[tuple[int, int]] = set()
        self.lily_pad_at: dict[tuple[int, int], float] = {}
        self.no_zombie_since: float | None = None
        self.reward_candidate: tuple[int, int] | None = None
        self.reward_candidate_since: float | None = None
        self.last_reward_click_ts: float = 0.0

    # ------------------------------------------------------------ guard rules
    def _can_plant_on(self, plant_name: str, row: int, col: int) -> tuple[bool, str]:
        """Validate mode bans, water/lily-pad rules, and cell occupancy."""
        name = normalize_plant_name(plant_name)
        if self.mode == "dont_pea" and name in PEA_FAMILY:
            return False, "blocked_pea"
        if not (1 <= row <= self.lawn.rows and 1 <= col <= self.lawn.cols):
            return False, "out_of_bounds"

        is_water = row in self.water_rows
        if name in AQUATIC_PLANTS:
            if not is_water:
                return False, "aquatic_on_land"
            if (row, col) in self.lily_pads or (row, col) in self.state.planted:
                return False, "cell_occupied"
            return True, "ok"

        if is_water:
            if name in LAND_ONLY_PLANTS:
                return False, "land_only_on_water"
            if (row, col) not in self.lily_pads:
                return False, "needs_lily_pad"

        if (row, col) in self.state.planted:
            return False, "cell_occupied"
        return True, "ok"

    def _plan_cell(
        self,
        frame: np.ndarray,
        plant_name: str,
        row: int,
        col: int,
    ) -> tuple[str, int, int] | None:
        """Return ``(plant_name, row, col)`` or ``('lily_pad', row, col)`` if water needs one."""
        name = normalize_plant_name(plant_name)
        if self.mode == "dont_pea" and name in PEA_FAMILY:
            return None
        if not (1 <= row <= self.lawn.rows and 1 <= col <= self.lawn.cols):
            return None
        if (row, col) in self.state.planted:
            return None
        if self.state.blocked_cells.get((row, col), 0.0) > time.monotonic():
            return None

        is_water = row in self.water_rows
        if name in AQUATIC_PLANTS:
            if not is_water or (row, col) in self.lily_pads:
                return None
            return (name, row, col) if self._is_ready(frame, name) else None

        if is_water:
            if name in LAND_ONLY_PLANTS:
                return None
            if (row, col) not in self.lily_pads:
                # Never drain our last 25 sun on bare lily pads we can't yet top!
                # Allow col-3 water defense pads at >= 50 sun (max 2 pre-placed),
                # and require >= min(75, cost) for all other water cells.
                min_sun_for_pad = 50 if col == 3 else min(75, self._cost(name))
                if self.state.last_sun < min_sun_for_pad:
                    return None
                return ("lily_pad", row, col) if self._is_ready(frame, "lily_pad") else None

        return (name, row, col) if self._is_ready(frame, name) else None

    # -------------------------------------------------------------- overrides
    def _read_sun(self, frame: np.ndarray) -> int:
        """Daytime Pool sun is always a multiple of 25 (rejects '75'->'15' OCR glitch)."""
        prev = self.state.last_sun
        val = super()._read_sun(frame)
        if self.mode != "fog" and val % 25 != 0:
            self.state.last_sun = prev
            return prev
        return val

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        if now - self.state.last_trophy_check_ts < 2.5:
            return
        self.state.last_trophy_check_ts = now
        if now - self.state.last_trophy_ts < 8.0:
            return
        banner = Rect(640, 0, 640, 140)
        tokens = self.classifier.ocr(frame, banner)
        joined = " ".join(t.text for t in tokens)
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in POOL_TROPHY_KEYWORDS):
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

    def _reconcile_planted(self, frame: np.ndarray, now: float) -> None:
        """Drop vanished top plants and bare lily pads, recording eaten rows."""
        to_remove: list[tuple[int, int]] = []
        for cell, name in list(self.state.planted.items()):
            age = now - self.state.planted_at.get(cell, now)
            if name in INSTANT_VANISH_PLANTS and age >= 2.5:
                to_remove.append(cell)
                if cell[0] in self.water_rows:
                    self.lily_pads.discard(cell)
                    self.lily_pad_at.pop(cell, None)
                continue
            if age < 4.0:
                continue
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                to_remove.append(cell)
                if name not in CONSUMABLE_PLANTS:
                    self.state.eaten_rows[cell[0]] = now
                if cell[0] in self.water_rows:
                    self.lily_pads.discard(cell)
                    self.lily_pad_at.pop(cell, None)
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)

        for cell in list(self.lily_pads):
            if cell in self.state.planted:
                continue
            age = now - self.lily_pad_at.get(cell, now)
            if age < 4.0:
                continue
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                self.lily_pads.discard(cell)
                self.lily_pad_at.pop(cell, None)
                self.state.eaten_rows[cell[0]] = now

    def plant(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        plant_name: str,
        row: int,
        col: int,
    ) -> bool:
        """Enforce dont_pea & water/lily-pad guards, then execute planting."""
        name = normalize_plant_name(plant_name)
        allowed, reason = self._can_plant_on(name, row, col)
        if not allowed:
            self.state.last_action = f"{reason}:{name}@({row},{col})"
            return False

        slot = self.slot_of.get(name)
        if slot is None:
            return False
        cost = self._cost(name)
        if not card_ready(frame, self.hud_cal, slot):
            return False
        if not self.execute:
            self.state.last_action = f"dry_plan:{name}@({row},{col})"
            return False

        if not self.select_slot(shm, tcp, slot):
            self.state.last_action = f"select_fail:{name}"
            return False
        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"move_fail:{name}@({row},{col})"
            return False

        pre_fr = self._read_fresh(shm, timeout=0.8)
        pre_img = pre_fr.bgr if pre_fr is not None else frame
        if detect_selected_slot(pre_img, self.hud_cal) != slot:
            if not self.select_slot(shm, tcp, slot):
                self.state.last_action = f"select_mismatch:{name}"
                return False
            pre_fr = self._read_fresh(shm, timeout=0.8)
            pre_img = pre_fr.bgr if pre_fr is not None else frame
            if detect_selected_slot(pre_img, self.hud_cal) != slot:
                self.state.last_action = f"select_mismatch:{name}"
                return False
        pre_seq = pre_fr.seq if pre_fr is not None else 0
        pre_sun: int | None = None
        pre_diff = cell_diff_fraction(
            pre_img, self.ref_empty, self.lawn, self.centers, row, col
        )

        verified = False
        post_sun_val: int | None = None
        for _attempt in range(2):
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

        self.state.last_sun_ocr_ts = 0.0

        if not verified:
            if name == "lily_pad" and pre_diff >= 0.06:
                # A lily pad is already on this water cell; record it so the top plant can land!
                self.lily_pads.add((row, col))
                self.lily_pad_at[(row, col)] = time.monotonic()
                self.state.last_action = f"lily_pad_exists:@({row},{col})"
                return False
            self.state.blocked_cells[(row, col)] = time.monotonic() + 20.0
            self.state.last_action = f"plant_unverified:{name}@({row},{col})"
            return False

        now = time.monotonic()
        if name == "lily_pad":
            self.lily_pads.add((row, col))
            self.lily_pad_at[(row, col)] = now
        else:
            self.state.planted[(row, col)] = name
            self.state.planted_at[(row, col)] = now
        base_sun = pre_sun if pre_sun is not None else self.state.last_sun
        self.state.last_sun = (
            post_sun_val if post_sun_val is not None else max(0, base_sun - cost)
        )
        self.state.sun_initialized = True
        self.state.pending_sun_jump = None
        self.state.actions += 1
        self.state.last_action = f"plant:{name}@({row},{col})"
        return True

    def collect_reward_card(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        row: int,
        col: int,
        now: float,
    ) -> bool:
        """Move cursor onto the stationary reward seed card and press cross."""
        self.last_reward_click_ts = now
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

    # -------------------------------------------------------- emergency logic
    def _emergency_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Emergency cherry_bomb / jalapeno / squash / tangle_kelp if zombie reaches col <= 3."""
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        urgent = [r for r in threat_rows if (earliest_col[r] or 99) <= 3]
        if not urgent:
            return None

        # 1. Tangle Kelp on bare water for urgent water threats (cheap 25 sun).
        if self._is_ready(frame, "tangle_kelp"):
            for r in urgent:
                if r not in self.water_rows:
                    continue
                ec = earliest_col[r] or 3
                for c in (ec, max(1, ec - 1), min(self.lawn.cols, ec + 1), 3, 2, 4):
                    act = self._plan_cell(frame, "tangle_kelp", r, c)
                    if act is not None:
                        return act

        # 2. Squash (50 sun) right on or in front of the zombie.
        #    On land rows, wait until ec <= 2 so we don't burn 50 sun repeatedly
        #    while still saving 100 sun for water-lane peashooters.
        if self._is_ready(frame, "squash"):
            for r in urgent:
                ec = earliest_col[r] or 3
                if r in self.land_rows and ec > 2:
                    continue
                for c in (ec, max(1, ec - 1), min(self.lawn.cols, ec + 1), 3, 2, 4):
                    if r in self.water_rows and (r, c) not in self.lily_pads:
                        continue
                    act = self._plan_cell(frame, "squash", r, c)
                    if act is not None:
                        return act

        # 3. Jalapeno (125 sun) clears the entire row.
        if self._is_ready(frame, "jalapeno"):
            for r in urgent:
                for c in (3, 2, 4, 1, 5):
                    if r in self.water_rows and (r, c) not in self.lily_pads:
                        continue
                    act = self._plan_cell(frame, "jalapeno", r, c)
                    if act is not None:
                        return act

        # 4. Cherry Bomb (150 sun, 3x3 blast — can plant on adjacent land row to hit water!).
        if self._is_ready(frame, "cherry_bomb"):
            for r in urgent:
                candidates = [
                    (r, 3),
                    (r, 2),
                    (r, 4),
                    (max(1, r - 1), 3),
                    (min(self.lawn.rows, r + 1), 3),
                    (max(1, r - 1), 2),
                    (min(self.lawn.rows, r + 1), 2),
                    (r, 1),
                ]
                for cr, cc in candidates:
                    if cr in self.water_rows and (cr, cc) not in self.lily_pads:
                        continue
                    act = self._plan_cell(frame, "cherry_bomb", cr, cc)
                    if act is not None:
                        return act

        # 5. If an urgent water row has no lily_pad for squash/jalapeno/cherry_bomb,
        #    place a lily_pad immediately so the emergency plant can land next tick.
        if self._is_ready(frame, "lily_pad") and any(
            self._is_ready(frame, p) for p in ("squash", "jalapeno", "cherry_bomb")
        ):
            for r in urgent:
                if r not in self.water_rows:
                    continue
                for c in (3, 2, 4):
                    act = self._plan_cell(frame, "lily_pad", r, c)
                    if act is not None:
                        return act

        return None

    # ------------------------------------------------------- strategy: pool
    def _choose_pool_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        attackers = ("peashooter", "snow_pea", "repeater", "threepeater", "fume_shroom", "cactus")
        atk_set = set(attackers)
        sunflowers = [cell for cell, n in self.state.planted.items() if n == "sunflower"]
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        all_rows = list(range(1, self.lawn.rows + 1))

        # 1. Emergency defense if zombie reaches col <= 3.
        emergency = self._emergency_action(frame, row_has_zombie, earliest_col)
        if emergency is not None:
            return emergency

        # 1b. Dynamic re-defense on rows where a plant was eaten in the last 18s.
        eaten_rows = self._recent_eaten_rows(row_has_zombie, earliest_col)
        for r in eaten_rows:
            ec = earliest_col.get(r) or 4
            if row_has_zombie.get(r, False) or r in self.water_rows:
                if r in self.water_rows and self._is_ready(frame, "tangle_kelp"):
                    for c in (ec, max(3, ec - 1), 5, 4):
                        act = self._plan_cell(frame, "tangle_kelp", r, c)
                        if act is not None:
                            return act
                if ec <= 5 and self._is_ready(frame, "squash"):
                    for c in (ec, max(2, ec - 1), 4, 3, 2):
                        act = self._plan_cell(frame, "squash", r, c)
                        if act is not None:
                            return act
                if r in self.land_rows and ec >= 5 and self._is_ready(frame, "potato_mine") and not self._row_plants(r, {"potato_mine"}):
                    for c in (max(2, ec - 3), 4, 3, 2):
                        act = self._plan_cell(frame, "potato_mine", r, c)
                        if act is not None:
                            return act
                if not self._row_plants(r, {"wall_nut", "tall_nut"}):
                    nut_cols = tuple(c for c in (4, 5) if c <= ec) or (4, 5)
                    for nut in ("tall_nut", "wall_nut"):
                        if nut not in self.slot_of:
                            continue
                        for c in nut_cols:
                            act = self._plan_cell(frame, nut, r, c)
                            if act is not None:
                                return act
            if len(self._row_plants(r, atk_set)) < 2:
                for p in ("repeater", "snow_pea", "peashooter", "threepeater", "fume_shroom", "cactus"):
                    if p not in self.slot_of:
                        continue
                    for c in (3, 2, 4):
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act

        # 2. Urgent defense on any threatened row lacking an attacker
        #    (water rows FIRST because Pool has NO pool cleaners until 3-4 shop!).
        #    For early land zombies at col >= 5 while economy is still building,
        #    use cheap 25-sun Potato Mine to save 75 sun for Sunflowers!
        ordered_threats = sorted(
            threat_rows,
            key=lambda r: (0 if r in self.water_rows else 1, earliest_col[r] or 99),
        )
        for r in ordered_threats:
            if not self._row_plants(r, atk_set | {"potato_mine"}):
                ec = earliest_col[r] or 9
                if len(sunflowers) < 4 and ec >= 8:
                    continue
                if (
                    r in self.land_rows
                    and ec >= 5
                    and len(sunflowers) < 6
                    and self._is_ready(frame, "potato_mine")
                ):
                    tcol = max(2, min(4, ec - 3))
                    for c in (tcol, 3, 2, 4):
                        act = self._plan_cell(frame, "potato_mine", r, c)
                        if act is not None:
                            return act
                for p in ("peashooter", "repeater", "snow_pea", "threepeater"):
                    if p not in self.slot_of:
                        continue
                    for c in (3, 2):
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act
                if r in self.water_rows and self._is_ready(frame, "tangle_kelp"):
                    ec = earliest_col[r] or 6
                    for c in (ec, max(3, ec - 1), 5, 4, 6):
                        act = self._plan_cell(frame, "tangle_kelp", r, c)
                        if act is not None:
                            return act

        # 3. Build 4 land Sunflowers in col 1 first (rows 1,2,5,6).
        sf_order = list(self.land_rows) + list(self.water_rows)
        land_col1_sf = sum(1 for (r, c) in sunflowers if c == 1 and r in self.land_rows)
        if land_col1_sf < len(self.land_rows):
            for r in self.land_rows:
                if (r, 1) not in self.state.planted:
                    act = self._plan_cell(frame, "sunflower", r, 1)
                    if act is not None:
                        return act
        if len(sunflowers) < 4:
            return None

        # 4. Proactively fill 1 attacker in col 3 on ALL 6 rows — WATER ROWS FIRST
        #    (_plan_cell automatically places the needed lily_pad on demand without
        #    wasting early sun on 8 empty lily pads!).
        col1_sf = sum(1 for (_r, c) in sunflowers if c == 1)
        priority_rows = list(self.water_rows) + list(self.land_rows)
        missing_col3 = [
            r for r in priority_rows if not self._row_plants(r, atk_set) and (r, 3) not in self.state.planted
        ]
        if missing_col3:
            ordered_missing = [r for r in ordered_threats if r in missing_col3] + [
                r for r in missing_col3 if r not in ordered_threats
            ]
            for r in ordered_missing:
                for p in ("peashooter", "snow_pea", "repeater", "threepeater"):
                    if p not in self.slot_of:
                        continue
                    act = self._plan_cell(frame, p, r, 3)
                    if act is not None:
                        return act
            # Still finish water col-1 sunflowers while waiting for attacker sun.
            if col1_sf < self.lawn.rows:
                for r in sf_order:
                    if (r, 1) not in self.state.planted:
                        act = self._plan_cell(frame, "sunflower", r, 1)
                        if act is not None:
                            return act
            return None

        # 6. Expand economy to 2 extra land sunflowers in col 2 (up to 8 total,
        #    land rows only so we never waste water lily pads before col-4 shooters).
        if len(sunflowers) < 8:
            for r in (2, 5, 1, 6):
                if r <= self.lawn.rows and (r, 2) not in self.state.planted:
                    act = self._plan_cell(frame, "sunflower", r, 2)
                    if act is not None:
                        return act

        # 7. Fill 2nd attacker (snow_pea / repeater / peashooter) in col 4 on all 6 rows
        #    (water rows FIRST so Buckethead Ducky Tube zombies get slowed & shredded!).
        missing_col4 = [r for r in priority_rows if (r, 4) not in self.state.planted]
        if missing_col4:
            ordered_c4 = [r for r in ordered_threats if r in missing_col4] + [
                r for r in missing_col4 if r not in ordered_threats
            ]
            for r in ordered_c4:
                for p in ("snow_pea", "repeater", "peashooter", "threepeater"):
                    if p not in self.slot_of:
                        continue
                    act = self._plan_cell(frame, p, r, 4)
                    if act is not None:
                        return act
            return None

        # 8. Fill wall_nut / tall_nut in col 5 on all 6 rows.
        for nut in ("tall_nut", "wall_nut"):
            if nut not in self.slot_of:
                continue
            for r in all_rows:
                if (r, 5) not in self.state.planted:
                    act = self._plan_cell(frame, nut, r, 5)
                    if act is not None:
                        return act

        # 8b. Proactive Spikeweed on land rows cols 7..8 when in deck (pops Zombonis!).
        if "spikeweed" in self.slot_of and len(sunflowers) >= 4:
            for c in (7, 8):
                for r in self.land_rows:
                    if (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, "spikeweed", r, c)
                        if act is not None:
                            return act

        # 9. Aggressive full-board firepower expansion on cols 2/3/4/5 and nuts on cols 5/6.
        row_order = threat_rows + [r for r in all_rows if r not in threat_rows]
        for p in ("repeater", "snow_pea", "peashooter", "threepeater", "fume_shroom", "cactus"):
            if p not in self.slot_of or not self._can_spend_for_expansion(p):
                continue
            for c in (2, 3, 4, 5):
                for r in row_order:
                    if (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act

        for nut in ("tall_nut", "wall_nut"):
            if nut not in self.slot_of or not self._can_spend_for_expansion(nut):
                continue
            for c in (5, 6):
                for r in row_order:
                    if (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, nut, r, c)
                        if act is not None:
                            return act

        return None

    # ---------------------------------------------------- strategy: dont_pea
    def _choose_dont_pea_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Zero peashooter-family strategy for *Don't Pea In The Pool*."""
        non_pea_shooters = (
            "cabbage_pult",
            "kernel_pult",
            "melon_pult",
            "winter_melon",
            "starfruit",
            "cactus",
            "fume_shroom",
        )
        all_attackers = set(non_pea_shooters) | {"chomper"}
        sunflowers = [cell for cell, n in self.state.planted.items() if n == "sunflower"]
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        all_rows = list(range(1, self.lawn.rows + 1))

        # 1. Emergency cherry_bomb / jalapeno / squash / tangle_kelp at col <= 3.
        emergency = self._emergency_action(frame, row_has_zombie, earliest_col)
        if emergency is not None:
            return emergency

        # 2. Early water threat: Tangle Kelp on bare water cell.
        if self._is_ready(frame, "tangle_kelp"):
            for r in threat_rows:
                if r not in self.water_rows:
                    continue
                if not self._row_plants(r, all_attackers):
                    ec = earliest_col[r] or 6
                    for c in (ec, max(3, ec - 1), 5, 6, 4, 3):
                        act = self._plan_cell(frame, "tangle_kelp", r, c)
                        if act is not None:
                            return act

        # 3. Early land threat: Potato Mine (when zombie far enough to arm) or Squash.
        for r in threat_rows:
            if r not in self.land_rows:
                continue
            if self._row_plants(r, all_attackers | {"potato_mine"}):
                continue
            ec = earliest_col[r] or 8
            if ec >= 5 and self._is_ready(frame, "potato_mine"):
                tcol = max(2, min(4, ec - 3))
                for c in (tcol, 3, 2, 4):
                    act = self._plan_cell(frame, "potato_mine", r, c)
                    if act is not None:
                        return act
            if ec <= 5 and self._is_ready(frame, "squash"):
                for c in (ec, max(2, ec - 1), 3, 4):
                    act = self._plan_cell(frame, "squash", r, c)
                    if act is not None:
                        return act

        # 4. Urgent non-pea shooter or Chomper on threatened unattacked row.
        for r in threat_rows:
            if not self._row_plants(r, all_attackers):
                for p in (*non_pea_shooters, "chomper"):
                    if p not in self.slot_of:
                        continue
                    cols = (4, 3) if p == "chomper" else (3, 2)
                    for c in cols:
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act

        # 5. Build strong Sunflower economy in cols 1..2 (land first, then water).
        sf_order = list(self.land_rows) + list(self.water_rows)
        col1_sf = sum(1 for (_r, c) in sunflowers if c == 1)
        if col1_sf < self.lawn.rows:
            for r in sf_order:
                if (r, 1) not in self.state.planted:
                    act = self._plan_cell(frame, "sunflower", r, 1)
                    if act is not None:
                        return act
        if len(sunflowers) < 4:
            return None

        # 6. Proactively place Lily Pads on water rows cols 1..5.
        if self._is_ready(frame, "lily_pad"):
            for c in (1, 3, 4, 2, 5):
                for r in self.water_rows:
                    if (r, c) not in self.lily_pads and (r, c) not in self.state.planted:
                        return ("lily_pad", r, c)

        # 7. Expand Sunflowers to col 2 (up to 10 total for instant-kill + chomper loop).
        if len(sunflowers) < 10:
            for r in sf_order:
                if (r, 2) not in self.state.planted:
                    act = self._plan_cell(frame, "sunflower", r, 2)
                    if act is not None:
                        return act

        # 8. Fill non-pea attackers (pults / starfruit / cactus / chomper) in col 3 & 4.
        for c in (3, 4):
            for r in all_rows:
                if (r, c) in self.state.planted:
                    continue
                for p in (*non_pea_shooters, "chomper"):
                    if p not in self.slot_of:
                        continue
                    act = self._plan_cell(frame, p, r, c)
                    if act is not None:
                        return act

        # 9. Wall-nut / Tall-nut wall in col 5 (protects Chompers & gives mines/squash time).
        for nut in ("tall_nut", "wall_nut"):
            if nut not in self.slot_of:
                continue
            for r in all_rows:
                if (r, 5) not in self.state.planted:
                    act = self._plan_cell(frame, nut, r, 5)
                    if act is not None:
                        return act

        # 10. Proactive Squash on threatened rows with zombies at col <= 6.
        if self._is_ready(frame, "squash"):
            for r in threat_rows:
                ec = earliest_col[r] or 9
                if ec <= 6:
                    for c in (ec, max(3, ec - 1), 6, 4):
                        act = self._plan_cell(frame, "squash", r, c)
                        if act is not None:
                            return act

        return None

    # --------------------------------------------------------- strategy: fog
    def _choose_fog_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Strategy for World 4 Fog: free Puff-shroom + Sea-shroom + Sun-shroom + Plantern + Cactus."""
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        all_rows = list(range(1, self.lawn.rows + 1))

        # 1. Emergency defense if zombie reaches col <= 3.
        emergency = self._emergency_action(frame, row_has_zombie, earliest_col)
        if emergency is not None:
            return emergency

        need_plantern = (
            "plantern" in self.slot_of
            and "plantern" not in self.state.planted.values()
        )
        fog_atk_set = {
            "fume_shroom",
            "scaredy_shroom",
            "peashooter",
            "snow_pea",
            "repeater",
            "cactus",
            "threepeater",
        }

        # 1b. Dynamic re-defense on rows where a plant was eaten in the last 18s.
        eaten_rows = self._recent_eaten_rows(row_has_zombie, earliest_col)
        for r in eaten_rows:
            ec = earliest_col.get(r) or 5
            if row_has_zombie.get(r, False):
                if r in self.land_rows and self._is_ready(frame, "puff_shroom"):
                    for c in (max(2, min(5, ec - 1)), 4, 3, 5, 2):
                        act = self._plan_cell(frame, "puff_shroom", r, c)
                        if act is not None:
                            return act
                if r in self.water_rows and self._is_ready(frame, "sea_shroom"):
                    for c in (max(2, min(5, ec - 1)), 4, 3, 5, 2):
                        if need_plantern and (r, c) == (3, 5):
                            continue
                        act = self._plan_cell(frame, "sea_shroom", r, c)
                        if act is not None:
                            return act
                if ec <= 5 and self._is_ready(frame, "squash"):
                    for c in (ec, max(2, ec - 1), 4, 3):
                        act = self._plan_cell(frame, "squash", r, c)
                        if act is not None:
                            return act
                if not self._row_plants(r, {"wall_nut", "tall_nut"}):
                    nut_cols = tuple(c for c in (4, 5) if c <= ec) or (4, 5)
                    for nut in ("tall_nut", "wall_nut"):
                        if nut not in self.slot_of:
                            continue
                        for c in nut_cols:
                            act = self._plan_cell(frame, nut, r, c)
                            if act is not None:
                                return act
            if len(self._row_plants(r, fog_atk_set)) < 2:
                fog_redef_cols: dict[str, tuple[int, ...]] = {
                    "fume_shroom": (3, 4, 2),
                    "repeater": (2, 3, 4),
                    "snow_pea": (2, 3, 4),
                    "peashooter": (2, 3, 4),
                    "cactus": (2, 3, 4),
                    "scaredy_shroom": (2,),
                }
                for p, cols in fog_redef_cols.items():
                    if p not in self.slot_of:
                        continue
                    for c in cols:
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act

        # 1c. Blover for Balloon Zombies / high threat if in deck.
        if "blover" in self.slot_of and self._is_ready(frame, "blover") and threat_rows:
            high_threat = (
                len(threat_rows) >= 2
                or any((earliest_col[r] or 99) <= 4 for r in threat_rows)
                or ("cactus" not in self.slot_of)
            )
            if high_threat and (
                any((earliest_col[r] or 99) <= 4 for r in threat_rows)
                or self._can_spend_for_expansion("blover", reserve=100)
            ):
                for r in list(self.land_rows) + list(self.water_rows):
                    for c in (6, 5, 4, 3, 2):
                        if need_plantern and (r, c) == (3, 5):
                            continue
                        act = self._plan_cell(frame, "blover", r, c)
                        if act is not None:
                            return act

        # 2. FREE Puff-shroom (0 sun) on land rows (1, 2, 5, 6), cols (4, 5, 3).
        if self._is_ready(frame, "puff_shroom"):
            for r in threat_rows:
                if r not in self.land_rows:
                    continue
                if not any(self.state.planted.get((r, c)) == "puff_shroom" for c in (4, 5, 3)):
                    for c in (4, 5, 3):
                        act = self._plan_cell(frame, "puff_shroom", r, c)
                        if act is not None:
                            return act
            for c in (4, 5, 3):
                for r in self.land_rows:
                    act = self._plan_cell(frame, "puff_shroom", r, c)
                    if act is not None:
                        return act

        # 3. FREE Sea-shroom (0 sun) on water rows (3, 4), cols (4, 5, 3).
        #    Reserve (3, 5) for Plantern if plantern is in deck and not yet planted.
        if self._is_ready(frame, "sea_shroom"):
            for r in threat_rows:
                if r not in self.water_rows:
                    continue
                if not any(self.state.planted.get((r, c)) == "sea_shroom" for c in (4, 5, 3)):
                    for c in (4, 5, 3):
                        if need_plantern and (r, c) == (3, 5):
                            continue
                        act = self._plan_cell(frame, "sea_shroom", r, c)
                        if act is not None:
                            return act
            for c in (4, 5, 3):
                for r in self.water_rows:
                    if need_plantern and (r, c) == (3, 5):
                        continue
                    act = self._plan_cell(frame, "sea_shroom", r, c)
                    if act is not None:
                        return act

        # 4. Sun-shroom (or Sunflower fallback) economy in col 1 (land first, then water).
        econ_plant = "sun_shroom" if "sun_shroom" in self.slot_of else "sunflower"
        econ_cells = [
            cell for cell, n in self.state.planted.items() if n in ("sun_shroom", "sunflower")
        ]
        econ_order = list(self.land_rows) + list(self.water_rows)
        col1_econ = sum(1 for (_r, c) in econ_cells if c == 1)
        if col1_econ < self.lawn.rows:
            for r in econ_order:
                if (r, 1) not in self.state.planted:
                    act = self._plan_cell(frame, econ_plant, r, 1)
                    if act is not None:
                        return act

        # 5. Plantern at (3, 5) or (4, 5) on a Lily Pad to clear the fog.
        if need_plantern:
            for r, c in ((3, 5), (4, 5), (2, 5), (5, 5)):
                if r <= self.lawn.rows and (r, c) not in self.state.planted:
                    act = self._plan_cell(frame, "plantern", r, c)
                    if act is not None:
                        return act

        # 6. Cactus (anti-Balloon Zombie on 4-3+) in col 2 across all 6 rows.
        if "cactus" in self.slot_of:
            row_order = threat_rows + [r for r in all_rows if r not in threat_rows]
            for r in row_order:
                if not self._row_plants(r, {"cactus"}):
                    for c in (2, 3):
                        act = self._plan_cell(frame, "cactus", r, c)
                        if act is not None:
                            return act

        # 6b. Magnet-shroom (up to 2, cols 3..4) to counter Buckethead/Football/Digger/Jack/Pogo.
        if "magnet_shroom" in self.slot_of and len(econ_cells) >= 4:
            magnet_count = sum(1 for n in self.state.planted.values() if n == "magnet_shroom")
            if magnet_count < 2:
                for r, c in ((2, 3), (5, 3), (2, 4), (5, 4), (3, 3), (4, 3), (3, 4), (4, 4)):
                    if r <= self.lawn.rows and (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, "magnet_shroom", r, c)
                        if act is not None:
                            return act

        # 7. Fume-shroom (and backup shooters) in col 2 & 3 on all 6 rows.
        fog_attackers = ("fume_shroom", "scaredy_shroom", "peashooter", "snow_pea", "repeater")
        atk_set = set(fog_attackers) | {"cactus"}
        row_order = threat_rows + [r for r in all_rows if r not in threat_rows]
        for p in fog_attackers:
            if p not in self.slot_of:
                continue
            p_cols = (2,) if p == "scaredy_shroom" else (2, 3)
            for r in row_order:
                if not self._row_plants(r, atk_set):
                    for c in p_cols:
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act
            for c in p_cols:
                for r in row_order:
                    act = self._plan_cell(frame, p, r, c)
                    if act is not None:
                        return act

        # 8. Proactively place Lily Pads on water rows cols 1..4 if free.
        if self._is_ready(frame, "lily_pad"):
            for c in (1, 2, 3, 4):
                for r in self.water_rows:
                    if (r, c) not in self.lily_pads and (r, c) not in self.state.planted:
                        return ("lily_pad", r, c)

        # 9. Wall-nut / Tall-nut in col 5 (or col 6 if col 5 occupied by shroom/plantern).
        for nut in ("tall_nut", "wall_nut"):
            if nut not in self.slot_of:
                continue
            for c in (5, 6):
                for r in all_rows:
                    if (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, nut, r, c)
                        if act is not None:
                            return act

        # 10. Aggressive full-board firepower expansion across cols 2/3/4/5 and free shrooms on col 6.
        for p in ("fume_shroom", "repeater", "snow_pea", "peashooter", "threepeater", "cactus"):
            if p not in self.slot_of or not self._can_spend_for_expansion(p):
                continue
            for c in (2, 3, 4, 5):
                for r in row_order:
                    if (r, c) not in self.state.planted:
                        act = self._plan_cell(frame, p, r, c)
                        if act is not None:
                            return act

        if self._is_ready(frame, "puff_shroom"):
            for c in (4, 5, 6):
                for r in self.land_rows:
                    act = self._plan_cell(frame, "puff_shroom", r, c)
                    if act is not None:
                        return act

        if self._is_ready(frame, "sea_shroom"):
            for c in (4, 5, 6):
                for r in self.water_rows:
                    if need_plantern and (r, c) == (3, 5):
                        continue
                    act = self._plan_cell(frame, "sea_shroom", r, c)
                    if act is not None:
                        return act

        return None

    def choose_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        if self.mode == "dont_pea":
            return self._choose_dont_pea_action(frame, row_has_zombie, earliest_col)
        if self.mode == "fog":
            return self._choose_fog_action(frame, row_has_zombie, earliest_col)
        return self._choose_pool_action(frame, row_has_zombie, earliest_col)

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
            "lily_pads": len(self.lily_pads),
            "threats": threats,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the closed-loop 6-row Pool/Fog player until victory, timeout, or anchor loss."""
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

                    # Pulse L3 once on the first verified active lawn frame for 2.5x turbo.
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
                    occupied = set(self.state.planted.keys())
                    row_has_zombie, earliest_col = detect_zombies(
                        fr.bgr,
                        self.ref_empty,
                        self.lawn,
                        self.centers,
                        occupied,
                        cursor_cell=cursor_cell,
                    )
                    orbs = [
                        o
                        for o in self._filter_sun_orbs(
                            detect_sun_orbs(fr.bgr, self.centers), now
                        )
                        if self.state.planted.get(o)
                        not in {"wall_nut", "tall_nut", "potato_mine"}
                    ]

                    # Auto reward-card pickup on final wave or after >8s with no zombies.
                    wave_prog = detect_wave_progress(fr.bgr)
                    final_wave_ready = wave_prog >= REWARD_FINAL_WAVE_PROGRESS
                    if any(row_has_zombie.values()) and not final_wave_ready:
                        self.no_zombie_since = None
                        self.reward_candidate = None
                        self.reward_candidate_since = None
                    else:
                        if not any(row_has_zombie.values()) and self.no_zombie_since is None:
                            self.no_zombie_since = now
                        quiet_ready = (
                            self.no_zombie_since is not None
                            and now - self.no_zombie_since >= REWARD_NO_ZOMBIE_SECONDS
                        )
                        if final_wave_ready or quiet_ready:
                            rcell = detect_reward_card(
                                fr.bgr, self.ref_empty, self.lawn, self.centers
                            )
                            if rcell is not None:
                                if rcell == self.reward_candidate:
                                    req_wait = (
                                        REWARD_FINAL_WAVE_STATIONARY_S
                                        if final_wave_ready
                                        else REWARD_STATIONARY_SECONDS
                                    )
                                    if (
                                        self.reward_candidate_since is not None
                                        and now - self.reward_candidate_since >= req_wait
                                        and now - self.last_reward_click_ts
                                        >= REWARD_CLICK_COOLDOWN
                                    ):
                                        self.collect_reward_card(
                                            shm, tcp, rcell[0], rcell[1], now
                                        )
                                else:
                                    self.reward_candidate = rcell
                                    self.reward_candidate_since = now
                            else:
                                self.reward_candidate = None
                                self.reward_candidate_since = None

                    # 1. Execute ready plant action first so sun orbs never starve defense.
                    action = self.choose_action(fr.bgr, row_has_zombie, earliest_col)
                    plant_note = ""
                    if action is not None:
                        plant_name, r, c = action
                        self.plant(shm, tcp, fr.bgr, plant_name, r, c)
                        plant_note = self.state.last_action

                    # 2. Pick up at most 2 nearby sun orbs (col <= 5) via D-pad so we
                    #    never stall 6s chasing falling sky suns on cols 6..9; let fast
                    #    left-stick sweep_sun scoop far-right sky suns whenever present.
                    near_orbs = [o for o in orbs if o[1] <= 5]
                    far_orbs = [o for o in orbs if o[1] > 5]
                    if near_orbs:
                        self.collect_sun_orbs(shm, tcp, near_orbs[:2], now)
                    elif (far_orbs or action is None) and self.mode != "fog":
                        self.sweep_sun(tcp, now)
                    if plant_note and not plant_note.startswith("plant:"):
                        self.state.last_action = f"{plant_note} | {self.state.last_action}"

                    if now - self.state.last_status_ts >= 5.0:
                        self.state.last_status_ts = now
                        self._emit_status(elapsed, mowers, earliest_col, orbs)

                    if not self.execute:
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
            "lily_pads": len(self.lily_pads),
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live 6-Row Pool & Fog Auto-Player for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Calibrated 6-row Pool/Fog profile JSON (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_REF_EMPTY,
        help=f"Clean empty Pool/Fog lawn 1280x720 BGR PNG (default: {DEFAULT_REF_EMPTY})",
    )
    parser.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        help=f"Comma-separated seed slot names (default: {DEFAULT_DECK})",
    )
    parser.add_argument(
        "--mode",
        choices=("pool", "dont_pea", "fog"),
        default="pool",
        help="Strategy mode: pool, dont_pea, or fog (default: pool)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=600.0,
        help="Max run duration in seconds (default: 600)",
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
        default=1,
        choices=(0, 1, 2),
        help="L3 presses at start: 1=1.5x, 2=2.0x (default: 1)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = [part.strip() for part in args.deck.split(",") if part.strip()]
    player = PoolAutoPlayer(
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
