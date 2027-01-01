from __future__ import annotations

import numpy as np
import time
from pvz_agent.automation.perception import (
    PLANT_VERIFY_DIFF_RISE,
    SUN_MAX_VALUE,
    SUN_SWEEP_FALLBACK_INTERVAL,
    card_ready,
    cell_diff_fraction,
    detect_cursor,
    detect_selected_slot,
    read_sun,
)
from pvz_agent.automation.rules import (
    SUN_ORB_PHANTOM_COOLDOWN_S,
    SUN_ORB_PHANTOM_MAX_VISITS,
)
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.transport.tcp_client import TcpClient


# Left-stick sweep pattern for collecting falling sun & coins across the lawn.
SWEEP_PATTERN: tuple[tuple[int, int, int], ...] = (
    (22000, -10000, 200),
    (22000, 12000, 200),
    (-22000, 12000, 200),
    (-22000, -10000, 200),
)


class LawnActions:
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
                self.state.orb_last_visit_ts.pop(cell, None)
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
                self.state.orb_last_visit_ts[(r, c)] = now
                time.sleep(0.04)
            else:
                break
        if collected > 0:
            self.state.last_sweep_ts = now
            self.state.last_action = f"collect_sun:{active_orbs}"
        return collected

    def sweep_sun(
        self,
        tcp: TcpClient,
        now: float,
        *,
        shm: ShmReader | None = None,
    ) -> None:
        """Lightweight fallback left-stick sweep when no sun orbs are collected."""
        if not self.execute:
            return
        if now - self.state.last_sweep_ts < SUN_SWEEP_FALLBACK_INTERVAL:
            return
        if shm is not None:
            fr = self._read_fresh(shm, timeout=0.5)
            if fr is None or not self._input_allowed(fr):
                return
        # Execute two short legs per cycle so we sweep efficiently without stalling defense.
        # Only update last_sweep_ts once at least one sweep leg actually executes so an
        # expired observation never puts fallback sweeping on cooldown.
        swept = False
        for _ in range(2):
            lx, ly, dur = SWEEP_PATTERN[self.state.sweep_idx % len(SWEEP_PATTERN)]
            tcp.sweep_stick(lx, ly, duration_ms=dur)
            self.state.sweep_idx += 1
            swept = True
            time.sleep(0.03)
        if swept:
            self.state.last_sweep_ts = now
            self.state.last_action = "sweep_sun_fallback"

    def select_slot(self, shm: ShmReader, tcp: TcpClient, target_slot: int) -> bool:
        """Cycle L1/R1 until ``detect_selected_slot(img, hud_cal) == target_slot`` (max 8 attempts)."""
        n = self.hud_cal.slot_count
        btn = "r1"
        for _ in range(8):
            fr = self._read_fresh(shm, timeout=1.0)
            if fr is None:
                return False
            if not self._input_allowed(fr):
                return False
            cur = detect_selected_slot(fr.bgr, self.hud_cal)
            if cur == target_slot:
                return True
            if not self.execute:
                return False
            # A transient missing highlight must not reverse an L1 traversal.
            if cur is not None:
                right_steps = (target_slot - cur) % n
                left_steps = (cur - target_slot) % n
                btn = "r1" if right_steps <= left_steps else "l1"
            tcp.pulse([btn], hold_ms=40, after_ms=125)
        fr = self._read_fresh(shm, timeout=0.5)
        return fr is not None and detect_selected_slot(fr.bgr, self.hud_cal) == target_slot

    def move_cursor(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        target_row: int,
        target_col: int,
    ) -> bool:
        """Move yellow ``[ ]`` grid cursor via D-pad (verify each step)."""
        woke_attempts = 0
        prev_cur: tuple[int, int] | None = None
        prev_delta: tuple[int, int] | None = None
        same_cur_count = 0
        step_cap = 3
        for _ in range(14):
            fr = self._read_fresh(shm, timeout=1.0)
            if fr is None:
                return False
            if not self._input_allowed(fr):
                print(f'{{"event":"move_dbg","reason":"anchor_rmse","target":[{target_row},{target_col}]}}', flush=True)
                return False
            cur = detect_cursor(fr.bgr, self.lawn, self.centers)
            if cur == (target_row, target_col):
                return True
            if not self.execute:
                return False
            if cur is None:
                woke_attempts += 1
                if woke_attempts > 5:
                    print(f'{{"event":"move_dbg","reason":"cur_none","target":[{target_row},{target_col}]}}', flush=True)
                    return False
                # Pull left/up first in case the cursor drifted off the right/bottom
                # lawn edge (e.g. col 10 bush margin on Pool), where dpad_right traps it!
                wake_btn = "dpad_left" if woke_attempts <= 3 else "dpad_up"
                tcp.pulse([wake_btn], hold_ms=45, after_ms=80)
                continue
            r, c = cur
            dr = target_row - r
            dc = target_col - c
            if cur == prev_cur:
                same_cur_count += 1
            else:
                same_cur_count = 0
            overshot = prev_delta is not None and (
                (dr != 0 and prev_delta[0] != 0 and (dr > 0) != (prev_delta[0] > 0))
                or (dc != 0 and prev_delta[1] != 0 and (dc > 0) != (prev_delta[1] > 0))
            )
            if same_cur_count >= 2 or overshot:
                step_cap = 1
            prev_cur = cur
            prev_delta = (dr, dc)
            if abs(dr) >= abs(dc) and dr != 0:
                btn = "dpad_down" if dr > 0 else "dpad_up"
                steps = min(step_cap, abs(dr))
            else:
                btn = "dpad_right" if dc > 0 else "dpad_left"
                steps = min(step_cap, abs(dc))
            for _ in range(steps):
                tcp.pulse([btn], hold_ms=35, after_ms=65)
        fr = self._read_fresh(shm, timeout=0.5)
        final_cur = (
            detect_cursor(fr.bgr, self.lawn, self.centers) if fr is not None else None
        )
        if final_cur == (target_row, target_col):
            return True
        cur_json = f"[{final_cur[0]},{final_cur[1]}]" if final_cur is not None else "null"
        print(
            f'{{"event":"move_dbg","reason":"max_iters","cur":{cur_json},"target":[{target_row},{target_col}]}}',
            flush=True,
        )
        return False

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
            self.state.blocked_cells[(row, col)] = time.monotonic() + 8.0
            self.state.last_action = f"move_fail:{plant_name}@({row},{col})"
            return False

        pre_fr = self._read_fresh(shm, timeout=0.8)
        cancel_reason: str | None = None
        if pre_fr is None:
            cancel_reason = "timeout"
        elif not self._input_allowed(pre_fr):
            cancel_reason = "anchor"
        elif detect_selected_slot(pre_fr.bgr, self.hud_cal) != slot:
            cancel_reason = "slot"
        elif detect_cursor(pre_fr.bgr, self.lawn, self.centers) != (row, col):
            cancel_reason = "cursor"
        elif not card_ready(pre_fr.bgr, self.hud_cal, slot):
            cancel_reason = "not_ready"

        if cancel_reason is not None:
            if cancel_reason in ("cursor", "not_ready"):
                self.state.blocked_cells[(row, col)] = time.monotonic() + 4.0
            self.state.last_action = f"plant_cancelled:{cancel_reason}:{plant_name}@({row},{col})"
            return False
        pre_img = pre_fr.bgr
        pre_seq = pre_fr.seq
        pre_sun: int | None = None
        pre_diff = cell_diff_fraction(
            pre_img, self.ref_empty, self.lawn, self.centers, row, col
        )

        verified = False
        post_sun_val: int | None = None
        # Retry observation, never the irreversible input.
        tcp.pulse(["cross"], hold_ms=60, after_ms=110)
        for _ in range(2):
            time.sleep(0.03)
            post_fr = self._read_fresh(shm, min_seq=pre_seq + 1, timeout=1.0)
            if post_fr is None or not self._input_allowed(post_fr):
                self.state.last_sun_ocr_ts = 0.0
                self.state.last_action = "plant_feedback_lost"
                return False
            pre_seq = post_fr.seq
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
        self._record_plant(plant_name, row, col, now)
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

    def _record_plant(self, name, row, col, now):
        self.state.planted[(row, col)] = name
        self.state.planted_at[(row, col)] = now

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
