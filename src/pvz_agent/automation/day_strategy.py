from __future__ import annotations

import numpy as np
from pvz_agent.automation.perception import card_ready, cell_diff_fraction
from pvz_agent.automation.rules import (
    EATEN_REDEFENSE_WINDOW_S,
    SUN_AGGRESSIVE_SPEND_THRESHOLD,
    SUN_RESERVE_EMERGENCY,
)


class DayStrategy:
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
            if self.clock() < until:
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
        ts = self.clock() if now is None else now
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
