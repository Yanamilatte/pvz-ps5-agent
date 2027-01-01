from __future__ import annotations

import numpy as np
from pvz_agent.planner.cards import PEA_PLANTS, normalize_plant_name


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

class PoolStrategy:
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
        if self.state.blocked_cells.get((row, col), 0.0) > self.clock():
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

    def _emergency_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
    ) -> tuple[str, int, int] | None:
        """Emergency cherry_bomb / jalapeno / squash / tangle_kelp if zombie reaches col <= 3,
        plus proactive land-row jalapeno (col <= 5, or col <= 6 when sun >= 200) to clear
        Zombonis and melt ice trails."""
        threat_rows = sorted(
            (r for r, has in row_has_zombie.items() if has and earliest_col[r] is not None),
            key=lambda r: earliest_col[r] or 99,
        )
        urgent = [r for r in threat_rows if (earliest_col[r] or 99) <= 3]
        jalapeno_max_col = 6 if self.state.last_sun >= 200 else 5
        jalapeno_land_rows = [
            r
            for r in threat_rows
            if r in self.land_rows and (earliest_col[r] or 99) <= jalapeno_max_col
        ]
        if not urgent and not jalapeno_land_rows:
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

        # 3. Jalapeno (125 sun) clears the entire row & melts any ice trail.
        #    Prefer un-iced backline cols (3, 2, 4, 1, 5) then fall back to any empty col.
        jalapeno_cols = (3, 2, 4, 1, 5) + tuple(range(6, self.lawn.cols + 1))
        if self._is_ready(frame, "jalapeno"):
            for r in urgent:
                for c in jalapeno_cols:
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

        # 6. Proactive Jalapeno on threatened land rows (col <= 5, or col <= 6 when
        #    sun >= 200) to stop Zombonis and melt ice trails before they crush backlines.
        if jalapeno_land_rows and self._is_ready(frame, "jalapeno"):
            for r in jalapeno_land_rows:
                for c in jalapeno_cols:
                    act = self._plan_cell(frame, "jalapeno", r, c)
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
                if r in self.land_rows and len(sunflowers) < 4 and ec >= 8:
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
