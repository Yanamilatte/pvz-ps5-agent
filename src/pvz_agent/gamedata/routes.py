"""Campaign route & per-level strategy generator from extracted Replanted data.

Generates deterministic, seed-picker-ready plans for:
- Adventure World 2–5 (``2-1`` .. ``5-10``) respecting progressive plant unlocks
- Cloudy Day (``cloudy-1`` .. ``cloudy-12``) with half-price / 8x-cooldown rules
- R.I.P. Permadeath Adventure (``1-1`` .. ``5-10``) tuned for ``Final Rest`` +
  ``Life Well Lived`` (zero lawnmower activations, single random mower warning)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .catalog import ReplantedCatalog, get_catalog

# Adventure special / conveyor levels that skip normal seed picking.
CONVEYOR_ADVENTURE_LEVELS: frozenset[str] = frozenset({"1-10", "2-10", "3-10", "4-10", "5-10"})
SPECIAL_ADVENTURE_RUNNERS: dict[str, tuple[str, str]] = {
    "1-5": ("special_minigame", "wall_nut_bowling"),
    "2-5": ("special_minigame", "scripts/play_whack.py"),
    "3-5": ("conveyor", "scripts/play_conveyor.py"),
    "4-5": ("special_minigame", "scripts/play_vasebreaker.py"),
    "1-10": ("conveyor", "scripts/play_conveyor.py"),
    "2-10": ("conveyor", "scripts/play_conveyor.py"),
    "3-10": ("conveyor", "scripts/play_conveyor.py"),
    "4-10": ("conveyor", "scripts/play_conveyor.py"),
    "5-5": ("conveyor", "scripts/play_conveyor.py"),
    "5-10": ("boss", "scripts/play_conveyor.py"),
}


def adventure_unlocked_max_seed(world: int, stage: int) -> int:
    """Return the highest Adventure plant ``seed_type`` available when entering ``world-stage``.

    Each world unlocks 8 plants (stages 1..8, skipping stage 5 minigame / stage 9 note):
    - Entering 1-1: only Peashooter (0)
    - Entering 2-1: all 8 Day plants (0..7)
    - Entering 3-1: Day + Night (0..15)
    - Entering 4-1: Day + Night + Pool (0..23)
    - Entering 5-1: Day + Night + Pool + Fog (0..31)
    - Entering 5-10: all 40 Adventure plants (0..39)
    """
    base = (world - 1) * 8
    # Unlocks earned BEFORE entering `stage` within `world`:
    # stage 1 -> +0, 2 -> +1, 3 -> +2, 4 -> +3, 5 -> +4, 6 -> +4 (after minigame),
    # 7 -> +5, 8 -> +6, 9 -> +7, 10 -> +8 (after stage 9 plant unlock; stage 4/9 note handling).
    stage_unlocks = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8}
    earned = base + stage_unlocks.get(stage, 8)
    # 1-1 starts with Peashooter (seed 0) already available.
    if world == 1 and stage == 1:
        return 0
    return min(39, max(0, earned - 1))


def _runner_for_level(short_key: str, terrain: str) -> tuple[str, str]:
    if short_key in SPECIAL_ADVENTURE_RUNNERS:
        return SPECIAL_ADVENTURE_RUNNERS[short_key]
    if terrain in ("pool", "fog"):
        return ("standard", "scripts/play_pool.py")
    return ("standard", "scripts/play_day.py")


def build_level_plan(
    level_key: str,
    *,
    campaign: str = "adventure",
    max_slots: int | None = None,
    unlocked_max_seed: int | None = None,
    catalog: ReplantedCatalog | None = None,
) -> dict[str, Any]:
    """Generate an executable strategy & seed-picker plan for a single level."""
    cat = catalog or get_catalog()
    level = cat.get_level(level_key)
    mode_tag = campaign.strip().lower()

    world, stage = 1, 1
    m = re.match(r"^([1-5])-(\d{1,2})$", level.short_key)
    if m:
        world, stage = int(m.group(1)), int(m.group(2))

    if unlocked_max_seed is None:
        if mode_tag == "adventure" and m:
            unlocked_max_seed = adventure_unlocked_max_seed(world, stage)
        elif mode_tag == "cloudy_day":
            # Cloudy Day unlocks at 5-1 (after 4-10, so seeds 0..31 guaranteed; up to 39 post-Adventure).
            unlocked_max_seed = 39
        else:
            # R.I.P. unlocks after Adventure (40 Adventure plants + optional 8 shop upgrades).
            unlocked_max_seed = 47

    if max_slots is None:
        if mode_tag == "adventure" and m:
            # Conservative slot progression: 6 slots in W1, 7 in W2, 8 in W3-W5.
            max_slots = 6 if world == 1 else (7 if world == 2 else 8)
        else:
            max_slots = 8

    # R.I.P. mode prioritizes zero-mower safety (Life Well Lived): bias toward extra instants.
    analysis = cat.analyze_level(
        level.short_key,
        max_slots=max_slots,
        unlocked_max_seed=unlocked_max_seed,
    )
    deck = list(analysis.recommended_deck)
    counters = dict(analysis.counter_reasons)
    warnings = list(analysis.warnings)

    if mode_tag == "rip":
        # Guarantee at least two emergency instants if slots & unlocks allow.
        instants = ("squash", "cherry_bomb", "jalapeno", "doom_shroom")
        present = [p for p in deck if p in instants]
        for inst in instants:
            if len(present) >= 2:
                break
            spec = cat.get_plant(inst)
            if spec.seed_type <= unlocked_max_seed and inst not in deck:
                if len(deck) < max_slots:
                    deck.append(inst)
                else:
                    # Replace last non-required filler slot.
                    for idx in range(len(deck) - 1, -1, -1):
                        if deck[idx] not in analysis.required_plants:
                            deck[idx] = inst
                            break
                counters[inst] = "R.I.P. zero-mower safety reserve (Life Well Lived)"
                present.append(inst)
        warnings.append(
            "R.I.P. permadeath: only 1 random lawnmower spawns; any mower kill voids Life Well Lived."
        )

    exec_mode, runner = _runner_for_level(level.short_key, level.terrain)
    if level.is_cloudy_day:
        exec_mode = "cloudy_day"
        runner = "scripts/play_pool.py" if level.terrain in ("pool", "fog") else "scripts/play_day.py"

    # Recompute chooser coordinates for final deck.
    targets = [
        list(cat.chooser_cell(pid))
        for pid in deck
        if cat.get_plant(pid).chooser_cell is not None
    ]
    targets_arg = ";".join(f"{r},{c}" for r, c in targets)

    # Risk-calibrated Turbo recommendation (1.5x/2.0x; never blocks trophies).
    high_risk_zombies = {"zomboni", "jack_in_the_box", "gargantuar", "giga_gargantuar", "pogo", "digger"}
    has_high_risk = bool(set(level.zombie_ids) & high_risk_zombies)
    turbo_steps = 1 if (mode_tag == "rip" and has_high_risk) else 2

    plan: dict[str, Any] = {
        "campaign": mode_tag,
        "level_key": level.short_key,
        "unity_name": level.unity_name,
        "terrain": level.terrain,
        "rows": level.rows,
        "waves": level.waves,
        "initial_sun": level.initial_sun,
        "execution_mode": exec_mode,
        "runner": runner,
        "background_template": level.terrain,
        "zombies": list(level.zombie_ids),
        "max_slots": max_slots,
        "unlocked_max_seed": unlocked_max_seed,
        "turbo_steps": turbo_steps,
        "deck": deck if exec_mode not in ("conveyor", "boss", "special_minigame") else [],
        "chooser_targets": targets if exec_mode not in ("conveyor", "boss", "special_minigame") else [],
        "seed_picker_targets": targets_arg if exec_mode not in ("conveyor", "boss", "special_minigame") else "",
        "counter_reasons": counters,
        "warnings": warnings,
    }
    if level.is_cloudy_day:
        plan["cloudy_day_deck_costs"] = {
            pid: {
                "normal_sun": cat.get_plant(pid).sun_cost,
                "cloudy_sun": cat.get_plant(pid).cloudy_cost,
                "cloudy_cd_2x_s": cat.get_plant(pid).refresh_seconds(turbo=2.0, cloudy=True),
            }
            for pid in deck
        }
    return plan


def generate_campaign_routes(root: Path | str | None = None) -> dict[str, Any]:
    """Build complete structured route plans for World 2–5, Cloudy Day (1–12), and R.I.P. (1-1..5-10)."""
    cat = get_catalog(root)

    adventure_w2_w5 = [
        build_level_plan(f"{w}-{s}", campaign="adventure", catalog=cat)
        for w in range(2, 6)
        for s in range(1, 11)
    ]
    cloudy_day = [
        build_level_plan(f"cloudy-{i}", campaign="cloudy_day", catalog=cat)
        for i in range(1, 13)
    ]
    rip_adventure = [
        build_level_plan(f"{w}-{s}", campaign="rip", catalog=cat)
        for w in range(1, 6)
        for s in range(1, 11)
    ]

    return {
        "game_version": "v1.4.1461.0",
        "counts": {
            "adventure_w2_w5": len(adventure_w2_w5),
            "cloudy_day": len(cloudy_day),
            "rip_adventure": len(rip_adventure),
        },
        "campaigns": {
            "adventure_w2_w5": adventure_w2_w5,
            "cloudy_day": cloudy_day,
            "rip_adventure": rip_adventure,
        },
    }
