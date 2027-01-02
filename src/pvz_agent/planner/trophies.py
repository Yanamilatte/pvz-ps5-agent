"""Complete 38-trophy dependency DAG for Plants vs. Zombies: Replanted.

Tier names (T0-T5), canonical trophy names, grades and prerequisites follow
``docs/PLAN.md``.  All trophy ids are snake_case and stable for persistence.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TIER_ORDER: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4", "T5")
TIER_INDEX: Mapping[str, int] = {tier: index for index, tier in enumerate(TIER_ORDER)}


class DAGError(ValueError):
    """The trophy dependency graph is invalid (unknown node, cycle, ...)."""


@dataclass(frozen=True)
class Trophy:
    id: str
    name: str
    tier: str
    grade: str
    description: str
    depends_on: tuple[str, ...] = ()
    profiles: tuple[str, ...] = ()
    card_preset: str | None = None

    @property
    def tier_index(self) -> int:
        return TIER_INDEX[self.tier]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "tier": self.tier,
            "grade": self.grade,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "profiles": list(self.profiles),
            "card_preset": self.card_preset,
        }


def _slug(value: str) -> str:
    """Normalize a trophy id/name for forgiving lookups."""
    cleaned = value.lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")


_RAW_TROPHIES: tuple[Trophy, ...] = (
    # ----- Tier 0: UI easter eggs (available from Level 1) ------------
    Trophy(
        "life_half_empty",
        "Life Half Empty",
        "T0",
        "bronze",
        "Pause menu retro glasses: enable Retro Zombie skin (available from Level 1).",
        profiles=("t0_retro_zombies", "t0_easter_eggs"),
    ),
    Trophy(
        "life_half_full",
        "Life Half Full",
        "T0",
        "bronze",
        "Pause menu retro glasses: enable Crab Head Zombie skin (available from Level 1).",
        profiles=("t0_crab_head", "t0_easter_eggs"),
    ),
    # ----- Tier 1: low-pressure single-level and idle macros -----------
    Trophy(
        "spudow",
        "SPUDOW!",
        "T1",
        "bronze",
        "Level 1-1: kill the first zombie with a Potato Mine.",
        profiles=("t1_spudow", "t1_single_level"),
        card_preset="spudow",
    ),
    Trophy(
        "last_mown_standing",
        "Last Mown Standing",
        "T1",
        "bronze",
        "Level 1-1: let the lawn mower kill the last zombie.",
        profiles=("t1_last_mown_standing", "t1_single_level"),
        card_preset="last_mown_standing",
    ),
    Trophy(
        "pyromaniac",
        "Pyromaniac",
        "T1",
        "bronze",
        "Level 1-1: clear the level using only explosive plants.",
        profiles=("t1_pyromaniac", "t1_single_level"),
        card_preset="pyromaniac",
    ),
    Trophy(
        "good_morning",
        "Good Morning",
        "T1",
        "bronze",
        "Level 1-1: clear a day level using only mushrooms and Coffee Bean.",
        profiles=("t1_good_morning", "t1_single_level"),
        card_preset="good_morning",
    ),
    Trophy(
        "penny_pincher",
        "Penny Pincher",
        "T1",
        "bronze",
        "Collect 30 Silver/Gold coins in a row in one level (Diamonds excluded).",
        profiles=("t1_penny_pincher", "t1_money_farm"),
        card_preset="penny_pincher",
    ),
    Trophy(
        "sunny_days",
        "Sunny Days",
        "T1",
        "bronze",
        "Hoard 8,000 sun in a single level.",
        profiles=("t1_sunny_days",),
        card_preset="sunny_days",
    ),
    Trophy(
        "morticulturalist",
        "Morticulturalist",
        "T1",
        "silver",
        "Collect all 49 plants (40 adventure + 9 shop plants for $98,000).",
        depends_on=("home_lawn_security",),
        profiles=("t1_money_farm",),
    ),
    Trophy(
        "towering_wisdom",
        "Towering Wisdom",
        "T1",
        "bronze",
        "Grow the Tree of Wisdom to 100 feet (buy tree food and feed it).",
        profiles=("t1_towering_wisdom",),
    ),
    # ----- Tier 2: standard grid tower defence -------------------------
    Trophy(
        "home_lawn_security",
        "Home Lawn Security",
        "T2",
        "silver",
        "Complete Adventure mode (50 levels including 5-10 Dr. Zomboss).",
    ),
    Trophy(
        "second_life",
        "Second Life",
        "T2",
        "gold",
        "Complete Adventure+ (auto-adapt to Crazy Dave's 3 locked cards).",
        depends_on=("home_lawn_security",),
    ),
    Trophy(
        "cryptozombologist",
        "Cryptozombologist",
        "T2",
        "silver",
        "Discover the Yeti Zombie in Adventure+ 4-10 (grants immediately on spawn).",
        depends_on=("home_lawn_security",),
    ),
    Trophy(
        "ask_me_about_mustache_mode",
        "Ask Me About Mustache Mode",
        "T2",
        "bronze",
        "Enable Mustache Mode on an active board (unlocks at Adventure 5-2 / post-Adventure).",
        depends_on=("home_lawn_security",),
        profiles=("t0_mustache_mode", "t0_easter_eggs"),
    ),
    Trophy(
        "dont_pea_in_the_pool",
        "Don't Pea In The Pool",
        "T2",
        "bronze",
        "Clear a daytime pool level without any peashooter-family plants.",
        card_preset="dont_pea_in_the_pool",
    ),
    Trophy(
        "no_fungus_among_us",
        "No Fungus Among Us",
        "T2",
        "silver",
        "Clear a night level without any mushroom-family plants.",
        card_preset="no_fungus_among_us",
    ),
    Trophy(
        "grounded",
        "Grounded",
        "T2",
        "silver",
        "Clear a roof level without any lobbed/catapult plants.",
        card_preset="grounded",
    ),
    Trophy(
        "explodonator",
        "Explodonator",
        "T2",
        "bronze",
        "Kill 10 zombies with a single Cherry Bomb.",
    ),
    Trophy(
        "disco_is_undead",
        "Disco is Undead",
        "T2",
        "bronze",
        "Hypnotize a Dancing Zombie.",
    ),
    Trophy(
        "sol_invictus",
        "Sol Invictus",
        "T2",
        "bronze",
        "Finish Last Stand with at least 2,000 sun remaining (money printer).",
        profiles=("t1_money_farm",),
        card_preset="sol_invictus",
    ),
    Trophy(
        "cloud_cover",
        "Cloud Cover",
        "T2",
        "bronze",
        "Complete all 12 Cloudy Day levels (weather ROI + half-price window).",
    ),
    # ----- Tier 3: minigames, puzzles and timed challenges -------------
    Trophy(
        "roll_some_heads",
        "Roll Some Heads",
        "T3",
        "silver",
        "Wall-nut Bowling: one Wall-nut hits at least 5 zombies.",
    ),
    Trophy(
        "wall_not_attack",
        "Wall-Not Attack",
        "T3",
        "bronze",
        "Clear ZomBotany without Wall-nut, Tall-nut or Pumpkin.",
        card_preset="wall_not_attack",
    ),
    Trophy(
        "sproing_sproing",
        "Sproing! Sproing!",
        "T3",
        "bronze",
        "Clear Pogo Party without Tall-nut or Magnet-shroom.",
        card_preset="sproing_sproing",
    ),
    Trophy(
        "shooting_star",
        "Shooting Star",
        "T3",
        "silver",
        "Clear Seeing Stars before the first flag zombie arrives.",
    ),
    Trophy(
        "beyond_the_grave",
        "Beyond The Grave",
        "T3",
        "gold",
        "Complete all 20 minigames.",
        depends_on=(
            "home_lawn_security",
            "roll_some_heads",
            "wall_not_attack",
            "sproing_sproing",
            "shooting_star",
            "popcorn_party",
        ),
    ),
    Trophy(
        "i_win",
        "I, Win",
        "T3",
        "bronze",
        "Complete all 9 I, Zombie puzzles.",
    ),
    Trophy(
        "smashing",
        "Smashing!",
        "T3",
        "bronze",
        "Complete all 9 Vasebreaker puzzles.",
    ),
    Trophy(
        "popcorn_party",
        "Popcorn Party",
        "T3",
        "bronze",
        "Kill 2 Gargantuars with Cob Cannons in one level.",
    ),
    Trophy(
        "nobel_peas_prize",
        "Nobel Peas Prize",
        "T3",
        "gold",
        "Earn the Golden Sunflower (adventure + 20 minigames + 18 puzzles + 10 survival; excludes Endless/Cloudy/R.I.P.).",
        depends_on=(
            "home_lawn_security",
            "beyond_the_grave",
            "i_win",
            "smashing",
        ),
    ),
    # ----- Tier 4: endless solvers and Zen Garden idle -----------------
    Trophy(
        "immortal",
        "Immortal",
        "T4",
        "silver",
        "Survive 20 flags (10 two-flag rounds) in Survival Endless.",
        depends_on=("home_lawn_security",),
    ),
    Trophy(
        "alive_and_planting",
        "Alive and Planting",
        "T4",
        "silver",
        "Reach 40 flags in Survival Endless (jitter-tolerant build).",
        depends_on=("immortal",),
    ),
    Trophy(
        "better_off_dead",
        "Better Off Dead",
        "T4",
        "bronze",
        "Win 10 consecutive I, Zombie Endless matches.",
        depends_on=("i_win",),
    ),
    Trophy(
        "china_shop",
        "China Shop",
        "T4",
        "bronze",
        "Win 15 consecutive Vasebreaker Endless matches.",
        depends_on=("smashing",),
    ),
    Trophy(
        "enlightened",
        "Enlightened",
        "T4",
        "bronze",
        "Collect all 38 distinct Zen Garden plant species (excluding Flower Pot & Marigold; historical flags allow selling immediately).",
        depends_on=("alive_and_planting", "sol_invictus"),
        profiles=("t1_zen_garden",),
    ),
    # ----- Tier 5: R.I.P. and platinum --------------------------------
    Trophy(
        "final_rest",
        "Final Rest",
        "T5",
        "silver",
        "Complete all 50 levels of R.I.P. mode.",
        depends_on=("home_lawn_security",),
    ),
    Trophy(
        "life_well_lived",
        "Life Well Lived",
        "T5",
        "gold",
        "Complete R.I.P. 50 levels without losing a single lawn mower.",
        depends_on=("final_rest",),
    ),
    Trophy(
        "the_complete_zombie",
        "The Complete Zombie",
        "T5",
        "platinum",
        "Unlock all 37 other trophies to earn the platinum.",
    ),
)


def _with_platinum_dependency(trophies: tuple[Trophy, ...]) -> tuple[Trophy, ...]:
    """Make the platinum depend on every other trophy in the catalog."""
    result: list[Trophy] = []
    for trophy in trophies:
        if trophy.id == "the_complete_zombie":
            deps = tuple(t.id for t in trophies if t.id != trophy.id)
            trophy = Trophy(
                id=trophy.id,
                name=trophy.name,
                tier=trophy.tier,
                grade=trophy.grade,
                description=trophy.description,
                depends_on=deps,
                profiles=trophy.profiles,
                card_preset=trophy.card_preset,
            )
        result.append(trophy)
    return tuple(result)


TROPHY_ORDER: tuple[str, ...] = tuple(t.id for t in _RAW_TROPHIES)
TROPHIES: dict[str, Trophy] = {
    trophy.id: trophy for trophy in _with_platinum_dependency(_RAW_TROPHIES)
}
TROPHY_LIST: tuple[Trophy, ...] = tuple(TROPHIES[tid] for tid in TROPHY_ORDER)
ALL_TROPHIES = TROPHY_LIST

_ALIASES: dict[str, str] = {}
for _trophy in TROPHIES.values():
    _ALIASES[_slug(_trophy.id)] = _trophy.id
    _ALIASES[_slug(_trophy.name)] = _trophy.id


def resolve_trophy_id(key: str) -> str:
    """Resolve a trophy id, canonical name or loose spelling to its id."""
    if not isinstance(key, str) or not key.strip():
        raise KeyError(f"unknown trophy: {key!r}")
    if key in TROPHIES:
        return key
    resolved = _ALIASES.get(_slug(key))
    if resolved is None:
        raise KeyError(f"unknown trophy: {key!r}")
    return resolved


def get_trophy(key: str) -> Trophy:
    """Return the Trophy for an id or canonical name."""
    return TROPHIES[resolve_trophy_id(key)]


def tier_counts() -> dict[str, int]:
    counts = {tier: 0 for tier in TIER_ORDER}
    for trophy in TROPHIES.values():
        counts[trophy.tier] += 1
    return counts


def validate_dag(trophies: Mapping[str, Trophy] | None = None) -> bool:
    """Validate ids, dependencies, tier names and acyclicity."""
    nodes = TROPHIES if trophies is None else trophies
    if not nodes:
        raise DAGError("empty trophy graph")
    for trophy in nodes.values():
        if trophy.tier not in TIER_INDEX:
            raise DAGError(f"{trophy.id}: unknown tier {trophy.tier!r}")
        if trophy.id in trophy.depends_on:
            raise DAGError(f"{trophy.id}: depends on itself")
        for dep in trophy.depends_on:
            if dep not in nodes:
                raise DAGError(f"{trophy.id}: unknown dependency {dep!r}")
    # Kahn's algorithm; a leftover node means there is a cycle.
    indegree = {tid: 0 for tid in nodes}
    children: dict[str, list[str]] = {tid: [] for tid in nodes}
    for trophy in nodes.values():
        indegree[trophy.id] = len(set(trophy.depends_on))
        for dep in set(trophy.depends_on):
            children[dep].append(trophy.id)
    ready = [tid for tid, degree in indegree.items() if degree == 0]
    visited = 0
    while ready:
        current = ready.pop()
        visited += 1
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != len(nodes):
        cyclic = sorted(tid for tid, degree in indegree.items() if degree > 0)
        raise DAGError(f"dependency cycle involving: {', '.join(cyclic)}")
    return True


def topological_order(trophies: Mapping[str, Trophy] | None = None) -> list[str]:
    """Return a stable topological order (tier first, then catalog order)."""
    nodes = TROPHIES if trophies is None else trophies
    validate_dag(nodes)
    order_index = {tid: index for index, tid in enumerate(nodes)}
    remaining = set(nodes)
    done: set[str] = set()
    ordered: list[str] = []
    while remaining:
        ready = [
            tid
            for tid in remaining
            if all(dep in done for dep in nodes[tid].depends_on)
        ]
        if not ready:
            raise DAGError("dependency cycle detected")
        ready.sort(key=lambda tid: (nodes[tid].tier_index, order_index[tid]))
        chosen = ready[0]
        ordered.append(chosen)
        done.add(chosen)
        remaining.remove(chosen)
    return ordered


def _completed_ids(completed: Iterable[str]) -> set[str]:
    return {resolve_trophy_id(item) for item in completed}


def next_available(completed: Iterable[str] = ()) -> list[Trophy]:
    """Return uncompleted trophies whose prerequisites are all completed."""
    done = _completed_ids(completed)
    order_index = {tid: index for index, tid in enumerate(TROPHY_ORDER)}
    available = [
        trophy
        for trophy in TROPHIES.values()
        if trophy.id not in done
        and all(dep in done for dep in trophy.depends_on)
    ]
    available.sort(key=lambda t: (t.tier_index, order_index[t.id]))
    return available


# Fail fast at import time if the hand-maintained graph is ever broken.
validate_dag()


__all__ = [
    "DAGError",
    "TIER_INDEX",
    "TIER_ORDER",
    "TROPHIES",
    "TROPHY_LIST",
    "ALL_TROPHIES",
    "TROPHY_ORDER",
    "Trophy",
    "get_trophy",
    "next_available",
    "resolve_trophy_id",
    "tier_counts",
    "topological_order",
    "validate_dag",
]
