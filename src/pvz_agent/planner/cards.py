"""Plant catalog and ban-constrained seed-slot strategy generator.

All plant names are snake_case.  Seed slots are 1-based: the first pick is
slot 1, matching ``GridServo.select_slot(slot)`` and ``plant(slot, row, col)``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Plant:
    name: str
    cost: int
    categories: tuple[str, ...]

    def has(self, category: str) -> bool:
        return category in self.categories


def _plant(name: str, cost: int, *categories: str) -> Plant:
    return Plant(name=name, cost=cost, categories=tuple(categories))


# The 49 classic plants (40 adventure + 9 shop), snake_case.
_PLANT_LIST: tuple[Plant, ...] = (
    _plant("peashooter", 100, "pea", "shooter"),
    _plant("sunflower", 50, "sun", "economy"),
    _plant("cherry_bomb", 150, "explosive", "instant"),
    _plant("wall_nut", 50, "nut", "defense"),
    _plant("potato_mine", 25, "explosive", "mine", "instant"),
    _plant("snow_pea", 175, "pea", "shooter", "ice"),
    _plant("chomper", 150, "chomper", "defense"),
    _plant("repeater", 200, "pea", "shooter"),
    _plant("puff_shroom", 0, "mushroom", "shooter"),
    _plant("sun_shroom", 25, "mushroom", "sun", "economy"),
    _plant("fume_shroom", 75, "mushroom", "shooter"),
    _plant("grave_buster", 75, "mushroom", "instant", "support"),
    _plant("hypno_shroom", 75, "mushroom", "instant", "support"),
    _plant("scaredy_shroom", 25, "mushroom", "shooter"),
    _plant("ice_shroom", 75, "mushroom", "instant", "ice"),
    _plant("doom_shroom", 125, "mushroom", "explosive", "instant"),
    _plant("lily_pad", 25, "pool", "support"),
    _plant("squash", 50, "instant", "defense"),
    _plant("threepeater", 325, "pea", "shooter"),
    _plant("tangle_kelp", 25, "pool", "instant", "defense"),
    _plant("jalapeno", 125, "explosive", "instant", "fire"),
    _plant("spikeweed", 100, "spike", "defense"),
    _plant("torchwood", 175, "fire", "support"),
    _plant("tall_nut", 125, "nut", "defense"),
    _plant("sea_shroom", 0, "mushroom", "pool", "shooter"),
    _plant("plantern", 25, "support"),
    _plant("cactus", 125, "shooter"),
    _plant("blover", 100, "instant", "support"),
    _plant("split_pea", 125, "pea", "shooter"),
    _plant("starfruit", 125, "shooter"),
    _plant("pumpkin", 125, "nut", "defense"),
    _plant("magnet_shroom", 100, "mushroom", "magnet", "support"),
    _plant("cabbage_pult", 100, "lobbed", "shooter"),
    _plant("flower_pot", 25, "roof", "support"),
    _plant("kernel_pult", 100, "lobbed", "shooter"),
    _plant("coffee_bean", 75, "mushroom", "support"),
    _plant("garlic", 50, "defense"),
    _plant("umbrella_leaf", 100, "defense", "support"),
    _plant("marigold", 50, "coin", "economy"),
    _plant("melon_pult", 300, "lobbed", "shooter"),
    _plant("gatling_pea", 250, "pea", "shooter"),
    _plant("twin_sunflower", 150, "sun", "economy"),
    _plant("gloom_shroom", 150, "mushroom", "shooter"),
    _plant("cattail", 225, "pool", "shooter"),
    _plant("winter_melon", 200, "lobbed", "shooter", "ice"),
    _plant("gold_magnet", 50, "magnet", "coin", "economy"),
    _plant("spikerock", 125, "spike", "defense"),
    _plant("cob_cannon", 500, "cannon"),
    _plant("imitater", 0, "support"),
)

PLANTS: dict[str, Plant] = {plant.name: plant for plant in _PLANT_LIST}
PLANT_NAMES: tuple[str, ...] = tuple(PLANTS)
ALL_CATEGORIES: frozenset[str] = frozenset(
    category for plant in PLANTS.values() for category in plant.categories
)

EXPLOSIVE_PLANTS: frozenset[str] = frozenset(
    name for name, plant in PLANTS.items() if plant.has("explosive")
)
MUSHROOM_PLANTS: frozenset[str] = frozenset(
    name for name, plant in PLANTS.items() if plant.has("mushroom")
)
PEA_PLANTS: frozenset[str] = frozenset(
    name for name, plant in PLANTS.items() if plant.has("pea")
)
LOBBED_PLANTS: frozenset[str] = frozenset(
    name for name, plant in PLANTS.items() if plant.has("lobbed")
)
NUT_PLANTS: frozenset[str] = frozenset(
    name for name, plant in PLANTS.items() if plant.has("nut")
)

DEFAULT_PREFERENCE: tuple[str, ...] = (
    "sunflower",
    "twin_sunflower",
    "sun_shroom",
    "peashooter",
    "snow_pea",
    "repeater",
    "kernel_pult",
    "cabbage_pult",
    "melon_pult",
    "winter_melon",
    "gloom_shroom",
    "fume_shroom",
    "starfruit",
    "threepeater",
    "wall_nut",
    "tall_nut",
    "pumpkin",
    "garlic",
    "potato_mine",
    "squash",
    "ice_shroom",
    "cherry_bomb",
    "jalapeno",
    "blover",
    "magnet_shroom",
    "gold_magnet",
    "marigold",
    "coffee_bean",
    "flower_pot",
    "lily_pad",
    "spikeweed",
    "spikerock",
    "chomper",
    "cactus",
    "split_pea",
    "torchwood",
    "umbrella_leaf",
    "plantern",
    "hypno_shroom",
    "scaredy_shroom",
    "grave_buster",
    "sea_shroom",
    "tangle_kelp",
    "cattail",
    "gatling_pea",
    "doom_shroom",
    "imitater",
    "cob_cannon",
    "puff_shroom",
)


def normalize_plant_name(name: str) -> str:
    """Normalize free-form plant names to snake_case."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"invalid plant name: {name!r}")
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "_", cleaned)).strip("_")


def _normalize_names(names: Sequence[str] | None, *, what: str, allow_unknown: bool = False) -> tuple[str, ...]:
    if names is None:
        return ()
    if isinstance(names, str):
        names = [names]
    result: list[str] = []
    for raw in names:
        name = normalize_plant_name(raw)
        if not allow_unknown and name not in PLANTS:
            raise ValueError(f"unknown plant in {what}: {raw!r} (normalized {name!r})")
        if name not in result:
            result.append(name)
    return tuple(result)


def _normalize_categories(categories: Sequence[str] | None, *, what: str) -> tuple[str, ...]:
    if categories is None:
        return ()
    if isinstance(categories, str):
        categories = [categories]
    result: list[str] = []
    for raw in categories:
        category = normalize_plant_name(raw)
        if category not in ALL_CATEGORIES:
            raise ValueError(f"unknown plant category in {what}: {raw!r}")
        if category not in result:
            result.append(category)
    return tuple(result)


@dataclass(frozen=True)
class CardConstraints:
    """Constraints applied when choosing seed slots.

    - ``banned_plants``: exact snake_case plant names that may not be used.
    - ``banned_categories``: any plant carrying one of these tags is banned.
    - ``allowed_plants``: if non-empty, a whitelist of permitted plants.
    - ``only_categories``: if non-empty, a plant must carry at least one tag.
    - ``required_plants``: plants that must be included (raise if impossible).
    - ``preferred_plants``: ordering hints (subject to bans/budget/slots).
    """

    banned_plants: tuple[str, ...] = ()
    banned_categories: tuple[str, ...] = ()
    allowed_plants: tuple[str, ...] = ()
    only_categories: tuple[str, ...] = ()
    required_plants: tuple[str, ...] = ()
    preferred_plants: tuple[str, ...] = ()
    max_slots: int = 10
    sun_budget: int | None = None
    notes: str = ""

    def normalized(self) -> "CardConstraints":
        return CardConstraints(
            banned_plants=_normalize_names(self.banned_plants, what="banned_plants"),
            banned_categories=_normalize_categories(self.banned_categories, what="banned_categories"),
            allowed_plants=_normalize_names(self.allowed_plants, what="allowed_plants"),
            only_categories=_normalize_categories(self.only_categories, what="only_categories"),
            required_plants=_normalize_names(self.required_plants, what="required_plants"),
            preferred_plants=_normalize_names(self.preferred_plants, what="preferred_plants"),
            max_slots=self.max_slots,
            sun_budget=self.sun_budget,
            notes=self.notes,
        )


# Level/trophy presets.  Bans are additive; explicit arguments can only make
# a preset stricter (except preferred ordering, where explicit names come first).
CARD_PRESETS: dict[str, CardConstraints] = {
    "spudow": CardConstraints(
        required_plants=("potato_mine",),
        preferred_plants=("potato_mine", "sunflower", "wall_nut", "squash"),
        notes="1-1: plant Potato Mine in front of the first zombie.",
    ),
    "last_mown_standing": CardConstraints(
        banned_plants=("wall_nut", "tall_nut", "pumpkin", "garlic"),
        preferred_plants=("sunflower",),
        notes="1-1: leave the last zombie for the lawn mower; no blockers.",
    ),
    "pyromaniac": CardConstraints(
        only_categories=("explosive",),
        preferred_plants=("potato_mine", "cherry_bomb", "jalapeno", "doom_shroom"),
        notes="1-1: only explosive plants may kill zombies.",
    ),
    "good_morning": CardConstraints(
        allowed_plants=tuple(sorted(MUSHROOM_PLANTS)),
        preferred_plants=(
            "sun_shroom",
            "puff_shroom",
            "fume_shroom",
            "scaredy_shroom",
            "ice_shroom",
            "doom_shroom",
            "coffee_bean",
        ),
        notes="Day level: only mushrooms and Coffee Bean.",
    ),
    "penny_pincher": CardConstraints(
        preferred_plants=(
            "marigold",
            "gold_magnet",
            "twin_sunflower",
            "sunflower",
            "kernel_pult",
            "wall_nut",
        ),
        notes="Marigold + Gold Magnet + left-stick sweep for 30 coins.",
    ),
    "sunny_days": CardConstraints(
        preferred_plants=(
            "twin_sunflower",
            "sunflower",
            "kernel_pult",
            "winter_melon",
            "wall_nut",
        ),
        notes="Hoard 8,000 sun with a Twin Sunflower back line.",
    ),
    "sol_invictus": CardConstraints(
        preferred_plants=(
            "twin_sunflower",
            "gold_magnet",
            "marigold",
            "winter_melon",
            "gloom_shroom",
            "kernel_pult",
        ),
        notes="Last Stand money printer: keep at least 2,000 sun at the end.",
    ),
    "dont_pea_in_the_pool": CardConstraints(
        banned_categories=("pea",),
        preferred_plants=(
            "sunflower",
            "twin_sunflower",
            "cabbage_pult",
            "melon_pult",
            "winter_melon",
            "lily_pad",
            "tangle_kelp",
            "wall_nut",
            "cherry_bomb",
            "jalapeno",
            "squash",
        ),
        notes="Daytime pool: no peashooter-family plants.",
    ),
    "no_fungus_among_us": CardConstraints(
        banned_categories=("mushroom",),
        preferred_plants=(
            "sunflower",
            "peashooter",
            "snow_pea",
            "repeater",
            "wall_nut",
            "kernel_pult",
            "cherry_bomb",
            "jalapeno",
        ),
        notes="Night level: no mushroom-family plants.",
    ),
    "grounded": CardConstraints(
        banned_categories=("lobbed",),
        preferred_plants=(
            "sunflower",
            "twin_sunflower",
            "peashooter",
            "snow_pea",
            "repeater",
            "gatling_pea",
            "starfruit",
            "cactus",
            "wall_nut",
            "flower_pot",
            "cherry_bomb",
            "jalapeno",
        ),
        notes="Roof level: no lobbed/catapult plants.",
    ),
    "wall_not_attack": CardConstraints(
        banned_plants=("wall_nut", "tall_nut", "pumpkin"),
        preferred_plants=(
            "sunflower",
            "peashooter",
            "repeater",
            "snow_pea",
            "kernel_pult",
            "potato_mine",
            "cherry_bomb",
            "jalapeno",
        ),
        notes="ZomBotany: no Wall-nut, Tall-nut or Pumpkin.",
    ),
    "sproing_sproing": CardConstraints(
        banned_plants=("tall_nut", "magnet_shroom", "gold_magnet"),
        preferred_plants=(
            "sunflower",
            "twin_sunflower",
            "peashooter",
            "repeater",
            "snow_pea",
            "wall_nut",
            "kernel_pult",
            "jalapeno",
            "squash",
        ),
        notes="Pogo Party: no Tall-nut or Magnet-shroom.",
    ),
}


def _merge_constraints(
    preset: str | CardConstraints | None,
    *,
    banned_plants: Sequence[str],
    banned_categories: Sequence[str],
    allowed_plants: Sequence[str],
    only_categories: Sequence[str],
    required_plants: Sequence[str],
    preferred_plants: Sequence[str],
    max_slots: int | None,
    sun_budget: int | None,
) -> tuple[CardConstraints, str | None]:
    base = CardConstraints()
    preset_name: str | None = None
    if preset is not None:
        if isinstance(preset, str):
            if preset not in CARD_PRESETS:
                raise ValueError(
                    f"unknown card preset: {preset!r} (available: {', '.join(sorted(CARD_PRESETS))})"
                )
            base = CARD_PRESETS[preset].normalized()
            preset_name = preset
        elif isinstance(preset, CardConstraints):
            base = preset.normalized()
        else:
            raise ValueError(f"invalid preset: {preset!r}")

    extra = CardConstraints(
        banned_plants=_normalize_names(banned_plants, what="banned_plants"),
        banned_categories=_normalize_categories(banned_categories, what="banned_categories"),
        allowed_plants=_normalize_names(allowed_plants, what="allowed_plants"),
        only_categories=_normalize_categories(only_categories, what="only_categories"),
        required_plants=_normalize_names(required_plants, what="required_plants"),
        preferred_plants=_normalize_names(preferred_plants, what="preferred_plants"),
    )

    def _union(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*a, *b)))

    merged_allowed: tuple[str, ...]
    if base.allowed_plants and extra.allowed_plants:
        merged_allowed = tuple(n for n in base.allowed_plants if n in extra.allowed_plants)
    else:
        merged_allowed = base.allowed_plants or extra.allowed_plants

    merged_only: tuple[str, ...]
    if base.only_categories and extra.only_categories:
        merged_only = tuple(c for c in base.only_categories if c in extra.only_categories)
    else:
        merged_only = base.only_categories or extra.only_categories

    if (base.allowed_plants and extra.allowed_plants and not merged_allowed
            or base.only_categories and extra.only_categories and not merged_only):
        raise ValueError("preset and requested allowlists do not overlap")

    merged = CardConstraints(
        banned_plants=_union(base.banned_plants, extra.banned_plants),
        banned_categories=_union(base.banned_categories, extra.banned_categories),
        allowed_plants=merged_allowed,
        only_categories=merged_only,
        required_plants=_union(base.required_plants, extra.required_plants),
        preferred_plants=_union(extra.preferred_plants, base.preferred_plants),
        max_slots=base.max_slots if max_slots is None else max_slots,
        sun_budget=base.sun_budget if sun_budget is None else sun_budget,
        notes=base.notes,
    )
    if not 1 <= merged.max_slots <= 10:
        raise ValueError("max_slots must be 1..10")
    if merged.sun_budget is not None and merged.sun_budget < 0:
        raise ValueError("sun_budget must be >= 0")
    return merged, preset_name


def _plant_rejection(
    name: str,
    constraints: CardConstraints,
    universe: frozenset[str],
) -> str | None:
    plant = PLANTS[name]
    if name not in universe:
        return "not in seed tray"
    if name in constraints.banned_plants:
        return "banned plant"
    for category in constraints.banned_categories:
        if plant.has(category):
            return f"banned category {category}"
    if constraints.allowed_plants and name not in constraints.allowed_plants:
        return "not in allowed plants"
    if constraints.only_categories and not any(
        plant.has(category) for category in constraints.only_categories
    ):
        return "outside only_categories"
    return None


def is_plant_allowed(
    plant: str,
    constraints: CardConstraints | None = None,
    *,
    banned_plants: Sequence[str] = (),
    banned_categories: Sequence[str] = (),
    allowed_plants: Sequence[str] = (),
    only_categories: Sequence[str] = (),
    seeds: Sequence[str] | None = None,
) -> bool:
    """Return True if ``plant`` may be planted under the given constraints."""
    name = normalize_plant_name(plant)
    if name not in PLANTS:
        raise ValueError(f"unknown plant: {plant!r}")
    if constraints is not None:
        merged = constraints.normalized()
    else:
        merged = CardConstraints()
    # Apply both filters independently: an empty intersection must not
    # accidentally become the sentinel for an unrestricted deck.
    extra = CardConstraints(
        banned_plants=tuple(banned_plants), banned_categories=tuple(banned_categories),
        allowed_plants=tuple(allowed_plants), only_categories=tuple(only_categories),
    ).normalized()
    universe = frozenset(PLANTS) if seeds is None else frozenset(_normalize_names(seeds, what="seeds"))
    return all(_plant_rejection(name, rule, universe) is None for rule in (merged, extra))


@dataclass(frozen=True)
class CardPick:
    slot: int
    plant: str
    cost: int
    categories: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict:
        return {
            "slot": self.slot,
            "plant": self.plant,
            "cost": self.cost,
            "categories": list(self.categories),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class CardStrategy:
    preset: str | None
    picks: tuple[CardPick, ...]
    banned_plants: tuple[str, ...]
    banned_categories: tuple[str, ...]
    allowed_plants: tuple[str, ...]
    only_categories: tuple[str, ...]
    required_plants: tuple[str, ...]
    max_slots: int
    sun_budget: int | None
    total_cost: int
    notes: tuple[str, ...] = ()

    @property
    def plants(self) -> list[str]:
        return [pick.plant for pick in self.picks]

    def to_dict(self) -> dict:
        return {
            "preset": self.preset,
            "max_slots": self.max_slots,
            "seed_slots": len(self.picks),
            "total_cost": self.total_cost,
            "sun_budget": self.sun_budget,
            "plants": self.plants,
            "picks": [pick.to_dict() for pick in self.picks],
            "banned_plants": list(self.banned_plants),
            "banned_categories": list(self.banned_categories),
            "allowed_plants": list(self.allowed_plants),
            "only_categories": list(self.only_categories),
            "required_plants": list(self.required_plants),
            "notes": list(self.notes),
        }


def generate_card_strategy(
    preset: str | CardConstraints | None = None,
    *,
    banned_plants: Sequence[str] = (),
    banned_categories: Sequence[str] = (),
    allowed_plants: Sequence[str] = (),
    only_categories: Sequence[str] = (),
    required_plants: Sequence[str] = (),
    preferred_plants: Sequence[str] = (),
    seeds: Sequence[str] | None = None,
    max_slots: int | None = None,
    sun_budget: int | None = None,
) -> CardStrategy:
    """Generate an ordered, 1-based seed-slot strategy.

    ``seeds`` optionally restricts the generator to the player's actual seed
    tray (unordered list of plant names).  Raises ``ValueError`` when the
    constraints are contradictory or a required plant cannot be included.
    """
    constraints, preset_name = _merge_constraints(
        preset,
        banned_plants=banned_plants,
        banned_categories=banned_categories,
        allowed_plants=allowed_plants,
        only_categories=only_categories,
        required_plants=required_plants,
        preferred_plants=preferred_plants,
        max_slots=max_slots,
        sun_budget=sun_budget,
    )
    if seeds is None:
        universe = frozenset(PLANTS)
    else:
        universe = frozenset(_normalize_names(seeds, what="seeds"))

    # Validate required plants explicitly for a helpful error message.
    for name in constraints.required_plants:
        rejection = _plant_rejection(name, constraints, universe)
        if rejection is not None:
            raise ValueError(f"required plant {name!r} is not usable: {rejection}")
    if len(constraints.required_plants) > constraints.max_slots:
        raise ValueError("more required plants than available seed slots")
    required_cost = sum(PLANTS[name].cost for name in constraints.required_plants)
    if constraints.sun_budget is not None and required_cost > constraints.sun_budget:
        raise ValueError(
            f"required plants cost {required_cost}, exceeding sun budget {constraints.sun_budget}"
        )

    eligible = [
        name
        for name in PLANTS
        if _plant_rejection(name, constraints, universe) is None
    ]
    eligible_set = set(eligible)

    # Build the candidate order: required -> preferred -> default -> rest.
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, reason: str) -> None:
        if name in seen or name not in eligible_set:
            return
        seen.add(name)
        ordered.append((name, reason))

    for name in constraints.required_plants:
        add(name, "required")
    for name in constraints.preferred_plants:
        add(name, "preferred")
    for name in DEFAULT_PREFERENCE:
        add(name, "default")
    for name in sorted(eligible_set - seen, key=lambda n: (PLANTS[n].cost, n)):
        add(name, "fallback")

    picks: list[CardPick] = []
    total_cost = 0
    skipped_for_budget: list[str] = []
    for name, reason in ordered:
        if len(picks) >= constraints.max_slots:
            break
        plant = PLANTS[name]
        if reason != "required" and constraints.sun_budget is not None:
            if total_cost + plant.cost > constraints.sun_budget:
                skipped_for_budget.append(name)
                continue
        picks.append(
            CardPick(
                slot=len(picks) + 1,
                plant=name,
                cost=plant.cost,
                categories=plant.categories,
                reason=reason,
            )
        )
        total_cost += plant.cost

    if not picks:
        raise ValueError("no eligible plants for the given constraints")

    notes: list[str] = []
    if constraints.notes:
        notes.append(constraints.notes)
    if constraints.sun_budget is not None:
        notes.append(f"sun budget {constraints.sun_budget}, planned spend {total_cost}")
    if skipped_for_budget:
        notes.append(
            "skipped for sun budget: " + ", ".join(skipped_for_budget)
        )
    if len(picks) == constraints.max_slots and len(ordered) > constraints.max_slots:
        notes.append(f"seed slots full at {constraints.max_slots}")

    return CardStrategy(
        preset=preset_name,
        picks=tuple(picks),
        banned_plants=constraints.banned_plants,
        banned_categories=constraints.banned_categories,
        allowed_plants=constraints.allowed_plants,
        only_categories=constraints.only_categories,
        required_plants=constraints.required_plants,
        max_slots=constraints.max_slots,
        sun_budget=constraints.sun_budget,
        total_cost=total_cost,
        notes=tuple(notes),
    )


# Common alias used by planners/agents.
build_card_strategy = generate_card_strategy


def constraints_for_trophy(trophy_id: str) -> CardConstraints | None:
    """Return the preset attached to a trophy id, if any."""
    from .trophies import TROPHIES, resolve_trophy_id

    trophy = TROPHIES[resolve_trophy_id(trophy_id)]
    if trophy.card_preset is None:
        return None
    return CARD_PRESETS[trophy.card_preset]


__all__ = [
    "ALL_CATEGORIES",
    "CARD_PRESETS",
    "DEFAULT_PREFERENCE",
    "EXPLOSIVE_PLANTS",
    "LOBBED_PLANTS",
    "MUSHROOM_PLANTS",
    "NUT_PLANTS",
    "PEA_PLANTS",
    "PLANTS",
    "PLANT_NAMES",
    "CardConstraints",
    "CardPick",
    "CardStrategy",
    "Plant",
    "build_card_strategy",
    "constraints_for_trophy",
    "generate_card_strategy",
    "is_plant_allowed",
    "normalize_plant_name",
]
