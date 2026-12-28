"""One decision per observed board, never a queued script.

Tile layers and reload state come from perception, not assumed success of
previous input. Names, sun prices and damage thresholds are tuning defaults.
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import ceil

from pvz_agent.control.grid_servo import Cell

COSTS = {
    "peashooter": 100, "sunflower": 50, "cherry_bomb": 150, "wall_nut": 50,
    "potato_mine": 25, "snow_pea": 175, "chomper": 150, "repeater": 200,
    "puff_shroom": 0, "sun_shroom": 25, "fume_shroom": 75, "grave_buster": 75,
    "hypno_shroom": 75, "scaredy_shroom": 25, "ice_shroom": 75, "doom_shroom": 125,
    "lily_pad": 25, "squash": 50, "threepeater": 325, "tangle_kelp": 25,
    "jalapeno": 125, "spikeweed": 100, "torchwood": 175, "tall_nut": 125,
    "sea_shroom": 0, "plantern": 25, "cactus": 125, "blover": 100,
    "split_pea": 125, "starfruit": 125, "pumpkin": 125, "magnet_shroom": 100,
    "cabbage_pult": 100, "flower_pot": 25, "kernel_pult": 100, "coffee_bean": 75,
    "garlic": 50, "umbrella_leaf": 100, "marigold": 50, "melon_pult": 300,
    "gatling_pea": 250, "twin_sunflower": 150, "gloom_shroom": 150, "cattail": 225,
    "winter_melon": 200, "gold_magnet": 50, "spikerock": 125, "cob_cannon": 500,
    "imitater": 0,  # use the copied card's actual name and cost in Board
}
UPGRADE = {
    "winter_melon": "melon_pult", "gloom_shroom": "fume_shroom",
    "twin_sunflower": "sunflower", "gatling_pea": "repeater",
    "spikerock": "spikeweed", "gold_magnet": "magnet_shroom",
}
AQUATIC = {"sea_shroom", "tangle_kelp", "lily_pad", "cattail"}
PRODUCERS = {"sunflower", "sun_shroom", "twin_sunflower"}
ROWS = {"day": 5, "night": 5, "pool": 6, "fog": 6, "roof": 5}
Placement = tuple[str, int, int]


@dataclass(frozen=True)
class Card:
    name: str
    slot: int
    cost: int  # nominal, before any discount
    ready: bool = True


@dataclass(frozen=True)
class Tile:
    plant: str = ""
    base: str = ""
    asleep: bool = False
    pumpkin_hp: float | None = None  # fraction remaining; None means no shell
    cob_ready: bool = False


@dataclass(frozen=True)
class Threat:
    row: int
    col: float
    kind: str = "zombie"
    hp: float = 1


@dataclass(frozen=True)
class Board:
    terrain: str
    sun: int
    cards: tuple[Card, ...]
    tiles: Mapping[Cell, Tile] = field(default_factory=dict)
    threats: tuple[Threat, ...] = ()
    cloudy: bool | None = None  # None outside weather mode; True = half price
    conveyor: bool = False
    flags: int = 0


@dataclass(frozen=True)
class Action:
    kind: str
    cell: Cell
    plant: str = ""
    slot: int | None = None
    target: Cell | None = None
    reason: str = ""


def endless_formation(cobs: int = 0) -> tuple[Placement, ...]:
    """Pool: the second tile of each double-width cob is reserved, never planted over."""
    if cobs not in (0, 4):
        raise ValueError("choose zero or four cannons")
    lanes = (2, 5, 1, 6, 3, 4)
    plan = [("sunflower", r, 1) for r in lanes]
    plan += [("winter_melon", r, 2) for r in lanes]
    plan += [("gloom_shroom", r, 5) for r in lanes]
    plan += [("gloom_shroom", r, c) for c in (6, 7) for r in (3, 4)]
    plan += [("pumpkin", r, c) for c in (5, 6, 7) for r in lanes if c == 5 or r in (3, 4)]
    if cobs:
        plan += [("cob_cannon", r, 3) for r in (2, 5, 1, 6)]
    else:
        plan += [("winter_melon", r, 3) for r in (2, 5, 1, 6)]
    plan += [("twin_sunflower", r, 1) for r in (3, 4)]
    return tuple(plan)


class Tactics:
    """Ordered goals, with responsive defense and explicit prerequisites."""

    def __init__(self, formation: Iterable[Placement] | None = None, *,
                 forbidden: Iterable[str] = (), reserve: int = 0,
                 endless: bool = False, cobs: int = 0, repair_at: float = 0.35):
        if reserve < 0 or not 0 <= repair_at <= 1 or cobs not in (0, 4):
            raise ValueError("invalid tactics configuration")
        self.formation = None if formation is None else tuple(formation)
        self.forbidden, self.reserve = frozenset(forbidden), reserve
        self.endless, self.cobs, self.repair_at = endless, cobs, repair_at

    def decide(self, board: Board) -> Action | None:
        if self.endless and board.flags >= 40:
            return None
        if self.endless and board.terrain != "pool":
            raise ValueError("endless formations require the pool")
        return _Turn(self, board).choose()


class _Turn:
    def __init__(self, policy: Tactics, b: Board):
        self.p, self.b = policy, b
        self.rows = ROWS[b.terrain]
        self.night = b.terrain in ("night", "fog")
        self.available = {}
        self.deck = set()
        for card in b.cards:
            if card.name in policy.forbidden or card.name not in COSTS or card.name == "imitater":
                continue
            self.deck.add(card.name)
            # Cloudy Day: half the nominal price, rounded UP to a multiple of five.
            price = 5 * ((card.cost + 9) // 10) if b.cloudy else card.cost
            if card.ready and card.cost >= 0 and (b.conveyor or price + policy.reserve <= b.sun):
                self.available.setdefault(card.name, card.slot)
        self.threats = sorted((z for z in b.threats if 1 <= z.row <= self.rows and z.hp > 0),
                              key=lambda z: (z.col, -z.hp, z.row))

    def tile(self, cell: Cell) -> Tile:
        return self.b.tiles.get(cell, Tile())

    def try_plant(self, name: str, cell: Cell, why: str) -> Action | None:
        r, c = cell
        if not (1 <= r <= self.rows and 1 <= c <= 9):
            raise ValueError(f"invalid placement {cell}")
        if name in self.p.forbidden or name not in COSTS:
            return None
        tile = self.tile(cell)
        if tile.plant == "unknown" or tile.base == "unknown":
            return None
        if c > 1 and self.tile((r, c - 1)).plant == "cob_cannon":
            return None
        water = self.rows == 6 and r in (3, 4)
        base = "lily_pad" if water else "flower_pot" if self.b.terrain == "roof" else ""
        if tile.base and tile.base != base:
            return None
        if name in AQUATIC and not water or name == "flower_pot" and base != name:
            return None
        if name in ("potato_mine", "spikeweed", "spikerock") and base:
            return None
        if name == "coffee_bean":
            if (self.night or not tile.asleep or not tile.plant.endswith("_shroom")
                    or (tile.plant in PRODUCERS and self.b.cloudy)):
                return None
        elif name == "grave_buster":
            if tile.plant != "grave":
                return None
        elif name in ("flower_pot", "lily_pad"):
            if tile.base or tile.plant:
                return None
        elif name == "pumpkin":
            if tile.plant in ("grave", "cob_cannon", "crater"):
                return None
            if tile.pumpkin_hp is not None and tile.pumpkin_hp > self.p.repair_at:
                return None
        elif name == "cob_cannon":
            if c == 9 or tile.plant == name:
                return None
            pair = [cell, (r, c + 1)]
            if any(self.tile(x).plant not in ("", "kernel_pult") for x in pair):
                return None
            for x in pair:
                if not self.tile(x).plant:
                    return self.try_plant("kernel_pult", x, "cob prerequisite")
        elif name in UPGRADE and not tile.plant:
            return self.try_plant(UPGRADE[name], cell, "upgrade prerequisite")
        elif tile.plant and tile.plant != UPGRADE.get(name):
            return None
        if name not in self.deck:
            return None
        if base and not tile.base and name != base and name not in ("sea_shroom", "tangle_kelp"):
            return self.try_plant(base, cell, f"support {name}")
        if name in ("sea_shroom", "tangle_kelp") and tile.base:
            return None
        if name in self.available:
            return Action("plant", cell, name, self.available[name], reason=why)
        return None

    def default_formation(self) -> Iterable[Placement]:
        if self.p.formation is not None:
            yield from self.p.formation
            return
        if self.p.endless:
            yield from endless_formation(self.p.cobs)
            return
        lanes = list(dict.fromkeys([z.row for z in self.threats] + list(range(1, self.rows + 1))))
        income = "sun_shroom" if self.night and "sun_shroom" in self.deck else "sunflower"
        threatened = {z.row for z in self.threats}
        for r in lanes:
            if income in self.deck and r not in threatened and not self.b.cloudy:
                yield income, r, 1
        for r in lanes:
            if self.b.terrain == "roof":
                attacks = ["cabbage_pult", "kernel_pult", "melon_pult", "starfruit"]
            elif self.night:
                attacks = ["fume_shroom", "puff_shroom", "sea_shroom", "scaredy_shroom"]
            else:
                attacks = []
            for name in attacks + ["peashooter", "repeater", "snow_pea", "starfruit", "cactus",
                                   "kernel_pult", "cabbage_pult", "melon_pult"]:
                if name in self.deck:
                    yield name, r, 3
        for r in lanes:
            for name in ("wall_nut", "tall_nut"):
                if name in self.deck:
                    yield name, r, 6
            if income in self.deck:
                if r in threatened or self.b.cloudy:
                    yield income, r, 1
                yield income, r, 2

    def defend(self) -> Action | None:
        if not self.threats:
            return None
        centers = [(z.row, min(9, max(1, ceil(z.col)))) for z in self.threats]
        def score(cell: Cell) -> float:
            r, c = cell
            return sum(z.hp for z in self.threats if abs(z.row - r) <= 1 and abs(z.col - c) <= 1.5)

        for cell, tile in sorted(self.b.tiles.items()):
            if tile.plant == "cob_cannon" and tile.cob_ready:
                return Action("fire", cell, target=max(centers, key=score), reason="cluster")
        for z, (r, c) in zip(self.threats, centers):
            if c > 5 and z.kind not in ("balloon", "gargantuar"):
                continue
            choices = ["blover", "cactus"] if z.kind == "balloon" else []
            choices += ["tangle_kelp", "squash", "cherry_bomb", "jalapeno", "wall_nut", "tall_nut"]
            for name in choices:
                if name not in self.available:
                    continue
                for col in (max(1, c - 1), c):
                    if action := self.try_plant(name, (r, col), "intercept"):
                        return action
        return None

    def choose(self) -> Action | None:
        if action := self.defend():
            return action
        # Clouds suspend sun producers until the sun returns. They do not
        # count as night for an observed sleeping attack mushroom.
        damaged = [(t.pumpkin_hp, k) for k, t in self.b.tiles.items()
                   if t.pumpkin_hp is not None and t.pumpkin_hp <= self.p.repair_at]
        for _, cell in sorted(damaged):
            if action := self.try_plant("pumpkin", cell, "repair"):
                return action
        if not self.night:
            for cell, tile in sorted(self.b.tiles.items()):
                if tile.asleep and (action := self.try_plant("coffee_bean", cell, "wake")):
                    return action
        for name, r, c in self.default_formation():
            if action := self.try_plant(name, (r, c), "formation"):
                return action
        if self.b.conveyor:
            # Consume belt cards in delivery order; never spend a bomb on an empty lawn.
            lanes = list(dict.fromkeys([z.row for z in self.threats] + list(range(1, self.rows + 1))))
            for name in self.available:
                if name in {"jalapeno", "squash", "cherry_bomb", "blover", "doom_shroom", "ice_shroom"}:
                    continue
                for r in lanes:
                    for c in range(1, 10):
                        if action := self.try_plant(name, (r, c), "conveyor"):
                            return action
        return None
