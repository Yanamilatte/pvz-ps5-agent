"""Tests for the declarative tower-defense tactical engine (tactical.py)."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from pvz_agent.engine.tactical import (
    AQUATIC,
    COSTS,
    PRODUCERS,
    ROWS,
    UPGRADE,
    Action,
    Board,
    Card,
    Tactics,
    Threat,
    Tile,
    endless_formation,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def cards(*names):
    return tuple(Card(name, i + 1, COSTS[name]) for i, name in enumerate(names))


def decide_for(name, cell, **kwargs):
    """Run decide() with an explicit single-entry formation targeting cell."""
    row, col = cell
    terrain = kwargs.pop("terrain", "day")
    sun = kwargs.pop("sun", 9999)
    card_list = kwargs.pop("card_list", None)
    if card_list is None:
        card_list = cards(name)
    tiles = kwargs.pop("tiles", None) or {}
    threats = kwargs.pop("threats", ())
    cloudy = kwargs.pop("cloudy", None)
    conveyor = kwargs.pop("conveyor", False)
    flags = kwargs.pop("flags", 0)
    policy = Tactics(formation=[(name, row, col)], **kwargs)
    return policy.decide(Board(
        terrain=terrain, sun=sun, cards=tuple(card_list), tiles=tiles,
        threats=tuple(threats), cloudy=cloudy, conveyor=conveyor, flags=flags,
    ))


def run(policy, *, terrain="day", sun=9999, card_list=(), tiles=None, threats=(),
        cloudy=None, conveyor=False, flags=0):
    return policy.decide(Board(
        terrain=terrain, sun=sun, cards=tuple(card_list), tiles=tiles or {},
        threats=tuple(threats), cloudy=cloudy, conveyor=conveyor, flags=flags,
    ))


# ---------------------------------------------------------------------------
# Dataclasses and constants
# ---------------------------------------------------------------------------


def test_dataclass_defaults():
    c = Card("sunflower", 1, 50)
    assert c.ready is True
    t = Tile()
    assert (t.plant, t.base, t.asleep, t.pumpkin_hp, t.cob_ready) == (
        "", "", False, None, False)
    z = Threat(3, 4.5)
    assert (z.kind, z.hp) == ("zombie", 1)
    b = Board("day", 50, ())
    assert b.tiles == {} and b.threats == ()
    assert b.cloudy is None and b.conveyor is False and b.flags == 0
    a = Action("wait", (1, 1))
    assert (a.plant, a.slot, a.target, a.reason) == ("", None, None, "")


@pytest.mark.parametrize("obj,field", [
    (Card("sunflower", 1, 50), "cost"),
    (Tile(), "plant"),
    (Threat(1, 1), "row"),
    (Action("plant", (1, 1)), "kind"),
    (Board("day", 0, ()), "sun"),
])
def test_dataclasses_are_frozen(obj, field):
    with pytest.raises(FrozenInstanceError):
        setattr(obj, field, 1)


def test_constants_cover_all_five_terrains():
    assert ROWS == {"day": 5, "night": 5, "pool": 6, "fog": 6, "roof": 5}


def test_cost_table_spot_checks_and_references():
    assert COSTS["sunflower"] == 50
    assert COSTS["peashooter"] == 100
    assert COSTS["puff_shroom"] == 0
    assert COSTS["sea_shroom"] == 0
    assert COSTS["cob_cannon"] == 500
    assert COSTS["imitater"] == 0
    assert UPGRADE == {
        "winter_melon": "melon_pult",
        "gloom_shroom": "fume_shroom",
        "twin_sunflower": "sunflower",
        "gatling_pea": "repeater",
        "spikerock": "spikeweed",
        "gold_magnet": "magnet_shroom",
    }
    assert AQUATIC == {"sea_shroom", "tangle_kelp", "lily_pad", "cattail"}
    assert PRODUCERS == {"sunflower", "sun_shroom", "twin_sunflower"}
    assert set(UPGRADE).issubset(COSTS)
    assert set(UPGRADE.values()).issubset(COSTS)
    assert AQUATIC.issubset(COSTS) and PRODUCERS.issubset(COSTS)


# ---------------------------------------------------------------------------
# endless_formation()
# ---------------------------------------------------------------------------


def test_endless_formation_zero_and_four_cannons():
    zero = endless_formation(0)
    four = endless_formation(4)
    assert len(zero) == 38 and len(four) == 38
    assert not any(name == "cob_cannon" for name, _, _ in zero)
    cob_cells = [(r, c) for name, r, c in four if name == "cob_cannon"]
    assert cob_cells == [(2, 3), (5, 3), (1, 3), (6, 3)]
    winter_col3 = [(r, c) for name, r, c in zero if name == "winter_melon" and c == 3]
    assert winter_col3 == [(2, 3), (5, 3), (1, 3), (6, 3)]


def test_endless_formation_reserves_second_cob_tile():
    plan = endless_formation(4)
    # Nothing is ever planned on column 4 (the second half of each cannon).
    assert all(c != 4 for _, _, c in plan)
    for r in (1, 2, 5, 6):
        assert not any((rr, cc) == (r, 4) for _, rr, cc in plan)


def test_endless_formation_layout_details():
    plan = endless_formation(4)
    assert len(set((r, c) for _, r, c in plan)) == 26  # some cells carry upgrades/shells
    assert all(1 <= r <= 6 and 1 <= c <= 9 for _, r, c in plan)
    assert all(name in COSTS for name, _, _ in plan)
    # Sunflower column, melon column, gloom column, and twin-sunflower upgrades.
    assert {(r, c) for name, r, c in plan if name == "sunflower"} == {
        (r, 1) for r in (2, 5, 1, 6, 3, 4)}
    assert {(r, c) for name, r, c in plan if name == "winter_melon"} == {
        (r, 2) for r in (2, 5, 1, 6, 3, 4)}
    assert {(r, c) for name, r, c in plan if name == "twin_sunflower"} == {(3, 1), (4, 1)}
    assert {(r, c) for name, r, c in plan if name == "gloom_shroom"} == {
        (r, 5) for r in (2, 5, 1, 6, 3, 4)} | {(3, 6), (3, 7), (4, 6), (4, 7)}
    assert {(r, c) for name, r, c in plan if name == "pumpkin"} == {
        (r, 5) for r in (2, 5, 1, 6, 3, 4)} | {(3, 6), (3, 7), (4, 6), (4, 7)}


@pytest.mark.parametrize("cobs", [1, 2, 3, 5, -1, 8])
def test_endless_formation_rejects_invalid_cannon_counts(cobs):
    with pytest.raises(ValueError, match="zero or four"):
        endless_formation(cobs)


# ---------------------------------------------------------------------------
# Tactics construction and endless gating
# ---------------------------------------------------------------------------


def test_tactics_constructor_defaults_and_conversion():
    pol = Tactics()
    assert pol.formation is None
    assert pol.forbidden == frozenset() and pol.reserve == 0
    assert pol.endless is False and pol.cobs == 0 and pol.repair_at == 0.35
    formation = [("sunflower", 1, 1)]
    pol2 = Tactics(formation, forbidden=["peashooter"], reserve=25, endless=True,
                   cobs=4, repair_at=0.5)
    assert pol2.formation == (("sunflower", 1, 1),)
    assert pol2.forbidden == frozenset({"peashooter"})
    assert (pol2.reserve, pol2.endless, pol2.cobs, pol2.repair_at) == (25, True, 4, 0.5)


@pytest.mark.parametrize("kwargs", [
    {"reserve": -1},
    {"repair_at": -0.1},
    {"repair_at": 1.1},
    {"repair_at": float("nan")},
    {"cobs": 1},
    {"cobs": 2},
    {"cobs": 3},
    {"cobs": 5},
    {"cobs": -4},
])
def test_tactics_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError, match="invalid tactics configuration"):
        Tactics(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"reserve": 0}, {"repair_at": 0}, {"repair_at": 1}, {"cobs": 0}, {"cobs": 4},
])
def test_tactics_accepts_boundary_configuration(kwargs):
    pol = Tactics(**kwargs)
    for key, value in kwargs.items():
        assert getattr(pol, key) == value


def test_endless_stops_once_forty_flags_reached():
    for flags in (40, 41, 100):
        pol = Tactics(endless=True, cobs=4)
        assert run(pol, terrain="day", card_list=cards("sunflower"),
                   threats=(Threat(1, 1),), flags=flags) is None
        assert run(pol, terrain="pool", card_list=cards("sunflower"), flags=flags) is None


@pytest.mark.parametrize("flags", [0, 1, 39])
@pytest.mark.parametrize("terrain", ["day", "night", "fog", "roof"])
def test_endless_before_forty_flags_requires_pool(terrain, flags):
    pol = Tactics(endless=True)
    with pytest.raises(ValueError, match="endless formations require the pool"):
        run(pol, terrain=terrain, card_list=cards("sunflower"), flags=flags)


def test_endless_pool_builds_endless_formation():
    pol = Tactics(endless=True)
    action = run(pol, terrain="pool", card_list=cards("sunflower", "winter_melon"),
                 flags=39)
    assert action == Action("plant", (2, 1), "sunflower", 1, reason="formation")


def test_endless_pool_fires_ready_cannon():
    pol = Tactics(endless=True)
    action = run(
        pol, terrain="pool", card_list=cards("squash"),
        tiles={(2, 3): Tile(plant="cob_cannon", cob_ready=True)},
        threats=(Threat(2, 8),), flags=10)
    assert action == Action("fire", (2, 3), target=(2, 8), reason="cluster")


def test_non_endless_ignores_flag_count():
    pol = Tactics()
    action = run(pol, terrain="day", card_list=cards("sunflower"), flags=40)
    assert action == Action("plant", (1, 1), "sunflower", 1, reason="formation")


def test_unknown_terrain_rejected():
    with pytest.raises(KeyError):
        run(Tactics(), terrain="desert", card_list=cards("sunflower"))


# ---------------------------------------------------------------------------
# Availability: cloudy pricing, reserve, conveyor, card filtering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("plant,price", [
    ("sunflower", 25),
    ("peashooter", 50),
    ("potato_mine", 15),
    ("snow_pea", 90),
    ("cherry_bomb", 75),
    ("puff_shroom", 0),
])
def test_cloudy_price_is_half_nominal_rounded_up_to_multiple_of_five(plant, price):
    ok = decide_for(plant, (1, 1), cloudy=True, sun=price)
    assert ok is not None and ok.plant == plant
    assert decide_for(plant, (1, 1), cloudy=True, sun=price - 1) is None


def test_cloudy_price_applies_to_cob_cannon():
    cards_ = cards("cob_cannon", "kernel_pult")
    kernels = {(1, 1): Tile(plant="kernel_pult"), (1, 2): Tile(plant="kernel_pult")}
    assert decide_for("cob_cannon", (1, 1), cloudy=True, sun=249,
                      card_list=cards_, tiles=kernels) is None
    action = decide_for("cob_cannon", (1, 1), cloudy=True, sun=250,
                        card_list=cards_, tiles=kernels)
    assert action is not None and action.plant == "cob_cannon"


@pytest.mark.parametrize("cloudy", [None, False])
def test_non_cloudy_uses_nominal_price(cloudy):
    assert decide_for("peashooter", (1, 1), cloudy=cloudy, sun=99) is None
    action = decide_for("peashooter", (1, 1), cloudy=cloudy, sun=100)
    assert action is not None and action.plant == "peashooter"


def test_reserve_is_added_after_discount():
    assert decide_for("snow_pea", (1, 1), cloudy=True, sun=99, reserve=10) is None
    assert decide_for("snow_pea", (1, 1), cloudy=True, sun=100, reserve=10) is not None
    assert decide_for("peashooter", (1, 1), sun=149, reserve=50) is None
    assert decide_for("peashooter", (1, 1), sun=150, reserve=50) is not None


def test_card_ready_and_nonnegative_cost():
    not_ready = (Card("peashooter", 1, 100, False),)
    assert decide_for("peashooter", (1, 1), card_list=not_ready) is None
    negative = (Card("peashooter", 1, -1, True),)
    assert decide_for("peashooter", (1, 1), card_list=negative) is None
    free = (Card("puff_shroom", 4, 0),)
    assert decide_for("puff_shroom", (1, 1), sun=0, card_list=free).slot == 4


def test_conveyor_ignores_sun_but_still_requires_ready_and_valid_cost():
    assert decide_for("peashooter", (1, 1), sun=0, conveyor=True) is not None
    assert decide_for("peashooter", (1, 1), sun=0, conveyor=True,
                      card_list=(Card("peashooter", 1, 100, False),)) is None
    assert decide_for("peashooter", (1, 1), sun=0, conveyor=True,
                      card_list=(Card("peashooter", 1, -5, True),)) is None


def test_forbidden_unknown_and_imitater_cards_are_ignored():
    assert decide_for("peashooter", (1, 1), forbidden=["peashooter"]) is None
    assert decide_for("peashooter", (1, 1), card_list=(Card("mystery", 1, 10),)) is None
    assert decide_for("peashooter", (1, 1), card_list=(Card("imitater", 1, 0),)) is None
    assert decide_for("imitater", (1, 1), card_list=(Card("imitater", 1, 0),)) is None


def test_duplicate_card_names_keep_first_slot():
    dup = (Card("peashooter", 3, 100), Card("peashooter", 7, 100))
    action = decide_for("peashooter", (1, 1), card_list=dup)
    assert action is not None and action.slot == 3


def test_affordability_boundary_without_reserve():
    assert decide_for("peashooter", (1, 1), sun=99) is None
    assert decide_for("peashooter", (1, 1), sun=100) is not None


# ---------------------------------------------------------------------------
# try_plant validation rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", [(0, 1), (6, 1), (1, 0), (1, 10), (-1, 3), (3, -1)])
def test_try_plant_rejects_out_of_grid_placements(cell):
    with pytest.raises(ValueError, match="invalid placement"):
        decide_for("peashooter", cell)


def test_try_plant_accepts_row_six_on_pool_and_fog():
    assert decide_for("peashooter", (6, 1), terrain="pool").cell == (6, 1)
    assert decide_for("peashooter", (6, 1), terrain="fog").cell == (6, 1)


@pytest.mark.parametrize("tile", [
    Tile(plant="unknown"),
    Tile(base="unknown"),
    Tile(plant="unknown", base="unknown"),
])
def test_unknown_tile_detection_suppresses_any_planting(tile):
    assert decide_for("peashooter", (1, 1), tiles={(1, 1): tile}) is None


def test_cob_cannon_reserves_its_second_tile():
    cob = {(1, 1): Tile(plant="cob_cannon")}
    assert decide_for("peashooter", (1, 2), tiles=cob) is None
    assert decide_for("sunflower", (1, 1), tiles=cob) is None
    assert decide_for("peashooter", (1, 3), tiles=cob) is not None
    assert decide_for("peashooter", (2, 2), tiles=cob) is not None


@pytest.mark.parametrize("terrain,tile", [
    ("pool", Tile(base="flower_pot")),
    ("roof", Tile(base="lily_pad")),
    ("day", Tile(base="lily_pad")),
    ("day", Tile(base="flower_pot")),
])
def test_base_mismatch_rejects_placement(terrain, tile):
    assert decide_for("peashooter", (1, 1), terrain=terrain, tiles={(1, 1): tile}) is None


@pytest.mark.parametrize("plant", ["sea_shroom", "tangle_kelp", "lily_pad", "cattail"])
@pytest.mark.parametrize("terrain,row", [
    ("day", 1), ("night", 1), ("roof", 1), ("pool", 1), ("pool", 2),
    ("pool", 5), ("pool", 6), ("fog", 1),
])
def test_aquatic_plants_require_pool_water_rows(plant, terrain, row):
    assert decide_for(plant, (row, 3), terrain=terrain) is None


def test_aquatic_plants_on_pool_water_rows():
    assert decide_for("sea_shroom", (3, 3), terrain="pool").plant == "sea_shroom"
    assert decide_for("tangle_kelp", (4, 3), terrain="pool").plant == "tangle_kelp"
    assert decide_for("lily_pad", (3, 3), terrain="pool").plant == "lily_pad"
    action = decide_for("cattail", (3, 3), terrain="pool",
                        card_list=cards("cattail", "lily_pad"))
    assert action == Action("plant", (3, 3), "lily_pad", 2, reason="support cattail")


@pytest.mark.parametrize("plant", ["sea_shroom", "tangle_kelp"])
def test_sea_shroom_and_tangle_kelp_refuse_lily_pad_base(plant):
    tiles = {(3, 3): Tile(base="lily_pad")}
    assert decide_for(plant, (3, 3), terrain="pool", tiles=tiles) is None


@pytest.mark.parametrize("plant", ["potato_mine", "spikeweed", "spikerock"])
@pytest.mark.parametrize("terrain,row", [("roof", 1), ("pool", 3), ("pool", 4)])
def test_ground_only_plants_refuse_raised_or_water_base(plant, terrain, row):
    card_list = cards(plant, "spikeweed", "flower_pot", "lily_pad")
    tiles = {(row, 3): Tile(base="lily_pad" if terrain == "pool" else "flower_pot")}
    assert decide_for(plant, (row, 3), terrain=terrain, card_list=card_list,
                      tiles=tiles) is None


@pytest.mark.parametrize("plant", ["potato_mine", "spikeweed"])
def test_ground_only_plants_allowed_on_bare_land(plant):
    assert decide_for(plant, (1, 3)).plant == plant
    assert decide_for(plant, (1, 3), terrain="pool").plant == plant
    assert decide_for(plant, (1, 3), terrain="roof",
                      card_list=cards(plant, "flower_pot"),
                      tiles={(1, 3): Tile(base="flower_pot")}) is None


def test_base_plant_placement_rules():
    assert decide_for("flower_pot", (1, 1), terrain="roof") == Action(
        "plant", (1, 1), "flower_pot", 1, reason="formation")
    assert decide_for("flower_pot", (1, 1), terrain="roof",
                      tiles={(1, 1): Tile(plant="sunflower")}) is None
    assert decide_for("flower_pot", (1, 1), terrain="roof",
                      tiles={(1, 1): Tile(base="flower_pot")}) is None
    assert decide_for("flower_pot", (1, 1)) is None
    assert decide_for("flower_pot", (3, 3), terrain="pool") is None
    assert decide_for("lily_pad", (3, 3), terrain="pool") == Action(
        "plant", (3, 3), "lily_pad", 1, reason="formation")
    assert decide_for("lily_pad", (3, 3), terrain="pool",
                      tiles={(3, 3): Tile(plant="peashooter")}) is None
    assert decide_for("lily_pad", (3, 3), terrain="pool",
                      tiles={(3, 3): Tile(base="lily_pad")}) is None


def test_roof_support_prerequisite():
    no_pot = decide_for("peashooter", (1, 1), terrain="roof",
                        card_list=cards("peashooter"))
    assert no_pot is None
    pot_first = decide_for("peashooter", (1, 1), terrain="roof",
                           card_list=cards("peashooter", "flower_pot"))
    assert pot_first == Action("plant", (1, 1), "flower_pot", 2,
                               reason="support peashooter")
    on_pot = decide_for("peashooter", (1, 1), terrain="roof",
                        tiles={(1, 1): Tile(base="flower_pot")})
    assert on_pot == Action("plant", (1, 1), "peashooter", 1, reason="formation")


def test_pool_support_prerequisite_and_water_rows():
    no_lily = decide_for("peashooter", (3, 3), terrain="pool",
                         card_list=cards("peashooter"))
    assert no_lily is None
    lily_first = decide_for("peashooter", (3, 3), terrain="pool",
                            card_list=cards("peashooter", "lily_pad"))
    assert lily_first == Action("plant", (3, 3), "lily_pad", 2,
                                reason="support peashooter")
    on_lily = decide_for("peashooter", (3, 3), terrain="pool",
                         tiles={(3, 3): Tile(base="lily_pad")})
    assert on_lily == Action("plant", (3, 3), "peashooter", 1, reason="formation")
    # Rows 1, 2, 5, 6 are land; rows 3, 4 are water.
    for row, expected in ((1, "peashooter"), (2, "peashooter"),
                          (3, "lily_pad"), (4, "lily_pad"), (5, "peashooter"),
                          (6, "peashooter")):
        action = decide_for("peashooter", (row, 3), terrain="pool",
                            card_list=cards("peashooter", "lily_pad"))
        assert action.plant == expected and action.cell == (row, 3)


def test_coffee_bean_wakes_sleeping_shroom_on_day():
    tiles = {(1, 1): Tile(plant="fume_shroom", asleep=True)}
    action = decide_for("coffee_bean", (1, 1), tiles=tiles)
    assert action == Action("plant", (1, 1), "coffee_bean", 1, reason="wake")
    # Also works on pool land rows (no support needed).
    action = decide_for("coffee_bean", (1, 1), terrain="pool", tiles=tiles)
    assert action is not None and action.plant == "coffee_bean"


@pytest.mark.parametrize("terrain,tile", [
    ("night", Tile(plant="fume_shroom", asleep=True)),
    ("fog", Tile(plant="fume_shroom", asleep=True)),
    ("day", Tile(plant="fume_shroom", asleep=False)),
    ("day", Tile(plant="peashooter", asleep=True)),
    ("day", Tile(plant="", asleep=True)),
    ("pool", Tile(plant="fume_shroom", asleep=True, base="")),
])
def test_coffee_bean_rejections(terrain, tile):
    cell = (3, 3) if terrain == "pool" else (1, 1)
    if terrain == "pool":
        tile = Tile(plant="fume_shroom", asleep=True)
        # Occupied water tile cannot receive the lily pad prerequisite.
    assert decide_for("coffee_bean", cell, terrain=terrain,
                      tiles={cell: tile}) is None


@pytest.mark.parametrize("plant", ["sunflower", "sun_shroom", "twin_sunflower"])
def test_coffee_bean_refuses_cloudy_sleeping_producers(plant):
    tiles = {(1, 1): Tile(plant=plant, asleep=True)}
    assert decide_for("coffee_bean", (1, 1), cloudy=True, tiles=tiles) is None


def test_coffee_bean_allows_cloudy_sleeping_non_producer():
    tiles = {(1, 1): Tile(plant="fume_shroom", asleep=True)}
    action = decide_for("coffee_bean", (1, 1), cloudy=True, tiles=tiles)
    assert action is not None and action.plant == "coffee_bean"


def test_grave_buster_only_targets_graves():
    assert decide_for("grave_buster", (1, 1),
                      tiles={(1, 1): Tile(plant="grave")}).plant == "grave_buster"
    assert decide_for("grave_buster", (1, 1)) is None
    assert decide_for("grave_buster", (1, 1),
                      tiles={(1, 1): Tile(plant="sunflower")}) is None
    on_pot = decide_for("grave_buster", (1, 1), terrain="roof",
                        tiles={(1, 1): Tile(plant="grave", base="flower_pot")})
    assert on_pot.plant == "grave_buster"
    # A roof grave without a flower pot cannot be potted because it is occupied.
    assert decide_for("grave_buster", (1, 1), terrain="roof",
                      card_list=cards("grave_buster", "flower_pot"),
                      tiles={(1, 1): Tile(plant="grave")}) is None


def test_pumpkin_placement_rules():
    assert decide_for("pumpkin", (1, 1)).plant == "pumpkin"
    assert decide_for("pumpkin", (1, 1),
                      tiles={(1, 1): Tile(plant="sunflower")}).plant == "pumpkin"
    for blocked in ("grave", "cob_cannon", "crater"):
        assert decide_for("pumpkin", (1, 1),
                          tiles={(1, 1): Tile(plant=blocked)}) is None
    # Healthy shell is left alone.
    assert decide_for("pumpkin", (1, 1),
                      tiles={(1, 1): Tile(pumpkin_hp=0.5)}) is None
    # Damaged shell at or below repair_at is replaced via the repair path.
    for hp in (0.0, 0.1, 0.35):
        action = decide_for("pumpkin", (1, 1), tiles={(1, 1): Tile(pumpkin_hp=hp)})
        assert action == Action("plant", (1, 1), "pumpkin", 1, reason="repair")
    assert decide_for("pumpkin", (1, 1),
                      tiles={(1, 1): Tile(pumpkin_hp=0.36)}) is None
    # Custom repair threshold.
    assert decide_for("pumpkin", (1, 1), repair_at=0.5,
                      tiles={(1, 1): Tile(pumpkin_hp=0.45)}).reason == "repair"
    assert decide_for("pumpkin", (1, 1), repair_at=0.0,
                      tiles={(1, 1): Tile(pumpkin_hp=0.0)}).reason == "repair"
    assert decide_for("pumpkin", (1, 1), repair_at=0.0,
                      tiles={(1, 1): Tile(pumpkin_hp=0.01)}) is None


def test_pumpkin_on_water_requires_lily_pad():
    action = decide_for("pumpkin", (3, 3), terrain="pool",
                        card_list=cards("pumpkin", "lily_pad"))
    assert action == Action("plant", (3, 3), "lily_pad", 2, reason="support pumpkin")
    on_lily = decide_for("pumpkin", (3, 3), terrain="pool",
                         tiles={(3, 3): Tile(base="lily_pad")})
    assert on_lily.plant == "pumpkin"


def test_repair_sorted_by_damage_then_cell():
    tiles = {
        (1, 2): Tile(pumpkin_hp=0.2),
        (2, 1): Tile(pumpkin_hp=0.2),
        (3, 3): Tile(pumpkin_hp=0.1),
    }
    action = run(Tactics(), card_list=cards("pumpkin"), tiles=tiles)
    assert action == Action("plant", (3, 3), "pumpkin", 1, reason="repair")
    tiles2 = {(1, 2): Tile(pumpkin_hp=0.2), (2, 1): Tile(pumpkin_hp=0.2)}
    action2 = run(Tactics(), card_list=cards("pumpkin"), tiles=tiles2)
    assert action2.cell == (1, 2)


def test_repair_requires_affordable_pumpkin_card():
    tiles = {(1, 1): Tile(pumpkin_hp=0.1)}
    assert run(Tactics(), card_list=cards("pumpkin"), sun=124, tiles=tiles) is None
    assert run(Tactics(), card_list=cards("pumpkin"), sun=125, tiles=tiles).reason == "repair"
    assert run(Tactics(), card_list=(), sun=9999, tiles=tiles) is None


@pytest.mark.parametrize("upgrade,base", list(UPGRADE.items()))
def test_upgrade_prerequisites(upgrade, base):
    on_empty = decide_for(upgrade, (1, 1), card_list=cards(upgrade, base))
    assert on_empty == Action("plant", (1, 1), base, 2, reason="upgrade prerequisite")
    on_base = decide_for(upgrade, (1, 1), card_list=cards(upgrade, base),
                         tiles={(1, 1): Tile(plant=base)})
    assert on_base == Action("plant", (1, 1), upgrade, 1, reason="formation")
    # Mismatched existing plant is not overwritten.
    assert decide_for(upgrade, (1, 1), card_list=cards(upgrade, base),
                      tiles={(1, 1): Tile(plant="peashooter")}) is None
    # Missing prerequisite card or missing upgrade card yields no action.
    assert decide_for(upgrade, (1, 1), card_list=cards(upgrade)) is None
    assert decide_for(upgrade, (1, 1), card_list=cards(base),
                      tiles={(1, 1): Tile(plant=base)}) is None
    assert decide_for(upgrade, (1, 1), card_list=cards(upgrade),
                      tiles={(1, 1): Tile(plant="peashooter")}) is None


def test_spikerock_refused_on_roof_even_over_spikeweed():
    tiles = {(1, 1): Tile(plant="spikeweed", base="flower_pot")}
    assert decide_for("spikerock", (1, 1), terrain="roof",
                      card_list=cards("spikerock", "spikeweed", "flower_pot"),
                      tiles=tiles) is None


def test_cob_cannon_build_rules():
    both_cards = cards("cob_cannon", "kernel_pult")
    # Empty pair: kernel_pult prerequisite on the first tile.
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards) == Action(
        "plant", (1, 3), "kernel_pult", 2, reason="cob prerequisite")
    # First tile ready, second empty.
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards,
                      tiles={(1, 3): Tile(plant="kernel_pult")}) == Action(
        "plant", (1, 4), "kernel_pult", 2, reason="cob prerequisite")
    # Both kernels present: cannon can be placed.
    kernels = {(1, 3): Tile(plant="kernel_pult"), (1, 4): Tile(plant="kernel_pult")}
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards, tiles=kernels) == Action(
        "plant", (1, 3), "cob_cannon", 1, reason="formation")
    # Edge column 9 cannot hold a double-width cannon; column 8 can.
    assert decide_for("cob_cannon", (1, 9), card_list=both_cards) is None
    kernels8 = {(1, 8): Tile(plant="kernel_pult"), (1, 9): Tile(plant="kernel_pult")}
    assert decide_for("cob_cannon", (1, 8), card_list=both_cards,
                      tiles=kernels8).plant == "cob_cannon"
    # Already a cannon or a blocker in the pair.
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards,
                      tiles={(1, 3): Tile(plant="cob_cannon")}) is None
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards,
                      tiles={(1, 4): Tile(plant="sunflower")}) is None
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards,
                      tiles={(1, 3): Tile(plant="sunflower")}) is None
    # Missing kernel_pult card, unready kernel_pult, or unaffordable cannon.
    assert decide_for("cob_cannon", (1, 3),
                      card_list=cards("cob_cannon")) is None
    assert decide_for("cob_cannon", (1, 3),
                      card_list=(Card("cob_cannon", 1, 500),
                                 Card("kernel_pult", 2, 100, False))) is None
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards, sun=100) == Action(
        "plant", (1, 3), "kernel_pult", 2, reason="cob prerequisite")
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards, sun=499,
                      tiles=kernels) is None
    assert decide_for("cob_cannon", (1, 3), card_list=both_cards, sun=500,
                      tiles=kernels).plant == "cob_cannon"


def test_cob_cannon_on_pool_water_requires_supports():
    card_list = cards("cob_cannon", "kernel_pult", "lily_pad")
    action = decide_for("cob_cannon", (3, 3), terrain="pool", card_list=card_list)
    assert action == Action("plant", (3, 3), "lily_pad", 3,
                            reason="support kernel_pult")
    supported = {
        (3, 3): Tile(plant="kernel_pult", base="lily_pad"),
        (3, 4): Tile(plant="kernel_pult", base="lily_pad"),
    }
    action = decide_for("cob_cannon", (3, 3), terrain="pool", card_list=card_list,
                        tiles=supported)
    assert action == Action("plant", (3, 3), "cob_cannon", 1, reason="formation")


def test_card_missing_from_deck_blocks_planting():
    assert decide_for("peashooter", (1, 1), card_list=cards("sunflower")) is None


# ---------------------------------------------------------------------------
# Default formation ordering across terrains
# ---------------------------------------------------------------------------


def test_day_formation_places_income_first():
    pol = Tactics()
    action = run(pol, card_list=cards("sunflower", "peashooter", "wall_nut"))
    assert action == Action("plant", (1, 1), "sunflower", 1, reason="formation")
    filled = {(1, 1): Tile(plant="sunflower")}
    action = run(pol, card_list=cards("sunflower", "peashooter", "wall_nut"), tiles=filled)
    assert action == Action("plant", (2, 1), "sunflower", 1, reason="formation")


def test_threatened_lane_skips_income_and_gets_defense_first():
    tiles = {(r, 1): Tile(plant="sunflower") for r in (1, 2, 3, 5)}
    pol = Tactics()
    action = run(pol, card_list=cards("sunflower", "peashooter"),
                 tiles=tiles, threats=(Threat(4, 7),))
    assert action == Action("plant", (4, 3), "peashooter", 2, reason="formation")


def test_night_formation_prefers_sun_shroom_and_night_attackers():
    pol = Tactics()
    action = run(pol, terrain="night", card_list=cards("sun_shroom", "fume_shroom"))
    assert action == Action("plant", (1, 1), "sun_shroom", 1, reason="formation")
    tiles = {(r, 1): Tile(plant="sun_shroom") for r in range(1, 6)}
    action = run(pol, terrain="night", card_list=cards("sun_shroom", "fume_shroom"),
                 tiles=tiles)
    assert action == Action("plant", (1, 3), "fume_shroom", 2, reason="formation")
    # Without sun_shroom the engine falls back to sunflower.
    action = run(pol, terrain="night", card_list=cards("sunflower", "fume_shroom"))
    assert action.plant == "sunflower"


def test_fog_behaves_as_night_with_six_rows():
    pol = Tactics()
    action = run(pol, terrain="fog", card_list=cards("sun_shroom", "fume_shroom"))
    assert action == Action("plant", (1, 1), "sun_shroom", 1, reason="formation")
    # Row 6 exists on fog; threat there is defended.
    action = run(Tactics(formation=[]), terrain="fog", card_list=cards("wall_nut"),
                 threats=(Threat(6, 2),))
    assert action == Action("plant", (6, 1), "wall_nut", 1, reason="intercept")


def test_roof_formation_uses_catapults_and_requires_flower_pot():
    pol = Tactics()
    assert run(pol, terrain="roof", card_list=cards("peashooter", "cabbage_pult")) is None
    action = run(pol, terrain="roof", card_list=cards("peashooter", "cabbage_pult",
                                                      "flower_pot"))
    assert action == Action("plant", (1, 3), "flower_pot", 3,
                            reason="support cabbage_pult")


def test_pool_formation_skips_water_rows_without_lily_pad():
    tiles = {(1, 3): Tile(plant="peashooter"), (2, 3): Tile(plant="peashooter")}
    no_lily = run(Tactics(), terrain="pool", card_list=cards("peashooter"), tiles=tiles)
    assert no_lily == Action("plant", (5, 3), "peashooter", 1, reason="formation")
    with_lily = run(Tactics(), terrain="pool", card_list=cards("peashooter", "lily_pad"),
                    tiles=tiles)
    assert with_lily == Action("plant", (3, 3), "lily_pad", 2,
                               reason="support peashooter")


def test_formation_wall_columns():
    assert run(Tactics(), card_list=cards("wall_nut")) == Action(
        "plant", (1, 6), "wall_nut", 1, reason="formation")
    assert run(Tactics(), card_list=cards("tall_nut")) == Action(
        "plant", (1, 6), "tall_nut", 1, reason="formation")
    assert run(Tactics(), card_list=cards("wall_nut", "tall_nut")).plant == "wall_nut"


def test_cloudy_suspends_income_loop_and_prefers_attackers():
    pol = Tactics()
    action = run(pol, card_list=cards("sunflower", "peashooter"), cloudy=True)
    assert action == Action("plant", (1, 3), "peashooter", 2, reason="formation")
    action = run(pol, card_list=cards("sunflower"), cloudy=True)
    assert action == Action("plant", (1, 1), "sunflower", 1, reason="formation")


def test_explicit_formation_order_is_respected():
    pol = Tactics(formation=[("wall_nut", 1, 6), ("sunflower", 1, 1)])
    action = run(pol, card_list=cards("sunflower", "wall_nut"))
    assert action == Action("plant", (1, 6), "wall_nut", 2, reason="formation")


def test_default_formation_returns_none_when_everything_is_blocked():
    tiles = {(r, c): Tile(plant="sunflower") for r in range(1, 6) for c in (1, 2)}
    assert run(Tactics(), card_list=cards("sunflower"), tiles=tiles) is None
    assert run(Tactics(), card_list=()) is None


# ---------------------------------------------------------------------------
# defend(): intercepts, priority, cob fire
# ---------------------------------------------------------------------------


def test_defend_no_threats_returns_none_with_empty_formation():
    assert run(Tactics(formation=[]), card_list=cards("wall_nut")) is None


def test_defend_filters_dead_and_out_of_range_threats():
    pol = Tactics(formation=[])
    threats = (Threat(2, 1, hp=0), Threat(2, 1, hp=-1), Threat(6, 1), Threat(0, 1))
    assert run(pol, card_list=cards("wall_nut"), threats=threats) is None
    # Row 6 is valid on pool/fog.
    assert run(pol, terrain="pool", card_list=cards("wall_nut"),
               threats=(Threat(6, 1),)).cell == (6, 1)
    assert run(pol, terrain="fog", card_list=cards("wall_nut"),
               threats=(Threat(6, 1),)).cell == (6, 1)


def test_defend_skips_regular_zombies_beyond_column_five():
    pol = Tactics(formation=[])
    assert run(pol, card_list=cards("wall_nut"), threats=(Threat(2, 6),)) is None
    assert run(pol, card_list=cards("wall_nut"), threats=(Threat(2, 5.01),)) is None
    assert run(pol, card_list=cards("wall_nut"),
               threats=(Threat(2, 5.0),)) == Action(
        "plant", (2, 4), "wall_nut", 1, reason="intercept")


@pytest.mark.parametrize("names,expected", [
    (("wall_nut",), "wall_nut"),
    (("squash", "wall_nut"), "squash"),
    (("jalapeno", "wall_nut"), "jalapeno"),
    (("tall_nut", "wall_nut"), "wall_nut"),
    (("tall_nut",), "tall_nut"),
    (("cherry_bomb", "jalapeno"), "cherry_bomb"),
])
def test_defend_intercept_priority(names, expected):
    action = run(Tactics(formation=[]), card_list=cards(*names),
                 threats=(Threat(2, 4),))
    assert action == Action("plant", (2, 3), expected, names.index(expected) + 1,
                            reason="intercept")


def test_tangle_kelp_only_works_on_water_and_falls_through_to_squash():
    pol = Tactics(formation=[])
    on_water = run(pol, terrain="pool", card_list=cards("tangle_kelp", "squash"),
                   threats=(Threat(3, 4),))
    assert on_water == Action("plant", (3, 3), "tangle_kelp", 1, reason="intercept")
    on_land = run(pol, card_list=cards("tangle_kelp", "squash"), threats=(Threat(2, 4),))
    assert on_land == Action("plant", (2, 3), "squash", 2, reason="intercept")


def test_defend_tries_column_before_target_then_target_column():
    pol = Tactics(formation=[])
    occupied = {(2, 3): Tile(plant="sunflower")}
    action = run(pol, card_list=cards("wall_nut"), tiles=occupied, threats=(Threat(2, 4),))
    assert action == Action("plant", (2, 4), "wall_nut", 1, reason="intercept")
    blocked = {(2, 3): Tile(plant="sunflower"), (2, 4): Tile(plant="sunflower")}
    assert run(pol, card_list=cards("wall_nut"), tiles=blocked,
               threats=(Threat(2, 4),)) is None


def test_defend_clamps_threat_center_columns():
    pol = Tactics(formation=[])
    low = run(pol, card_list=cards("wall_nut"), threats=(Threat(2, 0.2),))
    assert low == Action("plant", (2, 1), "wall_nut", 1, reason="intercept")


def test_balloon_defense_prefers_blover_and_ignores_column_cutoff():
    pol = Tactics(formation=[])
    assert run(pol, card_list=cards("blover", "cactus"),
               threats=(Threat(2, 8, kind="balloon"),)) == Action(
        "plant", (2, 7), "blover", 1, reason="intercept")
    assert run(pol, card_list=cards("cactus"),
               threats=(Threat(2, 8, kind="balloon"),)) == Action(
        "plant", (2, 7), "cactus", 1, reason="intercept")
    assert run(pol, card_list=cards("blover", "cactus"),
               threats=(Threat(2, 2, kind="balloon"),)) == Action(
        "plant", (2, 1), "blover", 1, reason="intercept")
    # Threat beyond column 9 clamps to column 9 -> tries columns 8 and 9.
    far = run(pol, card_list=cards("cactus"), threats=(Threat(2, 12, kind="balloon"),))
    assert far == Action("plant", (2, 8), "cactus", 1, reason="intercept")


def test_balloon_on_roof_needs_flower_pot_for_blover():
    pol = Tactics(formation=[])
    assert run(pol, terrain="roof", card_list=cards("blover"),
               threats=(Threat(2, 8, kind="balloon"),)) is None
    action = run(pol, terrain="roof", card_list=cards("blover", "flower_pot"),
                 threats=(Threat(2, 8, kind="balloon"),))
    assert action == Action("plant", (2, 7), "flower_pot", 2,
                            reason="support blover")


def test_gargantuar_ignores_column_cutoff_but_not_balloon_options():
    pol = Tactics(formation=[])
    action = run(pol, card_list=cards("jalapeno"),
                 threats=(Threat(2, 7, kind="gargantuar"),))
    assert action == Action("plant", (2, 6), "jalapeno", 1, reason="intercept")
    # blover is not offered for non-balloon threats.
    assert run(pol, card_list=cards("blover"),
               threats=(Threat(2, 3, kind="gargantuar"),)) is None


def test_ready_cob_fires_before_other_defense():
    tiles = {(1, 1): Tile(plant="cob_cannon", cob_ready=True)}
    action = run(Tactics(formation=[]), card_list=cards("squash"), tiles=tiles,
                 threats=(Threat(2, 3, hp=1), Threat(2, 3.5, hp=3)))
    assert action == Action("fire", (1, 1), target=(2, 3), reason="cluster")


def test_unready_cob_falls_through_to_normal_defense():
    tiles = {(1, 1): Tile(plant="cob_cannon", cob_ready=False)}
    action = run(Tactics(formation=[]), card_list=cards("squash"), tiles=tiles,
                 threats=(Threat(2, 3),))
    assert action == Action("plant", (2, 2), "squash", 1, reason="intercept")


def test_cob_target_maximizes_nearby_threat_hp():
    tiles = {(1, 1): Tile(plant="cob_cannon", cob_ready=True)}
    action = run(Tactics(formation=[]), card_list=cards("squash"), tiles=tiles,
                 threats=(Threat(1, 2, hp=1), Threat(5, 8, hp=10)))
    assert action == Action("fire", (1, 1), target=(5, 8), reason="cluster")


def test_cob_fires_at_far_threats_and_picks_first_ready_cannon():
    tiles = {
        (2, 3): Tile(plant="cob_cannon", cob_ready=True),
        (1, 1): Tile(plant="cob_cannon", cob_ready=True),
    }
    action = run(Tactics(formation=[]), card_list=(), tiles=tiles,
                 threats=(Threat(2, 9),))
    assert action == Action("fire", (1, 1), target=(2, 9), reason="cluster")


def test_threats_sorted_by_col_then_hp_desc_then_row():
    pol = Tactics(formation=[])
    # Lowest column wins even if a higher-hp threat exists further right.
    assert run(pol, card_list=cards("wall_nut"),
               threats=(Threat(2, 4), Threat(1, 2))) == Action(
        "plant", (1, 1), "wall_nut", 1, reason="intercept")
    # Same column: higher hp first.
    assert run(pol, card_list=cards("wall_nut"),
               threats=(Threat(1, 3, hp=1), Threat(2, 3, hp=5))) == Action(
        "plant", (2, 2), "wall_nut", 1, reason="intercept")
    # Same column and hp: lower row first.
    assert run(pol, card_list=cards("wall_nut"),
               threats=(Threat(3, 3, hp=5), Threat(1, 3, hp=5))) == Action(
        "plant", (1, 2), "wall_nut", 1, reason="intercept")


# ---------------------------------------------------------------------------
# choose(): overall ordering and conveyor fallback
# ---------------------------------------------------------------------------


def test_choose_defense_before_repair():
    tiles = {(1, 1): Tile(pumpkin_hp=0.1)}
    action = run(Tactics(formation=[]), card_list=cards("pumpkin", "squash"),
                 tiles=tiles, threats=(Threat(2, 3),))
    assert action == Action("plant", (2, 2), "squash", 2, reason="intercept")


def test_choose_repair_before_wake():
    tiles = {
        (1, 1): Tile(plant="fume_shroom", asleep=True),
        (1, 2): Tile(pumpkin_hp=0.2),
    }
    action = run(Tactics(), card_list=cards("pumpkin", "coffee_bean"), tiles=tiles)
    assert action == Action("plant", (1, 2), "pumpkin", 1, reason="repair")


def test_choose_wake_before_formation_on_day():
    tiles = {(1, 1): Tile(plant="fume_shroom", asleep=True)}
    action = run(Tactics(), card_list=cards("coffee_bean", "peashooter"), tiles=tiles)
    assert action == Action("plant", (1, 1), "coffee_bean", 1, reason="wake")
    # On night the wake step is skipped and formation proceeds.
    action = run(Tactics(), terrain="night", card_list=cards("coffee_bean", "peashooter"),
                 tiles=tiles)
    assert action == Action("plant", (1, 3), "peashooter", 2, reason="formation")


def test_choose_conveyor_formation_before_conveyor_fallback():
    action = run(Tactics(), sun=0, conveyor=True,
                 card_list=cards("sunflower", "jalapeno"))
    assert action == Action("plant", (1, 1), "sunflower", 1, reason="formation")


def test_choose_conveyor_fallback_plants_non_bombs_on_first_valid_cell():
    tiles = {(r, 3): Tile(plant="peashooter") for r in range(1, 6)}
    action = run(Tactics(), sun=0, conveyor=True, card_list=cards("peashooter"),
                 tiles=tiles)
    assert action == Action("plant", (1, 1), "peashooter", 1, reason="conveyor")
    # Card order decides which available card is consumed first.
    action = run(Tactics(), sun=0, conveyor=True,
                 card_list=cards("jalapeno", "peashooter"), tiles=tiles)
    assert action == Action("plant", (1, 1), "peashooter", 2, reason="conveyor")


@pytest.mark.parametrize("bomb", [
    "jalapeno", "squash", "cherry_bomb", "blover", "doom_shroom", "ice_shroom",
])
def test_choose_conveyor_never_spends_bombs_on_empty_lawn(bomb):
    tiles = {(r, 3): Tile(plant="peashooter") for r in range(1, 6)}
    assert run(Tactics(), sun=0, conveyor=True, card_list=cards(bomb),
               tiles=tiles) is None


def test_choose_conveyor_requires_ready_cards():
    assert run(Tactics(), sun=0, conveyor=True,
               card_list=(Card("peashooter", 1, 100, False),)) is None


def test_choose_does_not_mutate_board_tiles():
    tiles = {(1, 1): Tile(plant="sunflower")}
    snapshot = dict(tiles)
    run(Tactics(), card_list=cards("sunflower", "peashooter"), tiles=tiles)
    assert tiles == snapshot
    assert tiles[(1, 1)] == Tile(plant="sunflower")
