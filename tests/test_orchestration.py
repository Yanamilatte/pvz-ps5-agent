"""Tests for T0/T1 macros, 38-trophy planner, pvz-ctl CLI and pvz-mcp server.

Everything here is offline: fake controllers/servos and a fake runtime module.
No TCP connection, shared memory, subprocess bridge or real controller input.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from pvz_agent.control.grid_servo import Feedback, GridServo, ServoError
from pvz_agent.engine import macros as macros_mod
from pvz_agent.engine.macros import (
    EASTER_EGGS,
    PROFILES,
    GardenPlant,
    MacroContext,
    PlantedPlant,
    WorldState,
    Zombie,
    coerce_state,
    get_profile,
    list_profiles,
    macro_easter_egg,
    macro_good_morning,
    macro_last_mown_standing,
    macro_money_farm,
    macro_penny_pincher,
    macro_pyromaniac,
    macro_spudow,
    macro_standard_level,
    macro_sunny_days,
    macro_towering_wisdom,
    macro_zen_garden,
    run_profile,
)
from pvz_agent.planner import (
    CARD_PRESETS,
    PLANTS,
    TIER_ORDER,
    TROPHIES,
    TROPHY_ORDER,
    CardConstraints,
    DAGError,
    ProgressError,
    ProgressStore,
    Scheduler,
    generate_card_strategy,
    get_trophy,
    is_plant_allowed,
    next_available,
    resolve_trophy_id,
    tier_counts,
    topological_order,
    validate_dag,
)
from pvz_agent.planner.cards import (
    EXPLOSIVE_PLANTS,
    LOBBED_PLANTS,
    MUSHROOM_PLANTS,
    PEA_PLANTS,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeServo:
    def __init__(self, hook=None):
        self.calls: list[tuple] = []
        self.hook = hook

    def _call(self, *call):
        self.calls.append(call)
        if self.hook is not None:
            self.hook(*call)

    def move_to(self, row, col):
        self._call("move_to", row, col)
        return SimpleNamespace(cell=(row, col), slot=1, seq=1, reticle=None, active=True)

    def select_slot(self, slot):
        self._call("select_slot", slot)
        return SimpleNamespace(slot=slot, seq=2, cell=(1, 1), reticle=None, active=True)

    def plant(self, slot, row, col):
        self._call("plant", slot, row, col)

    def shovel(self, row, col):
        self._call("shovel", row, col)

    def press(self, button):
        self._call("press", button)

    def sweep(self, x, y, duration_ms=120):
        self._call("sweep", x, y, duration_ms)


class ExplodingClient:
    """Any access proves the dry run touched the controller."""

    def __getattr__(self, name):
        raise AssertionError(f"dry run touched client.{name}")


class FakeClock:
    def __init__(self, step: float = 0.001):
        self.t = 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


def _json_roundtrip(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _fake_runtime(monkeypatch, result=None, recorder=None):
    module = types.ModuleType("pvz_agent.runtime")
    calls: list[tuple] = []

    def fake_run(profile, seconds, execute):
        calls.append((profile, seconds, execute))
        if recorder is not None:
            recorder.append((profile, seconds, execute))
        if result is not None:
            return result
        return {
            "status": "dry_run",
            "profile": profile,
            "seconds": seconds,
            "execute": execute,
        }

    module.run = fake_run
    monkeypatch.setitem(sys.modules, "pvz_agent.runtime", module)
    return calls


def _tool_payload(result):
    """Extract JSON from a FastMCP 1.x/2.x call_tool result."""
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and structured:
        if set(structured) == {"result"}:
            return structured["result"]
        return structured
    content = getattr(result, "content", result)
    if isinstance(content, (list, tuple)) and content:
        text = getattr(content[0], "text", None)
        if text is not None:
            return json.loads(text)
    if isinstance(content, str):
        return json.loads(content)
    raise AssertionError(f"cannot decode tool result: {result!r}")


def _call_tool(server, name, arguments=None):
    return _tool_payload(asyncio.run(server.call_tool(name, arguments or {})))


# ---------------------------------------------------------------------------
# Planner: 38-trophy DAG
# ---------------------------------------------------------------------------


def test_trophy_catalog_has_all_38_trophies_in_tiers():
    assert len(TROPHIES) == 38
    assert len(TROPHY_ORDER) == 38
    assert tier_counts() == {"T0": 2, "T1": 8, "T2": 11, "T3": 9, "T4": 5, "T5": 3}
    assert validate_dag() is True
    order = topological_order()
    assert len(order) == 38
    assert set(order) == set(TROPHIES)
    assert order[-1] == "the_complete_zombie"
    # Prerequisites always appear before dependents.
    position = {tid: i for i, tid in enumerate(order)}
    for trophy in TROPHIES.values():
        for dep in trophy.depends_on:
            assert position[dep] < position[trophy.id]


def test_trophy_names_and_grades_match_plan_document():
    plan = (Path(__file__).resolve().parents[1] / "docs" / "PLAN.md").read_text(encoding="utf-8")
    for trophy in TROPHIES.values():
        assert trophy.name in plan, f"{trophy.name!r} missing from docs/PLAN.md"
    assert TROPHIES["the_complete_zombie"].grade == "platinum"
    assert TROPHIES["second_life"].grade == "gold"
    assert TROPHIES["morticulturalist"].grade == "silver"
    assert TROPHIES["spudow"].grade == "bronze"
    for trophy in TROPHIES.values():
        assert trophy.tier in TIER_ORDER
        assert re.fullmatch(r"[a-z0-9_]+", trophy.id)
    platinum = TROPHIES["the_complete_zombie"]
    assert set(platinum.depends_on) == set(TROPHIES) - {"the_complete_zombie"}


def test_validate_dag_detects_cycles_and_unknown_dependencies():
    original = TROPHIES["spudow"]
    cyclic = dict(TROPHIES)
    cyclic["spudow"] = type(original)(
        id=original.id,
        name=original.name,
        tier=original.tier,
        grade=original.grade,
        description=original.description,
        depends_on=("pyromaniac",),
        profiles=original.profiles,
        card_preset=original.card_preset,
    )
    cyclic["pyromaniac"] = type(original)(
        id="pyromaniac",
        name="Pyromaniac",
        tier="T1",
        grade="bronze",
        description="cycle",
        depends_on=("spudow",),
    )
    with pytest.raises(DAGError):
        validate_dag(cyclic)
    broken = dict(TROPHIES)
    broken["spudow"] = type(original)(
        id=original.id,
        name=original.name,
        tier=original.tier,
        grade=original.grade,
        description=original.description,
        depends_on=("does_not_exist",),
    )
    with pytest.raises(DAGError):
        validate_dag(broken)


def test_next_available_respects_dependencies():
    initial = {t.id for t in next_available()}
    assert {"life_half_empty", "life_half_full", "spudow", "home_lawn_security", "i_win"} <= initial
    assert "ask_me_about_mustache_mode" not in initial
    assert "second_life" not in initial
    assert "life_well_lived" not in initial
    assert "the_complete_zombie" not in initial

    after_adventure = {t.id for t in next_available(["home_lawn_security"])}
    assert {"ask_me_about_mustache_mode", "second_life", "cryptozombologist", "final_rest", "immortal", "morticulturalist"} <= after_adventure
    assert "life_well_lived" not in after_adventure

    after_final = {t.id for t in next_available(["home_lawn_security", "final_rest"])}
    assert "life_well_lived" in after_final

    everything_else = set(TROPHIES) - {"the_complete_zombie"}
    final_available = next_available(everything_else)
    assert [t.id for t in final_available] == ["the_complete_zombie"]
    assert next_available(set(TROPHIES)) == []


def test_resolve_trophy_id_by_name_and_id():
    assert resolve_trophy_id("spudow") == "spudow"
    assert resolve_trophy_id("SPUDOW!") == "spudow"
    assert resolve_trophy_id("Don't Pea In The Pool") == "dont_pea_in_the_pool"
    assert resolve_trophy_id("I, Win") == "i_win"
    assert resolve_trophy_id("The Complete Zombie") == "the_complete_zombie"
    assert get_trophy("Sproing! Sproing!").id == "sproing_sproing"
    with pytest.raises(KeyError):
        resolve_trophy_id("not_a_real_trophy")


# ---------------------------------------------------------------------------
# Planner: progress persistence
# ---------------------------------------------------------------------------


def test_progress_store_roundtrip_and_status(tmp_path):
    path = tmp_path / "state" / "progress.json"
    store = ProgressStore(path)
    assert not store.exists()
    assert store.load().completed == {}

    progress = store.mark_completed("SPUDOW!", notes="first zombie")
    assert progress.completed_ids == ["spudow"]
    assert path.exists()
    assert sorted(p.name for p in path.parent.iterdir()) == ["progress.json"]

    reloaded = ProgressStore(path).load()
    assert reloaded.is_completed("spudow")
    assert reloaded.completed["spudow"]["notes"] == "first zombie"
    assert reloaded.completed["spudow"]["completed_at"]

    status = store.status()
    assert status["total"] == 38
    assert status["completed_count"] == 1
    assert status["remaining"] == 37
    assert status["tiers"]["T1"] == {"completed": 1, "total": 8}
    assert status["platinum_unlocked"] is False
    assert "spudow" in status["completed"]
    _json_roundtrip(status)

    store.mark_incomplete("spudow")
    assert store.load().completed == {}
    with pytest.raises(KeyError):
        store.mark_completed("unknown_trophy")
    assert store.load().completed == {}


def test_progress_store_rejects_corrupt_and_unknown_entries(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProgressError):
        ProgressStore(bad_json).load()

    unknown = tmp_path / "unknown.json"
    unknown.write_text(
        json.dumps({"version": 1, "completed": {"made_up": {"completed_at": ""}}}),
        encoding="utf-8",
    )
    with pytest.raises(ProgressError):
        ProgressStore(unknown).load()

    future = tmp_path / "future.json"
    future.write_text(json.dumps({"version": 99, "completed": {}}), encoding="utf-8")
    with pytest.raises(ProgressError):
        ProgressStore(future).load()


def test_progress_path_env_override(monkeypatch, tmp_path):
    from pvz_agent.planner.progress import default_progress_path

    target = tmp_path / "custom" / "progress.json"
    monkeypatch.setenv("PVZ_PROGRESS_PATH", str(target))
    assert default_progress_path() == target
    assert ProgressStore().path == target


def test_scheduler_lists_trophies_and_recommends(tmp_path):
    store = ProgressStore(tmp_path / "progress.json")
    scheduler = Scheduler(store)
    assert len(scheduler.list_trophies()) == 38
    assert [t["id"] for t in scheduler.list_trophies(tier="T0")] == [
        "life_half_empty",
        "life_half_full",
    ]
    assert len(scheduler.list_trophies(status="available")) > 0
    assert scheduler.list_trophies(status="completed") == []

    recommendation = scheduler.recommend("pyromaniac")
    assert recommendation["status"] == "available"
    assert recommendation["card_strategy"]["plants"] == [
        "potato_mine",
        "cherry_bomb",
        "jalapeno",
        "doom_shroom",
    ]
    assert set(recommendation["card_strategy"]["plants"]) <= EXPLOSIVE_PLANTS

    done = scheduler.mark_complete("spudow")
    assert done["status"]["completed_count"] == 1
    assert done["completed_at"]
    assert any(t["id"] == "spudow" for t in scheduler.list_trophies(status="completed"))
    assert all(t["id"] != "spudow" for t in scheduler.next_tasks())
    assert len(scheduler.plan()) == 38
    assert scheduler.mark_incomplete("spudow")["completed"] is False

    with pytest.raises(ValueError):
        scheduler.list_trophies(tier="T9")
    with pytest.raises(ValueError):
        scheduler.list_trophies(status="bogus")


# ---------------------------------------------------------------------------
# Planner: ban-constrained card strategy generator
# ---------------------------------------------------------------------------


def test_plant_catalog_is_snake_case_and_consistent():
    assert len(PLANTS) == 49
    for name, plant in PLANTS.items():
        assert name == plant.name
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name)
        assert plant.cost >= 0
        assert plant.categories
    assert {"potato_mine", "cherry_bomb", "jalapeno", "doom_shroom"} <= EXPLOSIVE_PLANTS
    assert "squash" not in EXPLOSIVE_PLANTS
    assert {"wall_nut", "tall_nut", "pumpkin"} <= set(PLANTS)
    assert {"peashooter", "snow_pea", "repeater", "threepeater", "split_pea", "gatling_pea"} == set(
        PEA_PLANTS
    )
    assert {"cabbage_pult", "kernel_pult", "melon_pult", "winter_melon"} == set(LOBBED_PLANTS)
    assert "coffee_bean" in MUSHROOM_PLANTS


@pytest.mark.parametrize(
    ("preset", "forbidden"),
    [
        ("pyromaniac", lambda name: name not in EXPLOSIVE_PLANTS),
        ("good_morning", lambda name: name not in MUSHROOM_PLANTS),
        ("dont_pea_in_the_pool", lambda name: name in PEA_PLANTS),
        ("no_fungus_among_us", lambda name: name in MUSHROOM_PLANTS),
        ("grounded", lambda name: name in LOBBED_PLANTS),
        ("wall_not_attack", lambda name: name in {"wall_nut", "tall_nut", "pumpkin"}),
        ("sproing_sproing", lambda name: name in {"tall_nut", "magnet_shroom", "gold_magnet"}),
    ],
)
def test_card_presets_enforce_bans(preset, forbidden):
    strategy = generate_card_strategy(preset=preset)
    assert strategy.preset == preset
    assert 1 <= len(strategy.picks) <= strategy.max_slots
    assert [pick.slot for pick in strategy.picks] == list(range(1, len(strategy.picks) + 1))
    assert strategy.total_cost == sum(pick.cost for pick in strategy.picks)
    assert strategy.total_cost == sum(PLANTS[p].cost for p in strategy.plants)
    for pick in strategy.picks:
        assert not forbidden(pick.plant), f"{pick.plant} violates preset {preset}"
        assert pick.plant in PLANTS
    assert strategy.plants == [p.plant for p in strategy.picks]
    _json_roundtrip(strategy.to_dict())


def test_card_strategy_merges_constraints_budget_slots_and_seeds():
    positional = generate_card_strategy("pyromaniac")
    assert positional.preset == "pyromaniac"
    assert set(positional.plants) <= EXPLOSIVE_PLANTS

    strategy = generate_card_strategy(
        preset="pyromaniac",
        banned_plants=["cherry_bomb"],
        max_slots=2,
        sun_budget=150,
    )
    assert "cherry_bomb" not in strategy.plants
    assert len(strategy.picks) <= 2
    assert strategy.total_cost <= 150
    assert set(strategy.plants) <= EXPLOSIVE_PLANTS

    with pytest.raises(ValueError):
        generate_card_strategy(preset="pyromaniac", required_plants=["cherry_bomb"], banned_plants=["cherry_bomb"])
    with pytest.raises(ValueError):
        generate_card_strategy(required_plants=["potato_mine"], seeds=["sunflower", "peashooter"])
    with pytest.raises(ValueError):
        generate_card_strategy(required_plants=["cherry_bomb"], sun_budget=100)
    with pytest.raises(ValueError):
        generate_card_strategy(
            required_plants=["sunflower", "peashooter", "wall_nut", "potato_mine"],
            max_slots=3,
        )
    with pytest.raises(ValueError):
        generate_card_strategy(preset="no_such_preset")
    with pytest.raises(ValueError):
        generate_card_strategy(banned_plants=["not_a_plant"])
    with pytest.raises(ValueError):
        generate_card_strategy(banned_categories=["not_a_category"])

    seeds = ["kernel_pult", "sunflower", "wall_nut", "cabbage_pult"]
    from_tray = generate_card_strategy(seeds=seeds, max_slots=10)
    assert set(from_tray.plants) <= set(seeds)
    assert len(from_tray.plants) == len(seeds)

    required = generate_card_strategy(
        preset="spudow",
        required_plants=["potato_mine"],
        preferred_plants=["wall_nut"],
        max_slots=2,
    )
    assert required.plants == ["potato_mine", "wall_nut"]
    assert required.picks[0].reason == "required"
    assert required.picks[1].reason == "preferred"

    explicit = generate_card_strategy(
        preset="dont_pea_in_the_pool",
        only_categories=["instant"],
        seeds=["peashooter", "jalapeno", "cherry_bomb", "squash", "sunflower"],
    )
    assert set(explicit.plants) <= {"jalapeno", "cherry_bomb", "squash"}
    assert not set(explicit.plants) & PEA_PLANTS

    default = generate_card_strategy(max_slots=10)
    assert len(default.plants) == 10
    assert default.picks[0].slot == 1
    assert default.max_slots == 10
    assert len(default.to_dict()["picks"]) == 10


def test_is_plant_allowed_helper():
    assert is_plant_allowed("sunflower", CARD_PRESETS["no_fungus_among_us"])
    assert not is_plant_allowed("puff_shroom", CARD_PRESETS["no_fungus_among_us"])
    assert is_plant_allowed("puff_shroom", allowed_plants=["puff_shroom"])
    assert not is_plant_allowed("sunflower", allowed_plants=["puff_shroom"])
    assert is_plant_allowed("cherry_bomb", only_categories=["explosive"])
    assert not is_plant_allowed("peashooter", only_categories=["explosive"])
    assert not is_plant_allowed("wall_nut", banned_plants=["wall_nut"])
    with pytest.raises(ValueError):
        is_plant_allowed("made_up_plant")


# ---------------------------------------------------------------------------
# Macros: registry, state coercion and dry-run safety
# ---------------------------------------------------------------------------


def test_profile_registry_covers_t0_and_t1_scripts():
    required = {
        "t0_mustache_mode",
        "t0_retro_zombies",
        "t0_crab_head",
        "t0_easter_eggs",
        "t1_spudow",
        "t1_last_mown_standing",
        "t1_pyromaniac",
        "t1_good_morning",
        "t1_single_level",
        "t1_penny_pincher",
        "t1_money_farm",
        "t1_sunny_days",
        "t1_towering_wisdom",
        "t1_zen_garden",
    }
    assert required <= set(PROFILES)
    metadata = list_profiles()
    assert len(metadata) == len(PROFILES)
    for item in metadata:
        assert re.fullmatch(r"[a-z0-9_]+", item["name"])
        assert item["tier"] in ("T0", "T1")
        assert item["trophies"]
        for trophy in item["trophies"]:
            assert resolve_trophy_id(trophy) == trophy
    _json_roundtrip(metadata)
    assert get_profile("T1_SPUDOW").name == "t1_spudow"
    with pytest.raises(KeyError):
        get_profile("does_not_exist")
    for key in EASTER_EGGS:
        assert key in ("mustache", "retro_zombies", "crab_head")


def test_coerce_state_accepts_dict_duck_type_and_tuple_fields():
    raw = {
        "screen": "LEVEL",
        "sun": "150",
        "seeds": ["sunflower", "potato_mine"],
        "zombies": [{"row": 3, "col": 7.5}, (2, 8.0, "conehead")],
        "plants": [(1, 1, "sunflower", False), {"row": 3, "col": 5, "plant": "potato_mine"}],
        "unlocked_trophies": "SPUDOW!",
        "trophies": ["ignored because unlocked_trophies wins"],
    }
    state = coerce_state(raw)
    assert state.screen == "level"
    assert state.sun == 150
    assert state.seeds == ("sunflower", "potato_mine")
    assert state.zombies == (Zombie(3, 7.5), Zombie(2, 8.0, "conehead"))
    assert state.plants[0] == PlantedPlant(1, 1, "sunflower", False)
    assert state.plants[1].plant == "potato_mine"
    assert state.unlocked_trophies == ("SPUDOW!",)
    duck = SimpleNamespace(screen="pause", retro_flags={"mustache": True}, menu_selection="mustache")
    coerced = coerce_state(duck)
    assert coerced.screen == "pause"
    assert coerced.retro_flags == {"mustache": True}
    assert coerced.menu_selection == "mustache"
    assert coerce_state(None) is None


def test_all_profiles_dry_run_never_touch_client_and_are_json_serialisable():
    states = {
        "t0_mustache_mode": WorldState(screen="level"),
        "t0_retro_zombies": WorldState(screen="level"),
        "t0_crab_head": WorldState(screen="level"),
        "t0_easter_eggs": WorldState(screen="level"),
        "t1_spudow": WorldState(
            screen="level", sun=50, seeds=("potato_mine",), zombies=(Zombie(3, 7.0),)
        ),
        "t1_last_mown_standing": WorldState(screen="level"),
        "t1_pyromaniac": WorldState(
            screen="level", sun=200, seeds=("cherry_bomb",), zombies=(Zombie(3, 7.0),)
        ),
        "t1_good_morning": WorldState(screen="level", sun=100, seeds=("sun_shroom",)),
        "t1_single_level": WorldState(screen="level", sun=100, seeds=("sunflower",)),
        "t1_penny_pincher": WorldState(screen="level", sun=100, seeds=("marigold",)),
        "t1_money_farm": WorldState(screen="level", sun=100, seeds=("marigold",)),
        "t1_sunny_days": WorldState(screen="level", sun=100, seeds=("sunflower",)),
        "t1_towering_wisdom": WorldState(
            screen="tree_of_wisdom", tree_height=0, tree_food=1, coins=3000
        ),
        "t1_zen_garden": WorldState(
            screen="zen_garden", garden=(GardenPlant(1, "marigold", ("water",)),)
        ),
    }
    assert set(states) == set(PROFILES)
    for name in PROFILES:
        result = run_profile(
            name,
            sense=lambda s=states[name]: s,
            execute=False,
            client=ExplodingClient(),
            seconds=1.0,
            clock=FakeClock(),
            sleep_fn=lambda dt: None,
        )
        assert isinstance(result, dict)
        assert result["profile"] == name
        assert result["execute"] is False
        assert result["status"] == "dry_run", (name, result)
        if name != "t1_last_mown_standing":  # intentionally holds fire (no actions)
            assert result["actions"], name
        _json_roundtrip(result)


# ---------------------------------------------------------------------------
# Macros: T0 easter eggs
# ---------------------------------------------------------------------------


def test_t0_easter_egg_real_grid_servo_integration():
    class MenuWorld:
        def __init__(self):
            self.seq = 0
            self.screen = "level"
            self.options = ["retro_glasses", "mustache", "retro_zombies", "crab_head", "back"]
            self.selection = "retro_glasses"
            self.flags = {"mustache": False}
            self.pressed = []

        def press(self, button):
            self.seq += 1
            self.pressed.append(button)
            if button == "options":
                self.screen = "pause" if self.screen == "level" else "level"
                return
            if self.screen != "pause":
                return
            index = self.options.index(self.selection)
            if button == "dpad_down":
                self.selection = self.options[(index + 1) % len(self.options)]
            elif button == "cross" and self.selection in self.flags:
                self.flags[self.selection] = True

        def pulse(self, buttons, *, hold_ms, after_ms):
            for button in buttons:
                self.press(button)

        def sweep_stick(self, left_x, left_y, duration_ms):
            raise AssertionError("easter egg macro must not sweep the stick")

        def feedback(self):
            self.seq += 1
            return Feedback(seq=self.seq, cell=(1, 1), slot=1, reticle=None, active=True)

        def sense(self):
            if self.screen == "level":
                return WorldState(screen="level")
            return WorldState(
                screen="pause",
                menu_selection=self.selection,
                retro_flags=dict(self.flags),
            )

    world = MenuWorld()
    servo = GridServo(world, world.feedback, rows=5, slots=10)
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=world.sense,
        params={"targets": ("mustache",)},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_easter_egg(ctx)
    assert result["status"] == "completed"
    assert world.flags["mustache"] is True
    assert world.pressed == ["options", "dpad_down", "cross", "options"]
    assert world.screen == "level"
    assert [a["action"] for a in result["actions"]] == ["press", "press", "press", "press"]


def test_t0_easter_egg_already_done_dry_run_and_unconfirmed():
    already = WorldState(
        screen="pause",
        menu_selection="mustache",
        retro_flags={"mustache": True},
    )
    ctx = MacroContext(
        execute=True,
        servo=FakeServo(),
        sense=lambda: already,
        params={"targets": ("mustache",)},
        clock=FakeClock(),
    )
    result = macro_easter_egg(ctx)
    assert result["status"] == "already_done"
    assert result["actions"] == []

    dry = run_profile(
        "t0_easter_eggs",
        sense=lambda: WorldState(screen="level"),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert dry["actions"][0] == {"action": "press", "button": "options"}

    servo = FakeServo()
    stuck = WorldState(screen="pause", menu_selection="mustache", retro_flags={})
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: stuck,
        params={"targets": ("mustache",), "confirm_polls": 2},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_easter_egg(ctx)
    assert result["status"] == "failed"
    assert result["reason"] == "toggle_not_confirmed"
    assert servo.calls == [("press", "cross")]

    # No selection markers: falls back to the configured button sequence.
    fallback_servo = FakeServo()
    fallback_state = WorldState(screen="pause", menu_selection=None, retro_flags={})
    ctx = MacroContext(
        execute=True,
        servo=fallback_servo,
        sense=lambda: fallback_state,
        params={"targets": ("mustache",), "confirm_polls": 2},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_easter_egg(ctx)
    assert result["status"] == "failed"
    assert fallback_servo.calls == [("press", "dpad_down"), ("press", "cross")]

    wrong = MacroContext(
        execute=False,
        sense=lambda: WorldState(screen="main_menu"),
        params={"targets": ("mustache",)},
        clock=FakeClock(),
    )
    assert macro_easter_egg(wrong)["status"] == "wrong_screen"


# ---------------------------------------------------------------------------
# Macros: T1 single-level scripts
# ---------------------------------------------------------------------------


def test_spudow_plants_potato_mine_and_completes():
    servo = FakeServo()
    states = [
        WorldState(
            screen="level", sun=50, seeds=("potato_mine",), zombies=(Zombie(3, 7.0),)
        ),
        WorldState(
            screen="level",
            sun=25,
            seeds=("potato_mine",),
            zombies=(Zombie(3, 7.0),),
            plants=(PlantedPlant(3, 5, "potato_mine"),),
        ),
        WorldState(
            screen="level", sun=25, seeds=("potato_mine",), zombies=(), level_cleared=True
        ),
    ]
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: states.pop(0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_spudow(ctx)
    assert result["status"] == "completed"
    assert servo.calls == [("plant", 1, 3, 5)]
    assert result["potato_mine"] == [3, 5]
    assert result["zombie_seen"] is True

    missing_servo = FakeServo()
    ctx = MacroContext(
        execute=True,
        servo=missing_servo,
        sense=lambda: WorldState(
            screen="level", sun=50, seeds=("sunflower",), zombies=(Zombie(3, 7.0),)
        ),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_spudow(ctx)
    assert result["status"] == "missing_seed"
    assert result["plant"] == "potato_mine"
    assert missing_servo.calls == []

    dry = run_profile(
        "t1_spudow",
        sense=lambda: WorldState(
            screen="level", sun=50, seeds=("potato_mine",), zombies=(Zombie(3, 7.0),)
        ),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert dry["actions"][0] == {"action": "plant", "slot": 1, "row": 3, "col": 5}

    no_feedback = run_profile(
        "t1_spudow", sense=lambda: None, execute=False, clock=FakeClock()
    )
    assert no_feedback["status"] == "no_feedback"


def test_last_mown_standing_never_plants():
    servo = FakeServo()
    states = [
        WorldState(screen="level", zombies=(Zombie(3, 2.0),)),
        WorldState(screen="level", zombies=(), level_cleared=True, mowers_used=1),
    ]
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: states.pop(0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_last_mown_standing(ctx)
    assert result["status"] == "completed"
    assert result["mowers_used"] == 1
    assert servo.calls == []

    ctx = MacroContext(
        execute=True,
        servo=FakeServo(),
        sense=lambda: WorldState(screen="level", level_cleared=True, mowers_used=0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_last_mown_standing(ctx)
    assert result["status"] == "failed"
    assert result["reason"] == "mower_not_used"

    dry = run_profile(
        "t1_last_mown_standing",
        sense=lambda: WorldState(screen="level", zombies=(Zombie(3, 2.0),)),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert dry["actions"] == []


def test_pyromaniac_uses_only_explosive_plants():
    servo = FakeServo()
    states = [
        WorldState(
            screen="level",
            sun=300,
            seeds=("peashooter", "cherry_bomb", "potato_mine"),
            ready_slots=(2, 3),
            zombies=(Zombie(3, 6.0), Zombie(3, 7.0), Zombie(3, 8.0)),
        ),
        WorldState(screen="level", sun=150, seeds=("peashooter", "cherry_bomb"), zombies=(), level_cleared=True),
    ]
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: states.pop(0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_pyromaniac(ctx)
    assert result["status"] == "completed"
    assert servo.calls == [("plant", 2, 3, 7)]
    assert all(p["plant"] in EXPLOSIVE_PLANTS for p in result["plants_planted"])

    # Single zombie: cheap potato mine is preferred over cherry bomb.
    single_servo = FakeServo()
    ctx = MacroContext(
        execute=True,
        servo=single_servo,
        sense=lambda: WorldState(
            screen="level",
            sun=300,
            seeds=("cherry_bomb", "potato_mine"),
            zombies=(Zombie(2, 6.4),),
        ),
        params={"max_iterations": 1},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_pyromaniac(ctx)
    assert result["status"] == "timeout"
    assert single_servo.calls[0] == ("plant", 2, 2, 4)

    no_seeds_servo = FakeServo()
    ctx = MacroContext(
        execute=True,
        servo=no_seeds_servo,
        sense=lambda: WorldState(
            screen="level", sun=300, seeds=("peashooter", "sunflower"), zombies=(Zombie(3, 7.0),)
        ),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_pyromaniac(ctx)
    assert result["status"] == "missing_seed"
    assert no_seeds_servo.calls == []


def test_good_morning_only_mushrooms_and_wakes_with_coffee_bean():
    servo = FakeServo()
    states = [
        WorldState(
            screen="level", sun=200, seeds=("sun_shroom", "coffee_bean", "peashooter")
        ),
        WorldState(
            screen="level",
            sun=175,
            seeds=("sun_shroom", "coffee_bean", "peashooter"),
            plants=(PlantedPlant(1, 1, "sun_shroom", True),),
        ),
        WorldState(
            screen="level",
            sun=100,
            seeds=("sun_shroom", "coffee_bean", "peashooter"),
            plants=(PlantedPlant(1, 1, "sun_shroom", False),),
            level_cleared=True,
        ),
    ]
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: states.pop(0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_good_morning(ctx)
    assert result["status"] == "completed"
    assert servo.calls == [("plant", 1, 1, 1), ("plant", 2, 1, 1)]
    assert all(p["plant"] in MUSHROOM_PLANTS for p in result["plants_planted"])
    assert "peashooter" not in [p["plant"] for p in result["plants_planted"]]

    missing_servo = FakeServo()
    ctx = MacroContext(
        execute=True,
        servo=missing_servo,
        sense=lambda: WorldState(
            screen="level",
            sun=100,
            seeds=("peashooter",),
            plants=(PlantedPlant(1, 1, "sun_shroom", True),),
        ),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_good_morning(ctx)
    assert result["status"] == "missing_seed"
    assert result["plant"] == "coffee_bean"
    assert missing_servo.calls == []


def test_standard_single_level_plants_defender_when_threatened():
    servo = FakeServo()
    states = [
        WorldState(
            screen="level",
            sun=200,
            seeds=("sunflower", "peashooter"),
            zombies=(Zombie(3, 4.0),),
        ),
        WorldState(screen="level", level_cleared=True),
    ]
    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=lambda: states.pop(0),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_standard_level(ctx)
    assert result["status"] == "completed"
    assert servo.calls == [("plant", 2, 3, 4)]


# ---------------------------------------------------------------------------
# Macros: T1 money / sun / Tree of Wisdom / Zen Garden
# ---------------------------------------------------------------------------


def test_penny_pincher_sweeps_coins_and_plants_marigold():
    world = {"sun": 100, "coins_collected": 0, "plants": []}

    def hook(*call):
        kind = call[0]
        if kind == "plant":
            _, slot, row, col = call
            world["plants"].append(PlantedPlant(row, col, "marigold"))
            world["sun"] -= 50
        elif kind == "sweep":
            world["coins_collected"] += 5

    servo = FakeServo(hook=hook)

    def sense():
        return WorldState(
            screen="level",
            sun=world["sun"],
            seeds=("marigold", "gold_magnet"),
            plants=tuple(world["plants"]),
            coins_collected=world["coins_collected"],
        )

    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=sense,
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_penny_pincher(ctx)
    assert result["status"] == "completed"
    assert result["coins_collected"] >= 30
    assert any(c[0] == "plant" and c[1] == 1 for c in servo.calls)
    sweeps = [c for c in servo.calls if c[0] == "sweep"]
    assert sweeps
    for _, x, y, duration in sweeps:
        assert -32768 <= x <= 32767 and -32768 <= y <= 32767
        assert duration == 120
    assert 1 <= len(world["plants"]) <= 2
    assert all(p.plant == "marigold" and p.col <= 4 for p in world["plants"])

    dry = run_profile(
        "t1_penny_pincher",
        sense=lambda: WorldState(screen="level", sun=100, seeds=("marigold",)),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert any(a["action"] == "sweep" for a in dry["actions"])


def test_sunny_days_hoards_8000_sun_with_twin_sunflowers():
    world = {"sun": 50, "plants": []}

    def hook(*call):
        if call[0] == "sweep":
            world["sun"] += 1000
        elif call[0] == "plant":
            _, slot, row, col = call
            world["sun"] -= 50 if slot == 2 else 150
            world["plants"].append(PlantedPlant(row, col, "twin_sunflower" if slot == 1 else "sunflower"))

    servo = FakeServo(hook=hook)

    def sense():
        return WorldState(
            screen="level",
            sun=world["sun"],
            seeds=("twin_sunflower", "sunflower"),
            plants=tuple(world["plants"]),
        )

    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=sense,
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_sunny_days(ctx)
    assert result["status"] == "completed"
    assert result["peak_sun"] >= 8000
    planted_cols = [c[3] for c in servo.calls if c[0] == "plant"]
    assert planted_cols and all(1 <= col <= 4 for col in planted_cols)
    assert any(c[0] == "sweep" for c in servo.calls)


def test_money_farm_sol_invictus_success_failure_and_dry_run():
    world = {"sun": 50, "coins": 0, "plants": [], "cleared": False}

    def hook(*call):
        if call[0] == "sweep":
            world["sun"] += 600
            world["coins"] += 2
            if world["sun"] >= 2000:
                world["cleared"] = True
        elif call[0] == "plant":
            _, slot, row, col = call
            world["sun"] -= 50
            world["plants"].append(PlantedPlant(row, col, "marigold"))

    servo = FakeServo(hook=hook)

    def sense():
        return WorldState(
            screen="level",
            sun=world["sun"],
            seeds=("marigold",),
            plants=tuple(world["plants"]),
            coins_collected=world["coins"],
            level_cleared=world["cleared"],
        )

    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=sense,
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_money_farm(ctx)
    assert result["status"] == "completed"
    assert result["peak_sun"] >= 2000
    assert result["peak_coins"] > 0
    assert any(c[0] == "plant" for c in servo.calls)

    ctx = MacroContext(
        execute=True,
        servo=FakeServo(),
        sense=lambda: WorldState(screen="level", sun=100, level_cleared=True),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_money_farm(ctx)
    assert result["status"] == "failed"
    assert result["reason"] == "insufficient_sun_remaining"

    dry = run_profile(
        "t1_money_farm",
        sense=lambda: WorldState(
            screen="level", sun=100, seeds=("marigold", "twin_sunflower")
        ),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert [a["action"] for a in dry["actions"]][:2] == ["sweep", "plant"]


def test_towering_wisdom_buys_and_feeds_to_100ft():
    world = {"height": 0.0, "food": 0, "coins": 10000, "presses": []}

    def hook(*call):
        if call[0] != "press":
            raise AssertionError(f"unexpected call {call}")
        button = call[1]
        world["presses"].append(button)
        if button == "square" and world["coins"] >= 2500:
            world["coins"] -= 2500
            world["food"] += 1
        elif button == "cross" and world["food"] > 0:
            world["food"] -= 1
            world["height"] += 25.0

    servo = FakeServo(hook=hook)

    def sense():
        return WorldState(
            screen="tree_of_wisdom",
            tree_height=world["height"],
            tree_food=world["food"],
            coins=world["coins"],
        )

    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=sense,
        params={"buy_buttons": ("square",), "feed_buttons": ("cross",), "max_stalls": 5},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_towering_wisdom(ctx)
    assert result["status"] == "completed"
    assert result["height"] >= 100
    assert result["feedings"] == 4
    assert result["purchases"] == 4
    assert world["presses"] == ["square", "cross"] * 4
    assert servo.calls == [("press", b) for b in world["presses"]]

    broke = MacroContext(
        execute=True,
        servo=FakeServo(),
        sense=lambda: WorldState(
            screen="shop", tree_height=0, tree_food=0, coins=100
        ),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_towering_wisdom(broke)
    assert result["status"] == "failed"
    assert result["reason"] == "insufficient_funds"

    stalled_servo = FakeServo()
    stalled_state = WorldState(
        screen="tree_of_wisdom", tree_height=0, tree_food=1, coins=0
    )
    ctx = MacroContext(
        execute=True,
        servo=stalled_servo,
        sense=lambda: stalled_state,
        params={"max_stalls": 3},
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_towering_wisdom(ctx)
    assert result["status"] == "stalled"
    assert result["feedings"] == 3

    dry = run_profile(
        "t1_towering_wisdom",
        sense=lambda: WorldState(
            screen="tree_of_wisdom", tree_height=0, tree_food=0, coins=3000
        ),
        execute=False,
        clock=FakeClock(),
    )
    assert dry["status"] == "dry_run"
    assert dry["planned_action"] == "buy"

    wrong = MacroContext(
        execute=False,
        sense=lambda: WorldState(screen="level"),
        clock=FakeClock(),
    )
    assert macro_towering_wisdom(wrong)["status"] == "wrong_screen"


def test_zen_garden_cares_for_plants_and_sells_duplicates():
    world = {
        "garden": [
            {"index": 1, "plant": "marigold", "needs": ["water"], "duplicate": False},
            {"index": 2, "plant": "sunflower", "needs": [], "duplicate": True},
        ],
        "selection": 1,
    }

    def hook(*call):
        if call[0] != "press":
            raise AssertionError(f"unexpected call {call}")
        button = call[1]
        if button == "dpad_right":
            world["selection"] = min(2, world["selection"] + 1)
        elif button == "dpad_left":
            world["selection"] = max(1, world["selection"] - 1)
        elif button == "cross":
            for plant in world["garden"]:
                if plant["index"] == world["selection"]:
                    plant["needs"] = []
        elif button == "square":
            world["garden"] = [
                p for p in world["garden"] if p["index"] != world["selection"]
            ]

    servo = FakeServo(hook=hook)

    def sense():
        garden = tuple(
            GardenPlant(
                p["index"],
                p["plant"],
                tuple(p["needs"]),
                p["duplicate"],
            )
            for p in world["garden"]
        )
        settled = not any(p["needs"] or p["duplicate"] for p in world["garden"])
        unlocked = ("enlightened",) if settled else ()
        return WorldState(
            screen="zen_garden",
            garden=garden,
            garden_selection=world["selection"],
            unlocked_trophies=unlocked,
        )

    ctx = MacroContext(
        execute=True,
        servo=servo,
        sense=sense,
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_zen_garden(ctx)
    assert result["status"] == "completed"
    assert result["cared"] == 1
    assert result["sold"] == 1
    assert servo.calls == [
        ("press", "dpad_left"),
        ("press", "cross"),
        ("press", "dpad_right"),
        ("press", "square"),
    ]
    assert result["events"] == [
        {"plant": "marigold", "index": 1, "care": "water"},
        {"plant": "sunflower", "index": 2, "sell": True},
    ]

    unknown_need_servo = FakeServo()
    ctx = MacroContext(
        execute=True,
        servo=unknown_need_servo,
        sense=lambda: WorldState(
            screen="zen_garden",
            garden=(GardenPlant(1, "marigold", ("mystery_tool",)),),
            garden_selection=1,
        ),
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    result = macro_zen_garden(ctx)
    assert result["status"] == "failed"
    assert result["reason"] == "unknown_need"

    wrong = MacroContext(
        execute=False,
        sense=lambda: WorldState(screen="level"),
        clock=FakeClock(),
    )
    assert macro_zen_garden(wrong)["status"] == "wrong_screen"


# ---------------------------------------------------------------------------
# Macros: time budget, errors and GridServo contract
# ---------------------------------------------------------------------------


def test_time_budget_expires_and_servo_failure_at_deadline_is_timeout():
    clock = FakeClock(step=0.001)
    result = run_profile(
        "t1_penny_pincher",
        sense=lambda: WorldState(screen="level", sun=100),
        execute=True,
        servo=FakeServo(),
        seconds=0.05,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert result["status"] == "timeout"
    assert result["execute"] is True

    class InhibitedServo(FakeServo):
        def plant(self, slot, row, col):
            raise ServoError("input inhibited")

    clock = FakeClock(step=0.0)
    result = run_profile(
        "t1_spudow",
        sense=lambda: WorldState(
            screen="level", sun=50, seeds=("potato_mine",), zombies=(Zombie(3, 7.0),)
        ),
        execute=True,
        servo=InhibitedServo(),
        seconds=0.0,
        clock=clock,
        sleep_fn=clock.sleep,
    )
    assert result["status"] == "timeout"
    assert "input inhibited" in result["error"]


def test_run_profile_validates_and_reports_errors_as_dicts():
    with pytest.raises(KeyError):
        run_profile("not_a_profile", sense=lambda: None, execute=False)
    with pytest.raises(ValueError):
        run_profile("t1_spudow", sense=lambda: None, seconds=-1, execute=False)
    with pytest.raises(ValueError):
        run_profile("t1_spudow", sense=lambda: None, seconds=math.nan, execute=False)

    result = run_profile("t1_spudow", sense=lambda: None, execute=True)
    assert result["status"] == "failed"
    assert "requires" in result["error"]

    def broken_sense():
        raise RuntimeError("sensor exploded")

    result = run_profile("t1_spudow", sense=broken_sense, execute=False)
    assert result["status"] == "failed"
    assert "sensor exploded" in result["error"]
    assert result["profile"] == "t1_spudow"


def test_run_profile_adapts_sense_feedback_when_executing():
    """``run_profile`` builds the real GridServo lazily from client + feedback."""

    class RecordingClient:
        def __init__(self):
            self.seq = 0
            self.pulses = []

        def pulse(self, buttons, *, hold_ms, after_ms):
            self.seq += 1
            self.pulses.append((tuple(buttons), hold_ms, after_ms))

        def sweep_stick(self, left_x, left_y, duration_ms):
            self.seq += 1

    client = RecordingClient()
    pressed = {"done": False}

    def sense():
        if pressed["done"]:
            return {"seq": client.seq + 1, "screen": "pause", "retro_flags": {"mustache": True}}
        # GridServo feedback plus macro world fields in one object.
        return SimpleNamespace(
            seq=client.seq + 1,
            cell=(1, 1),
            slot=1,
            reticle=None,
            active=True,
            screen="pause",
            menu_selection="mustache",
            retro_flags={},
        )

    original_pulse = client.pulse

    def pulse(buttons, *, hold_ms, after_ms):
        original_pulse(buttons, hold_ms=hold_ms, after_ms=after_ms)
        if buttons == ["cross"]:
            pressed["done"] = True

    client.pulse = pulse
    result = run_profile(
        "t0_mustache_mode",
        sense=sense,
        client=client,
        execute=True,
        seconds=1.0,
        clock=FakeClock(),
        sleep_fn=lambda dt: None,
    )
    assert result["status"] == "completed"
    assert client.pulses == [(("cross",), 35, 45)]


def test_run_profile_accepts_runtime_call_signature():
    """Mirror pvz_agent.runtime.run's exact keyword call into run_profile."""
    servo = FakeServo()
    result = run_profile(
        "t1_spudow",
        sense=lambda: WorldState(
            screen="level", sun=50, seeds=("potato_mine",), zombies=(Zombie(3, 7.0),)
        ),
        servo=servo,
        seconds=1.0,
        execute=False,
        rows=5,
        slots=10,
        params=None,
    )
    assert result["status"] == "dry_run"
    assert result["profile"] == "t1_spudow"
    assert result["execute"] is False
    assert servo.calls == []  # dry run never calls the provided servo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_run_forwards_lazily_with_dry_run_default(monkeypatch):
    from pvz_agent import cli

    calls = _fake_runtime(monkeypatch)
    result = cli.run("t1_spudow")
    assert calls == [("t1_spudow", 30.0, False)]
    assert result == {
        "status": "dry_run",
        "profile": "t1_spudow",
        "seconds": 30.0,
        "execute": False,
    }
    result = cli.run("t1_spudow", 7.5, True)
    assert calls[-1] == ("t1_spudow", 7.5, True)
    assert result["execute"] is True

    with pytest.raises(ValueError):
        cli.run("")
    with pytest.raises(ValueError):
        cli.run("t1_spudow", -1)
    with pytest.raises(ValueError):
        cli.run("t1_spudow", float("inf"))
    with pytest.raises(TypeError):
        cli.run("t1_spudow", 5, "yes")  # type: ignore[arg-type]
    assert len(calls) == 2


def test_cli_run_returns_runtime_result_and_rejects_non_dict(monkeypatch):
    from pvz_agent import cli

    _fake_runtime(monkeypatch, result={"status": "completed", "extra": 1})
    assert cli.run("t1_spudow", 3, True) == {"status": "completed", "extra": 1}

    module = types.ModuleType("pvz_agent.runtime")
    module.run = lambda profile, seconds, execute: ["not", "a", "dict"]
    monkeypatch.setitem(sys.modules, "pvz_agent.runtime", module)
    with pytest.raises(TypeError):
        cli.run("t1_spudow")


def test_cli_and_mcp_import_do_not_import_runtime():
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    code = (
        "import sys; import pvz_agent.cli, pvz_agent.mcp_server; "
        "assert 'pvz_agent.runtime' not in sys.modules; "
        "assert callable(pvz_agent.cli.run) and callable(pvz_agent.mcp_server.run); "
        "print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_cli_main_run_outputs_json_and_handles_errors(monkeypatch, capsys):
    from pvz_agent import cli

    calls = _fake_runtime(monkeypatch)
    assert cli.main(["run", "t1_spudow"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execute"] is False
    assert calls == [("t1_spudow", 30.0, False)]

    assert cli.main(["run", "t1_spudow", "--seconds", "12.5", "--execute"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execute"] is True
    assert calls[-1] == ("t1_spudow", 12.5, True)

    module = types.ModuleType("pvz_agent.runtime")
    module.run = lambda profile, seconds, execute: 123
    monkeypatch.setitem(sys.modules, "pvz_agent.runtime", module)
    assert cli.main(["run", "t1_spudow"]) == 1
    captured = capsys.readouterr()
    error = json.loads(captured.err)
    assert "must return a dict" in error["error"]

    monkeypatch.setitem(sys.modules, "pvz_agent.runtime", None)
    assert cli.main(["run", "t1_spudow"]) == 1
    captured = capsys.readouterr()
    assert "runtime" in json.loads(captured.err)["error"]


def test_cli_planner_and_cards_commands(tmp_path, capsys):
    from pvz_agent import cli

    progress = tmp_path / "progress.json"

    assert cli.main(["--progress", str(progress), "status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["completed_count"] == 0
    assert status["total"] == 38
    assert not progress.exists()

    assert cli.main(["--progress", str(progress), "complete", "SPUDOW!", "--notes", "mine"]) == 0
    completed = json.loads(capsys.readouterr().out)
    assert completed["trophy"]["id"] == "spudow"
    assert completed["status"]["completed_count"] == 1
    assert progress.exists()

    assert cli.main(["--progress", str(progress), "status"]) == 0
    assert "spudow" in json.loads(capsys.readouterr().out)["completed"]

    assert cli.main(["--progress", str(progress), "trophies", "--tier", "T0"]) == 0
    t0 = json.loads(capsys.readouterr().out)
    assert [t["id"] for t in t0] == [
        "life_half_empty",
        "life_half_full",
    ]

    assert cli.main(["--progress", str(progress), "trophies", "--status", "completed"]) == 0
    assert [t["id"] for t in json.loads(capsys.readouterr().out)] == ["spudow"]

    assert cli.main(["--progress", str(progress), "next", "--limit", "3"]) == 0
    nxt = json.loads(capsys.readouterr().out)
    assert len(nxt) == 3
    assert all(t["status"] == "available" for t in nxt)
    assert all(t["id"] != "spudow" for t in nxt)

    assert cli.main(["--progress", str(progress), "recommend", "pyromaniac"]) == 0
    recommendation = json.loads(capsys.readouterr().out)
    assert set(recommendation["card_strategy"]["plants"]) <= EXPLOSIVE_PLANTS

    assert cli.main(["--progress", str(progress), "plan"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan) == 38
    assert {t["id"]: t["status"] for t in plan}["spudow"] == "completed"

    assert cli.main(["profiles"]) == 0
    profiles = json.loads(capsys.readouterr().out)
    assert {p["name"] for p in profiles} == set(PROFILES)

    assert cli.main(["cards", "--preset", "dont_pea_in_the_pool"]) == 0
    cards = json.loads(capsys.readouterr().out)
    assert cards["preset"] == "dont_pea_in_the_pool"
    assert not set(cards["plants"]) & PEA_PLANTS
    assert [p["slot"] for p in cards["picks"]] == list(range(1, len(cards["picks"]) + 1))

    assert (
        cli.main(
            [
                "cards",
                "--preset",
                "dont_pea_in_the_pool",
                "--ban",
                "cherry_bomb",
                "--sun-budget",
                "400",
                "--max-slots",
                "4",
            ]
        )
        == 0
    )
    cards = json.loads(capsys.readouterr().out)
    assert "cherry_bomb" not in cards["plants"]
    assert not set(cards["plants"]) & PEA_PLANTS
    assert cards["total_cost"] <= 400
    assert len(cards["picks"]) <= 4

    assert cli.main(["--progress", str(progress), "uncomplete", "spudow"]) == 0
    assert json.loads(capsys.readouterr().out)["completed"] is False

    assert cli.main(["--progress", str(progress), "reset"]) == 1
    assert "requires --yes" in json.loads(capsys.readouterr().err)["error"]
    assert cli.main(["--progress", str(progress), "reset", "--yes"]) == 0
    assert json.loads(capsys.readouterr().out)["completed_count"] == 0

    assert cli.main(["complete", "not_a_trophy"]) == 1
    assert "unknown trophy" in json.loads(capsys.readouterr().err)["error"]
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["cards", "--preset", "nope"])
    assert excinfo.value.code == 2


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------


def test_mcp_server_registers_tools_and_run_schema():
    from pvz_agent import mcp_server

    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {tool.name for tool in tools}
    assert {
        "run",
        "list_profiles",
        "list_trophies",
        "trophy_status",
        "get_progress",
        "next_trophies",
        "complete_trophy",
        "mark_trophy_complete",
        "uncomplete_trophy",
        "recommend_trophy",
        "card_strategy",
        "generate_card_strategy",
        "list_card_presets",
    } <= names
    run_tool = next(tool for tool in tools if tool.name == "run")
    schema = run_tool.input_schema
    assert schema["required"] == ["profile"]
    assert schema["properties"]["seconds"]["default"] == 30.0
    assert schema["properties"]["execute"]["default"] is False
    assert run_tool.description and "dry-run" in run_tool.description.lower()


def test_mcp_run_forwards_to_runtime_with_dry_run_default(monkeypatch):
    from pvz_agent import mcp_server

    calls = _fake_runtime(monkeypatch)
    result = mcp_server.run("t1_spudow")
    assert calls == [("t1_spudow", 30.0, False)]
    assert result["execute"] is False

    payload = _call_tool(mcp_server.mcp, "run", {"profile": "t1_spudow", "seconds": 4.5, "execute": True})
    assert payload["profile"] == "t1_spudow"
    assert calls[-1] == ("t1_spudow", 4.5, True)

    payload = _call_tool(mcp_server.mcp, "run", {"profile": "t1_spudow"})
    assert payload["execute"] is False
    assert calls[-1] == ("t1_spudow", 30.0, False)


def test_mcp_planner_tools_use_progress_env_and_constraints(monkeypatch, tmp_path):
    from pvz_agent import mcp_server

    progress = tmp_path / "mcp-progress.json"
    monkeypatch.setenv("PVZ_PROGRESS_PATH", str(progress))

    status = _call_tool(mcp_server.mcp, "trophy_status")
    assert status["completed_count"] == 0
    assert status["total"] == 38

    done = _call_tool(mcp_server.mcp, "complete_trophy", {"trophy": "SPUDOW!", "notes": "mcp"})
    assert done["trophy"]["id"] == "spudow"
    assert done["status"]["completed_count"] == 1
    assert progress.exists()

    status = mcp_server.trophy_status()
    assert "spudow" in status["completed"]

    t0 = _call_tool(mcp_server.mcp, "list_trophies", {"tier": "T0"})
    assert len(t0) == 2
    completed = _call_tool(mcp_server.mcp, "list_trophies", {"status": "completed"})
    assert [t["id"] for t in completed] == ["spudow"]

    nxt = _call_tool(mcp_server.mcp, "next_trophies", {"limit": 5})
    assert len(nxt) == 5
    assert all(t["status"] == "available" for t in nxt)

    recommendation = _call_tool(mcp_server.mcp, "recommend_trophy", {"trophy": "pyromaniac"})
    assert set(recommendation["card_strategy"]["plants"]) <= EXPLOSIVE_PLANTS

    cards = _call_tool(
        mcp_server.mcp,
        "card_strategy",
        {"preset": "grounded", "banned_plants": ["sunflower"], "max_slots": 5},
    )
    assert "sunflower" not in cards["plants"]
    assert not set(cards["plants"]) & LOBBED_PLANTS
    assert len(cards["plants"]) <= 5
    assert [p["slot"] for p in cards["picks"]] == list(range(1, len(cards["picks"]) + 1))

    presets = mcp_server.list_card_presets()
    assert "grounded" in presets and "dont_pea_in_the_pool" in presets

    profiles = _call_tool(mcp_server.mcp, "list_profiles")
    assert {p["name"] for p in profiles} == set(PROFILES)

    undone = _call_tool(mcp_server.mcp, "uncomplete_trophy", {"trophy": "spudow"})
    assert undone["completed"] is False

    with pytest.raises(ValueError):
        mcp_server.reset_progress()
    reset = mcp_server.reset_progress(confirm=True)
    assert reset["completed_count"] == 0
