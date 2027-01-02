"""Tests for extracted PvZ: Replanted gamedata, perception templates, routes, CLI and MCP."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pvz_agent import cli, mcp_server
from pvz_agent.automation.day import DayAutoPlayer
from pvz_agent.engine.observer import Observer
from pvz_agent.gamedata import (
    DEFAULT_BASE_TICK_HZ,
    TURBO_SPEEDS,
    adventure_unlocked_max_seed,
    analyze_level,
    build_level_plan,
    cloudy_day_cost,
    cloudy_day_refresh_ticks,
    generate_campaign_routes,
    get_catalog,
    get_visual_templates,
    resolve_chooser_targets,
)
from pvz_agent.gamedata.templates import sprite_fingerprint24
from pvz_agent.planner import TROPHIES
from pvz_agent.vision import (
    LawnPerception,
    Screen,
    ScreenClassifier,
    replanted_hud_calibration,
    replanted_lawn_calibration,
)


def test_catalog_counts_and_modes():
    cat = get_catalog()
    summary = cat.summary()
    assert summary["plants"] == 80
    assert summary["zombies"] == 37
    assert summary["levels"] == 142
    assert summary["achievements"] == 37
    assert summary["projectiles"] == 16
    assert summary["store_items"] == 28
    assert summary["base_tick_hz_default"] == DEFAULT_BASE_TICK_HZ == 120.0
    assert tuple(summary["turbo_speeds"]) == TURBO_SPEEDS == (1.0, 1.5, 2.0, 2.5)

    assert cat.cloudy_day is not None
    assert cat.cloudy_day.cost_reduction_factor == pytest.approx(0.5)
    assert cat.cloudy_day.cooldown_reduction_factor == pytest.approx(0.125)
    assert cat.gamepad_cursor is not None
    assert cat.gamepad_cursor.cursor_speed == pytest.approx(10.0)
    assert cat.gamepad_cursor.shovel_hold_time == pytest.approx(1.0)


def test_plant_lookups_chooser_grid_and_cloudy_formulas():
    cat = get_catalog()
    pea = cat.get_plant("peashooter")
    assert pea.seed_type == 0
    assert pea.sun_cost == 100
    assert pea.cloudy_cost == 50
    assert pea.chooser_cell == (1, 1)
    assert cat.get_plant(0) == pea
    assert cat.get_plant("豌豆射手") == pea

    snow = cat.get_plant("snow_pea")
    assert snow.sun_cost == 175
    assert snow.cloudy_cost == 90
    assert cloudy_day_cost(25) == 15
    assert cloudy_day_cost(0) == 0

    cob = cat.get_plant("cob_cannon")
    assert cob.seed_type == 47
    assert cob.chooser_cell == (6, 8)
    assert cloudy_day_refresh_ticks(5000) == 625
    assert cob.refresh_seconds(turbo=2.0, cloudy=True) == pytest.approx(625 / 240.0, abs=0.002)

    targets = resolve_chooser_targets(["sunflower", "peashooter", "puff_shroom", "lily_pad"])
    assert targets == [(1, 2), (1, 1), (2, 1), (3, 1)]


def test_zombie_and_level_counter_deck_advisor():
    cat = get_catalog()
    zomb = cat.get_zombie("zomboni")
    assert zomb.zombie_type == 12
    assert zomb.crushes_plants is True

    a36 = analyze_level("3-6", max_slots=8)
    assert a36.level.terrain == "pool"
    assert a36.level.rows == 6
    assert "zomboni" in a36.level.zombie_ids
    assert "lily_pad" in a36.recommended_deck
    assert "spikeweed" in a36.recommended_deck
    assert "jalapeno" in a36.recommended_deck
    assert len(a36.recommended_deck) == 8
    assert len(a36.chooser_targets) == 8

    a46 = analyze_level("4-6", max_slots=8)
    assert a46.level.terrain == "fog"
    assert "digger" in a46.level.zombie_ids
    assert "magnet_shroom" in a46.recommended_deck
    assert "sun_shroom" in a46.recommended_deck

    cd1 = analyze_level("cloudy-1", max_slots=7)
    assert cd1.level.is_cloudy_day is True
    assert cd1.level.initial_sun == 100
    assert "potato_mine" in cd1.recommended_deck
    assert any("Cloudy Day" in w for w in cd1.warnings)
    assert cat.get_level("cd-1") == cd1.level


def test_trophy_dag_reflects_il2cpp_audit():
    assert TROPHIES["ask_me_about_mustache_mode"].tier == "T2"
    assert "home_lawn_security" in TROPHIES["ask_me_about_mustache_mode"].depends_on
    assert "immortal" not in TROPHIES["nobel_peas_prize"].depends_on
    assert "38" in TROPHIES["enlightened"].description
    assert "20 flags" in TROPHIES["immortal"].description


def test_achievements_localization_and_layouts():
    cat = get_catalog()
    mustache = cat.get_achievement("ask_me_about_mustache_mode")
    assert mustache.playstation_id == 20
    assert "5-2" in mustache.verified_note
    assert cat.get_achievement(20) == mustache
    assert cat.get_achievement("Home Lawn Security").playstation_id == 1

    rock = cat.get_loc("$LETS_ROCK_BUTTON")
    assert rock is not None
    assert rock["en"] == "LET'S ROCK!"
    assert "躁起来" in rock["zh_hans"]

    layouts = cat.ui_layouts()
    assert "profile_comparison_1280x720" in layouts
    assert layouts["coordinate_system"]["target_ps5_capture"] == [1280, 720]


def test_replanted_hud_and_lawn_calibrations():
    hud = replanted_hud_calibration(slot_count=8)
    assert hud.coin_roi.x == 47 and hud.coin_roi.y == 676
    assert hud.sun_roi.y == 86
    assert hud.slot_rect(2).x - hud.slot_rect(1).x == 69

    roof_cal = replanted_lawn_calibration("roof")
    roof_lp = LawnPerception("roof", calibration=roof_cal)
    # Leftmost column 1 sits lower (larger Y) than column 5 by ~68px; right cols 6..9 are flat.
    _, y_c1 = roof_lp.cell_center(1, 1)
    _, y_c5 = roof_lp.cell_center(1, 5)
    _, y_c6 = roof_lp.cell_center(1, 6)
    _, y_c9 = roof_lp.cell_center(1, 9)
    assert 60 <= (y_c1 - y_c5) <= 75
    assert y_c6 == y_c9


def test_screen_classifier_recognizes_exact_sony_replanted_strings():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for text, expected in (
        ("躁起来吧！", Screen.SEED_SELECT),
        ("游戏暂停", Screen.PAUSE),
        ("冒险模式完成", Screen.VICTORY),
        ("乌云正在聚集！", Screen.LAWN),
    ):
        clf = ScreenClassifier(ocr_engine=lambda _img, t=text: [[None, t, 0.99]])
        assert clf.classify(frame) == expected


def test_visual_templates_and_perception_integration(tmp_path: Path):
    empty_vt = get_visual_templates(tmp_path)
    assert empty_vt.available is False
    assert empty_vt.load_background_720p("day") is None
    assert empty_vt.match_character_crop(np.zeros((48, 48, 3), dtype=np.uint8)) == []

    vt = get_visual_templates()
    assert vt.available is True
    bg = vt.load_background_720p("day")
    if bg is not None:
        assert bg.shape == (720, 1280, 3)
        # DayAutoPlayer falls back cleanly to extracted PC terrain background when ref_empty is missing.
        loaded = DayAutoPlayer._load_ref_empty(tmp_path / "does_not_exist.png", terrain="pool")
        assert loaded.shape == (720, 1280, 3)

    pea = vt.load_plant_sprite("peashooter")
    if pea is not None:
        fp = sprite_fingerprint24(pea)
        assert fp.shape == (576,)
        top = vt.match_plant_crop(pea, top_k=1)
        assert top and top[0][0] == "peashooter" and top[0][1] > 0.99

    zomboni = vt.load_zombie_sprite("zomboni")
    if zomboni is not None:
        ztop = vt.match_zombie_crop(zomboni, candidates=("zombie", "zomboni", "balloon"), top_k=1)
        assert ztop and ztop[0][0] == "zomboni" and ztop[0][1] > 0.99

        # Observer bootstraps conveyor_plants & zombie classification from extracted templates.
        import cv2

        cv2.imwrite(str(tmp_path / "anchor.png"), np.zeros((16, 16, 3), dtype=np.uint8))
        obs = Observer(
            tmp_path,
            {
                "terrain": "pool",
                "slots": 6,
                "anchor": [0, 0, "anchor.png"],
                "conveyor_plants": ["peashooter", "lily_pad", "wall_nut"],
                "classify_zombies": True,
                "level_zombies": ["zombie", "zomboni"],
            },
        )
        assert set(obs.belt.keys()) == {"peashooter", "lily_pad", "wall_nut"}


def test_campaign_route_generator():
    assert adventure_unlocked_max_seed(2, 1) == 7
    assert adventure_unlocked_max_seed(3, 1) == 15
    assert adventure_unlocked_max_seed(5, 1) == 31

    routes = generate_campaign_routes()
    assert routes["counts"] == {"adventure_w2_w5": 40, "cloudy_day": 12, "rip_adventure": 50}

    # Check Adventure 2-1 respects unlocked ceiling (seeds 0..7 only — no Puff-shroom yet!).
    p21 = build_level_plan("2-1", campaign="adventure")
    assert p21["unlocked_max_seed"] == 7
    assert "puff_shroom" not in p21["deck"]
    assert p21["seed_picker_targets"]

    # Check Adventure 4-10 is conveyor with empty seed picker targets.
    p410 = build_level_plan("4-10", campaign="adventure")
    assert p410["execution_mode"] == "conveyor"
    assert p410["deck"] == []

    # Check Cloudy Day includes per-card Cloudy Day costs & 8x cooldowns.
    cd5 = build_level_plan("cloudy-5", campaign="cloudy_day")
    assert cd5["execution_mode"] == "cloudy_day"
    assert cd5["initial_sun"] == 100
    assert "cloudy_day_deck_costs" in cd5 and cd5["cloudy_day_deck_costs"]

    # Check R.I.P. 3-6 slows turbo on Zomboni risk and includes 2+ emergency instants.
    rip36 = build_level_plan("3-6", campaign="rip")
    assert rip36["turbo_steps"] == 1
    assert any("Life Well Lived" in w for w in rip36["warnings"])
    instants = {"squash", "cherry_bomb", "jalapeno", "doom_shroom"}
    assert len(set(rip36["deck"]) & instants) >= 2


def test_cli_and_mcp_gamedata_endpoints(capsys: pytest.CaptureFixture[str]):
    rc = cli.main(["gamedata", "deck", "3-6", "--max-slots", "7"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["level"]["short_key"] == "3-6"
    assert len(payload["recommended_deck"]) == 7
    assert payload["seed_picker_targets_arg"].count(";") == 6

    rc2 = cli.main(["gamedata", "route", "cloudy_day"])
    assert rc2 == 0
    cd_route = json.loads(capsys.readouterr().out)
    assert len(cd_route) == 12

    assert mcp_server.gamedata_summary()["levels"] == 142
    assert mcp_server.lookup_plant("sunflower")["sun_cost"] == 50
    assert "flying" in mcp_server.lookup_zombie("balloon")["tags"]
    assert mcp_server.lookup_level("4-10")["terrain"] == "fog"
    rec = mcp_server.recommend_level_deck("4-4", max_slots=8)
    assert "blover" in rec["recommended_deck"]
    assert mcp_server.lookup_trophy_data("cryptozombologist")["playstation_id"] == 11
    route_res = mcp_server.get_campaign_route("cloudy_day")
    assert route_res["count"] == 12
