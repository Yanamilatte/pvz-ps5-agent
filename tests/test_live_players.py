import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pvz_agent.automation.frames import FreshFrames
from pvz_agent.transport.shm_reader import Frame
from pvz_agent.transport.tcp_client import TcpClient
from scripts import start_level, seed_picker
from pvz_agent.automation import actions, day, pool
from scripts.play_conveyor import ConveyorAutoPlayer
from scripts.play_vasebreaker import VasebreakerAutoPlayer


def frame(seq, flags=1, age=0):
    now = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
    return Frame(seq, now - age, flags, np.zeros((720, 1280, 3), np.uint8))


def test_gate_requires_progress_and_recent_connected_stream():
    gate = FreshFrames()
    shm = Mock()
    shm.read.side_effect = [frame(2), frame(2), frame(4, 0), frame(6, 3),
                            frame(8, age=1_500_000), frame(10)]
    assert gate._read_fresh(shm).seq == 2
    assert gate._read_fresh(shm).seq == 10
    shm.read.side_effect = None
    shm.read.return_value = frame(10)
    assert gate._read_fresh(shm, timeout=0.02) is None
    assert gate._observation is None


def test_burst_needs_another_frame(monkeypatch):
    gate = FreshFrames()
    gate.host = gate.port = None
    gate.execute = True
    gate._input_allowed = lambda fr: fr.seq == 2
    shm = Mock()
    shm.read.side_effect = [frame(2), frame(2), frame(4)]
    gate._read_fresh(shm)
    pulse = Mock()
    monkeypatch.setattr(TcpClient, "pulse", pulse)
    with gate._controller(shm) as tcp:
        tcp.pulse(["l3"])
        with pytest.raises(RuntimeError, match="inactive"):
            tcp.pulse(["l3"])
        gate.execute = False
        with pytest.raises(RuntimeError, match="disabled"):
            tcp.pulse(["cross"])
    pulse.assert_called_once()


@pytest.mark.parametrize("text,active,action", [
    ("", False, "unknown"), ("游戏结束", False, "unknown"),
    ("继续", True, "wait"), ("泳池 开始游戏", False, "square"),
    ("游戏结束 再来一次", False, "cross"), ("1.0x", True, "capture"),
])
def test_transition(text, active, action):
    assert start_level.transition(text, active) == action


def test_seed_not_ready_never_confirms():
    picker = seed_picker.SeedPicker.__new__(seed_picker.SeedPicker)
    picker.execute = True
    tcp = Mock()
    assert not picker.press_rock_and_confirm(None, tcp, ready_timeout=0)
    tcp.pulse.assert_not_called()


def player(cls):
    p = cls.__new__(cls)
    p.execute = True
    p.anchor = None
    p.state = day.PlayerState()
    p.select_slot = p.move_cursor = Mock(return_value=True)
    p.slot_of = {"sunflower": 1}
    p.hud_cal = p.centers = None
    p.lawn = SimpleNamespace(rows=6, cols=9)
    p.mode = "pool"
    p.lily_pads = set()
    p.water_rows = (3, 4)
    p._cost = lambda name: 50
    p.ref_empty = frame(0).bgr
    return p


@pytest.mark.parametrize("cls", [day.DayAutoPlayer, pool.PoolAutoPlayer])
@pytest.mark.parametrize("failure", ["timeout", "slot", "cursor", "feedback"])
def test_plant_never_reuses_old_frame_or_retries_blindly(monkeypatch, cls, failure):
    p = player(cls)
    tcp = Mock()
    monkeypatch.setattr(actions, "card_ready", lambda *a: True)
    monkeypatch.setattr(actions, "detect_selected_slot", lambda *a: 2 if failure == "slot" else 1)
    monkeypatch.setattr(actions, "detect_cursor", lambda *a: None if failure == "cursor" else (1, 1))
    monkeypatch.setattr(actions, "cell_diff_fraction", lambda *a: 0)
    p._read_fresh = Mock(side_effect=[None if failure == "timeout" else frame(2), None])
    assert not p.plant(None, tcp, p.ref_empty, "sunflower", 1, 1)
    assert tcp.pulse.call_count == int(failure == "feedback")
    assert not p.state.planted and not p.state.actions


@pytest.mark.parametrize("cls,method", [(ConveyorAutoPlayer, "plant_conveyor"),
                                        (VasebreakerAutoPlayer, "plant_card")])
def test_no_blind_conveyor_or_vase_input(cls, method):
    p = player(cls)
    p._read_fresh = Mock(return_value=None)
    tcp = Mock()
    assert not getattr(p, method)(None, tcp, p.ref_empty, 1, 1)
    tcp.pulse.assert_not_called()


def test_pool_guards():
    p = player(pool.PoolAutoPlayer)
    assert not p._can_plant_on("sunflower", 3, 1)[0]
    assert not p._can_plant_on("lily_pad", 1, 1)[0]
    p.lily_pad_at = {}
    p._record_plant("lily_pad", 3, 1, 1.0)
    assert p._can_plant_on("sunflower", 3, 1)[0]
    p.mode = "dont_pea"
    assert not p._can_plant_on("peashooter", 3, 1)[0]


def test_sun_outliers_and_night_increment():
    assert day.filter_sun_reading(15, 0, None) == (15, None)
    assert day.filter_sun_reading(4125, 125, None) == (125, 4125)
    assert day.filter_sun_reading(4125, 125, 4125) == (4125, None)


def test_whack_dry_run_batch_never_moves():
    from scripts.play_whack import WhackAutoPlayer
    p = player(WhackAutoPlayer)
    p.execute = False
    tcp = Mock()
    assert p.whack_batch(None, tcp, p.ref_empty, {(1, 2): 0.8}, (1, 1), []) == 0
    tcp.pulse.assert_not_called()


@pytest.mark.parametrize("cls", [day.DayAutoPlayer, pool.PoolAutoPlayer])
def test_one_confirmed_plant_updates_state_once(monkeypatch, cls):
    p = player(cls)
    tcp = Mock()
    monkeypatch.setattr(actions, "card_ready", Mock(side_effect=[True, True, False]))
    monkeypatch.setattr(actions, "detect_selected_slot", lambda *a: 1)
    monkeypatch.setattr(actions, "detect_cursor", lambda *a: (1, 1))
    monkeypatch.setattr(actions, "cell_diff_fraction", lambda *a: 0)
    p._read_fresh = Mock(side_effect=[frame(2), frame(4)])
    assert p.plant(None, tcp, p.ref_empty, "sunflower", 1, 1)
    tcp.pulse.assert_called_once()
    assert p.state.planted == {(1, 1): "sunflower"}
    assert p.state.actions == 1 and p.state.last_sun == 0


def test_start_level_dry_run_has_no_tcp_or_output(monkeypatch, tmp_path):
    from pathlib import Path
    from unittest.mock import MagicMock
    profile = Path(__file__).parents[1] / "profiles/day_1_7_calibrated.json"
    fake = MagicMock()
    fake.__enter__.return_value.read.return_value = frame(2)
    monkeypatch.setattr(start_level, "ShmReader", lambda: fake)
    monkeypatch.setattr(start_level, "load_anchor_template", lambda *a: None)
    monkeypatch.setattr(start_level, "detect_cursor", lambda *a: None)
    monkeypatch.setattr(start_level, "TcpClient", Mock(side_effect=AssertionError))
    clf = Mock()
    clf.ocr.return_value = [SimpleNamespace(text="游戏结束 再来一次")]
    monkeypatch.setattr(start_level, "ScreenClassifier", lambda **k: clf)
    out = tmp_path / "ref.png"
    assert start_level.main([str(out), str(profile)]) == 0
    assert not out.exists()


def test_missed_slot_does_not_reverse_l1(monkeypatch):
    p = player(pool.PoolAutoPlayer)
    del p.select_slot
    p.hud_cal = SimpleNamespace(slot_count=7)
    p._read_fresh = Mock(side_effect=[frame(2), frame(4), frame(6)])
    monkeypatch.setattr(actions, "detect_selected_slot", Mock(side_effect=[3, None, 1]))
    tcp = Mock()
    assert p.select_slot(None, tcp, 1)
    assert [call.args[0] for call in tcp.pulse.call_args_list] == [["l1"], ["l1"]]


def test_pool_reobserves_after_plant():
    p = player(pool.PoolAutoPlayer)
    p.choose_action = Mock(return_value=("lily_pad", 3, 3))
    p.plant = Mock(return_value=True)
    p.collect_sun_orbs = Mock()
    p.sweep_sun = Mock()
    p.no_zombie_since = None
    obs = pool.Observation((1, 1), [], {3: True}, {3: 8}, [(5, 2)], 0.1)
    p._tick(frame(2), None, None, 1, 1, obs)
    p.plant.assert_called_once()
    p.collect_sun_orbs.assert_not_called()
    p.sweep_sun.assert_not_called()


def test_pool_still_collects_sun_when_plant_fails_or_non_lily():
    p = player(pool.PoolAutoPlayer)
    p.choose_action = Mock(return_value=("peashooter", 1, 2))
    p.plant = Mock(return_value=False)
    p.collect_sun_orbs = Mock(return_value=1)
    p.sweep_sun = Mock()
    p.no_zombie_since = None
    obs = pool.Observation((1, 1), [], {1: True}, {1: 8}, [(5, 2), (2, 7)], 0.1)
    p._tick(frame(2), None, None, 1, 1, obs)
    p.plant.assert_called_once()
    p.collect_sun_orbs.assert_called_once_with(None, None, [(5, 2)], 1)


def test_move_cursor_uses_two_step_burst(monkeypatch):
    p = player(day.DayAutoPlayer)
    del p.move_cursor
    p._read_fresh = Mock(side_effect=[frame(2), frame(6)])
    monkeypatch.setattr(actions, "detect_cursor", Mock(side_effect=[(1, 1), (1, 3)]))
    monkeypatch.setattr(actions.time, "sleep", lambda _s: None)
    tcp = Mock()
    assert p.move_cursor(None, tcp, 1, 3)
    assert [call.args[0] for call in tcp.pulse.call_args_list] == [
        ["dpad_right"],
        ["dpad_right"],
    ]


def test_failed_orb_or_expired_sweep_does_not_cooldown_sweep():
    from pvz_agent.automation.frames import ObservationExpired

    p = player(day.DayAutoPlayer)
    p.move_cursor = Mock(return_value=False)
    assert p.collect_sun_orbs(None, Mock(), [(2, 3)], now=10.0) == 0
    assert p.state.last_sweep_ts == 0.0

    tcp = Mock()
    tcp.sweep_stick.side_effect = ObservationExpired("expired")
    with pytest.raises(ObservationExpired):
        p.sweep_sun(tcp, now=10.0)
    assert p.state.last_sweep_ts == 0.0


def test_pool_does_not_ignore_distant_unprotected_water():
    p = player(pool.PoolAutoPlayer)
    p.land_rows = (1, 2, 5, 6)
    p.clock = lambda: 1
    p.slot_of = {"sunflower": 1, "lily_pad": 2, "peashooter": 3}
    p._is_ready = lambda frame, name: name in p.slot_of
    assert p.choose_action(p.ref_empty, {3: True}, {3: 9}) == ("lily_pad", 3, 3)


def test_expired_sweep_rejected_before_new_decision(monkeypatch):
    from pvz_agent.automation.frames import ObservationExpired
    p = player(pool.PoolAutoPlayer)
    p.host = p.port = None
    p._observation = frame(2, age=1_500_000)
    sweep = Mock()
    monkeypatch.setattr(TcpClient, "sweep_stick", sweep)
    with p._controller(None) as tcp:
        with pytest.raises(ObservationExpired):
            tcp.sweep_stick(1, 2, duration_ms=100)
        sweep.assert_not_called()
        p._observation = frame(4)
        tcp.sweep_stick(1, 2, duration_ms=100)
    sweep.assert_called_once()


def test_conveyor_move_fail_blocks_cell():
    from scripts.play_conveyor import ConveyorState, choose_target_cell

    p = player(ConveyorAutoPlayer)
    p.state = ConveyorState()
    p.move_cursor = Mock(return_value=False)
    tcp = Mock()

    before = time.monotonic()
    assert not p.plant_conveyor(None, tcp, p.ref_empty, 1, 5, card_type="wall_nut")
    assert p.state.last_action == "move_fail@(1,5)"
    assert (1, 5) in p.state.blocked_cells
    assert p.state.blocked_cells[(1, 5)] >= before + 7.0
    tcp.pulse.assert_not_called()

    next_cell = choose_target_cell(
        6,
        {},
        {1: True},
        {1: 7},
        blocked=set(p.state.blocked_cells.keys()),
        card_type="wall_nut",
        water_rows=(3, 4),
    )
    assert next_cell is not None and next_cell != (1, 5)


@pytest.mark.parametrize("water_rows,expect_skip", [((3, 4), False), ((), True)])
def test_conveyor_grave_buster_skip_only_without_water(monkeypatch, water_rows, expect_skip):
    from unittest.mock import MagicMock
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.seconds = 5.0
    p.interval = 0.01
    p.turbo = False
    p.anchor_check = False
    p.storm = False
    p.shm_path = None
    p.host = p.port = None
    p.lawn = SimpleNamespace(rows=6 if water_rows else 5, cols=9, water_rows=water_rows)

    fr = frame(2)
    fake_shm = MagicMock()
    fake_shm.__enter__.return_value = fake_shm
    monkeypatch.setattr(play_conveyor, "ShmReader", lambda *_a, **_k: fake_shm)

    fake_tcp = MagicMock()
    fake_tcp.__enter__.return_value = fake_tcp
    p._controller = Mock(return_value=fake_tcp)

    def _read_once(_shm, **_k):
        p._stop_requested = True
        return fr

    p._read_fresh = _read_once
    p._soft_end_check = lambda *_a: (None, "")
    p._check_trophy_popup = lambda *_a: None
    p._reconcile_planted = lambda *_a: 0
    p._update_reward_candidate = lambda *_a: None
    p.plant_conveyor = Mock(return_value=True)

    monkeypatch.setattr(play_conveyor, "detect_mowers", lambda *_a: [True] * p.lawn.rows)
    monkeypatch.setattr(play_conveyor, "detect_cursor", lambda *_a: (1, 1))
    monkeypatch.setattr(play_conveyor, "detect_zombies", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(play_conveyor, "lawn_activity_metrics", lambda *_a: (0.5, 100.0))
    monkeypatch.setattr(play_conveyor, "detect_conveyor_card_type", lambda *_a: "grave_buster")

    p._stop_requested = False
    p.run()

    if expect_skip:
        p.plant_conveyor.assert_not_called()
        assert p.state.last_action == "skip_grave_buster"
        assert [c.args[0] for c in fake_tcp.pulse.call_args_list] == [["r1"]]
    else:
        p.plant_conveyor.assert_called_once()
        assert p.state.last_action != "skip_grave_buster"
        fake_tcp.pulse.assert_not_called()


def test_conveyor_pool_shooter_prefers_backline_and_lily_pads():
    from scripts.play_conveyor import choose_target_cell

    # Urgent threat on row 1 col 3 -> shooter plants safely in col 1 (backline).
    cell = choose_target_cell(
        6,
        {},
        {1: True},
        {1: 3},
        card_type="default",
        water_rows=(3, 4),
    )
    assert cell == (1, 1)

    # Water row 3 has a lily pad at (3, 1) and an incoming zombie -> shooter lands on (3, 1).
    cell_water = choose_target_cell(
        6,
        {(1, 1): "conveyor", (2, 1): "conveyor", (5, 1): "conveyor", (6, 1): "conveyor"},
        {3: True},
        {3: 6},
        card_type="default",
        water_rows=(3, 4),
        lily_pads={(3, 1)},
    )
    assert cell_water == (3, 1)


@pytest.mark.parametrize("cell_height", [84, 92])
def test_detect_cursor_pool_6row_and_wallnut_exclusion(cell_height):
    import json
    from pathlib import Path
    import cv2
    from pvz_agent.automation.perception import detect_cursor
    from pvz_agent.calibration import profile_geometry

    cfg = json.loads(
        (Path(__file__).parents[1] / "profiles/pool_calibrated.json").read_text(encoding="utf-8")
    )
    cfg["lawn"]["cell_height"] = cell_height
    _, lawn, centers = profile_geometry(cfg)

    # Build a synthetic 720p Pool lawn with an orange-brown Wall-nut (H=21) on (5, 6)
    # and a real yellow `[ ]` cursor (H=29, 56x82 px, +4px vertical offset) around a Wall-nut on (1, 5).
    img = np.full((720, 1280, 3), (40, 120, 40), dtype=np.uint8)
    wallnut_bgr = tuple(
        int(x) for x in cv2.cvtColor(np.uint8([[[21, 210, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cursor_bgr = tuple(
        int(x) for x in cv2.cvtColor(np.uint8([[[29, 230, 245]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )

    # Decoy Wall-nut on (5, 6) with no cursor.
    wx, wy = centers[(5, 6)]
    cv2.rectangle(img, (wx - 22, wy - 28), (wx + 22, wy + 28), wallnut_bgr, -1)
    assert detect_cursor(img, lawn, centers) is None

    # Target Wall-nut + yellow 4-corner `[ ]` cursor on Row 1 Col 5 (1, 5).
    cx, cy = centers[(1, 5)]
    cy_actual = cy + 4  # mirrors real Pool Row-1 bracket offset
    cv2.rectangle(img, (cx - 20, cy_actual - 26), (cx + 20, cy_actual + 26), wallnut_bgr, -1)
    x0, x1 = cx - 28, cx + 28
    y0, y1 = cy_actual - 41, cy_actual + 41
    # Draw 4 yellow L-shaped corner brackets.
    for bx, dx in ((x0, 12), (x1, -12)):
        for by, dy in ((y0, 10), (y1, -10)):
            cv2.line(img, (bx, by), (bx + dx, by), cursor_bgr, 4)
            cv2.line(img, (bx, by), (bx, by + dy), cursor_bgr, 4)

    assert detect_cursor(img, lawn, centers) == (1, 5)


def test_conveyor_lily_pad_cap_and_water_shooter_priority():
    from scripts.play_conveyor import choose_target_cell

    # Both water rows already have 2 bare (unoccupied) lily pads -> return None to cycle r1.
    bare_pads = {(3, 1), (3, 2), (4, 1), (4, 2)}
    assert (
        choose_target_cell(
            6,
            {},
            {},
            {},
            card_type="lily_pad",
            water_rows=(3, 4),
            lily_pads=bare_pads,
        )
        is None
    )

    # Once row 3 has shooters on (3, 1) and (3, 2), row 3 has 0 bare pads -> can place (3, 3).
    assert (
        choose_target_cell(
            6,
            {(3, 1): "conveyor", (3, 2): "conveyor"},
            {},
            {},
            card_type="lily_pad",
            water_rows=(3, 4),
            lily_pads=bare_pads,
        )
        == (3, 3)
    )

    # All cols 1..4 covered on water rows -> never plant lily pads in col >= 5.
    full_pads = {(r, c) for r in (3, 4) for c in (1, 2, 3, 4)}
    full_planted = {cell: "conveyor" for cell in full_pads}
    assert (
        choose_target_cell(
            6,
            full_planted,
            {},
            {},
            card_type="lily_pad",
            water_rows=(3, 4),
            lily_pads=full_pads,
        )
        is None
    )

    # Bare lily pad on water row 3 (even at col 2) gets a shooter promptly when row 3 has 0 shooters.
    assert (
        choose_target_cell(
            6,
            {(1, 2): "conveyor", (2, 1): "conveyor", (5, 1): "conveyor", (6, 1): "conveyor"},
            {},
            {},
            card_type="default",
            water_rows=(3, 4),
            lily_pads={(3, 2)},
        )
        == (3, 2)
    )

    # Shooters stay strictly in backline cols 1..4 (never col 5).
    all_backline = {(r, c): "conveyor" for r in (1, 2, 5, 6) for c in (1, 2, 3, 4)}
    assert (
        choose_target_cell(
            6,
            all_backline,
            {1: True},
            {1: 6},
            card_type="default",
            water_rows=(3, 4),
        )
        is None
    )

    # Wall-nut prefers col 5 across rows, then col 6 (never col 4 before col 6).
    assert (
        choose_target_cell(
            6,
            {(r, 5): "wall_nut" for r in (1, 2, 5, 6)},
            {1: True},
            {1: 7},
            card_type="wall_nut",
            water_rows=(3, 4),
        )
        == (1, 6)
    )


def test_conveyor_cherry_bomb_hold_and_cluster_targeting():
    from scripts.play_conveyor import choose_target_cell

    # No zombies -> hold (return None).
    assert choose_target_cell(6, {}, {}, {}, card_type="cherry_bomb", water_rows=(3, 4)) is None

    # Single distant zombie at col 9 -> hold (return None).
    assert (
        choose_target_cell(
            6, {}, {2: True}, {2: 9}, card_type="cherry_bomb", water_rows=(3, 4)
        )
        is None
    )

    # Single zombie at col 8 -> triggers on land row 2 (clamped col 7).
    assert (
        choose_target_cell(
            6, {}, {2: True}, {2: 8}, card_type="cherry_bomb", water_rows=(3, 4)
        )
        == (2, 7)
    )

    # Threat on water row 3 prefers adjacent land row 2 for 3x3 splash (even if pad exists).
    assert (
        choose_target_cell(
            6,
            {},
            {3: True},
            {3: 5},
            card_type="cherry_bomb",
            water_rows=(3, 4),
            lily_pads={(3, 5)},
        )
        == (2, 5)
    )

    # Real threat at row 2 col 5 -> target (2, 5).
    assert (
        choose_target_cell(
            6, {}, {2: True}, {2: 5}, card_type="cherry_bomb", water_rows=(3, 4)
        )
        == (2, 5)
    )

    # Occupied exact cell (2, 5) -> falls back to adjacent col (2, 4).
    assert (
        choose_target_cell(
            6,
            {(2, 5): "wall_nut"},
            {2: True},
            {2: 5},
            card_type="cherry_bomb",
            water_rows=(3, 4),
        )
        == (2, 4)
    )

    # Multi-row cluster on rows 1 & 2 -> prefers interior row 2 for 3x3 splash.
    assert (
        choose_target_cell(
            6,
            {},
            {1: True, 2: True},
            {1: 5, 2: 6},
            card_type="cherry_bomb",
            water_rows=(3, 4),
        )
        == (2, 5)
    )

    # Two threatened rows at col 8 -> triggers at clamped col 7.
    target = choose_target_cell(
        6,
        {},
        {2: True, 5: True},
        {2: 8, 5: 8},
        card_type="cherry_bomb",
        water_rows=(3, 4),
    )
    assert target is not None and target[1] == 7


def test_conveyor_run_masks_lily_pads_and_holds_cherry_bomb(monkeypatch):
    from unittest.mock import MagicMock
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.state.planted = {(1, 1): "conveyor"}
    p.state.lily_pads = {(3, 1), (4, 1)}
    p.seconds = 5.0
    p.interval = 0.01
    p.turbo = False
    p.anchor_check = False
    p.storm = False
    p.shm_path = None
    p.host = p.port = None
    p.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))

    fr = frame(2)
    fake_shm = MagicMock()
    fake_shm.__enter__.return_value = fake_shm
    monkeypatch.setattr(play_conveyor, "ShmReader", lambda *_a, **_k: fake_shm)

    fake_tcp = MagicMock()
    fake_tcp.__enter__.return_value = fake_tcp
    p._controller = Mock(return_value=fake_tcp)

    def _read_once(_shm, **_k):
        p._stop_requested = True
        return fr

    p._read_fresh = _read_once
    p._soft_end_check = lambda *_a: (None, "")
    p._check_trophy_popup = lambda *_a: None
    p._reconcile_planted = lambda *_a: 0
    p._update_reward_candidate = lambda *_a: None
    p.plant_conveyor = Mock(return_value=True)

    seen_masked: list[set[tuple[int, int]]] = []

    def _fake_detect_zombies(_bgr, _ref, _lawn, _centers, planted_cells, **_k):
        seen_masked.append(set(planted_cells))
        return {}, {}

    monkeypatch.setattr(play_conveyor, "detect_mowers", lambda *_a: [True] * 6)
    monkeypatch.setattr(play_conveyor, "detect_cursor", lambda *_a: (1, 1))
    monkeypatch.setattr(play_conveyor, "detect_zombies", _fake_detect_zombies)
    monkeypatch.setattr(play_conveyor, "lawn_activity_metrics", lambda *_a: (0.5, 100.0))
    monkeypatch.setattr(play_conveyor, "detect_conveyor_card_type", lambda *_a: "cherry_bomb")

    p._stop_requested = False
    p.run()

    # detect_zombies received both planted cells and bare lily_pads!
    assert seen_masked == [{(1, 1), (3, 1), (4, 1)}]
    # Cherry Bomb held on belt when no zombies -> r1 cycle with skip_cherry_hold.
    p.plant_conveyor.assert_not_called()
    assert p.state.last_action == "skip_cherry_hold"
    assert [c.args[0] for c in fake_tcp.pulse.call_args_list] == [["r1"]]


def test_detect_conveyor_card_type_shovel_and_empty():
    import cv2
    from scripts.play_conveyor import detect_conveyor_card_type

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert detect_conveyor_card_type(img) == "empty"

    # Draw bright yellow pointer triangle above the Shovel icon (x=855, y=10..20).
    yellow_bgr = tuple(
        int(x) for x in cv2.cvtColor(np.uint8([[[28, 220, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cv2.rectangle(img, (850, 10), (862, 20), yellow_bgr, -1)
    assert detect_conveyor_card_type(img) == "shovel"


def test_conveyor_plant_unverified_evicts_phantom_lily_pad(monkeypatch):
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))
    p.state.lily_pads = {(4, 2), (3, 1)}
    p.state.lily_pad_at = {(4, 2): 1.0, (3, 1): 1.0}
    p._observation = frame(2)
    p._read_fresh = Mock(return_value=frame(4))
    monkeypatch.setattr(play_conveyor, "cell_diff_fraction", lambda *_a: 0.4)

    tcp = Mock()
    assert not p.plant_conveyor(None, tcp, p.ref_empty, 4, 2, card_type="cherry_bomb")
    assert (4, 2) not in p.state.lily_pads
    assert (4, 2) not in p.state.lily_pad_at
    # Untouched lily pad remains tracked.
    assert (3, 1) in p.state.lily_pads
    assert p.state.last_action == "plant_unverified@(4,2):next_card"
    assert [c.args[0] for c in tcp.pulse.call_args_list] == [["cross"], ["r1"]]


def test_conveyor_run_skips_shovel_with_l1(monkeypatch):
    from unittest.mock import MagicMock
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.seconds = 5.0
    p.interval = 0.01
    p.turbo = False
    p.anchor_check = False
    p.storm = False
    p.shm_path = None
    p.host = p.port = None
    p.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))

    fr = frame(2)
    fake_shm = MagicMock()
    fake_shm.__enter__.return_value = fake_shm
    monkeypatch.setattr(play_conveyor, "ShmReader", lambda *_a, **_k: fake_shm)

    fake_tcp = MagicMock()
    fake_tcp.__enter__.return_value = fake_tcp
    p._controller = Mock(return_value=fake_tcp)

    def _read_once(_shm, **_k):
        p._stop_requested = True
        return fr

    p._read_fresh = _read_once
    p._soft_end_check = lambda *_a: (None, "")
    p._check_trophy_popup = lambda *_a: None
    p._reconcile_planted = lambda *_a: 0
    p._update_reward_candidate = lambda *_a: None
    p.plant_conveyor = Mock(return_value=True)

    monkeypatch.setattr(play_conveyor, "detect_mowers", lambda *_a: [True] * 6)
    monkeypatch.setattr(play_conveyor, "detect_cursor", lambda *_a: (1, 1))
    monkeypatch.setattr(play_conveyor, "detect_zombies", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(play_conveyor, "lawn_activity_metrics", lambda *_a: (0.5, 100.0))
    monkeypatch.setattr(play_conveyor, "detect_conveyor_card_info", lambda *_a: ("shovel", 855))

    p._stop_requested = False
    p.run()

    p.plant_conveyor.assert_not_called()
    assert p.state.last_action == "skip_shovel"
    assert [c.args[0] for c in fake_tcp.pulse.call_args_list] == [["l1"]]


def test_conveyor_empty_escape_pulses_l1_then_r1_after_three(monkeypatch):
    from unittest.mock import MagicMock
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.seconds = 20.0
    p.interval = 0.01
    p.turbo = False
    p.anchor_check = False
    p.storm = False
    p.shm_path = None
    p.host = p.port = None
    p.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))

    fake_shm = MagicMock()
    fake_shm.__enter__.return_value = fake_shm
    monkeypatch.setattr(play_conveyor, "ShmReader", lambda *_a, **_k: fake_shm)

    fake_tcp = MagicMock()
    fake_tcp.__enter__.return_value = fake_tcp
    p._controller = Mock(return_value=fake_tcp)

    # Simulate 6 ticks spaced 0.5s apart (>= 0.4s EMPTY_ESCAPE_INTERVAL):
    # tick 1 -> wait_conveyor_card; ticks 2..4 -> l1; tick 5 -> r1; tick 6 -> l1.
    tick_clock = iter([10.0, 10.0, 10.0, 10.5, 10.5, 11.0, 11.0, 11.5, 11.5, 12.0, 12.0, 12.5, 12.5, 13.0])
    last_t = [10.0]

    def _fake_monotonic():
        try:
            last_t[0] = next(tick_clock)
        except StopIteration:
            last_t[0] += 0.5
        return last_t[0]

    monkeypatch.setattr(play_conveyor.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(play_conveyor.time, "sleep", lambda _s: None)

    reads = [0]

    def _read_six(_shm, **_k):
        reads[0] += 1
        if reads[0] >= 6:
            p._stop_requested = True
        return frame(reads[0] * 2)

    p._read_fresh = _read_six
    p._soft_end_check = lambda *_a: (None, "")
    p._check_trophy_popup = lambda *_a: None
    p._reconcile_planted = lambda *_a: 0
    p._update_reward_candidate = lambda *_a: None
    p.plant_conveyor = Mock(return_value=True)

    monkeypatch.setattr(play_conveyor, "detect_mowers", lambda *_a: [True] * 6)
    monkeypatch.setattr(play_conveyor, "detect_cursor", lambda *_a: (1, 1))
    monkeypatch.setattr(play_conveyor, "detect_zombies", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(play_conveyor, "lawn_activity_metrics", lambda *_a: (0.5, 100.0))
    monkeypatch.setattr(play_conveyor, "detect_conveyor_card_info", lambda *_a: ("empty", None))

    p._stop_requested = False
    p.run()

    assert [c.args[0] for c in fake_tcp.pulse.call_args_list] == [
        ["l1"],
        ["l1"],
        ["l1"],
        ["r1"],
        ["l1"],
    ]
    assert p.state.last_action == "escape_empty_belt"


def test_conveyor_skip_right_half_pulses_l1_and_flips_after_four(monkeypatch):
    from unittest.mock import MagicMock
    from scripts import play_conveyor

    p = player(ConveyorAutoPlayer)
    p.state = play_conveyor.ConveyorState()
    p.seconds = 5.0
    p.interval = 0.01
    p.turbo = False
    p.anchor_check = False
    p.storm = False
    p.shm_path = None
    p.host = p.port = None
    p.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))

    fake_shm = MagicMock()
    fake_shm.__enter__.return_value = fake_shm
    monkeypatch.setattr(play_conveyor, "ShmReader", lambda *_a, **_k: fake_shm)

    fake_tcp = MagicMock()
    fake_tcp.__enter__.return_value = fake_tcp
    p._controller = Mock(return_value=fake_tcp)

    reads = [0]

    def _read_five(_shm, **_k):
        reads[0] += 1
        if reads[0] >= 5:
            p._stop_requested = True
        return frame(reads[0] * 2)

    p._read_fresh = _read_five
    p._soft_end_check = lambda *_a: (None, "")
    p._check_trophy_popup = lambda *_a: None
    p._reconcile_planted = lambda *_a: 0
    p._update_reward_candidate = lambda *_a: None
    p.plant_conveyor = Mock(return_value=True)

    monkeypatch.setattr(play_conveyor, "detect_mowers", lambda *_a: [True] * 6)
    monkeypatch.setattr(play_conveyor, "detect_cursor", lambda *_a: (1, 1))
    monkeypatch.setattr(play_conveyor, "detect_zombies", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(play_conveyor, "lawn_activity_metrics", lambda *_a: (0.5, 100.0))
    # Cherry bomb held on the right half of the belt (cx=560 >= 460) -> pulses l1,
    # then flips to r1 on the 5th consecutive skip in the same direction.
    monkeypatch.setattr(
        play_conveyor, "detect_conveyor_card_info", lambda *_a: ("cherry_bomb", 560)
    )
    monkeypatch.setattr(play_conveyor.time, "sleep", lambda _s: None)

    p._stop_requested = False
    p.run()

    assert p.state.last_action == "skip_cherry_hold"
    assert [c.args[0] for c in fake_tcp.pulse.call_args_list] == [
        ["l1"],
        ["l1"],
        ["l1"],
        ["l1"],
        ["r1"],
    ]

    # plant_unverified on right half (cx >= 460) also pulses l1 instead of r1.
    p2 = player(ConveyorAutoPlayer)
    p2.state = play_conveyor.ConveyorState(last_card_cx=600)
    p2.lawn = SimpleNamespace(rows=6, cols=9, water_rows=(3, 4))
    p2._observation = frame(2)
    p2._read_fresh = Mock(return_value=frame(4))
    monkeypatch.setattr(play_conveyor, "cell_diff_fraction", lambda *_a: 0.4)
    tcp2 = Mock()
    assert not p2.plant_conveyor(None, tcp2, p2.ref_empty, 1, 1, card_type="default")
    assert [c.args[0] for c in tcp2.pulse.call_args_list] == [["cross"], ["l1"]]


def test_conveyor_land_row_zero_shooters_beats_water_row_with_shooter():
    from scripts.play_conveyor import choose_target_cell

    # Land rows 1, 2, 5, 6 have 0 shooters (row 1 even has a Wall-nut blocker),
    # while water row 3 already has 1 shooter and a bare lily pad at (3, 2) + incoming zombie.
    # A new shooter MUST go to an undefended land row (0 shooters), NOT water row 3 (1 shooter).
    cell = choose_target_cell(
        6,
        {
            (1, 5): "wall_nut",
            (2, 5): "wall_nut",
            (3, 1): "conveyor",
            (4, 1): "conveyor",
        },
        {3: True},
        {3: 7},
        card_type="default",
        water_rows=(3, 4),
        lily_pads={(3, 1), (3, 2), (4, 1), (4, 2)},
    )
    assert cell is not None
    assert cell[0] in (1, 2, 5, 6)
    assert cell[1] == 1


def test_move_cursor_uses_three_step_burst(monkeypatch):
    p = player(day.DayAutoPlayer)
    del p.move_cursor
    p._read_fresh = Mock(side_effect=[frame(2), frame(6)])
    monkeypatch.setattr(actions, "detect_cursor", Mock(side_effect=[(1, 1), (1, 4)]))
    tcp = Mock()
    assert p.move_cursor(None, tcp, 1, 4)
    assert [call.args[0] for call in tcp.pulse.call_args_list] == [
        ["dpad_right"],
        ["dpad_right"],
        ["dpad_right"],
    ]


def test_collect_sun_orbs_breaks_on_first_move_failure():
    p = player(day.DayAutoPlayer)
    p.move_cursor = Mock(return_value=False)
    tcp = Mock()
    assert p.collect_sun_orbs(None, tcp, [(2, 3), (4, 5)], now=10.0) == 0
    p.move_cursor.assert_called_once_with(None, tcp, 2, 3)


def test_filter_sun_orbs_cools_down_flickering_phantom_orb(monkeypatch):
    p = player(day.DayAutoPlayer)
    p.move_cursor = Mock(return_value=True)
    monkeypatch.setattr(actions.time, "sleep", lambda _s: None)
    tcp = Mock()

    # Visit 1 at t=1.0
    assert p._filter_sun_orbs([(1, 4)], now=1.0) == [(1, 4)]
    assert p.collect_sun_orbs(None, tcp, [(1, 4)], now=1.0) == 1
    assert p.state.orb_visit_counts[(1, 4)] == 1

    # Flickers out for a tick at t=2.0 -> visit count stays sticky!
    assert p._filter_sun_orbs([], now=2.0) == []
    assert p.state.orb_visit_counts[(1, 4)] == 1

    # Reappears & Visit 2 at t=3.0
    assert p._filter_sun_orbs([(1, 4)], now=3.0) == [(1, 4)]
    assert p.collect_sun_orbs(None, tcp, [(1, 4)], now=3.0) == 1
    assert p.state.orb_visit_counts[(1, 4)] == 2

    # Flickers out at t=4.0, reappears at t=5.0 -> enters 10s cooldown immediately!
    assert p._filter_sun_orbs([], now=4.0) == []
    assert p._filter_sun_orbs([(1, 4)], now=5.0) == []
    assert p.state.orb_cooldown_until[(1, 4)] == 15.0

    # Still suppressed during cooldown, allowed again at t=15.0
    assert p._filter_sun_orbs([(1, 4)], now=10.0) == []
    assert p._filter_sun_orbs([(1, 4)], now=15.0) == [(1, 4)]

    # Single visit that genuinely disappears expires after SUN_ORB_PHANTOM_COOLDOWN_S
    assert p.collect_sun_orbs(None, tcp, [(2, 5)], now=20.0) == 1
    assert p._filter_sun_orbs([], now=30.5) == []
    assert (2, 5) not in p.state.orb_visit_counts


@pytest.mark.parametrize(
    "reason,expect_blocked",
    [
        ("timeout", False),
        ("anchor", False),
        ("slot", False),
        ("cursor", True),
        ("not_ready", True),
    ],
)
def test_plant_cancelled_logs_reason_and_blocks_cursor_or_not_ready(
    monkeypatch, reason, expect_blocked
):
    p = player(pool.PoolAutoPlayer)
    tcp = Mock()
    monkeypatch.setattr(
        actions,
        "card_ready",
        Mock(side_effect=[True, False] if reason == "not_ready" else [True, True]),
    )
    monkeypatch.setattr(
        actions,
        "detect_selected_slot",
        lambda *_a: 2 if reason == "slot" else 1,
    )
    monkeypatch.setattr(
        actions,
        "detect_cursor",
        lambda *_a: (5, 2) if reason == "cursor" else (6, 2),
    )
    if reason == "anchor":
        p._input_allowed = lambda _fr: False
    p._read_fresh = Mock(return_value=None if reason == "timeout" else frame(2))

    before = time.monotonic()
    assert not p.plant(None, tcp, p.ref_empty, "sunflower", 6, 2)
    tcp.pulse.assert_not_called()
    assert p.state.last_action == f"plant_cancelled:{reason}:sunflower@(6,2)"
    if expect_blocked:
        assert (6, 2) in p.state.blocked_cells
        assert p.state.blocked_cells[(6, 2)] >= before + 3.5
    else:
        assert (6, 2) not in p.state.blocked_cells


def test_anchor_occluded_by_fx_allows_sun_blocks_pause_victory_gameover():
    from pvz_agent.automation.perception import anchor_occluded_by_fx

    p = player(pool.PoolAutoPlayer)
    tpl = np.full((52, 52, 3), (52, 66, 97), dtype=np.uint8)
    p.anchor = (628, 26, tpl)

    def _active_base() -> np.ndarray:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Wooden top rail (BGR: R > G > B, 50 <= R <= 150, B <= 70)
        img[12:18, 116:550] = (35, 65, 110)
        # Bright cream sun counter box (high V, low S)
        img[86:110, 22:80] = (205, 232, 245)
        # Shovel anchor region
        img[26:78, 628:680] = tpl
        return img

    # 1. Clean active frame -> allowed
    clean = _active_base()
    assert p._input_allowed(Frame(2, 0, 1, clean))

    # 2. Glowing yellow sun orb flying over the shovel (rmse >> 65) -> allowed via FX check
    sun_occluded = _active_base()
    sun_occluded[26:78, 628:680] = (80, 235, 250)  # bright yellow sun glow
    assert anchor_occluded_by_fx(sun_occluded, p.anchor)
    assert p._input_allowed(Frame(4, 0, 1, sun_occluded))

    # 3. Zombie entering house / game over: shovel disappears revealing blue sky -> blocked
    blue_sky = _active_base()
    blue_sky[26:78, 628:680] = (242, 198, 105)
    assert not anchor_occluded_by_fx(blue_sky, p.anchor)
    assert not p._input_allowed(Frame(6, 0, 1, blue_sky))

    # 4. Dimmed pause screen (rmse >= 75 on real pause captures) -> blocked
    paused = (clean.astype(np.float32) * 0.45).astype(np.uint8)
    paused[26:78, 628:680] = (0, 0, 0)
    assert not anchor_occluded_by_fx(paused, p.anchor)
    assert not p._input_allowed(Frame(8, 0, 1, paused))

    # 5. Victory parchment screen -> blocked
    victory = np.full((720, 1280, 3), (120, 175, 225), dtype=np.uint8)
    assert not anchor_occluded_by_fx(victory, p.anchor)
    assert not p._input_allowed(Frame(10, 0, 1, victory))


def test_seed_picker_polls_flyin_and_never_double_toggles(monkeypatch):
    monkeypatch.setattr(seed_picker.time, "sleep", lambda _s: None)

    # Case 1: Card fly-in lands on the 3rd poll -> single cross press, no retry.
    picker = seed_picker.SeedPicker(execute=True)
    picker.move_cursor_to = Mock(return_value=(True, frame(2)))
    picker._read_fresh = Mock(side_effect=[frame(4), frame(6), frame(8)])
    monkeypatch.setattr(
        seed_picker,
        "count_filled_slots",
        Mock(side_effect=[0, 0, 0, 1]),
    )
    tcp = Mock()
    assert picker.pick_target(None, tcp, 2, 3, slots=7)
    tcp.pulse.assert_called_once_with(["cross"], hold_ms=110, after_ms=320)

    # Case 2: Card lands after the 4 polls during move_cursor_to re-verification ->
    # detects landed card on fr_re and returns True without pressing cross a 2nd time!
    picker2 = seed_picker.SeedPicker(execute=True)
    picker2.move_cursor_to = Mock(side_effect=[(True, frame(2)), (True, frame(14))])
    picker2._read_fresh = Mock(side_effect=[frame(4), frame(6), frame(8), frame(10)])
    monkeypatch.setattr(
        seed_picker,
        "count_filled_slots",
        Mock(side_effect=[0, 0, 0, 0, 0, 1]),
    )
    tcp2 = Mock()
    assert picker2.pick_target(None, tcp2, 3, 4, slots=7)
    tcp2.pulse.assert_called_once_with(["cross"], hold_ms=110, after_ms=320)


def test_plant_move_fail_blocks_cell_and_move_cursor_step_backoff(monkeypatch, capsys):
    # 1. LawnActions.plant() sets 8s blocked_cells backoff on move_fail.
    p = player(pool.PoolAutoPlayer)
    p.slot_of = {"spikeweed": 5}
    p.select_slot = Mock(return_value=True)
    p.move_cursor = Mock(return_value=False)
    monkeypatch.setattr(actions, "card_ready", lambda *_a: True)
    tcp = Mock()

    before = time.monotonic()
    assert not p.plant(None, tcp, p.ref_empty, "spikeweed", 1, 7)
    assert p.state.last_action == "move_fail:spikeweed@(1,7)"
    assert (1, 7) in p.state.blocked_cells
    assert p.state.blocked_cells[(1, 7)] >= before + 7.5
    tcp.pulse.assert_not_called()

    # 2. move_cursor() drops to 1-step bursts after overshoot so it converges cleanly.
    p2 = player(day.DayAutoPlayer)
    del p2.move_cursor
    p2._read_fresh = Mock(side_effect=[frame(2), frame(4), frame(6), frame(8)])
    # Start (1,1) -> target (1,4): 3-step burst overshoots to (1,6), then steps back by 1!
    monkeypatch.setattr(
        actions, "detect_cursor", Mock(side_effect=[(1, 1), (1, 6), (1, 5), (1, 4)])
    )
    tcp2 = Mock()
    assert p2.move_cursor(None, tcp2, 1, 4)
    assert [c.args[0] for c in tcp2.pulse.call_args_list] == [
        ["dpad_right"],
        ["dpad_right"],
        ["dpad_right"],
        ["dpad_left"],
        ["dpad_left"],
    ]

    # 3. Exhausting 14 iterations prints move_dbg with reason="max_iters", cur, and target.
    p3 = player(day.DayAutoPlayer)
    del p3.move_cursor
    p3._read_fresh = Mock(side_effect=[frame(i * 2) for i in range(1, 17)])
    monkeypatch.setattr(actions, "detect_cursor", lambda *_a: (1, 1))
    tcp3 = Mock()
    assert not p3.move_cursor(None, tcp3, 1, 7)
    out = capsys.readouterr().out
    assert '"reason":"max_iters"' in out
    assert '"cur":[1,1]' in out
    assert '"target":[1,7]' in out


def test_detect_cursor_occluded_corner_on_ice_trail():
    import json
    from pathlib import Path
    import cv2
    from pvz_agent.automation.perception import detect_cursor
    from pvz_agent.calibration import profile_geometry

    cfg = json.loads(
        (Path(__file__).parents[1] / "profiles/pool_calibrated.json").read_text(encoding="utf-8")
    )
    _, lawn, centers = profile_geometry(cfg)

    img = np.full((720, 1280, 3), (40, 120, 40), dtype=np.uint8)
    # Draw a bright white-blue Zomboni ice trail across Row 1 cols 4..9.
    x_ice0 = centers[(1, 4)][0] - 36
    x_ice1 = centers[(1, 9)][0] + 36
    y_ice = centers[(1, 8)][1]
    cv2.rectangle(img, (x_ice0, y_ice - 34), (x_ice1, y_ice + 38), (245, 238, 228), -1)

    # Decoy Wall-nut on (5, 6) must still be ignored.
    wallnut_bgr = tuple(
        int(x) for x in cv2.cvtColor(np.uint8([[[21, 210, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    wx, wy = centers[(5, 6)]
    cv2.rectangle(img, (wx - 22, wy - 28), (wx + 22, wy + 28), wallnut_bgr, -1)
    assert detect_cursor(img, lawn, centers) is None

    # Draw slightly saturation-washed yellow `[ ]` cursor on Row 1 Col 8 (+4px vertical offset).
    cursor_bgr = tuple(
        int(x) for x in cv2.cvtColor(np.uint8([[[29, 132, 245]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cx, cy = centers[(1, 8)]
    cy_actual = cy + 4
    x0, x1 = cx - 28, cx + 28
    y0, y1 = cy_actual - 41, cy_actual + 41
    for bx, dx in ((x0, 12), (x1, -12)):
        for by, dy in ((y0, 10), (y1, -10)):
            cv2.line(img, (bx, by), (bx + dx, by), cursor_bgr, 4)
            cv2.line(img, (bx, by), (bx, by + dy), cursor_bgr, 4)

    # Completely occlude the top-right bracket corner with a cyan Snow Pea projectile.
    cv2.circle(img, (x1 - 4, y0 + 4), 16, (250, 210, 90), -1)

    assert detect_cursor(img, lawn, centers) == (1, 8)


def test_pool_strategy_jalapeno_clears_threatened_land_row():
    p = player(pool.PoolAutoPlayer)
    p.land_rows = (1, 2, 5, 6)
    p.clock = lambda: 100.0
    p.slot_of = {"sunflower": 1, "lily_pad": 2, "jalapeno": 5, "peashooter": 6}
    p._is_ready = lambda _frame, name: name in p.slot_of

    # 1. With sun >= 200 and Zomboni/threat on land row 1 at col 6 -> fires jalapeno at (1, 3).
    p.state.last_sun = 625
    assert p.choose_action(p.ref_empty, {1: True}, {1: 6}) == ("jalapeno", 1, 3)

    # 2. If (1, 3) is blocked (e.g. iced over), prefers (1, 2) next.
    p.state.blocked_cells[(1, 3)] = 130.0
    assert p.choose_action(p.ref_empty, {1: True}, {1: 6}) == ("jalapeno", 1, 2)

    # 3. If cols 1..5 are all occupied, falls back to empty col 6 on that row.
    p.state.blocked_cells.clear()
    for c in (1, 2, 3, 4, 5):
        p.state.planted[(1, c)] = "sunflower"
    assert p.choose_action(p.ref_empty, {1: True}, {1: 6}) == ("jalapeno", 1, 6)

    # 4. With sun < 200, col 6 does NOT trigger proactive jalapeno, but col 5 DOES.
    p.state.planted.clear()
    p.state.last_sun = 125
    act_col6 = p.choose_action(p.ref_empty, {1: True}, {1: 6})
    assert act_col6 is None or act_col6[0] != "jalapeno"
    assert p.choose_action(p.ref_empty, {1: True}, {1: 5}) == ("jalapeno", 1, 3)
