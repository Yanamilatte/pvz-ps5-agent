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
                            frame(8, age=600_000), frame(10)]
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
