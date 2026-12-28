"""Runtime tests over a real MockBridge: temp mmap BGR 1280x720 frames + TCP."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from pvz_agent.calibration import Patches
from pvz_agent.control.grid_servo import ServoError
from pvz_agent.engine.arcade import Arcade
from pvz_agent.engine.tactical import Action, Threat
from pvz_agent.runtime import run
from pvz_agent.transport import MockBridge
from pvz_agent.transport.shm_reader import FLAG_PAUSED_OR_STALE, FLAG_STREAM_CONNECTED

BG, ANCHOR = (60, 130, 50), (10, 640)
COLS, ROWS = (180, 292, 404, 516, 628, 740, 852, 964, 1076), (175, 275, 375, 475, 575)
CENTERS = {(r, c): (COLS[c - 1], ROWS[r - 1]) for r in range(1, 6) for c in range(1, 10)}
COLORS = {"empty": (180, 100, 60), "starfruit": (40, 180, 60), "unknown": (140, 140, 140),
          "plant": (200, 120, 40), "a": (180, 60, 60), "b": (60, 180, 60), "c": (60, 180, 180)}


def _config(tmp_path, layers, **cfg):
    """Write synthetic PNG assets (24x24 patches, 16x16 anchor) and return a profile."""
    (tmp_path / "assets").mkdir(exist_ok=True)

    def png(name, color, size=24):
        rel = f"assets/{name}.png"
        cv2.imwrite(str(tmp_path / rel), np.full((size, size, 3), color, np.uint8))
        return rel

    spec = {"mode": "stars", "terrain": "day", "required": [[3, 4]], "deck": ["starfruit"], "slots": 1,
            "settle_ms": 50, "anchor": [ANCHOR[0], ANCHOR[1], png("anchor", (220, 220, 220), 16)],
            "patches": {layer: {label: [png(f"{layer}-{label}", color), 0, 0]
                                for label, color in labels.items()} for layer, labels in layers.items()}}
    return {**spec, **cfg}


def _profile(tmp_path, layers, **cfg):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(_config(tmp_path, layers, **cfg)), encoding="utf-8")
    return str(path)


def _frame(tiles=None, *, cell=None, slot=None, anchor=True, zombie=False):
    f = np.full((720, 1280, 3), BG, np.uint8)
    if anchor:
        f[ANCHOR[1]:ANCHOR[1] + 16, ANCHOR[0]:ANCHOR[0] + 16] = (220, 220, 220)
    for k, color in (tiles or {}).items():
        cx, cy = CENTERS[k]
        f[cy - 12:cy + 12, cx - 12:cx + 12] = color
    if slot is not None:
        x, y = 270 + (slot - 1) * 72, 14
        cv2.rectangle(f, (x, y), (x + 65, y + 85), (255, 255, 255), 4)
    if cell is not None:
        cx, cy = CENTERS[cell]
        cv2.rectangle(f, (cx - 40, cy - 35), (cx + 40, cy + 35), (255, 255, 255), 4)
    if zombie:
        f[350:400, 165:195] = (90, 120, 110)
    return f


def _all(label):
    return {k: COLORS[label] for k in CENTERS}


@contextmanager
def _drive(bridge, frame_at, interval=0.025):
    """Publish a fresh frame every 25ms from a thread while the block runs."""
    stop = threading.Event()

    def loop():
        for i in range(1000):
            if stop.is_set():
                break
            bridge.publish(frame_at(i))
            stop.wait(interval)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    path = tmp_path / "frame.shm"
    with MockBridge(path) as b:
        monkeypatch.setenv("PVZ_BRIDGE_SHM_PATH", str(path))
        monkeypatch.setenv("PVZ_BRIDGE_PORT", str(b.port))
        yield b


def test_stars_execute_sends_expected_cross_pulse(tmp_path, bridge):
    profile = _profile(tmp_path, {"puzzle": {"empty": COLORS["empty"]}})
    frame = _frame(_all("empty"), cell=(3, 4), slot=1)
    bridge.publish(frame)
    with _drive(bridge, lambda i: frame):
        report = run(profile, seconds=0.5, execute=True)
    assert report["execute"] is True and report["stop"] == "duration"
    assert report["frames"] >= 1 and report["actions"] >= 1
    assert report["last"] == {"kind": "plant", "cell": (3, 4), "plant": "starfruit",
                              "slot": 1, "target": None, "reason": ""}
    pulses = [h for h in bridge.history if h["cmd"] == "pulse"]
    assert pulses and all(h["buttons"] == ["cross"] and h["hold_ms"] == 35 and h["after_ms"] == 45
                          for h in pulses)
    assert {h["cmd"] for h in bridge.history} == {"ping", "pulse"}


def test_dry_run_decides_but_never_sends(tmp_path, bridge):
    profile = _profile(tmp_path, {"puzzle": {"empty": COLORS["empty"]}})
    frame = _frame(_all("empty"), cell=(3, 4), slot=1)
    bridge.publish(frame)
    with _drive(bridge, lambda i: frame):
        report = run(profile, seconds=0.25, execute=False)
    assert report["frames"] >= 1 and report["actions"] == 0
    assert report["last"]["kind"] == "plant" and bridge.history == []


def test_inactive_screen_stops_without_action(tmp_path, bridge):
    profile = _profile(tmp_path, {"puzzle": {"empty": COLORS["empty"]}})
    frame = _frame(_all("empty"), cell=(3, 4), slot=1, anchor=False)
    bridge.publish(frame)
    with _drive(bridge, lambda i: frame):
        report = run(profile, seconds=0.5, execute=True)
    assert report["stop"] == "inactive_screen" and report["last"] is None
    assert report["frames"] == 0 and report["actions"] == 0
    assert [h["cmd"] for h in bridge.history] == ["ping"]


def test_stale_or_paused_stream_raises(tmp_path, bridge):
    profile = _profile(tmp_path, {"puzzle": {"empty": COLORS["empty"]}})
    frame = _frame(_all("empty"), cell=(3, 4), slot=1)
    bridge.publish(frame, flags=FLAG_STREAM_CONNECTED | FLAG_PAUSED_OR_STALE)
    with pytest.raises(ServoError, match="stale"):
        run(profile, seconds=0.5, execute=False)
    bridge.publish(frame)  # connected again, but the timestamp ages past 250ms
    time.sleep(0.3)
    with pytest.raises(ServoError, match="stale"):
        run(profile, seconds=0.5, execute=False)


@pytest.mark.parametrize("execute", [False, True])
def test_watchdog_breach_trips_and_only_execute_sends(tmp_path, bridge, execute):
    profile = _profile(tmp_path, {}, watchdog="breach")
    clean, zombie = _frame(), _frame(zombie=True)
    bridge.publish(clean)
    with _drive(bridge, lambda i: zombie if i >= 6 else clean):
        report = run(profile, seconds=2.0, execute=execute)
    assert report["stop"] == "breach" and report["actions"] == 0
    expected = ["ping", "ping", "emergency_close_game"] if execute else []
    assert [h["cmd"] for h in bridge.history] == expected


def test_patch_ambiguity_drops_cell_and_blocks_stars(tmp_path):
    frame = _frame(_all("empty"))
    ambiguous = Patches(tmp_path, _config(tmp_path, {"puzzle": {
        "empty": COLORS["empty"], "starfruit": COLORS["empty"]}}), CENTERS)
    assert ambiguous.scan(frame, "puzzle") == {}
    assert Arcade({"mode": "stars", "required": [[3, 4]]}, ambiguous, CENTERS).decide(
        frame, (), None, {"starfruit": 1}) is None
    unique = Patches(tmp_path, _config(tmp_path, {"puzzle": {"empty": COLORS["empty"]}}), CENTERS)
    assert len(unique.scan(frame, "puzzle")) == 45


def _arcade(tmp_path, mode, layers=None, **cfg):
    return Arcade({"mode": mode, **cfg}, Patches(tmp_path, _config(tmp_path, layers or {}), CENTERS), CENTERS)


def test_arcade_whack_targets_changed_region(tmp_path):
    arcade = _arcade(tmp_path, "whack", roi=[140, 120, 1000, 500])
    prev = _frame()
    assert arcade.decide(prev, (), None, {}) is None
    nxt = prev.copy()
    cx, cy = CENTERS[(2, 6)]
    cv2.rectangle(nxt, (cx - 12, cy - 12), (cx + 12, cy + 12), (240, 240, 240), -1)
    assert arcade.decide(nxt, (), None, {}) == Action("square", (2, 6))
    arcade.previous = prev
    assert arcade.decide(np.full_like(prev, 200), (), None, {}) is None  # scene flash


def test_arcade_bowling_geometry_and_threshold(tmp_path):
    zombies = tuple(Threat(r, c, hp=1) for r, c in ((1, 3), (2, 4), (1, 5), (2, 6), (1, 7)))
    assert _arcade(tmp_path, "bowling", min_hits=5, launch_col=1).decide(
        _frame(), zombies, None, {}) == Action("cross", (1, 1))
    assert _arcade(tmp_path, "bowling", min_hits=6, launch_col=1).decide(
        _frame(), zombies, None, {}) is None


def test_arcade_vasebreaker_break_lantern_emergency(tmp_path):
    arcade = _arcade(tmp_path, "vasebreaker",
                     {"puzzle": {k: COLORS[k] for k in ("unknown", "plant", "empty")}})
    frame = _frame({(1, 5): COLORS["plant"], (2, 5): COLORS["unknown"], (2, 4): COLORS["empty"]})
    assert arcade.decide(frame, (), None, {"plantern": 1}) == Action("plant", (2, 4), "plantern", 1)
    assert arcade.decide(frame, (), None, {}) == Action("cross", (1, 5))
    assert arcade.decide(frame, (Threat(1, 1.0, hp=1),), None, {}) == Action("stop", (1, 1), reason="vase breach")


def test_arcade_match3_twist_and_partial_board(tmp_path):
    layers = {"puzzle": {k: COLORS[k] for k in ("a", "b", "c")}}
    grid = ["caababab", "abbababa", "abababab", "babababa", "abababab"]
    frame = _frame({(r + 1, c + 1): COLORS[ch] for r, row in enumerate(grid) for c, ch in enumerate(row)})
    assert _arcade(tmp_path, "match3", layers).decide(frame, (), None, {}) == Action("swap", (1, 4), target=(2, 4))
    assert _arcade(tmp_path, "twist", layers).decide(frame, (), None, {}) == Action("cross", (1, 2))
    partial = frame.copy()
    cx, cy = CENTERS[(5, 8)]
    partial[cy - 12:cy + 12, cx - 12:cx + 12] = BG
    assert _arcade(tmp_path, "match3", layers).decide(partial, (), None, {}) is None
