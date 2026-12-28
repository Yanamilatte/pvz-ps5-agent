"""Campaign routing and synthetic Observer.world checks; no network or OCR."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pvz_agent.engine.campaign import campaign
from pvz_agent.engine.observer import Observer
from pvz_agent.engine.tactical import COSTS
from pvz_agent.planner import Scheduler
from pvz_agent.planner.cards import PLANTS
from pvz_agent.runtime import _run

@pytest.fixture(autouse=True)
def _progress(tmp_path, monkeypatch):
    monkeypatch.setenv("PVZ_PROGRESS_PATH", str(tmp_path / "progress.json"))

class _Client:
    def __init__(self):
        self.pulses = []
    def pulse(self, buttons, hold_ms=0, after_ms=0):
        self.pulses.append((buttons, hold_ms, after_ms))

class _Play:
    def __init__(self):
        self.calls = []
    def __call__(self, profile, budget, execute):
        self.calls.append((profile, execute))
        return {"status": "completed", "stop": "duration"}

class _Read:
    def __init__(self, *images):
        self.images, self.n = images, 0
    def __call__(self):
        image = self.images[min(self.n, len(self.images) - 1)]
        self.n += 1
        return SimpleNamespace(seq=self.n, bgr=image)

def _anchor(tmp_path, name, color, x=10, y=640):
    cv2.imwrite(str(tmp_path / name), np.full((16, 16, 3), color, np.uint8))
    return (x, y, name)

def _img(tmp_path, *anchors):
    img = np.full((720, 1280, 3), (40, 40, 40), np.uint8)
    for x, y, name in anchors:
        patch = cv2.imread(str(tmp_path / name))
        h, w = patch.shape[:2]
        img[y:y + h, x:x + w] = patch
    return img

def _observer(tmp_path, *markers, **cfg):
    ui, anchors = {}, [_anchor(tmp_path, "anchor.png", (220, 220, 220))]
    for i, key in enumerate(markers):
        marker = _anchor(tmp_path, f"m{i}.png", (30 * (i + 1), 200, 90), x=40 + 20 * i)
        ui[key] = list(marker)
        anchors.append(marker)
    profile = {"mode": "lawn", "terrain": "day", "settle_ms": 50, "deck": ["sunflower"],
               "slots": 1, "anchor": list(anchors[0]), "ui": ui, "patches": {}, **cfg}
    return Observer(tmp_path, profile), _img(tmp_path, *anchors)

def test_locked_task_is_skipped(tmp_path):
    route = {"unlocked": _anchor(tmp_path, "p.png", (50, 200, 100)), "wait": 0.05, "steps": []}
    client, play = _Client(), _Play()
    result = campaign(tmp_path, {"second_life": route}, 1, True, _Read(_img(tmp_path)), client, play)
    assert result["stop"] == "no_ready_route" and result["completed"] == []
    assert client.pulses == [] and play.calls == []

def test_proof_marks_complete_and_prevents_replay(tmp_path):
    before = _anchor(tmp_path, "before.png", (200, 100, 50))
    proof = _anchor(tmp_path, "proof.png", (50, 200, 100), x=40)
    frame = _img(tmp_path, before, proof)
    route = {"unlocked": proof, "wait": 0.1, "steps": [
        {"before": before, "button": "cross"},
        {"before": before, "profile": "level.json", "seconds": 1}]}
    tasks = {"ask_me_about_mustache_mode": route}
    client, play = _Client(), _Play()
    first = campaign(tmp_path, tasks, 2, True, _Read(frame), client, play)
    assert first["completed"] == ["ask_me_about_mustache_mode"] and first["stop"] == "no_ready_route"
    assert client.pulses == [(["cross"], 35, 45)]
    assert play.calls == [(str(tmp_path / "level.json"), True)]
    assert "ask_me_about_mustache_mode" in Scheduler().store.load().completed
    client, play = _Client(), _Play()
    second = campaign(tmp_path, tasks, 2, True, _Read(frame), client, play)
    assert second["stop"] == "no_ready_route" and second["completed"] == []
    assert client.pulses == [] and play.calls == []

def test_missing_proof_does_not_mark_complete(tmp_path):
    before = _anchor(tmp_path, "before.png", (200, 100, 50))
    proof = _anchor(tmp_path, "proof.png", (50, 200, 100), x=40)
    good, missing = _img(tmp_path, before, proof), _img(tmp_path, before)
    route = {"unlocked": proof, "wait": 0.05, "steps": [{"before": before, "button": "cross"}]}
    client, play = _Client(), _Play()
    result = campaign(tmp_path, {"ask_me_about_mustache_mode": route}, 1, True,
                      _Read(good, good, missing), client, play)
    assert result["stop"] == "unconfirmed_trophy" and result["completed"] == []
    assert client.pulses == [(["cross"], 35, 45)]
    assert Scheduler().store.load().completed == {}

def test_nested_campaign_is_refused(tmp_path):
    path = tmp_path / "nested.json"
    path.write_text(json.dumps({"campaign": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="nested campaigns are not allowed"):
        _run(str(path), 1, False, allow_campaign=False)

def test_world_t0_level_skips_sun_ocr(tmp_path):
    obs, frame = _observer(tmp_path, "screen:level", macro="t0_mustache_mode")
    obs._balance = lambda _: (_ for _ in ()).throw(AssertionError("T0 read sun"))
    state = obs.world(frame)
    assert state is not None and state.screen == "level" and state.sun is None

def test_world_zen_garden_markers(tmp_path):
    obs, frame = _observer(tmp_path, "screen:zen_garden", "selected:2", "need:1:water",
                           "duplicate:1", garden=["marigold", "gold_magnet"],
                           sell_duplicates=True)
    state = obs.world(frame)
    assert state is not None and state.screen == "zen_garden" and state.garden_selection == 2
    assert [(g.plant, g.needs, g.duplicate) for g in state.garden] == [
        ("marigold", ("water",), True), ("gold_magnet", (), False)]

def test_world_tree_missing_ocr_is_not_buy_request(tmp_path):
    obs, frame = _observer(tmp_path, "screen:tree")
    obs.hud.coins = lambda bgr: None
    assert obs.world(frame) is None

def test_world_lawn_counter_failure_returns_none(tmp_path):
    obs, frame = _observer(tmp_path, "screen:level", macro="t0_mustache_mode",
                           counters={"mowers_used": [0, 0, 20, 20]})
    obs.hud._read_counter = lambda *args, **kwargs: None
    assert obs.world(frame) is None

def test_cost_catalog_agrees_between_tactics_and_planner():
    assert COSTS == {name: plant.cost for name, plant in PLANTS.items()}
