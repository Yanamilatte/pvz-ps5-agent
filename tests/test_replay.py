import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from pvz_agent import cli
from pvz_agent.automation import replay
from pvz_agent.transport.shm_reader import Frame
from pvz_agent.transport.tcp_client import TcpClient


@pytest.fixture
def session(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("replay must never use live IPC")
    monkeypatch.setattr(TcpClient, "__init__", forbidden)
    monkeypatch.setattr(replay.ShmReader, "__init__", forbidden)
    cfg = json.loads((Path(__file__).parents[1] / "profiles/day_1_7_calibrated.json").read_text())
    cfg["anchor"] = [0, 0, "anchor.png"]
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(cfg))
    ref = tmp_path / "empty.png"
    img = np.zeros((720, 1280, 3), np.uint8)
    assert cv2.imwrite(str(ref), img)
    assert cv2.imwrite(str(tmp_path / "anchor.png"), img[:8, :8])
    folder = tmp_path / "session"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "00000000.png"), img)
    img[:8, :8] = 255
    img[310:340, 397:427] = (0, 0, 200)
    assert cv2.imwrite(str(folder / "00000001.png"), img)
    return folder, profile, ref


def test_offline_reproducible_and_anchor_gated(session):
    result = replay.replay(*session, mode="clear")
    assert result == replay.replay(*session, mode="clear")
    first, second = result["observations"]
    assert first["active"] and not second["active"]
    assert second["proposal"] is None
    assert first["earliest"][2] is None and second["earliest"][2] == 2
    assert second["t"] == 0.2


def test_benchmark_cli(session, capsys):
    folder, profile, ref = map(str, session)
    assert cli.main(["benchmark", "--session", folder, "--profile", profile,
                     "--ref-empty", ref, "--repeat", "2", "--mode", "clear"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["frames"] == 4 and report["decision_ms"]["p50"] >= 0
    assert report["vision_ms"]["p95"] >= report["vision_ms"]["p50"]


def test_record_roundtrip_and_reject_duplicates(session, monkeypatch):
    folder = session[0].parent / "capture"
    stream = MagicMock()
    stream.__enter__.return_value = stream
    pixels = np.full((720, 1280, 3), 77, np.uint8)
    def read(copy):
        ts = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
        return Frame(2, ts, 1, pixels)
    stream.read.side_effect = read
    monkeypatch.setattr(replay, "ShmReader", lambda path: stream)
    assert replay.record(folder, 0.12, 30)["frames"] == 1
    [(t, seq, img)] = list(replay.samples(folder, 5))
    assert (t, seq) == (0, 2) and np.array_equal(img, pixels)
    with pytest.raises(FileExistsError):
        replay.record(folder, 1, 5)
    log = folder / "frames.jsonl"
    row = json.loads(log.read_text())
    log.write_text(log.read_text() + json.dumps(dict(row, index=1)))
    with pytest.raises(ValueError, match="sequence"):
        list(replay.samples(folder, 5))


def test_bad_config(session):
    with pytest.raises(ValueError, match="mismatch"):
        replay.replay(*session, mode="pool")
    with pytest.raises(ValueError, match="fps"):
        replay.replay(*session, fps=0)
    path = session[0] / "empty"
    path.mkdir()
    with pytest.raises(ValueError, match="no replay"):
        replay.replay(path, *session[1:])
