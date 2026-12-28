"""Unit tests for offline profile validation and 720p frame checks."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pvz_agent.calibration import load_frame_720p, validate_profile
from pvz_agent.cli import main as cli_main


def _write_patch(path: Path, color: tuple[int, int, int], size: int = 12) -> None:
    patch = np.full((size, size, 3), color, dtype=np.uint8)
    assert cv2.imwrite(str(path), patch)


def _make_profile(tmp_path: Path, *, mode: str = "lawn", watchdog: str = "off") -> tuple[Path, Path]:
    anchor_file = tmp_path / "anchor.png"
    ui_file = tmp_path / "pause.png"
    empty_file = tmp_path / "empty.png"
    _write_patch(anchor_file, (10, 200, 30))
    _write_patch(ui_file, (200, 50, 40))
    _write_patch(empty_file, (120, 120, 120))

    profile_path = tmp_path / "day.json"
    config = {
        "terrain": "day",
        "mode": mode,
        "anchor": [20, 62, "anchor.png"],
        "tolerance": 10,
        "deck": ["sunflower", "peashooter"],
        "ui": {"screen:pause": [100, 80, "pause.png"]},
        "patches": {"plant": {"empty": ["empty.png", 0, 0]}},
        "watchdog": watchdog,
    }
    profile_path.write_text(json.dumps(config), encoding="utf-8")

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[62:74, 20:32] = (10, 200, 30)
    frame[80:92, 100:112] = (200, 50, 40)
    frame_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(frame_path), frame)
    return profile_path, frame_path


def test_validate_profile_without_frame(tmp_path: Path) -> None:
    profile_path, _ = _make_profile(tmp_path)
    result = validate_profile(profile_path)
    assert result["valid"] is True
    assert result["terrain"] == "day"
    assert result["rows"] == 5
    assert result["cols"] == 9
    assert result["slots"] == 2
    assert result["ui_markers"] == ["screen:pause"]
    assert result["patch_layers"] == {"plant": ["empty"]}
    assert "frame_check" not in result


def test_validate_profile_with_matching_frame(tmp_path: Path) -> None:
    profile_path, frame_path = _make_profile(tmp_path)
    result = validate_profile(profile_path, frame_path=frame_path)
    fc = result["frame_check"]
    assert fc["shape"] == [720, 1280, 3]
    assert fc["anchor_active"] is True
    assert fc["matched_ui"] == ["screen:pause"]
    assert fc["reticle"] is None


def test_validate_profile_with_blank_frame(tmp_path: Path) -> None:
    profile_path, _ = _make_profile(tmp_path)
    blank_path = tmp_path / "blank.png"
    assert cv2.imwrite(str(blank_path), np.zeros((720, 1280, 3), dtype=np.uint8))
    result = validate_profile(profile_path, frame_path=blank_path)
    assert result["frame_check"]["anchor_active"] is False
    assert result["frame_check"]["matched_ui"] == []


def test_load_frame_720p_rejects_wrong_size(tmp_path: Path) -> None:
    small_path = tmp_path / "small.png"
    assert cv2.imwrite(str(small_path), np.zeros((360, 640, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="1280x720"):
        load_frame_720p(small_path)


def test_validate_profile_rejects_watchdog_in_i_zombie(tmp_path: Path) -> None:
    profile_path, _ = _make_profile(tmp_path, mode="i_zombie", watchdog="breach")
    with pytest.raises(ValueError, match="watchdog"):
        validate_profile(profile_path)


def test_validate_profile_rejects_campaign_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "campaign.json"
    manifest.write_text(json.dumps({"campaign": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="campaign"):
        validate_profile(manifest)


def test_cli_validate_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    profile_path, frame_path = _make_profile(tmp_path)
    rc = cli_main(["validate", str(profile_path), "--frame", str(frame_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["frame_check"]["anchor_active"] is True
