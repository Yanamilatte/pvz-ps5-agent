"""Offline preparation from synthetic captures; no bridge or game assets."""
import json

import cv2
import numpy as np
import pytest

from pvz_agent.calibration import crop_patch, draw_overlay, load_frame_720p, validate_profile
from pvz_agent.cli import main
from pvz_agent.vision import FRAME_SHAPE, HudCalibration, LawnPerception


@pytest.fixture
def capture(tmp_path):
    path = tmp_path / "frame.png"
    frame = np.zeros(FRAME_SHAPE, np.uint8)
    frame[710:, 1260:] = (20, 80, 150)
    frame[230:260, 160:200] = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
    assert cv2.imwrite(str(path), frame)
    return path


def test_crop_specs_round_trip_through_validate(capture, tmp_path, capsys):
    profile = tmp_path / "roof.json"
    config = {"terrain": "roof", "lawn": {"row_centers": [195, 295, 395, 495, 595]}}
    profile.write_text(json.dumps(config))
    anchor = tmp_path / "anchor.png"
    patch = tmp_path / "tiles/target.png"
    assert main(["crop", str(capture), str(anchor), "--rect", "1260", "710", "20", "10"]) == 0
    config["anchor"] = json.loads(capsys.readouterr().out)["spec"]
    assert config["anchor"] == [1260, 710, "anchor.png"]
    assert main(["crop", str(capture), str(patch), "--profile", str(profile),
                 "--cell", "1", "1", "11", "8", "--offset", "3", "-2"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["spec"] == ["tiles/target.png", 3, -2]
    # Roof column 1 is 48 pixels below the configured row center.
    assert result["rect"] == [178, 237, 11, 8]
    np.testing.assert_array_equal(cv2.imread(str(patch)), load_frame_720p(capture)[237:245, 178:189])
    config["ui"] = {"screen:level": config["anchor"]}
    config["patches"] = {"reticle": {"target": result["spec"]}}
    profile.write_text(json.dumps(config))
    check = validate_profile(profile, capture)["frame_check"]
    assert check["anchor_active"] and check["matched_ui"] == ["screen:level"]
    assert check["layer_hits"] == {"reticle": {"1,1": "target"}}
    assert check["reticle"] == [1, 1]


@pytest.mark.parametrize("terrain, rows", [
    ("day", 5), ("night", 5), ("pool", 6), ("fog", 6), ("roof", 5),
])
def test_overlay_uses_real_grid_and_hud(capture, tmp_path, terrain, rows):
    path = tmp_path / "preview.png"
    result = draw_overlay(capture, path, terrain=terrain)
    assert (result["terrain"], result["rows"], result["cols"]) == (terrain, rows, 9)
    image = load_frame_720p(path)
    lawn = LawnPerception(terrain)
    hud = HudCalibration()
    for box in (hud.sun_roi, hud.coin_roi, hud.wave_roi, hud.weather_roi, hud.conveyor_roi,
                hud.slot_rect(10), lawn.mower_roi(rows)):
        assert image[box.y, box.x].any()
    for row in range(1, rows + 1):
        for col in range(1, 10):
            x, y = lawn.cell_center(row, col)
            assert image[y, x].any()
    x, y = lawn.cell_polygon(rows, 9)[2]
    assert image[round(y), round(x)].any()
    assert not load_frame_720p(capture)[hud.sun_roi.y, hud.sun_roi.x].any()


def test_cli_overlay_accepts_geometry_before_templates(capture, tmp_path, capsys):
    profile = tmp_path / "draft.json"
    profile.write_text(json.dumps({"terrain": "fog", "deck": ["a", "b"],
                                   "hud": {"sun_roi": [60, 70, 100, 24]}}))
    path = tmp_path / "preview.png"
    assert main(["overlay", str(capture), str(path), "--profile", str(profile)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["rows"], result["slots"]) == (6, 2)
    image = load_frame_720p(path)
    assert image[70, 60].any() and not image[12, 20].any()
    assert image[14, 342].any() and not image[14, 414].any()


@pytest.mark.parametrize("options", [
    {"rect": (-1, 0, 4, 4)}, {"rect": (0, 0, 2, 10)}, {"rect": (1277, 718, 3, 3)},
    {"rect": (0, 0, 4, 4), "offset": (1, 1)}, {"cell": (6, 1, 3, 3)},
    {"cell": (1, 0, 4, 4)}, {"cell": (1, 10, 4, 4)}, {"cell": (3, 2, 0, 4)},
    {"cell": (1, 1, 4, 4), "offset": (True, 0)},
    # Fits at (3, 2), but would run off the left edge when scanning column 1.
    {"cell": (3, 2, 8, 8), "offset": (-180, 0)},
])
def test_invalid_crop_writes_nothing(capture, tmp_path, options):
    output = tmp_path / "invalid.png"
    with pytest.raises(ValueError):
        crop_patch(capture, output, **options)
    assert not output.exists()


@pytest.mark.parametrize("shape, dtype", [
    ((720, 1280), np.uint8), ((720, 1280, 4), np.uint8), (FRAME_SHAPE, np.uint16),
])
def test_load_frame_rejects_implicit_color_conversion(tmp_path, shape, dtype):
    path = tmp_path / "wrong.png"
    assert cv2.imwrite(str(path), np.zeros(shape, dtype))
    with pytest.raises(ValueError, match="uint8 BGR"):
        load_frame_720p(path)


def test_cli_reports_output_errors_without_overwriting(capture, tmp_path, capsys):
    before = capture.read_bytes()
    assert main(["overlay", str(capture), str(capture)]) == 1
    assert json.loads(capsys.readouterr().err)["type"] == "FileExistsError"
    assert capture.read_bytes() == before
    with pytest.raises(ValueError, match="png"):
        crop_patch(capture, tmp_path / "lossy.jpg", rect=(0, 0, 3, 3))


@pytest.mark.parametrize("override", [
    {"hud": {"sun_roi": [-1, 12, 150, 48]}}, {"hud": {"slot_origin": [900, 10]}},
    {"lawn": {"row_centers": [150, 200, 200, 350, 450]}}, {"slots": 1.5},
    {"deck": "sunflower"},
])
def test_validate_and_preview_reject_bad_geometry(capture, tmp_path, override):
    profile = tmp_path / "bad.json"
    profile.write_text(json.dumps({"anchor": [0, 0, "frame.png"], **override}))
    with pytest.raises(ValueError):
        validate_profile(profile)
    with pytest.raises(ValueError):
        draw_overlay(capture, tmp_path / "preview.png", profile=profile)
