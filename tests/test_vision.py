"""Deterministic synthetic 1280x720 BGR tests for pvz_agent.vision."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

import pvz_agent.vision as vision
from pvz_agent.vision import (
    FRAME_HEIGHT,
    FRAME_SHAPE,
    FRAME_WIDTH,
    ConveyorIcon,
    HudCalibration,
    HudParser,
    HudValues,
    LawnCalibration,
    LawnPerception,
    OcrToken,
    PumpkinStatus,
    Rect,
    Screen,
    ScreenClassifier,
    SlotIdentityCache,
    Terrain,
    Threat,
    WaveInfo,
    Weather,
    default_lawn_calibration,
    fingerprint24,
    normalize_ocr_result,
)


# ---------------------------------------------------------------------------
# Synthetic frame helpers
# ---------------------------------------------------------------------------
def make_frame(color: tuple[int, int, int] = (60, 130, 50)) -> np.ndarray:
    return np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), color, dtype=np.uint8)


def rapid_token(text: str, score: float = 0.99):
    box = [[0, 0], [20, 0], [20, 12], [0, 12]]
    return [box, text, score]


def fake_ocr(texts: list[str] | None, score: float = 0.99):
    def _engine(_image: np.ndarray):
        if texts is None:
            return None
        return [rapid_token(text, score) for text in texts]

    return _engine


def assert_point_near(
    actual: tuple[float, float], expected: tuple[float, float], tol: float = 2.0
) -> None:
    assert abs(actual[0] - expected[0]) <= tol, (actual, expected)
    assert abs(actual[1] - expected[1]) <= tol, (actual, expected)


# Terrain background colours chosen to be distinguishable from HSV targets.
TERRAIN_BG: dict[Terrain, tuple[int, int, int]] = {
    Terrain.DAY: (60, 130, 50),
    Terrain.NIGHT: (25, 55, 25),
    Terrain.POOL: (180, 140, 60),
    Terrain.FOG: (55, 80, 65),
    Terrain.ROOF: (50, 90, 150),
}


# ---------------------------------------------------------------------------
# ScreenClassifier
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["游戏结束"], Screen.GAME_OVER),
        (["僵尸吃掉了你的脑子"], Screen.GAME_OVER),
        (["关卡完成"], Screen.VICTORY),
        (["获得新植物"], Screen.VICTORY),
        (["继续游戏", "返回主菜单"], Screen.PAUSE),
        (["选择你的植物", "开始战斗"], Screen.SEED_SELECT),
        (["商店", "购买"], Screen.SHOP),
        (["选择关卡"], Screen.LEVEL_SELECT),
        (["开始冒险"], Screen.MAIN_MENU),
        (["阳光 275", "第1波"], Screen.LAWN),
    ],
)
def test_screen_classifier_default_chinese(texts, expected):
    frame = make_frame((30, 30, 30))
    cv2.putText(
        frame, "SCREEN", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
    )
    classifier = ScreenClassifier(ocr_engine=fake_ocr(texts))
    assert classifier.lang == "zh_CN"
    assert classifier.fallback_lang == "en_US"
    assert classifier.classify(frame) is expected
    screen, text = classifier.classify_detail(frame)
    assert screen is expected
    assert all(t in text for t in texts)


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["GAME OVER"], Screen.GAME_OVER),
        (["THE ZOMBIES ATE YOUR BRAINS"], Screen.GAME_OVER),
        (["LEVEL COMPLETE"], Screen.VICTORY),
        (["RESUME"], Screen.PAUSE),
        (["CHOOSE YOUR SEEDS"], Screen.SEED_SELECT),
        (["SHOP"], Screen.SHOP),
        (["SELECT LEVEL"], Screen.LEVEL_SELECT),
        (["ADVENTURE"], Screen.MAIN_MENU),
        (["SUN 150"], Screen.LAWN),
    ],
)
def test_screen_classifier_english_fallback(texts, expected):
    frame = make_frame()
    # Default is Simplified Chinese; English must be used as fallback.
    classifier = ScreenClassifier(lang="zh_CN", ocr_engine=fake_ocr(texts))
    assert classifier.classify(frame) is expected


def test_screen_classifier_en_us_primary_and_chinese_fallback():
    frame = make_frame()
    en = ScreenClassifier(lang="en_US", ocr_engine=fake_ocr(["PAUSED"]))
    assert en.lang == "en_US"
    assert en.fallback_lang == "zh_CN"
    assert en.classify(frame) is Screen.PAUSE

    # Primary English has no match, Chinese fallback wins.
    en_fallback = ScreenClassifier(lang="en_US", ocr_engine=fake_ocr(["继续游戏"]))
    assert en_fallback.classify(frame) is Screen.PAUSE

    # Word boundaries prevent SUNFLOWER from matching the HUD SUN keyword.
    classifier = ScreenClassifier(ocr_engine=fake_ocr(["SUNFLOWER"]))
    assert classifier.classify(frame) is Screen.UNKNOWN
    assert classifier.classify_text("SUN 250") is Screen.LAWN
    assert classifier.is_lawn(frame) is False

    lawn = ScreenClassifier(ocr_engine=fake_ocr(["阳光 50"]))
    assert lawn.is_lawn(frame) is True


def test_screen_classifier_unknown_low_confidence_and_invalid_lang():
    frame = make_frame()
    assert (
        ScreenClassifier(ocr_engine=fake_ocr(["HELLO WORLD"])).classify(frame)
        is Screen.UNKNOWN
    )
    assert ScreenClassifier(ocr_engine=fake_ocr(None)).classify(frame) is Screen.UNKNOWN
    assert (
        ScreenClassifier(ocr_engine=fake_ocr(["游戏结束"], score=0.2)).classify(frame)
        is Screen.UNKNOWN
    )
    assert (
        ScreenClassifier(
            ocr_engine=fake_ocr(["游戏结束"], score=0.2), min_confidence=0.1
        ).classify(frame)
        is Screen.GAME_OVER
    )
    with pytest.raises(ValueError):
        ScreenClassifier(lang="fr_FR")
    with pytest.raises(ValueError):
        ScreenClassifier().classify_text("x", lang="xx")
    # Default construction is lazy: no RapidOCR model is loaded until OCR runs.
    default = ScreenClassifier()
    assert default.lang == "zh_CN"
    assert default._engine is None


def test_ocr_normalisation_formats_and_keyword_overrides():
    frame = make_frame()
    assert normalize_ocr_result(None) == []
    assert normalize_ocr_result("") == []
    assert normalize_ocr_result("PAUSE") == [OcrToken("PAUSE", 1.0, None)]

    raw_tuple = (
        [
            rapid_token("阳光 100", 0.95),
            rapid_token("金币 20", 0.2),
        ],
        [0.01, 0.02],
    )
    tokens = normalize_ocr_result(raw_tuple, min_confidence=0.5)
    assert [t.text for t in tokens] == ["阳光 100"]
    assert tokens[0].score == pytest.approx(0.95)

    raw_dict = [{"text": "GAME OVER", "score": 0.8}, {"txt": "X", "confidence": 0.4}]
    tokens = normalize_ocr_result(raw_dict, min_confidence=0.5)
    assert [t.text for t in tokens] == ["GAME OVER"]
    assert [t.text for t in normalize_ocr_result([("RESUME", 0.9)])] == ["RESUME"]

    classifier = ScreenClassifier(
        ocr_engine=fake_ocr(["SPECIAL BANNER"]),
        keyword_overrides={"zh_CN": {Screen.VICTORY: ["SPECIAL BANNER"]}},
    )
    assert classifier.classify(frame) is Screen.VICTORY

    engine = ScreenClassifier(ocr_engine=lambda _img: ([[None, "SUN 7", 0.9]], [0.1]))
    assert engine.ocr(frame)[0].text == "SUN 7"
    assert engine.ocr_text(frame) == "SUN 7"


# ---------------------------------------------------------------------------
# HudParser
# ---------------------------------------------------------------------------
def test_hud_sun_and_coin_ocr_recognition():
    frame = make_frame((20, 20, 20))
    cal = HudCalibration()
    sun_center = (cal.sun_roi.x + 24, cal.sun_roi.y + 24)
    cv2.circle(frame, sun_center, 16, (0, 220, 255), -1)
    coin_center = (cal.coin_roi.x + 20, cal.coin_roi.y + 23)
    cv2.circle(frame, coin_center, 14, (20, 190, 245), -1)

    def ocr(image: np.ndarray):
        if image.shape[:2] == (cal.sun_roi.h, cal.sun_roi.w):
            return [rapid_token("阳光 275")]
        if image.shape[:2] == (cal.coin_roi.h, cal.coin_roi.w):
            return [rapid_token("金币 1,250")]
        return []

    hud = HudParser(ocr_engine=ocr)
    assert hud.sun(frame) == 275
    assert hud.coins(frame) == 1250
    assert hud.hud_values(frame) == HudValues(275, 1250)

    # English fallback labels and bare numeric tokens.
    assert HudParser(ocr_engine=fake_ocr(["SUN 1,000"])).sun(frame) == 1000
    assert HudParser(ocr_engine=fake_ocr(["$42"])).coins(frame) == 42
    assert HudParser(ocr_engine=fake_ocr(["Coins: 7"])).coins(frame) == 7
    assert HudParser(ocr_engine=fake_ocr(None)).sun(frame) is None
    assert HudParser(ocr_engine=fake_ocr(["no digits"])).coins(frame) is None
    assert HudParser(lang="en_US", ocr_engine=fake_ocr(["金币 88"])).coins(frame) == 88


def test_hud_selected_slot_detection():
    frame = make_frame((15, 15, 15))
    cal = HudCalibration()
    # Draw icons in several slots (inside the border ring only).
    for slot in (1, 3, 5, 7):
        rect = cal.slot_rect(slot).inset(8)
        cv2.rectangle(
            frame,
            (rect.x, rect.y),
            (rect.x2 - 1, rect.y2 - 1),
            (90, 170, 90),
            -1,
        )
        cv2.circle(
            frame,
            (rect.x + rect.w // 2, rect.y + rect.h // 2),
            10,
            (210, 210, 60),
            -1,
        )
    hud = HudParser(ocr_engine=fake_ocr([]))
    assert hud.selected_slot(frame) is None

    # Yellow selection border on slot 3.
    r3 = cal.slot_rect(3)
    cv2.rectangle(frame, (r3.x, r3.y), (r3.x2 - 1, r3.y2 - 1), (0, 230, 255), 3)
    assert hud.selected_slot(frame) == 3

    # Replace with a white border on slot 7.
    cv2.rectangle(frame, (r3.x, r3.y), (r3.x2 - 1, r3.y2 - 1), (15, 15, 15), 3)
    r7 = cal.slot_rect(7)
    cv2.rectangle(frame, (r7.x, r7.y), (r7.x2 - 1, r7.y2 - 1), (245, 245, 245), 3)
    assert hud.selected_slot(frame) == 7


def _draw_slot_icon(
    frame: np.ndarray,
    cal: HudCalibration,
    slot: int,
    kind: int,
) -> Rect:
    rect = cal.slot_rect(slot).inset(8)
    patch = frame[rect.y : rect.y2, rect.x : rect.x2]
    patch[:] = (195, 200, 190)
    cx = rect.w // 2
    cy = rect.h // 2
    if kind == 0:
        cv2.circle(patch, (cx, cy), 14, (60, 200, 60), -1)
        cv2.rectangle(patch, (cx - 3, cy + 10), (cx + 3, rect.h - 4), (40, 90, 40), -1)
    else:
        pts = np.array([[cx, 6], [rect.w - 6, rect.h - 6], [6, rect.h - 6]], np.int32)
        cv2.fillPoly(patch, [pts], (220, 120, 40))
        cv2.line(patch, (8, 8), (rect.w - 8, rect.h - 8), (250, 250, 250), 3)
    return rect


def test_slot_identity_cache_and_cooldown_ratio():
    cal = HudCalibration()
    frame = make_frame((10, 10, 10))
    _draw_slot_icon(frame, cal, 2, kind=0)
    _draw_slot_icon(frame, cal, 4, kind=0)
    _draw_slot_icon(frame, cal, 5, kind=1)
    hud = HudParser(ocr_engine=fake_ocr([]))

    id2 = hud.slot_identity(frame, 2)
    id4 = hud.slot_identity(frame, 4)
    id5 = hud.slot_identity(frame, 5)
    assert id2 is not None and id4 == id2 and id5 != id2
    assert hud.slot_ratio(frame, 2) == pytest.approx(1.0)
    assert hud.slot_cooldown(frame, 2) == pytest.approx(0.0)
    assert hud.slot_ready(frame, 2) is True

    # Empty (dark) slot yields no observation.
    assert hud.slot_identity(frame, 9) is None
    assert hud.slot_ratio(frame, 9) is None
    assert hud.slot_cooldown(frame, 9) is None
    assert hud.slot_ready(frame, 9) is False

    # Darken the bottom 60% of slot 2 to simulate a cooldown mask.
    cool = frame.copy()
    rect = cal.slot_rect(2).inset(cal.slot_inner_margin)
    y_cut = rect.y + int(rect.h * 0.4)
    cool[y_cut : rect.y2, rect.x : rect.x2] = (
        cool[y_cut : rect.y2, rect.x : rect.x2].astype(np.float32) * 0.25
    ).astype(np.uint8)

    # Strip matching keeps the underlying icon identity stable.
    assert hud.slot_identity(cool, 2) == id2
    ratio = hud.slot_ratio(cool, 2)
    assert ratio is not None and 0.30 < ratio < 0.85
    assert hud.slot_cooldown(cool, 2) == pytest.approx(1.0 - ratio)
    assert hud.slot_ready(cool, 2) is False

    # Global darkening also reduces the brightness ratio.
    dark = frame.copy()
    dark[rect.y : rect.y2, rect.x : rect.x2] = (
        dark[rect.y : rect.y2, rect.x : rect.x2].astype(np.float32) * 0.25
    ).astype(np.uint8)
    dark_ratio = hud.slot_ratio(dark, 2)
    assert dark_ratio is not None and 0.15 < dark_ratio < 0.40
    assert hud.slot_identity(dark, 2) == id2

    # Restoring the ready frame returns to ratio 1.0.
    assert hud.slot_ratio(frame, 2) == pytest.approx(1.0)
    assert hud.slot_ready(frame, 2) is True

    # Invalid slot indexes are rejected.
    with pytest.raises(ValueError):
        hud.slot_ratio(frame, 0)
    with pytest.raises(ValueError):
        hud.slot_identity(frame, 11)

    # Direct cache API.
    cache = SlotIdentityCache(similarity_threshold=0.9)
    pattern_a = np.full((32, 32, 3), 150, np.uint8)
    pattern_a[6:26, 6:26] = (30, 200, 40)
    pattern_b = np.full((32, 32, 3), 150, np.uint8)
    cv2.line(pattern_b, (2, 29), (29, 2), (240, 40, 40), 5)
    identity = cache.remember(pattern_a, ready_brightness=150.0)
    assert cache.identify(pattern_a) == identity
    assert cache.identify(pattern_b) is None
    assert cache.remember(pattern_b) != identity
    assert len(cache) == 2
    obs = cache.observe(pattern_a, 75.0)
    assert obs.identity == identity
    assert obs.ratio == pytest.approx(0.5)
    assert cache.get(identity).ready_brightness == pytest.approx(150.0)
    cache.clear()
    assert len(cache) == 0


def _make_card(kind: int, size: int = 56) -> np.ndarray:
    card = np.full((size, size, 3), 85, np.uint8)
    if kind == 0:
        cv2.rectangle(card, (4, 4), (26, 26), (50, 200, 50), -1)
        cv2.circle(card, (40, 40), 11, (40, 40, 230), -1)
        cv2.line(card, (6, 48), (48, 8), (240, 240, 240), 3)
    else:
        for x in range(4, size - 4, 10):
            cv2.rectangle(card, (x, 4), (x + 5, size - 5), (230, 160, 40), -1)
        cv2.circle(card, (28, 28), 13, (40, 40, 240), 3)
    return card


def test_conveyor_24x24_icon_fingerprints():
    cal = HudCalibration()
    frame = make_frame((30, 30, 30))
    roi = cal.conveyor_roi
    frame[roi.y : roi.y2, roi.x : roi.x2] = (30, 30, 30)
    card_a = _make_card(0)
    card_b = _make_card(1)
    xs = [roi.x + 30, roi.x + 130, roi.x + 230]
    frame[roi.y + 7 : roi.y + 7 + 56, xs[0] : xs[0] + 56] = card_a
    frame[roi.y + 7 : roi.y + 7 + 56, xs[1] : xs[1] + 56] = card_a
    frame[roi.y + 7 : roi.y + 7 + 56, xs[2] : xs[2] + 56] = card_b

    hud = HudParser(ocr_engine=fake_ocr([]))
    icons = hud.conveyor_icons(frame)
    assert len(icons) == 3
    assert all(isinstance(icon, ConveyorIcon) for icon in icons)
    assert [icon.x for icon in icons] == pytest.approx(xs, abs=1)
    for icon in icons:
        assert icon.fingerprint.shape == (24, 24)
        assert icon.fingerprint.dtype == np.float32
        assert np.linalg.norm(icon.fingerprint) == pytest.approx(1.0, abs=1e-4)
        assert icon.w >= 50 and icon.h >= 50
        assert icon.center[0] == pytest.approx(icon.x + icon.w / 2)

    assert np.allclose(icons[0].fingerprint, icons[1].fingerprint)
    assert icons[0].digest == icons[1].digest
    assert not np.allclose(icons[0].fingerprint, icons[2].fingerprint)
    assert icons[0].digest != icons[2].digest
    fps = hud.conveyor_fingerprints(frame)
    assert len(fps) == 3 and np.allclose(fps[0], icons[0].fingerprint)

    # Empty conveyor belt.
    empty = make_frame((30, 30, 30))
    assert hud.conveyor_icons(empty) == ()
    assert hud.conveyor_fingerprints(empty) == ()

    # Direct fingerprint helper is deterministic and brightness-scale tolerant.
    fp = fingerprint24(card_a)
    assert fp.shape == (24, 24)
    assert np.allclose(fp, fingerprint24(card_a))
    scaled = np.clip(card_a.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
    assert np.allclose(fp, fingerprint24(scaled), atol=0.05)


def test_wave_progress_bar():
    cal = HudCalibration()
    frame = make_frame((15, 15, 15))
    roi = cal.wave_roi
    frame[roi.y : roi.y2, roi.x : roi.x2] = (25, 25, 25)
    fill_w = int(roi.w * 0.4)
    frame[roi.y : roi.y2, roi.x : roi.x + fill_w] = (40, 200, 60)
    hud = HudParser(ocr_engine=fake_ocr([]))

    info = hud.wave_info(frame)
    assert isinstance(info, WaveInfo)
    assert info.progress == pytest.approx(0.4, abs=0.02)
    assert info.filled_px == fill_w
    assert info.total_px == roi.w
    assert hud.wave_progress(frame) == pytest.approx(info.progress)

    full = make_frame((15, 15, 15))
    full[roi.y : roi.y2, roi.x : roi.x2] = (220, 200, 60)
    assert hud.wave_progress(full) == pytest.approx(1.0)

    dark = make_frame((15, 15, 15))
    dark[roi.y : roi.y2, roi.x : roi.x2] = (25, 25, 25)
    assert hud.wave_progress(dark) is None
    assert hud.wave_info(dark) is None


def test_cloudy_day_weather_detection():
    cal = HudCalibration()
    roi = cal.weather_roi
    hud = HudParser(ocr_engine=fake_ocr([]))

    sunny = make_frame((30, 30, 30))
    sunny[roi.y : roi.y2, roi.x : roi.x2] = (230, 150, 40)  # blue sky
    assert hud.weather(sunny) is Weather.SUNNY
    assert hud.is_cloudy(sunny) is False
    assert hud.cloud_ratio(sunny) == pytest.approx(0.0, abs=0.01)

    cloudy = make_frame((30, 30, 30))
    cloudy[roi.y : roi.y2, roi.x : roi.x2] = (195, 200, 205)  # grey cloud
    assert hud.weather(cloudy) is Weather.CLOUDY
    assert hud.is_cloudy(cloudy) is True
    assert hud.cloud_ratio(cloudy) == pytest.approx(1.0, abs=0.01)

    half = make_frame((30, 30, 30))
    half[roi.y : roi.y2, roi.x : roi.x2] = (230, 150, 40)
    half[roi.y : roi.y2, roi.x : roi.x + roi.w // 2] = (195, 200, 205)
    assert hud.weather(half) is Weather.CLOUDY
    assert hud.cloud_ratio(half) == pytest.approx(0.5, abs=0.02)

    unknown = make_frame((30, 30, 30))
    unknown[roi.y : roi.y2, roi.x : roi.x2] = (25, 25, 25)
    assert hud.weather(unknown) is Weather.UNKNOWN
    assert hud.is_cloudy(unknown) is False


# ---------------------------------------------------------------------------
# LawnPerception
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("terrain", "rows"),
    [
        (Terrain.DAY, 5),
        (Terrain.NIGHT, 5),
        (Terrain.POOL, 6),
        (Terrain.FOG, 6),
        (Terrain.ROOF, 5),
    ],
)
def test_lawn_cell_centers_and_inverse_all_terrains(terrain, rows):
    perception = LawnPerception(terrain)
    assert perception.terrain is terrain
    assert perception.rows == rows
    assert perception.cols == 9
    centers = {}
    for row in range(1, rows + 1):
        for col in range(1, 10):
            x, y = perception.cell_center(row, col)
            assert 0 <= x < FRAME_WIDTH and 0 <= y < FRAME_HEIGHT
            assert perception.cell_at(x, y) == (row, col)
            centers[(row, col)] = (x, y)
        assert centers[(row, 1)][0] < centers[(row, 9)][0]
    for col in range(1, 10):
        assert centers[(1, col)][1] < centers[(rows, col)][1]

    with pytest.raises(ValueError):
        perception.cell_center(0, 1)
    with pytest.raises(ValueError):
        perception.cell_center(rows + 1, 1)
    with pytest.raises(ValueError):
        perception.cell_center(1, 10)
    assert perception.cell_at(-100, -100) is None


def test_pool_water_rows_and_roof_piecewise_affine():
    pool = LawnPerception("pool")
    assert pool.water_rows == (3, 4)
    # Water rows exist in the 6-row grid.
    assert pool.cell_center(3, 5)[1] < pool.cell_center(4, 5)[1]
    # Fog levels are night pool levels: six rows with two water lanes.
    fog = LawnPerception("fog")
    assert fog.rows == 6
    assert fog.water_rows == (3, 4)

    roof = LawnPerception("roof")
    cal = roof.calibration
    # Left segment: moving right raises the roof (y decreases by |left_dy|).
    y1 = roof.cell_center(1, 1)[1]
    y2 = roof.cell_center(1, 2)[1]
    y5 = roof.cell_center(1, 5)[1]
    assert y1 - y2 == pytest.approx(-cal.roof_left_dy)
    assert y2 - y5 == pytest.approx(-3 * cal.roof_left_dy)
    # Right segment: moving right lowers the roof (y increases by right_dy).
    y6 = roof.cell_center(1, 6)[1]
    y8 = roof.cell_center(1, 8)[1]
    y9 = roof.cell_center(1, 9)[1]
    assert y8 - y6 == pytest.approx(2 * cal.roof_right_dy)
    assert y9 - y8 == pytest.approx(cal.roof_right_dy)
    # Different slopes on the two roof segments.
    assert cal.roof_left_dy < 0 < cal.roof_right_dy

    # Cell polygons are slanted on each roof slope, axis-aligned elsewhere.
    tl, tr, br, bl = roof.cell_polygon(2, 3)
    assert tl[1] > tr[1]  # left segment rises to the right
    assert bl[1] > br[1]
    tl7, tr7, br7, bl7 = roof.cell_polygon(2, 7)
    assert tr7[1] > tl7[1]  # right segment falls to the right
    assert br7[1] > bl7[1]

    day = LawnPerception("day")
    tl, tr, br, bl = day.cell_polygon(2, 3)
    assert tl[1] == pytest.approx(tr[1])
    assert bl[1] == pytest.approx(br[1])
    assert tl[0] == pytest.approx(bl[0])

    # All roof cells still round-trip through cell_at.
    for row in range(1, 6):
        for col in range(1, 10):
            assert roof.cell_at(*roof.cell_center(row, col)) == (row, col)


def test_invalid_terrain_and_custom_calibration():
    with pytest.raises(ValueError):
        LawnPerception("space")
    with pytest.raises(ValueError):
        LawnPerception(Terrain.DAY, calibration=replace(default_lawn_calibration("day"), rows=4))

    base = default_lawn_calibration("day")
    custom = replace(
        base,
        col_centers=tuple(x + 10 for x in base.col_centers),
        row_centers=tuple(y + 5 for y in base.row_centers),
    )
    perception = LawnPerception("day", calibration=custom)
    assert perception.calibration is custom
    assert perception.cell_center(1, 1) == (190, 180)
    assert perception.lawn_roi.x >= 0 and perception.lawn_roi.y >= 0

    hud_cal = HudCalibration(slot_origin=(100, 20))
    assert hud_cal.slot_rect(1) == Rect(100, 20, 66, 86)
    assert hud_cal.slot_rect(2) == Rect(100 + 66 + 6, 20, 66, 86)
    with pytest.raises(ValueError):
        hud_cal.slot_rect(0)
    with pytest.raises(ValueError):
        hud_cal.slot_rect(11)

    rect = Rect(10, 20, 30, 40)
    assert rect.x2 == 40 and rect.y2 == 60 and rect.area == 1200
    assert rect.contains(10, 20) and not rect.contains(40, 60)
    assert rect.inset(2) == Rect(12, 22, 26, 36)
    assert rect.clamp(20, 30) == Rect(10, 20, 10, 10)
    with pytest.raises(ValueError):
        Rect(0, 0, 0, 5)
    with pytest.raises(ValueError):
        rect.inset(20)


@pytest.mark.parametrize(
    ("terrain", "row", "col"),
    [
        (Terrain.DAY, 2, 4),
        (Terrain.NIGHT, 3, 6),
        (Terrain.POOL, 4, 5),
        (Terrain.FOG, 1, 2),
        (Terrain.ROOF, 2, 7),
    ],
)
def test_cursor_highlight_detection(terrain, row, col):
    perception = LawnPerception(terrain)
    frame = make_frame(TERRAIN_BG[terrain])
    cal = perception.calibration
    cx, cy = perception.cell_center(row, col)
    w = int(cal.cell_width * 0.78)
    h = int(cal.cell_height * 0.72)
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h

    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 230, 255), 3)
    assert perception.cursor(frame) == (row, col)

    # White highlight is also accepted.
    white = make_frame(TERRAIN_BG[terrain])
    cv2.rectangle(white, (x0, y0), (x1, y1), (245, 245, 245), 3)
    assert perception.cursor(white) == (row, col)

    # No highlight.
    assert perception.cursor(make_frame(TERRAIN_BG[terrain])) is None

    # Solid sun-like disk is not a rectangular highlight.
    sun = make_frame(TERRAIN_BG[terrain])
    cv2.circle(sun, (cx, cy), 27, (0, 230, 255), -1)
    assert perception.cursor(sun) is None

    # Highlight outside the lawn ROI (top HUD) is ignored.
    outside = make_frame(TERRAIN_BG[terrain])
    cv2.rectangle(outside, (40, 20), (120, 80), (245, 245, 245), 3)
    assert perception.cursor(outside) is None


@pytest.mark.parametrize("terrain", list(Terrain))
def test_hsv_sun_and_coin_centroids(terrain):
    perception = LawnPerception(terrain)
    frame = make_frame(TERRAIN_BG[terrain])
    sun_positions = [(400, 300), (900, 500)]
    for x, y in sun_positions:
        cv2.circle(frame, (x, y), 26, (0, 220, 255), -1)
    gold_pos = (600, 420)
    silver_pos = (700, 250)
    cv2.circle(frame, gold_pos, 11, (20, 190, 245), -1)
    cv2.circle(frame, silver_pos, 11, (200, 200, 205), -1)

    suns = perception.sun_centroids(frame)
    assert len(suns) == 2
    assert_point_near(suns[0], sun_positions[0])
    assert_point_near(suns[1], sun_positions[1])

    coins = perception.coin_centroids(frame)
    assert len(coins) == 2
    # Sorted by (y, x): silver (y=250) first, gold (y=420) second.
    assert_point_near(coins[0], silver_pos)
    assert_point_near(coins[1], gold_pos)

    empty = make_frame(TERRAIN_BG[terrain])
    assert perception.sun_centroids(empty) == ()
    assert perception.coin_centroids(empty) == ()


@pytest.mark.parametrize("terrain", list(Terrain))
def test_row_zombie_threats(terrain):
    perception = LawnPerception(terrain)
    frame = make_frame(TERRAIN_BG[terrain])
    zombie_color = (95, 110, 95)
    row2_col8 = perception.cell_center(2, 8)
    row4_col3 = perception.cell_center(4, 3)
    cv2.ellipse(frame, row2_col8, (17, 35), 0, 0, 360, zombie_color, -1)
    cv2.ellipse(frame, row4_col3, (17, 35), 0, 0, 360, zombie_color, -1)
    # Saturated plant and bright sun must not count as zombies.
    cv2.circle(frame, perception.cell_center(1, 2), 16, (40, 200, 40), -1)
    cv2.circle(frame, perception.cell_center(3, 5), 24, (0, 220, 255), -1)

    threats = perception.threats(frame)
    assert len(threats) == 2
    by_row = {t.row: t for t in threats}
    assert set(by_row) == {2, 4}
    assert by_row[2].col == 8
    assert by_row[4].col == 3
    assert by_row[2].score > 0 and by_row[4].score > 0
    # Closer to the house (col 3) is more threatening than col 8.
    assert by_row[4].score > by_row[2].score
    # Threat supports attribute and index access for row/col.
    assert isinstance(by_row[2], Threat)
    assert (by_row[2][0], by_row[2][1]) == (by_row[2].row, by_row[2].col)

    scores = perception.row_threat_scores(frame)
    assert len(scores) == perception.rows
    assert scores[1] > 0 and scores[3] > 0
    assert scores[0] == 0 and scores[2] == 0
    assert all(scores[i] == 0 for i in range(perception.rows) if i not in (1, 3))

    empty = make_frame(TERRAIN_BG[terrain])
    assert perception.threats(empty) == ()
    assert perception.row_threat_scores(empty) == (0.0,) * perception.rows


def test_pumpkin_damage_detection():
    perception = LawnPerception("day")
    bg = TERRAIN_BG[Terrain.DAY]
    frame = make_frame(bg)
    cx, cy = perception.cell_center(2, 3)
    orange = (20, 120, 240)
    cv2.rectangle(frame, (cx - 42, cy - 33), (cx + 42, cy + 33), orange, 10)

    intact = perception.pumpkin_damage(frame, 2, 3)
    assert intact is not None and 0.0 <= intact <= 0.1
    statuses = perception.pumpkins(frame)
    assert len(statuses) == 1
    status = statuses[0]
    assert isinstance(status, PumpkinStatus)
    assert (status.row, status.col) == (2, 3)
    assert status.coverage > 0.3
    assert status.damage == pytest.approx(intact)

    # No pumpkin in another cell.
    assert perception.pumpkin_damage(frame, 5, 5) is None

    # Compact sun/gold-like blob is not a pumpkin shell.
    cv2.circle(frame, perception.cell_center(4, 4), 22, (20, 190, 245), -1)
    assert perception.pumpkin_damage(frame, 4, 4) is None

    # Erase the right half of the shell to simulate damage.
    damaged = make_frame(bg)
    cv2.rectangle(damaged, (cx - 42, cy - 33), (cx - 32, cy + 33), orange, -1)
    cv2.rectangle(damaged, (cx - 42, cy + 23), (cx + 42, cy + 33), orange, -1)
    damage = perception.pumpkin_damage(damaged, 2, 3)
    assert damage is not None
    assert damage > intact + 0.2
    assert 0.0 < damage <= 1.0
    damaged_status = perception.pumpkins(damaged)
    assert len(damaged_status) == 1
    assert damaged_status[0].coverage < status.coverage
    assert damaged_status[0].damage == pytest.approx(damage)

    # Invalid cell.
    with pytest.raises(ValueError):
        perception.pumpkin_damage(frame, 0, 1)


@pytest.mark.parametrize(
    ("terrain", "present_rows"),
    [
        (Terrain.DAY, (1, 3, 5)),
        (Terrain.POOL, (2, 5)),
        (Terrain.ROOF, (1, 4)),
    ],
)
def test_mower_integrity_detection(terrain, present_rows):
    perception = LawnPerception(terrain)
    frame = make_frame(TERRAIN_BG[terrain])
    expected_x: dict[int, float] = {}
    for row in present_rows:
        roi = perception.mower_roi(row)
        cx = roi.x + roi.w / 2.0
        cy = roi.y + roi.h / 2.0
        expected_x[row] = cx
        cv2.ellipse(
            frame, (int(round(cx)), int(round(cy))), (24, 17), 0, 0, 360, (30, 30, 220), -1
        )

    mowers = perception.mowers(frame)
    assert len(mowers) == perception.rows
    for row in range(1, perception.rows + 1):
        if row in expected_x:
            assert mowers[row - 1] is not None
            assert mowers[row - 1] == pytest.approx(expected_x[row], abs=2.0)
        else:
            assert mowers[row - 1] is None

    integrity = perception.mower_integrity(frame)
    assert len(integrity) == perception.rows
    for row in range(1, perception.rows + 1):
        assert integrity[row - 1] == (row in expected_x)
        assert perception.mower_intact(frame, row) == (row in expected_x)

    assert all(x is None for x in perception.mowers(make_frame(TERRAIN_BG[terrain])))
    with pytest.raises(ValueError):
        perception.mower_intact(frame, 0)
    with pytest.raises(ValueError):
        perception.mower_roi(perception.rows + 1)


def test_frame_validation_across_all_apis():
    bad_shape = np.zeros((10, 10, 3), np.uint8)
    bad_dtype = np.zeros(FRAME_SHAPE, np.float32)
    not_array = [[0]]

    classifier = ScreenClassifier(ocr_engine=fake_ocr(["阳光"]))
    hud = HudParser(ocr_engine=fake_ocr(["阳光 1"]))
    lawn = LawnPerception("day")

    for bad in (bad_shape, bad_dtype, not_array):
        with pytest.raises((TypeError, ValueError)):
            classifier.ocr(bad)
        with pytest.raises((TypeError, ValueError)):
            classifier.classify(bad)
        with pytest.raises((TypeError, ValueError)):
            hud.sun(bad)
        with pytest.raises((TypeError, ValueError)):
            hud.selected_slot(bad)
        with pytest.raises((TypeError, ValueError)):
            hud.conveyor_icons(bad)
        with pytest.raises((TypeError, ValueError)):
            hud.wave_progress(bad)
        with pytest.raises((TypeError, ValueError)):
            hud.weather(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.cursor(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.sun_centroids(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.coin_centroids(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.threats(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.pumpkins(bad)
        with pytest.raises((TypeError, ValueError)):
            lawn.mowers(bad)


def test_public_exports_and_frame_constants():
    assert FRAME_SHAPE == (720, 1280, 3)
    assert (FRAME_WIDTH, FRAME_HEIGHT) == (1280, 720)
    for name in (
        "ScreenClassifier",
        "HudParser",
        "SlotIdentityCache",
        "LawnPerception",
        "LawnCalibration",
        "HudCalibration",
        "Terrain",
        "Threat",
        "Weather",
    ):
        assert name in vision.__all__
        assert hasattr(vision, name)
