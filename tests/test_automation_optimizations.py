from __future__ import annotations

import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from pvz_agent.automation import day, observation, perception, pool
from pvz_agent.automation.foreground import foreground
from pvz_agent.automation.frames import FreshFrames
from pvz_agent.automation.ocr_gate import (
    RoiDiffGate,
    SUN_OCR_GATE_MAD,
    SUN_OCR_ROI,
    TROPHY_BANNER_ROI,
    TROPHY_OCR_GATE_MAD,
)
from pvz_agent.transport.shm_reader import (
    FLAG_STREAM_CONNECTED,
    HEADER_STRUCT,
    HEIGHT,
    MAGIC,
    PIXEL_BYTES,
    PIXEL_FORMAT_BGR24,
    PROTOCOL_VERSION,
    SEQ_OFFSET,
    STRIDE,
    TIMESTAMP_US_OFFSET,
    TOTAL_SIZE,
    WIDTH,
    ShmReader,
)
from pvz_agent.vision import LawnCalibration, LawnPerception, Terrain
from pvz_agent.vision.common import to_hsv


def _make_lawn(rows: int = 5, cols: int = 9):
    col_centers = tuple(332.0 + 76.0 * i for i in range(cols))
    row_pitch = 95.0 if rows == 5 else 81.0
    row_centers = tuple(232.0 + row_pitch * i for i in range(rows))
    cal = LawnCalibration(
        rows=rows,
        cols=cols,
        col_centers=col_centers,
        row_centers=row_centers,
        cell_width=76.0,
        cell_height=row_pitch,
    )
    lawn = LawnPerception(
        terrain=Terrain.DAY if rows == 5 else Terrain.POOL,
        calibration=cal,
    )
    centers = {
        (r + 1, c + 1): (int(round(cx)), int(round(cy)))
        for r, cy in enumerate(row_centers)
        for c, cx in enumerate(col_centers)
    }
    return lawn, centers


def _make_player(cls):
    p = cls.__new__(cls)
    p.execute = True
    p.anchor = None
    p.mode = "pool"
    p.state = day.PlayerState()
    p._sun_ocr_gate = RoiDiffGate(SUN_OCR_ROI, mad_threshold=SUN_OCR_GATE_MAD)
    p._trophy_ocr_gate = RoiDiffGate(
        TROPHY_BANNER_ROI, mad_threshold=TROPHY_OCR_GATE_MAD
    )
    p.classifier = Mock()
    p.classifier._get_engine.return_value = Mock()
    p.classifier.ocr.return_value = []
    return p


def test_roi_diff_gate_lifecycle():
    gate = RoiDiffGate((10, 20, 40, 20), mad_threshold=2.0)
    frame = np.full((720, 1280, 3), 100, dtype=np.uint8)

    assert gate.has_changed(frame) is True
    gate.commit(frame)
    assert gate.ran_count == 1
    assert gate.has_changed(frame) is False
    assert gate.skipped_count == 1

    # Sub-threshold change (+1) still skips.
    noisy = frame.copy()
    noisy[20:40, 10:50] = 101
    assert gate.has_changed(noisy) is False
    assert gate.skipped_count == 2

    # Change outside the ROI still skips.
    outside = frame.copy()
    outside[500:550, 500:550] = 250
    assert gate.has_changed(outside) is False

    # Change inside the ROI triggers OCR.
    changed = frame.copy()
    changed[20:40, 10:50] = 140
    assert gate.has_changed(changed) is True

    # Invalidate forces the next check even on the exact same frame.
    gate.invalidate()
    assert gate.has_changed(frame) is True


def test_day_sun_ocr_gate_skips_static_and_runs_on_change_or_reset(monkeypatch):
    p = _make_player(day.DayAutoPlayer)
    calls = []

    def fake_read_sun(frame, engine):
        calls.append(int(frame[90, 30, 0]))
        return 150 if frame[90, 30, 0] == 10 else 200

    monkeypatch.setattr(day, "read_sun", fake_read_sun)
    f1 = np.full((720, 1280, 3), 10, dtype=np.uint8)
    f2 = f1.copy()
    f2[86:110, 22:80] = 80

    # First read runs OCR even before sun_initialized.
    assert p._read_sun(f1) == 150
    assert len(calls) == 1

    # Simulate regular periodic tick (last_sun_ocr_ts > 0): unchanged ROI skips OCR.
    p.state.last_sun_ocr_ts = 10.0
    assert p._read_sun(f1) == 150
    assert len(calls) == 1
    assert p._sun_ocr_gate.skipped_count == 1

    # Post-plant invalidation (last_sun_ocr_ts == 0.0) always forces OCR.
    p.state.last_sun_ocr_ts = 0.0
    assert p._read_sun(f1) == 150
    assert len(calls) == 2

    # Changed ROI immediately runs OCR even with last_sun_ocr_ts > 0.
    p.state.last_sun_ocr_ts = 20.0
    assert p._read_sun(f2) == 200
    assert len(calls) == 3


def test_pool_sun_ocr_gate_invalidates_on_rejected_non_25_reading(monkeypatch):
    p = _make_player(pool.PoolAutoPlayer)
    p.state.last_sun = 75
    p.state.sun_initialized = True
    p.state.last_sun_ocr_ts = 5.0
    readings = iter([15, 75])
    monkeypatch.setattr(day, "read_sun", lambda frame, engine: next(readings))

    frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
    # Glitch 15 is rejected in non-fog pool mode and must NOT lock the gate.
    assert p._read_sun(frame) == 75
    # Next read on the same frame still retries OCR because gate was invalidated.
    assert p._read_sun(frame) == 75
    with pytest.raises(StopIteration):
        next(readings)


@pytest.mark.parametrize("cls", [day.DayAutoPlayer, pool.PoolAutoPlayer])
def test_trophy_popup_gate_skips_unchanged_banner_and_detects_toast(cls):
    p = _make_player(cls)
    base = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # First check runs OCR and caches banner crop.
    p._check_trophy_popup(base, now=10.0)
    assert p.classifier.ocr.call_count == 1

    # Next check after cooldown on unchanged banner skips OCR.
    p._check_trophy_popup(base, now=25.0)
    assert p.classifier.ocr.call_count == 1
    assert p._trophy_ocr_gate.skipped_count == 1

    # A toast popping up in the top-right banner triggers OCR immediately.
    toast = base.copy()
    toast[20:100, 900:1240] = 240
    p._check_trophy_popup(toast, now=40.0)
    assert p.classifier.ocr.call_count == 2


def test_foreground_cv2_absdiff_matches_int16_reference():
    rng = np.random.default_rng(1234)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    ref = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    hsv = to_hsv(frame)

    got = foreground(frame, ref, hsv, 32)
    diff_ref = np.max(np.abs(frame.astype(np.int16) - ref.astype(np.int16)), axis=2)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_sun = (((h >= 18) & (h <= 40) & (s >= 90) & (v >= 175)) | ((s < 50) & (v >= 240)))
    is_green = (h >= 38) & (h <= 82) & (s >= 110) & (v >= 40)
    is_water = (h >= 82) & (h <= 125) & (s >= 35) & (v >= 95)
    expected = (diff_ref > 32) & (~is_sun) & (~is_green) & (~is_water)
    assert np.array_equal(got, expected)


def test_observe_reuses_single_hsv_conversion_and_matches_standalone(monkeypatch):
    lawn, centers = _make_lawn(rows=5, cols=9)
    ref = np.full((720, 1280, 3), 50, dtype=np.uint8)
    frame = ref.copy()

    # Draw a synthetic sun orb near (2, 4).
    cx, cy = centers[(2, 4)]
    cv2.circle(frame, (cx, cy), 24, (0, 235, 250), -1)  # yellow halo
    cv2.circle(frame, (cx, cy), 10, (235, 252, 255), -1)  # bright white-yellow core

    # Draw a wave progress bar at bottom-right.
    frame[692:694, 1075:1223] = (20, 20, 20)
    frame[696:700, 1075:1150] = (30, 220, 120)

    hsv = to_hsv(frame)
    assert perception.detect_sun_orbs(frame, centers) == perception.detect_sun_orbs(
        frame, centers, hsv=hsv
    )
    assert perception.detect_wave_progress(frame) == pytest.approx(
        perception.detect_wave_progress(frame, hsv=hsv)
    )

    to_hsv_calls = 0
    orig_to_hsv = observation.to_hsv

    def counting_to_hsv(img):
        nonlocal to_hsv_calls
        to_hsv_calls += 1
        return orig_to_hsv(img)

    monkeypatch.setattr(observation, "to_hsv", counting_to_hsv)
    monkeypatch.setattr(perception, "to_hsv", counting_to_hsv)

    obs = observation.observe(frame, ref, lawn, centers, planted={})
    assert to_hsv_calls == 1
    assert (2, 4) in obs.orbs
    assert obs.wave > 0.4


def test_detect_reward_card_roi_matches_white_card_and_pool_variant():
    day_lawn, day_centers = _make_lawn(rows=5, cols=9)
    ref = np.full((720, 1280, 3), 40, dtype=np.uint8)
    frame = ref.copy()

    # Place a bright white seed card on (3, 6).
    cx, cy = day_centers[(3, 6)]
    frame[cy - 45 : cy + 25, cx - 25 : cx + 25] = (245, 245, 245)
    assert perception.detect_reward_card(frame, ref, day_lawn, day_centers) == (3, 6)
    assert perception.detect_reward_card(
        frame, ref, day_lawn, day_centers, hsv=to_hsv(frame)
    ) == (3, 6)

    pool_lawn, pool_centers = _make_lawn(rows=6, cols=9)
    pframe = ref.copy()
    pcx, pcy = pool_centers[(4, 7)]
    pframe[pcy - 30 : pcy + 30, pcx - 25 : pcx + 25] = (245, 245, 245)
    assert pool.detect_reward_card(pframe, ref, pool_lawn, pool_centers) == (4, 7)
    assert pool.detect_reward_card(
        pframe, ref, pool_lawn, pool_centers, hsv=to_hsv(pframe)
    ) == (4, 7)


def test_shm_peek_seq_avoids_copy_until_new_frame_arrives(tmp_path):
    shm_file = tmp_path / "frame.shm"
    now_us = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
    header = HEADER_STRUCT.pack(
        MAGIC,
        PROTOCOL_VERSION,
        WIDTH,
        HEIGHT,
        STRIDE,
        PIXEL_FORMAT_BGR24,
        FLAG_STREAM_CONNECTED,
        2,
        now_us,
        b"\x00" * 16,
    )
    shm_file.write_bytes(header + bytes(PIXEL_BYTES))

    with ShmReader(shm_file) as reader:
        assert reader.peek_seq() == 2

        read_calls = 0
        orig_read = reader.read

        def counting_read(*args, **kwargs):
            nonlocal read_calls
            read_calls += 1
            return orig_read(*args, **kwargs)

        reader.read = counting_read  # type: ignore[method-assign]

        gate = FreshFrames()
        first = gate._read_fresh(reader, timeout=0.5)
        assert first is not None and first.seq == 2
        assert read_calls == 1

        # While seq stays at 2, _read_fresh must peek without calling read().
        assert gate._read_fresh(reader, timeout=0.03) is None
        assert read_calls == 1

        # Advance seq to 4 from a writer thread while _read_fresh waits.
        def bump_seq():
            time.sleep(0.015)
            with open(shm_file, "r+b") as fh:
                ts = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
                fh.seek(SEQ_OFFSET)
                fh.write(struct.pack("<Q", 4))
                fh.seek(TIMESTAMP_US_OFFSET)
                fh.write(struct.pack("<Q", ts))
                fh.flush()

        t = threading.Thread(target=bump_seq)
        t.start()
        nxt = gate._read_fresh(reader, timeout=0.5)
        t.join()

        assert nxt is not None and nxt.seq == 4
        assert read_calls == 2
