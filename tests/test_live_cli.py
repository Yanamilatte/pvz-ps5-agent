"""Unit tests for live debugging CLI commands: probe, grab, and pulse."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from pvz_agent.calibration import load_frame_720p
from pvz_agent.cli import main as cli_main
from pvz_agent.live import grab_frame, inspect_frame, probe_bridge, pulse_button
from pvz_agent.transport import (
    FLAG_PAUSED_OR_STALE,
    FLAG_STREAM_CONNECTED,
    MockBridge,
)
from pvz_agent.transport.shm_reader import (
    HEADER_STRUCT,
    HEIGHT,
    MAGIC,
    PIXEL_FORMAT_BGR24,
    PROTOCOL_VERSION,
    STRIDE,
    WIDTH,
)


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _synthetic_frame(color: tuple[int, int, int] = (60, 130, 50)) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), color, dtype=np.uint8)
    frame[10:40, 20:60] = (5, 250, 15)
    # Highlight seed slot 2 border for deterministic selected_slot check.
    x, y = 270 + (2 - 1) * 72, 14
    cv2.rectangle(frame, (x, y), (x + 65, y + 85), (255, 255, 255), 4)
    return frame


def _write_raw_shm(
    path: Path,
    *,
    seq: int = 2,
    timestamp_us: int | None = None,
    flags: int = FLAG_STREAM_CONNECTED,
    magic: bytes = MAGIC,
    version: int = PROTOCOL_VERSION,
    width: int = WIDTH,
    height: int = HEIGHT,
    stride: int = STRIDE,
    pixel_format: int = PIXEL_FORMAT_BGR24,
    fill: tuple[int, int, int] = (12, 34, 56),
) -> Path:
    if timestamp_us is None:
        timestamp_us = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
    header = HEADER_STRUCT.pack(
        magic,
        version,
        width,
        height,
        stride,
        pixel_format,
        flags,
        seq,
        timestamp_us,
        b"\x00" * 16,
    )
    pixels = np.full((HEIGHT, WIDTH, 3), fill, dtype=np.uint8)
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(pixels.tobytes())
    return path


@pytest.fixture
def live_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    shm_path = tmp_path / "frame.shm"
    with MockBridge(shm_path) as bridge:
        monkeypatch.setenv("PVZ_BRIDGE_HOST", "127.0.0.1")
        monkeypatch.setenv("PVZ_BRIDGE_PORT", str(bridge.port))
        monkeypatch.setenv("PVZ_BRIDGE_SHM_PATH", str(shm_path))
        yield bridge, shm_path


# --------------------------------------------------------------------------- #
# pvz-ctl probe
# --------------------------------------------------------------------------- #
def test_probe_both_tcp_and_shm_healthy(
    live_bridge, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, shm_path = live_bridge
    seq = bridge.publish(_synthetic_frame())
    assert seq == 2

    rc = cli_main(["probe"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["ready"] is True
    assert payload["shm_path_matches"] is True
    assert payload["tcp"]["ok"] is True
    assert payload["tcp"]["bridge_version"] == PROTOCOL_VERSION
    assert payload["tcp"]["stream_connected"] is True
    assert payload["tcp"]["frame_seq"] == 2
    assert payload["tcp"]["error"] is None

    shm = payload["shm"]
    assert shm["ok"] is True
    assert shm["path"] == str(shm_path)
    assert shm["width"] == WIDTH
    assert shm["height"] == HEIGHT
    assert shm["resolution"] == "1280x720"
    assert shm["stream_connected"] is True
    assert shm["paused_or_stale"] is False
    assert shm["seq"] == 2
    assert shm["timestamp_us"] > 0
    assert shm["age_ms"] is not None and 0.0 <= shm["age_ms"] < 250.0
    assert shm["stale"] is False


def test_probe_partial_only_shm_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shm_path = _write_raw_shm(tmp_path / "only.shm", seq=4)
    closed_port = _free_port()

    rc = cli_main(
        [
            "probe",
            "--host",
            "127.0.0.1",
            "--port",
            str(closed_port),
            "--shm",
            str(shm_path),
            "--timeout",
            "0.5",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["ready"] is False
    assert payload["tcp"]["ok"] is False
    assert payload["tcp"]["error_type"] == "BridgeConnectionError"
    assert payload["shm"]["ok"] is True
    assert payload["shm"]["seq"] == 4
    assert payload["shm"]["resolution"] == "1280x720"
    assert payload["shm"]["stream_connected"] is True
    assert payload["shm"]["stale"] is False


def test_probe_partial_only_tcp_up(
    live_bridge, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, _ = live_bridge
    bridge.publish(_synthetic_frame())
    missing_shm = tmp_path / "does_not_exist.shm"

    rc = cli_main(["probe", "--shm", str(missing_shm)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["ready"] is False
    assert payload["tcp"]["ok"] is True
    assert payload["tcp"]["frame_seq"] == 2
    assert payload["shm"]["ok"] is False
    assert payload["shm"]["exists"] is False
    assert payload["shm"]["error_type"] == "FileNotFoundError"
    assert payload["shm_path_matches"] is None


def test_probe_reports_stale_and_corrupt_shm(tmp_path: Path) -> None:
    closed_port = _free_port()

    uninitialized = _write_raw_shm(
        tmp_path / "uninit.shm", seq=0, timestamp_us=0, flags=FLAG_STREAM_CONNECTED
    )
    res = probe_bridge(port=closed_port, shm_path=uninitialized, timeout=0.5)
    assert res["shm"]["ok"] is True
    assert res["shm"]["age_ms"] is None
    assert res["shm"]["stale"] is True
    assert res["ready"] is False

    paused = _write_raw_shm(
        tmp_path / "paused.shm",
        seq=6,
        flags=FLAG_STREAM_CONNECTED | FLAG_PAUSED_OR_STALE,
    )
    res_paused = probe_bridge(port=closed_port, shm_path=paused, timeout=0.5)
    assert res_paused["shm"]["ok"] is True
    assert res_paused["shm"]["paused_or_stale"] is True
    assert res_paused["shm"]["stale"] is True

    bad_magic = _write_raw_shm(tmp_path / "bad.shm", magic=b"BADMAGIC")
    res_bad = probe_bridge(port=closed_port, shm_path=bad_magic, timeout=0.5)
    assert res_bad["shm"]["ok"] is False
    assert res_bad["shm"]["exists"] is True
    assert res_bad["shm"]["error_type"] == "ShmFormatError"


# --------------------------------------------------------------------------- #
# pvz-ctl grab
# --------------------------------------------------------------------------- #
def test_grab_writes_exact_bgr_png_and_refuses_overwrite(
    live_bridge, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, shm_path = live_bridge
    frame1 = _synthetic_frame((10, 80, 190))
    bridge.publish(frame1)
    out = tmp_path / "captures" / "frame.png"

    rc = cli_main(["grab", str(out), "--wait-seconds", "1.0"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["output"] == str(out)
    assert payload["shm_path"] == str(shm_path)
    assert payload["width"] == WIDTH
    assert payload["height"] == HEIGHT
    assert payload["seq"] == 2
    assert payload["connected"] is True
    assert payload["paused_or_stale"] is False
    assert payload["stale"] is False
    assert payload["age_ms"] is not None and payload["age_ms"] >= 0
    assert "inspect" not in payload
    np.testing.assert_array_equal(load_frame_720p(out), frame1)

    # Refuses overwrite by default without modifying the file.
    original_bytes = out.read_bytes()
    frame2 = _synthetic_frame((200, 30, 40))
    bridge.publish(frame2)
    rc_dup = cli_main(["grab", str(out), "--wait-seconds", "0.5"])
    assert rc_dup == 1
    err = json.loads(capsys.readouterr().err)
    assert err["type"] == "FileExistsError"
    assert out.read_bytes() == original_bytes

    # With --overwrite, replaces with the newer frame.
    rc_over = cli_main(["grab", str(out), "--wait-seconds", "0.5", "--overwrite"])
    assert rc_over == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["seq"] == 4
    np.testing.assert_array_equal(load_frame_720p(out), frame2)


def test_grab_waits_for_fresh_frame_and_supports_allow_stale(
    live_bridge, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, shm_path = live_bridge
    # Initially MockBridge has seq=0, timestamp_us=0 -> stale.
    out_timeout = tmp_path / "timeout.png"
    rc_timeout = cli_main(["grab", str(out_timeout), "--wait-seconds", "0.05"])
    assert rc_timeout == 1
    assert json.loads(capsys.readouterr().err)["type"] == "TimeoutError"
    assert not out_timeout.exists()

    # With --allow-stale, grabs the stale/disconnected frame immediately.
    stale_frame = _synthetic_frame((55, 66, 77))
    bridge.publish(stale_frame, flags=FLAG_PAUSED_OR_STALE)
    out_stale = tmp_path / "stale.png"
    rc_stale = cli_main(["grab", str(out_stale), "--allow-stale", "--wait-seconds", "0.1"])
    assert rc_stale == 0
    stale_meta = json.loads(capsys.readouterr().out)
    assert stale_meta["connected"] is False
    assert stale_meta["paused_or_stale"] is True
    assert stale_meta["stale"] is True
    np.testing.assert_array_equal(load_frame_720p(out_stale), stale_frame)

    # Without --allow-stale, waits for a fresh connected frame published async.
    fresh_frame = _synthetic_frame((99, 111, 222))

    def publish_soon() -> None:
        time.sleep(0.06)
        bridge.publish(fresh_frame, flags=FLAG_STREAM_CONNECTED)

    thread = threading.Thread(target=publish_soon, daemon=True)
    thread.start()
    try:
        out_fresh = tmp_path / "fresh.png"
        rc_fresh = cli_main(["grab", str(out_fresh), "--wait-seconds", "1.0"])
        assert rc_fresh == 0
        fresh_meta = json.loads(capsys.readouterr().out)
        assert fresh_meta["connected"] is True
        assert fresh_meta["stale"] is False
        assert fresh_meta["seq"] == 4
        np.testing.assert_array_equal(load_frame_720p(out_fresh), fresh_frame)
    finally:
        thread.join(timeout=2.0)

    # Rejects non-PNG output extension.
    rc_ext = cli_main(["grab", str(tmp_path / "bad.jpg"), "--shm", str(shm_path)])
    assert rc_ext == 1
    assert json.loads(capsys.readouterr().err)["type"] == "ValueError"


def test_grab_with_inspect_summary(
    live_bridge,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bridge, _ = live_bridge
    frame = _synthetic_frame()
    bridge.publish(frame)

    def fake_ocr(image: np.ndarray):
        # Full frame -> pause menu keyword; small HUD ROIs -> sun/coins numbers.
        if image.shape[:2] == (HEIGHT, WIDTH):
            return [[None, "继续游戏", 0.99]]
        if image.shape[1] == 150:
            return [[None, "阳光 150", 0.98]]
        return [[None, "金币 2500", 0.95]]

    # Direct helper call with injected OCR engine.
    out1 = tmp_path / "inspect_direct.png"
    res = grab_frame(out1, inspect=True, ocr_engine=fake_ocr)
    summary = res["inspect"]
    assert summary["screen"] == "pause"
    assert "继续游戏" in summary["ocr_text"]
    assert summary["sun"] == 150
    assert summary["coins"] == 2500
    assert summary["selected_slot"] == 2
    assert summary["is_blank"] is False
    assert len(summary["mean_bgr"]) == 3
    assert "ocr_error" not in summary

    # CLI --inspect path (patch RapidOcrEngine.__call__ so no ONNX runtime needed).
    from pvz_agent.vision.screen_classifier import RapidOcrEngine

    monkeypatch.setattr(RapidOcrEngine, "__call__", lambda self, img: fake_ocr(img))
    out2 = tmp_path / "inspect_cli.png"
    rc = cli_main(["grab", str(out2), "--inspect", "--wait-seconds", "1.0"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["inspect"]["screen"] == "pause"
    assert cli_payload["inspect"]["sun"] == 150
    assert cli_payload["inspect"]["selected_slot"] == 2


def test_inspect_frame_handles_ocr_failure_gracefully() -> None:
    def broken_ocr(_image: np.ndarray):
        raise RuntimeError("ocr unavailable")

    summary = inspect_frame(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), ocr_engine=broken_ocr)
    assert summary["is_blank"] is True
    assert summary["screen"] == "unknown"
    assert "ocr unavailable" in summary["ocr_error"]


def test_grab_rejects_old_timestamp_without_allow_stale(tmp_path: Path) -> None:
    old_ts = max(1, (time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000) - 600_000)
    shm_path = _write_raw_shm(tmp_path / "old.shm", seq=2, timestamp_us=old_ts)
    with pytest.raises(TimeoutError):
        grab_frame(tmp_path / "out.png", shm_path=shm_path, wait_seconds=0.02)

    meta = grab_frame(
        tmp_path / "out.png", shm_path=shm_path, wait_seconds=0.02, allow_stale=True
    )
    assert meta["connected"] is True
    assert meta["paused_or_stale"] is False
    assert meta["stale"] is True
    assert meta["age_ms"] >= 500.0


# --------------------------------------------------------------------------- #
# pvz-ctl pulse
# --------------------------------------------------------------------------- #
def test_pulse_dry_run_default_never_contacts_bridge(
    live_bridge, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, _ = live_bridge

    rc = cli_main(["pulse", "DPAD_RIGHT"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execute"] is False
    assert payload["sent"] is False
    assert payload["host"] == "127.0.0.1"
    assert payload["port"] == bridge.port
    assert payload["command"] == {
        "cmd": "pulse",
        "buttons": ["dpad_right"],
        "hold_ms": 35,
        "after_ms": 80,
    }
    assert "response" not in payload
    assert bridge.history == []


def test_pulse_execute_sends_atomic_pulse_via_tcp(
    live_bridge, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, _ = live_bridge

    rc = cli_main(
        ["pulse", "cross", "--hold-ms", "20", "--after-ms", "25", "--execute"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["execute"] is True
    assert payload["sent"] is True
    assert payload["command"] == {
        "cmd": "pulse",
        "buttons": ["cross"],
        "hold_ms": 20,
        "after_ms": 25,
    }
    assert payload["response"]["ok"] is True
    assert payload["response"]["elapsed_ms"] >= 35

    assert len(bridge.history) == 1
    entry = bridge.history[0]
    assert entry["cmd"] == "pulse"
    assert entry["buttons"] == ["cross"]
    assert entry["hold_ms"] == 20
    assert entry["after_ms"] == 25


def test_pulse_validation_and_connection_error(
    live_bridge, capsys: pytest.CaptureFixture[str]
) -> None:
    bridge, _ = live_bridge

    for bad_argv in (
        ["pulse", "not_a_button"],
        ["pulse", "cross", "--hold-ms", "0"],
        ["pulse", "cross", "--hold-ms", "5001"],
        ["pulse", "cross", "--after-ms", "-1"],
        ["pulse", "cross", "--after-ms", "5001"],
    ):
        assert cli_main(bad_argv) == 1
        assert json.loads(capsys.readouterr().err)["type"] == "ValueError"
    assert bridge.history == []

    # Execute against closed port surfaces BridgeConnectionError.
    closed_port = _free_port()
    rc = cli_main(
        ["pulse", "cross", "--port", str(closed_port), "--timeout", "0.5", "--execute"]
    )
    assert rc == 1
    assert json.loads(capsys.readouterr().err)["type"] == "BridgeConnectionError"

    with pytest.raises(TypeError):
        pulse_button("cross", execute="yes")  # type: ignore[arg-type]


def test_cli_import_does_not_eagerly_import_live_or_transport() -> None:
    import os
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    code = (
        "import sys; import pvz_agent.cli; "
        "assert 'pvz_agent.live' not in sys.modules; "
        "assert 'pvz_agent.runtime' not in sys.modules; "
        "assert 'pvz_agent.transport' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
