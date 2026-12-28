"""Real cross-language integration tests: C++17 ``pvz::Bridge`` <-> Python.

Compiles ``bridge/pvz_bridge.cpp`` with a tiny stdin-driven C++ harness in
``tmp_path`` and verifies wire-level and binary shared-memory compatibility
against Python's ``ShmReader``, ``TcpClient``, ``Watchdog``, ``runtime._read``
and ``cli.main`` without leaving any build artifacts in the repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pvz_agent import cli, runtime
from pvz_agent.control.watchdog import GuardFrame, Watchdog
from pvz_agent.transport.shm_reader import (
    HEIGHT,
    STRIDE,
    WIDTH,
    ShmReader,
)
from pvz_agent.transport.tcp_client import (
    BridgeCommandError,
    DualSenseButton,
    TcpClient,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = REPO_ROOT / "bridge"

_HARNESS_CPP = r"""
#include "pvz_bridge.h"

#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void emit_state(const pvz::Controller &c) {
    std::cout << "{\"buttons\":" << c.buttons
              << ",\"left_x\":" << c.left_x
              << ",\"left_y\":" << c.left_y
              << ",\"right_x\":" << c.right_x
              << ",\"right_y\":" << c.right_y
              << ",\"l2\":" << unsigned(c.l2)
              << ",\"r2\":" << unsigned(c.r2) << "}\n" << std::flush;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    pvz::Config cfg;
    cfg.path = argv[1];
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    pvz::Bridge bridge(cfg);
    std::cout << "{\"ready\":true,\"port\":" << bridge.port() << "}\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "connect") {
            int flag = 0;
            iss >> flag;
            bridge.set_connected(flag != 0);
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "publish") {
            unsigned b = 0, g = 0, r = 0, pad = 0;
            iss >> b >> g >> r >> pad;
            size_t pitch = pvz::stride + pad;
            std::vector<uint8_t> buf(pitch * pvz::height, 0);
            for (unsigned y = 0; y < pvz::height; ++y) {
                uint8_t *row = buf.data() + size_t(y) * pitch;
                for (unsigned x = 0; x < pvz::width; ++x) {
                    row[x * 3 + 0] = uint8_t((b + x) & 0xFF);
                    row[x * 3 + 1] = uint8_t((g + y) & 0xFF);
                    row[x * 3 + 2] = uint8_t(r & 0xFF);
                }
            }
            bool ok = bridge.publish_bgr(buf.data(), pitch);
            std::cout << "{\"ok\":" << (ok ? "true" : "false") << "}\n" << std::flush;
        } else if (cmd == "merge") {
            pvz::Controller phys{};
            iss >> phys.buttons;
            emit_state(bridge.merge(phys));
        } else if (cmd == "quit") {
            break;
        }
    }
    return 0;
}
"""


def _find_cxx() -> str | None:
    for candidate in ("clang++", "c++", "g++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


@pytest.fixture(scope="module")
def cpp_harness_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = _find_cxx()
    if cxx is None:
        pytest.skip("C++17 compiler not available")
    build_dir = tmp_path_factory.mktemp("pvz_cpp_interop")
    harness_src = build_dir / "interop_harness.cpp"
    harness_src.write_text(_HARNESS_CPP, encoding="utf-8")
    binary = build_dir / "interop_harness"
    cmd = [
        cxx,
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        "-pthread",
        f"-I{BRIDGE_DIR}",
        str(BRIDGE_DIR / "pvz_bridge.cpp"),
        str(harness_src),
        "-o",
        str(binary),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C++ build failed:\n{res.stderr}"
    return binary


class _CppBridgeProc:
    def __init__(self, binary: Path, shm_path: Path) -> None:
        self.shm_path = shm_path
        self.proc = subprocess.Popen(
            [str(binary), str(shm_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = json.loads(self._readline())
        assert ready["ready"] is True
        self.port = int(ready["port"])

    def _readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"C++ bridge exited early: {stderr}")
        return line

    def cmd(self, text: str) -> dict:
        assert self.proc.stdin is not None
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        return json.loads(self._readline())

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=3.0)


@pytest.fixture
def cpp_bridge(cpp_harness_bin: Path, tmp_path: Path):
    shm_path = tmp_path / "cpp_interop.shm"
    proc = _CppBridgeProc(cpp_harness_bin, shm_path)
    try:
        yield proc
    finally:
        proc.close()


def test_cpp_shm_publish_exact_and_padded_stride_with_runtime_read(
    cpp_bridge: _CppBridgeProc,
) -> None:
    assert cpp_bridge.cmd("connect 1")["ok"] is True
    assert cpp_bridge.cmd("publish 10 20 77 0")["ok"] is True

    with ShmReader(cpp_bridge.shm_path) as reader:
        frame = runtime._read(reader)
        assert frame.stream_connected is True
        assert frame.paused_or_stale is False
        assert frame.seq % 2 == 0 and frame.seq >= 2
        assert frame.timestamp_us > 0
        assert frame.bgr.shape == (HEIGHT, WIDTH, 3)
        assert frame.bgr.dtype == np.uint8
        assert tuple(int(v) for v in frame.bgr[0, 0]) == (10, 20, 77)
        assert tuple(int(v) for v in frame.bgr[15, 25]) == ((10 + 25) & 0xFF, (20 + 15) & 0xFF, 77)
        prev_seq = frame.seq

        # Now publish with a padded pitch (stride + 96) and verify exact crop.
        assert cpp_bridge.cmd("publish 50 90 199 96")["ok"] is True
        frame2 = runtime._read(reader)
        assert frame2.seq > prev_seq
        assert tuple(int(v) for v in frame2.bgr[0, 0]) == (50, 90, 199)
        assert tuple(int(v) for v in frame2.bgr[719, 1279]) == (
            (50 + 1279) & 0xFF,
            (90 + 719) & 0xFF,
            199,
        )


def test_cpp_tcp_all_commands_wire_compatibility(cpp_bridge: _CppBridgeProc) -> None:
    assert cpp_bridge.cmd("connect 1")["ok"] is True
    assert cpp_bridge.cmd("publish 1 2 3 0")["ok"] is True

    with TcpClient(host="127.0.0.1", port=cpp_bridge.port, timeout=2.0) as client:
        pong = client.ping()
        assert pong["ok"] is True
        assert pong["bridge_version"] == 1
        assert pong["stream_connected"] is True
        assert os.path.samefile(pong["shm_path"], cpp_bridge.shm_path)
        assert pong["frame_seq"] >= 2

        # Verify bitmask alignment with libchiaki ChiakiControllerButton:
        # cross=1, l1=256, dpad_right=32
        client.set_state(
            buttons=[DualSenseButton.CROSS, DualSenseButton.L1, "dpad_right"],
            left_x=12345,
            left_y=-23456,
            right_x=-1000,
            right_y=2000,
            l2=180,
            r2=90,
            ttl_ms=120,
        )
        merged = cpp_bridge.cmd("merge 0")
        assert merged["buttons"] == (1 | 32 | 256)
        assert merged["left_x"] == 12345
        assert merged["left_y"] == -23456
        assert merged["right_x"] == -1000
        assert merged["right_y"] == 2000
        assert merged["l2"] == 180
        assert merged["r2"] == 90

        # Physical controller buttons merge via logical OR.
        merged_phys = cpp_bridge.cmd("merge 2")  # circle = 2
        assert merged_phys["buttons"] == (1 | 2 | 32 | 256)

        # Wait for TTL auto-zero.
        time.sleep(0.18)
        expired = cpp_bridge.cmd("merge 0")
        assert expired["buttons"] == 0
        assert expired["left_x"] == 0
        assert expired["l2"] == 0

        # Pulse and sweep_stick wire contracts.
        pulse_resp = client.pulse([DualSenseButton.DPAD_DOWN], hold_ms=35, after_ms=45)
        assert pulse_resp["ok"] is True
        assert pulse_resp["elapsed_ms"] >= 70

        sweep_resp = client.sweep_stick(left_x=24000, left_y=-12000, duration_ms=60)
        assert sweep_resp["ok"] is True
        assert cpp_bridge.cmd("merge 0")["left_x"] == 0

        # release_all clears active state immediately.
        client.set_state(buttons=["triangle"], ttl_ms=1000)
        assert cpp_bridge.cmd("merge 0")["buttons"] == 8
        assert client.release_all()["ok"] is True
        assert cpp_bridge.cmd("merge 0")["buttons"] == 0

        # Disconnecting stream rejects new inputs with "disconnected".
        assert cpp_bridge.cmd("connect 0")["ok"] is True
        with pytest.raises(BridgeCommandError, match="disconnected"):
            client.pulse(["cross"], hold_ms=35, after_ms=45)


def test_cpp_watchdog_preempts_inflight_pulse_and_triggers_ps(
    cpp_bridge: _CppBridgeProc,
) -> None:
    assert cpp_bridge.cmd("connect 1")["ok"] is True
    assert cpp_bridge.cmd("publish 5 5 5 0")["ok"] is True

    pulse_error: list[BaseException] = []
    started = threading.Event()

    with TcpClient(host="127.0.0.1", port=cpp_bridge.port, timeout=2.0) as client:
        def run_long_pulse() -> None:
            started.set()
            try:
                client.pulse([DualSenseButton.DPAD_RIGHT], hold_ms=400, after_ms=50)
            except BaseException as exc:  # noqa: BLE001
                pulse_error.append(exc)

        worker = threading.Thread(target=run_long_pulse)
        worker.start()
        started.wait(timeout=1.0)
        # Wait briefly so the C++ bridge has accepted the pulse.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if cpp_bridge.cmd("merge 0")["buttons"] == 32:
                break
            time.sleep(0.01)
        assert cpp_bridge.cmd("merge 0")["buttons"] == 32

        # Watchdog detects a mower displacement and triggers emergency_close_game
        # on its own thread-local socket.
        guard = Watchdog(client, lambda: None, interval=0.05, displacement=12.0)
        assert guard.check(GuardFrame(seq=1, mowers=(100.0, 100.0))) is False
        assert guard.check(GuardFrame(seq=2, mowers=(125.0, 100.0))) is True
        assert guard.reason == "mower_moved"
        assert guard.error is None

        # C++ bridge immediately switches to PS button (32768) and preempts the pulse.
        state = cpp_bridge.cmd("merge 0")
        assert state["buttons"] == 32768

        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert len(pulse_error) == 1
        assert isinstance(pulse_error[0], BridgeCommandError)
        assert "preempted" in str(pulse_error[0])


def test_cli_accepts_progress_option_after_subcommand(tmp_path: Path, capsys) -> None:
    progress = tmp_path / "after_subcmd_progress.json"
    assert cli.main(["status", "--progress", str(progress)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 38
    assert os.path.normpath(payload["path"]) == os.path.normpath(str(progress))

    assert cli.main(["complete", "SPUDOW!", "--progress", str(progress)]) == 0
    capsys.readouterr()
    assert cli.main(["--progress", str(progress), "status"]) == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["completed_count"] == 1
    assert "spudow" in payload2["completed"]
