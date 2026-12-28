from __future__ import annotations

import json
import mmap
import os
import platform
import queue
import shutil
import signal
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest

from pvz_agent.transport import (
    DEFAULT_SHM_PATH,
    FLAG_PAUSED_OR_STALE,
    FLAG_STREAM_CONNECTED,
    BridgeCommandError,
    BridgeConnectionError,
    BridgeProtocolError,
    DualSenseButton,
    Frame,
    MockBridge,
    ShmError,
    ShmFormatError,
    ShmReadError,
    ShmReader,
    TcpClient,
    normalize_buttons,
)
from pvz_agent.transport import shm_reader
from pvz_agent.transport.shm_reader import (
    FLAGS_OFFSET,
    HEADER_SIZE,
    HEADER_STRUCT,
    HEIGHT,
    MAGIC,
    MAX_READ_RETRIES,
    PIXEL_BYTES,
    PIXEL_FORMAT_BGR24,
    PROTOCOL_VERSION,
    SEQ_OFFSET,
    STRIDE,
    TIMESTAMP_US_OFFSET,
    TOTAL_SIZE,
    WIDTH,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_shm(
    path: Path,
    *,
    seq: int = 2,
    timestamp_us: int = 1_000_000,
    flags: int = FLAG_STREAM_CONNECTED,
    fill: tuple[int, int, int] = (7, 31, 211),
    magic: bytes = MAGIC,
    version: int = PROTOCOL_VERSION,
    width: int = WIDTH,
    height: int = HEIGHT,
    stride: int = STRIDE,
    pixel_format: int = PIXEL_FORMAT_BGR24,
) -> Path:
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
    pixels = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    pixels[...] = fill
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(pixels.tobytes())
    return path


def _write_shm_header_field(path: Path, offset: int, fmt: str, value: Any) -> None:
    with open(path, "r+b") as fh:
        fh.seek(offset)
        fh.write(struct.pack(fmt, value))


def _write_shm_pixel(
    path: Path, y: int, x: int, bgr: tuple[int, int, int]
) -> None:
    offset = HEADER_SIZE + (y * WIDTH + x) * 3
    with open(path, "r+b") as fh:
        fh.seek(offset)
        fh.write(bytes(bgr))


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _recv_json_line(
    conn: socket.socket,
    buf: bytearray,
    stop_event: Optional[threading.Event] = None,
) -> Optional[dict[str, Any]]:
    while True:
        newline = buf.find(b"\n")
        if newline >= 0:
            line = bytes(buf[:newline])
            del buf[: newline + 1]
            if not line.strip():
                continue
            return json.loads(line.decode("utf-8"))
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            if stop_event is not None and stop_event.is_set():
                return None
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)


def _send_json(conn: socket.socket, payload: dict[str, Any]) -> None:
    conn.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))


class _ReconnectServer:
    """Scripted TCP server for reconnect/no-replay tests.

    Connection 0: read one request, record it, close without replying.
    Connection 1: reply ok to two requests (ping, set_state), then close.
    Connection 2+: reply ok to all requests until stopped.
    """

    def __init__(self) -> None:
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.listener.settimeout(0.1)
        self.port = int(self.listener.getsockname()[1])
        self.received: list[tuple[int, dict[str, Any]]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _record(self, conn_index: int, request: dict[str, Any]) -> None:
        with self._lock:
            self.received.append((conn_index, request))

    def _run(self) -> None:
        conn_index = 0
        while not self._stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.1)
            with self._lock:
                self._conns.append(conn)
            try:
                buf = bytearray()
                if conn_index == 0:
                    req = _recv_json_line(conn, buf, self._stop)
                    if req is not None:
                        self._record(conn_index, req)
                    # Drop the connection without replying.
                elif conn_index == 1:
                    for _ in range(2):
                        req = _recv_json_line(conn, buf, self._stop)
                        if req is None:
                            break
                        self._record(conn_index, req)
                        _send_json(conn, {"id": req.get("id"), "ok": True})
                    # Close after two replies to simulate an idle disconnect.
                else:
                    while not self._stop.is_set():
                        req = _recv_json_line(conn, buf, self._stop)
                        if req is None:
                            break
                        self._record(conn_index, req)
                        _send_json(conn, {"id": req.get("id"), "ok": True})
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
            conn_index += 1

    def close(self) -> None:
        self._stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)


class _HangingServer:
    """Accepts a connection, records requests, and never replies (timeout test)."""

    def __init__(self) -> None:
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.listener.settimeout(0.1)
        self.port = int(self.listener.getsockname()[1])
        self.received: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.1)
            with self._lock:
                self._conns.append(conn)
            buf = bytearray()
            while not self._stop.is_set():
                try:
                    req = _recv_json_line(conn, buf, self._stop)
                except ValueError:
                    req = None
                if req is None:
                    if self._stop.is_set():
                        break
                    # Connection closed by client.
                    try:
                        conn.settimeout(0.01)
                        if conn.recv(1) == b"":
                            break
                    except OSError:
                        break
                    continue
                with self._lock:
                    self.received.append(req)
                # Intentionally never reply.

    def close(self) -> None:
        self._stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)


class _QueueServer:
    """Serves a scripted list of raw response bytes (or callables) on one conn."""

    def __init__(self, responses: list[Any]) -> None:
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(4)
        self.listener.settimeout(0.1)
        self.port = int(self.listener.getsockname()[1])
        self.responses = responses
        self.received: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._conns: list[socket.socket] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            conn, _ = self.listener.accept()
        except OSError:
            return
        conn.settimeout(0.1)
        with self._lock:
            self._conns.append(conn)
        buf = bytearray()
        try:
            for item in self.responses:
                req = _recv_json_line(conn, buf, self._stop)
                if req is None:
                    break
                with self._lock:
                    self.received.append(req)
                data = item(req) if callable(item) else item
                if isinstance(data, str):
                    data = data.encode("utf-8")
                conn.sendall(data)
            self._stop.wait(2.0)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self.listener.close()
        except OSError:
            pass
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._thread.join(timeout=1.0)


# --------------------------------------------------------------------------- #
# ShmReader
# --------------------------------------------------------------------------- #
def test_shm_reader_copy_reads_header_and_pixels(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(
        path,
        seq=2,
        timestamp_us=1234567,
        flags=FLAG_STREAM_CONNECTED | FLAG_PAUSED_OR_STALE,
    )
    _write_shm_pixel(path, 0, 0, (7, 31, 211))
    _write_shm_pixel(path, HEIGHT - 1, WIDTH - 1, (1, 2, 3))

    with ShmReader(path) as reader:
        assert reader.closed is False
        frame = reader.read()
        assert isinstance(frame, Frame)
        assert frame.seq == 2
        assert frame.timestamp_us == 1234567
        assert frame.flags == FLAG_STREAM_CONNECTED | FLAG_PAUSED_OR_STALE
        assert frame.stream_connected is True
        assert frame.paused_or_stale is True
        assert frame.bgr.shape == (HEIGHT, WIDTH, 3)
        assert frame.bgr.dtype == np.uint8
        assert frame.bgr.flags.c_contiguous
        assert frame.bgr[0, 0].tolist() == [7, 31, 211]
        assert frame.bgr[HEIGHT - 1, WIDTH - 1].tolist() == [1, 2, 3]
        assert frame.bgr[360, 640].tolist() == [7, 31, 211]

        # copy=True owns its memory: later shared-memory writes do not mutate it.
        _write_shm_pixel(path, 0, 0, (9, 8, 7))
        assert frame.bgr[0, 0].tolist() == [7, 31, 211]

    assert reader.closed is True
    with pytest.raises(ShmError):
        reader.read()


def test_shm_reader_unsafe_live_zero_copy(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(path, seq=2, timestamp_us=42, flags=FLAG_STREAM_CONNECTED)

    with ShmReader(path) as reader:
        live = reader.read(copy=False)
        assert live.seq == 2
        assert live.timestamp_us == 42
        assert live.flags == FLAG_STREAM_CONNECTED
        assert live.bgr.shape == (HEIGHT, WIDTH, 3)
        assert live.bgr[0, 0].tolist() == [7, 31, 211]

        # Mutating the mapped file is visible immediately through the live view.
        _write_shm_pixel(path, 0, 0, (9, 8, 7))
        _write_shm_pixel(path, HEIGHT - 1, WIDTH - 1, (4, 5, 6))
        assert live.bgr[0, 0].tolist() == [9, 8, 7]
        assert live.bgr[HEIGHT - 1, WIDTH - 1].tolist() == [4, 5, 6]

        copied = reader.read(copy=True)
        assert copied.bgr[0, 0].tolist() == [9, 8, 7]
        _write_shm_pixel(path, 0, 0, (1, 2, 3))
        assert copied.bgr[0, 0].tolist() == [9, 8, 7]
        assert live.bgr[0, 0].tolist() == [1, 2, 3]

        # Unsafe live read does not reject an odd (in-progress) sequence.
        _write_shm_header_field(path, SEQ_OFFSET, "<Q", 5)
        odd = reader.read(copy=False)
        assert odd.seq == 5


def test_shm_reader_default_path_uses_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "env_frame.shm"
    _write_shm(path)
    monkeypatch.setenv("PVZ_BRIDGE_SHM_PATH", str(path))
    reader = ShmReader()
    assert os.fspath(reader.path) == str(path)
    with reader:
        assert reader.read().bgr[0, 0].tolist() == [7, 31, 211]

    monkeypatch.delenv("PVZ_BRIDGE_SHM_PATH", raising=False)
    assert os.fspath(ShmReader().path) == DEFAULT_SHM_PATH


def test_shm_reader_seqlock_retries_odd_then_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(path, seq=1, timestamp_us=111, fill=(1, 1, 1))
    pauses: list[int] = []

    def fake_pause(attempt: int) -> None:
        pauses.append(attempt)
        if len(pauses) == 1:
            # Writer finishes while the reader backs off.
            _write_shm(path, seq=2, timestamp_us=222, fill=(22, 33, 44))

    monkeypatch.setattr(shm_reader, "_retry_pause", fake_pause)
    with ShmReader(path) as reader:
        frame = reader.read()
    assert pauses == [0]
    assert frame.seq == 2
    assert frame.timestamp_us == 222
    assert np.all(frame.bgr == np.array([22, 33, 44], dtype=np.uint8))


def test_shm_reader_seqlock_mismatch_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(path, seq=2, timestamp_us=777, fill=(7, 31, 211))
    real_read_u64 = shm_reader._read_u64
    seq_reads = iter([2, 4, 2, 2])
    pauses: list[int] = []

    def fake_read_u64(mm: mmap.mmap, offset: int) -> int:
        if offset == SEQ_OFFSET:
            return next(seq_reads)
        return real_read_u64(mm, offset)

    monkeypatch.setattr(shm_reader, "_read_u64", fake_read_u64)
    monkeypatch.setattr(shm_reader, "_retry_pause", lambda attempt: pauses.append(attempt))

    with ShmReader(path) as reader:
        frame = reader.read()
    assert pauses == [0]
    assert frame.seq == 2
    assert frame.timestamp_us == 777
    assert frame.bgr[0, 0].tolist() == [7, 31, 211]


def test_shm_reader_gives_up_after_five_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(path, seq=1)
    pauses: list[int] = []
    monkeypatch.setattr(shm_reader, "_retry_pause", lambda attempt: pauses.append(attempt))

    with ShmReader(path) as reader:
        with pytest.raises(ShmReadError):
            reader.read(copy=True)
    assert MAX_READ_RETRIES == 5
    assert len(pauses) == 5


def test_shm_reader_concurrent_writer_never_tears(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    _write_shm(path, seq=0, timestamp_us=0, fill=(0, 0, 0))
    stop = threading.Event()
    writer_error: list[BaseException] = []

    def writer() -> None:
        fd = os.open(path, os.O_RDWR)
        try:
            mm = mmap.mmap(fd, TOTAL_SIZE, access=mmap.ACCESS_WRITE)
            view = np.frombuffer(
                mm, dtype=np.uint8, count=PIXEL_BYTES, offset=HEADER_SIZE
            )
            gen = 0
            try:
                while not stop.is_set():
                    gen += 1
                    fill = gen % 251
                    seq = struct.unpack_from("<Q", mm, SEQ_OFFSET)[0]
                    odd = seq if (seq & 1) else seq + 1
                    struct.pack_into("<Q", mm, SEQ_OFFSET, odd)
                    shm_reader.memory_barrier()
                    view[:] = fill
                    struct.pack_into("<Q", mm, TIMESTAMP_US_OFFSET, gen)
                    shm_reader.memory_barrier()
                    struct.pack_into("<Q", mm, SEQ_OFFSET, odd + 1)
                    shm_reader.memory_barrier()
                    time.sleep(0.0003)
            finally:
                try:
                    mm.close()
                except BufferError:
                    pass
        except BaseException as exc:  # pragma: no cover - diagnostic
            writer_error.append(exc)
        finally:
            os.close(fd)

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        with ShmReader(path) as reader:
            seen = 0
            attempts = 0
            while seen < 30 and attempts < 200:
                attempts += 1
                try:
                    frame = reader.read(copy=True)
                except ShmReadError:
                    continue
                assert frame.seq % 2 == 0
                expected = frame.timestamp_us % 251
                assert int(frame.bgr[0, 0, 0]) == expected
                assert int(frame.bgr.min()) == expected
                assert int(frame.bgr.max()) == expected
                seen += 1
            assert seen == 30
    finally:
        stop.set()
        thread.join(timeout=2.0)
    assert not writer_error, writer_error


def test_arm64_memory_barrier_is_real() -> None:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        assert shm_reader._MEMORY_BARRIER is not shm_reader._noop_barrier
    # Must be callable everywhere.
    shm_reader.memory_barrier()
    shm_reader.arm64_barrier()


def test_shm_reader_format_errors_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ShmReader(tmp_path / "missing.shm").read()

    too_small = tmp_path / "small.shm"
    too_small.write_bytes(b"\x00" * 100)
    with pytest.raises(ShmFormatError) as excinfo:
        ShmReader(too_small).read()
    assert isinstance(excinfo.value, ValueError)

    bad_cases = [
        {"magic": b"BADMAGIC"},
        {"version": 2},
        {"width": 1920},
        {"height": 1080},
        {"stride": 1280 * 4},
        {"pixel_format": 2},
    ]
    for index, kwargs in enumerate(bad_cases):
        path = tmp_path / f"bad_{index}.shm"
        _write_shm(path, **kwargs)
        with pytest.raises(ShmFormatError):
            ShmReader(path).read()


# --------------------------------------------------------------------------- #
# DualSenseButton / validation
# --------------------------------------------------------------------------- #
def test_dualsense_button_str_enum() -> None:
    expected = {
        "cross",
        "circle",
        "square",
        "triangle",
        "dpad_up",
        "dpad_down",
        "dpad_left",
        "dpad_right",
        "l1",
        "r1",
        "l3",
        "r3",
        "options",
        "share",
        "ps",
        "touchpad",
    }
    assert {button.value for button in DualSenseButton} == expected
    assert len(list(DualSenseButton)) == 16
    assert DualSenseButton.CROSS == "cross"
    assert isinstance(DualSenseButton.CROSS, str)
    assert str(DualSenseButton.DPAD_RIGHT) == "dpad_right"
    assert DualSenseButton("circle") is DualSenseButton.CIRCLE
    assert json.dumps(DualSenseButton.L1) == '"l1"'

    assert normalize_buttons([DualSenseButton.L1, "l1", "CROSS", " r1 "]) == [
        "l1",
        "cross",
        "r1",
    ]
    assert normalize_buttons("cross") == ["cross"]
    assert normalize_buttons(None) == []
    with pytest.raises(ValueError):
        normalize_buttons(["not_a_button"])
    with pytest.raises(ValueError):
        normalize_buttons([123])  # type: ignore[list-item]


def test_tcp_client_validation_happens_before_network(tmp_path: Path) -> None:
    with MockBridge(tmp_path / "frame.shm") as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            with pytest.raises(ValueError):
                client.pulse(["bogus"])
            with pytest.raises(ValueError):
                client.set_state(["l1"], left_x=40000)
            with pytest.raises(ValueError):
                client.set_state(["l1"], left_y=-40000)
            with pytest.raises(ValueError):
                client.set_state(["l1"], right_x=40000)
            with pytest.raises(ValueError):
                client.set_state(["l1"], right_y=40000)
            with pytest.raises(ValueError):
                client.set_state(["l1"], l2=256)
            with pytest.raises(ValueError):
                client.set_state(["l1"], r2=-1)
            with pytest.raises(ValueError):
                client.set_state(["l1"], ttl_ms=5001)
            with pytest.raises(ValueError):
                client.set_state(["l1"], ttl_ms=-1)
            with pytest.raises(ValueError):
                client.pulse(["cross"], hold_ms=-1)
            with pytest.raises(ValueError):
                client.pulse(["cross"], after_ms=-1)
            with pytest.raises(ValueError):
                client.sweep_stick(0, 32768)
            with pytest.raises(ValueError):
                client.sweep_stick(-32769, 0)
            with pytest.raises(ValueError):
                client.sweep_stick(0, 0, duration_ms=-1)
            assert bridge.history == []


def test_tcp_client_env_defaults_and_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with MockBridge(tmp_path / "frame.shm") as bridge:
        monkeypatch.setenv("PVZ_BRIDGE_HOST", "127.0.0.1")
        monkeypatch.setenv("PVZ_BRIDGE_PORT", str(bridge.port))
        client = TcpClient()
        assert client.host == "127.0.0.1"
        assert client.port == bridge.port
        assert client.ping()["ok"] is True
        client.close()
        client.close()  # idempotent
        with pytest.raises(BridgeConnectionError):
            client.ping()


# --------------------------------------------------------------------------- #
# MockBridge + TcpClient
# --------------------------------------------------------------------------- #
def test_mock_bridge_publish_and_reader(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        assert bridge.port > 0
        assert path.exists()
        assert path.stat().st_size == TOTAL_SIZE

        first = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
        first[...] = (7, 31, 211)
        with ShmReader(path) as reader:
            initial = reader.read()
            assert initial.seq == 0
            assert initial.bgr[0, 0].tolist() == [0, 0, 0]

            seq1 = bridge.publish(first)
            assert seq1 == 2
            frame = reader.read()
            assert frame.seq == 2
            assert frame.timestamp_us > 0
            assert frame.flags & FLAG_STREAM_CONNECTED
            assert frame.stream_connected is True
            assert np.all(frame.bgr == np.array([7, 31, 211], dtype=np.uint8))

            live = reader.read(copy=False)
            second = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
            second[...] = (1, 2, 3)
            seq2 = bridge.publish(second)
            assert seq2 == 4
            # Live view tracks the new frame; the earlier copy stays intact.
            assert live.bgr[0, 0].tolist() == [1, 2, 3]
            assert frame.bgr[0, 0].tolist() == [7, 31, 211]

            with pytest.raises(ValueError):
                bridge.publish(np.zeros((10, 10, 3), dtype=np.uint8))
            with pytest.raises(ValueError):
                bridge.publish(np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32))
    assert not path.exists()


def test_ping_and_history(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            response = client.ping()
            assert response["ok"] is True
            assert response["bridge_version"] == PROTOCOL_VERSION
            assert response["stream_connected"] is True
            assert response["frame_seq"] == 0
            assert os.path.realpath(response["shm_path"]) == os.path.realpath(str(path))

            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            frame[...] = (7, 31, 211)
            assert bridge.publish(frame) == 2
            assert client.ping()["frame_seq"] == 2

        assert [entry["cmd"] for entry in bridge.history] == ["ping", "ping"]
        assert bridge.history[0].cmd == "ping"
        assert bridge.history[0]["id"] == 1
        assert bridge.history[1]["id"] == 2
        assert all(entry["ok"] is True for entry in bridge.history)


def test_pulse_defaults_press_and_release(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            result: dict[str, Any] = {}

            def run_pulse() -> None:
                result["response"] = client.pulse(["cross"])

            thread = threading.Thread(target=run_pulse, daemon=True)
            thread.start()
            bridge.wait_until(lambda s: "cross" in s["buttons"], timeout=1.0)
            thread.join(timeout=2.0)
            assert not thread.is_alive()

            response = result["response"]
            assert response["ok"] is True
            assert response["elapsed_ms"] >= 70  # nominal 35 + 45 = 80ms
            assert response["elapsed_ms"] < 1000

            entry = bridge.history[-1]
            assert entry["cmd"] == "pulse"
            assert entry["buttons"] == ["cross"]
            assert entry["hold_ms"] == 35
            assert entry["after_ms"] == 45
            assert entry["ok"] is True

            bridge.wait_until(lambda s: "cross" not in s["buttons"], timeout=1.0)
            event_names = [event["event"] for event in bridge.events]
            assert "pulse_press" in event_names
            assert "pulse_release" in event_names
            press = next(e for e in bridge.events if e["event"] == "pulse_press")
            release = next(e for e in bridge.events if e["event"] == "pulse_release")
            assert release["time"] - press["time"] >= 0.025


def test_pulse_custom_duration_and_enum_buttons(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            result: dict[str, Any] = {}

            def run_pulse() -> None:
                result["response"] = client.pulse(
                    [DualSenseButton.CIRCLE, "square"], hold_ms=100, after_ms=50
                )

            thread = threading.Thread(target=run_pulse, daemon=True)
            thread.start()
            snap = bridge.wait_until(
                lambda s: "circle" in s["buttons"] and "square" in s["buttons"],
                timeout=1.0,
            )
            assert snap["pulse_active"] is True
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            response = result["response"]
            assert response["ok"] is True
            assert response["elapsed_ms"] >= 130
            assert bridge.history[-1]["buttons"] == ["circle", "square"]
            assert bridge.history[-1]["hold_ms"] == 100
            assert bridge.history[-1]["after_ms"] == 50
            bridge.wait_until(lambda s: not s["buttons"], timeout=1.0)


def test_set_state_sustained_ttl_renew_and_release(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            assert (
                client.set_state(
                    [DualSenseButton.L1, "r1"],
                    left_x=1234,
                    left_y=-2345,
                    right_x=300,
                    right_y=-400,
                    l2=12,
                    r2=34,
                    ttl_ms=400,
                )["ok"]
                is True
            )
            snap = bridge.snapshot()
            assert snap["buttons"] == ["l1", "r1"]
            assert (snap["left_x"], snap["left_y"]) == (1234, -2345)
            assert (snap["right_x"], snap["right_y"]) == (300, -400)
            assert (snap["l2"], snap["r2"]) == (12, 34)
            assert snap["ttl_active"] is True
            assert snap["ttl_remaining_ms"] > 0

            # Renew before the original TTL expires and change part of the state.
            time.sleep(0.05)
            client.set_state(["l1"], left_x=100, ttl_ms=800)
            time.sleep(0.42)  # past the original 400ms deadline, inside renewal
            snap = bridge.snapshot()
            assert snap["buttons"] == ["l1"]
            assert snap["left_x"] == 100
            assert snap["left_y"] == 0
            assert snap["ttl_active"] is True

            # release_all clears sustained state immediately.
            assert client.release_all()["ok"] is True
            snap = bridge.snapshot()
            assert snap["buttons"] == []
            assert (snap["left_x"], snap["left_y"]) == (0, 0)
            assert snap["ttl_active"] is False
            assert any(e["event"] == "release_all" for e in bridge.events)

            # A fresh short-TTL state expires automatically and zeroes everything.
            client.set_state(["triangle"], left_x=-50, l2=9, ttl_ms=80)
            assert "triangle" in bridge.pressed_buttons
            expired = bridge.wait_until(
                lambda s: not s["buttons"] and not s["ttl_active"], timeout=2.0
            )
            assert expired["left_x"] == 0
            assert expired["l2"] == 0
            assert any(e["event"] == "ttl_expired" for e in bridge.events)

            cmds = [entry["cmd"] for entry in bridge.history]
            assert cmds == ["set_state", "set_state", "release_all", "set_state"]


def test_sweep_stick_deflects_and_recenters(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with TcpClient("127.0.0.1", bridge.port) as client:
            result: dict[str, Any] = {}

            def run_sweep() -> None:
                result["response"] = client.sweep_stick(24000, -12000, duration_ms=150)

            thread = threading.Thread(target=run_sweep, daemon=True)
            thread.start()
            snap = bridge.wait_until(
                lambda s: s["left_x"] == 24000 and s["left_y"] == -12000,
                timeout=1.0,
            )
            assert snap["sweep_active"] is True
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert result["response"]["ok"] is True
            bridge.wait_until(
                lambda s: s["left_x"] == 0
                and s["left_y"] == 0
                and not s["sweep_active"],
                timeout=1.0,
            )
            entry = bridge.history[-1]
            assert entry["cmd"] == "sweep_stick"
            assert entry["left_x"] == 24000
            assert entry["left_y"] == -12000
            assert entry["duration_ms"] == 150
            names = [event["event"] for event in bridge.events]
            assert "sweep_start" in names
            assert "sweep_end" in names


@pytest.mark.parametrize("shared,cmd", [(True, "pulse"), (False, "pulse"), (True, "sweep")])
def test_emergency_preempts_and_latches(tmp_path, shared, cmd):
    from concurrent.futures import ThreadPoolExecutor

    with MockBridge(tmp_path / "frame.shm") as bridge, TcpClient(port=bridge.port) as client, \
            TcpClient(port=bridge.port) as second, ThreadPoolExecutor(1) as pool:
        if cmd == "pulse":
            future = pool.submit(client.pulse, ["cross"], 2000, 2000)
        else:
            future = pool.submit(client.sweep_stick, 20000, 20000, 2000)
        bridge.wait_until(lambda s: s[cmd + "_active"])
        start = time.monotonic()
        assert (client if shared else second).emergency_close_game()["ok"]
        with pytest.raises(BridgeCommandError, match="preempted"):
            future.result(timeout=1.5)
        assert time.monotonic() - start < 1.5
        snap = bridge.snapshot()
        assert snap["buttons"] == [] and not snap[cmd + "_active"]
        assert (snap["left_x"], snap["left_y"]) == (0, 0)
        assert cmd + "_preempted" in [e["event"] for e in bridge.events]
        with pytest.raises(BridgeCommandError, match="busy"):
            client.pulse(["cross"])
        client.release_all()
        assert client.pulse(["cross"], 10, 10)["ok"]


def test_mock_refuses_existing_file(tmp_path):
    path = tmp_path / "existing"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        MockBridge(path)
    assert path.read_bytes() == b"keep"


def test_tcp_client_auto_reconnect_without_replaying_side_effects(
    tmp_path: Path,
) -> None:
    server = _ReconnectServer()
    client = TcpClient("127.0.0.1", server.port, timeout=1.0)
    try:
        # Connection 0: the bridge dies after receiving pulse; client must
        # raise and must NOT resend pulse on the next connection.
        with pytest.raises(BridgeConnectionError):
            client.pulse(["cross"], hold_ms=1, after_ms=1)
        assert [req["cmd"] for _, req in server.received] == ["pulse"]

        # Connection 1: ping and set_state succeed, then server closes.
        assert client.ping()["ok"] is True
        assert client.set_state(["l1"], ttl_ms=100)["ok"] is True

        # Give the FIN time to arrive; the client detects the dead idle socket
        # and transparently opens connection 2 for release_all.
        time.sleep(0.1)
        assert client.release_all()["ok"] is True

        received = list(server.received)
        commands = [req["cmd"] for _, req in received]
        assert commands == ["pulse", "ping", "set_state", "release_all"]
        assert commands.count("pulse") == 1
        conn_indices = [index for index, _ in received]
        assert conn_indices == [0, 1, 1, 2]
        assert received[1][1]["id"] == 2
        assert received[2][1]["id"] == 3
        assert received[3][1]["id"] == 4
    finally:
        client.close()
        server.close()


def test_tcp_client_timeout_does_not_replay() -> None:
    server = _HangingServer()
    client = TcpClient("127.0.0.1", server.port, timeout=0.15)
    try:
        with pytest.raises(BridgeConnectionError):
            client.pulse(["cross"], hold_ms=1, after_ms=0)
        time.sleep(0.1)
        with server._lock:
            commands = [req["cmd"] for req in server.received]
        assert commands == ["pulse"]
    finally:
        client.close()
        server.close()


def test_tcp_client_connection_refused() -> None:
    port = _free_port()
    with TcpClient("127.0.0.1", port, timeout=0.3) as client:
        with pytest.raises(BridgeConnectionError):
            client.ping()


def test_tcp_client_protocol_and_command_errors() -> None:
    # Invalid JSON response -> BridgeProtocolError.
    server = _QueueServer([b"not-json\n"])
    try:
        with TcpClient("127.0.0.1", server.port, timeout=0.5) as client:
            with pytest.raises(BridgeProtocolError):
                client.ping()
    finally:
        server.close()

    # Mismatched response id -> BridgeProtocolError.
    server = _QueueServer([b'{"id":999,"ok":true}\n'])
    try:
        with TcpClient("127.0.0.1", server.port, timeout=0.5) as client:
            with pytest.raises(BridgeProtocolError):
                client.ping()
    finally:
        server.close()

    # ok:false -> BridgeCommandError; connection stays usable for next command.
    server = _QueueServer(
        [
            lambda req: (
                json.dumps(
                    {"id": req.get("id"), "ok": False, "error": "bad button"}
                )
                + "\n"
            ).encode("utf-8"),
            lambda req: (
                json.dumps({"id": req.get("id"), "ok": True}) + "\n"
            ).encode("utf-8"),
        ]
    )
    try:
        with TcpClient("127.0.0.1", server.port, timeout=0.5) as client:
            with pytest.raises(BridgeCommandError) as excinfo:
                client.pulse(["cross"])
            assert excinfo.value.response is not None
            assert excinfo.value.response["error"] == "bad button"
            assert client.release_all()["ok"] is True
        assert [req["cmd"] for req in server.received] == ["pulse", "release_all"]
    finally:
        server.close()


def test_mock_bridge_rejects_bad_requests(tmp_path: Path) -> None:
    path = tmp_path / "frame.shm"
    with MockBridge(path) as bridge:
        with socket.create_connection(("127.0.0.1", bridge.port), timeout=1.0) as conn:
            conn.sendall(b"not json\n")
            conn.sendall(
                b'{"id": 10, "cmd": "pulse", "buttons": ["nope"]}\n'
            )
            conn.sendall(
                b'{"id": 11, "cmd": "set_state", "left_x": 99999}\n'
            )
            conn.sendall(b'{"id": 12, "cmd": "unknown_cmd"}\n')
            conn.sendall(b'{"id": 13, "cmd": "ping"}\n')
            fh = conn.makefile("rb")
            responses = [json.loads(fh.readline().decode()) for _ in range(5)]
        assert responses[0]["ok"] is False
        assert responses[1]["ok"] is False
        assert responses[2]["ok"] is False
        assert responses[3]["ok"] is False
        assert "unknown command" in responses[3]["error"]
        assert responses[4]["ok"] is True
        assert responses[4]["id"] == 13


# --------------------------------------------------------------------------- #
# Real C++ bridge cross-process interop
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = REPO_ROOT / "bridge"


def _wait_ready_line(proc: subprocess.Popen[str], timeout: float = 10.0) -> tuple[int, list[str]]:
    lines: list[str] = []
    q: "queue.Queue[Optional[str]]" = queue.Queue()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = max(0.01, deadline - time.monotonic())
        try:
            line = q.get(timeout=min(0.2, remaining))
        except queue.Empty:
            if proc.poll() is not None:
                break
            continue
        if line is None:
            break
        lines.append(line.rstrip("\r\n"))
        parts = line.strip().split()
        if len(parts) == 2 and parts[0] == "READY":
            try:
                return int(parts[1]), lines
            except ValueError:
                pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
    stderr = proc.stderr.read() if proc.stderr is not None else ""
    raise AssertionError(
        f"C++ test bridge did not print 'READY <port>'; "
        f"stdout={lines!r} stderr={stderr!r} returncode={proc.returncode}"
    )


def _wait_for_cpp_frame(path: Path, timeout: float = 5.0) -> Frame:
    expected = np.array([7, 31, 211], dtype=np.uint8)
    deadline = time.monotonic() + timeout
    last_error: Optional[BaseException] = None
    reader: Optional[ShmReader] = None
    try:
        while time.monotonic() < deadline:
            if reader is None:
                try:
                    reader = ShmReader(path)
                    reader.__enter__()
                except (OSError, ShmError) as exc:
                    last_error = exc
                    time.sleep(0.02)
                    continue
            try:
                frame = reader.read(copy=True)
            except ShmReadError as exc:
                last_error = exc
                time.sleep(0.01)
                continue
            if frame.seq > 0 and np.all(frame.bgr == expected):
                # Exercise the unsafe zero-copy path on the same C++ mapping.
                live = reader.read(copy=False)
                assert live.bgr.shape == (HEIGHT, WIDTH, 3)
                assert live.bgr[0, 0].tolist() == [7, 31, 211]
                assert live.bgr[HEIGHT - 1, WIDTH - 1].tolist() == [7, 31, 211]
                return frame
            time.sleep(0.01)
        raise AssertionError(
            f"no static BGR [7, 31, 211] frame from C++ bridge within {timeout}s; "
            f"last_error={last_error!r}"
        )
    finally:
        if reader is not None:
            reader.close()


def test_cpp_bridge_cross_process_interop(tmp_path: Path) -> None:
    clang = shutil.which("clang++")
    if clang is None:
        pytest.skip("clang++ is not available")

    binary = tmp_path / "pvz_bridge_test"
    compile_result = subprocess.run(
        [
            clang,
            "-std=c++17",
            str(BRIDGE_DIR / "pvz_bridge.cpp"),
            str(BRIDGE_DIR / "test_bridge.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert compile_result.returncode == 0, (
        f"clang++ failed:\nstdout:\n{compile_result.stdout}\n"
        f"stderr:\n{compile_result.stderr}"
    )
    assert binary.exists()

    shm_path = tmp_path / "cpp_frame.shm"
    env = dict(os.environ)
    env["PVZ_BRIDGE_SHM_PATH"] = str(shm_path)
    env["PVZ_BRIDGE_PORT"] = "0"

    proc = subprocess.Popen(
        [str(binary), "--serve"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    client: Optional[TcpClient] = None
    try:
        port, _lines = _wait_ready_line(proc)
        assert 0 < port < 65536

        client = TcpClient("127.0.0.1", port, timeout=5.0)
        ping = client.ping()
        assert ping["ok"] is True
        assert ping["bridge_version"] == PROTOCOL_VERSION
        assert isinstance(ping["stream_connected"], bool)
        assert isinstance(ping["frame_seq"], int)
        assert os.path.realpath(ping["shm_path"]) == os.path.realpath(str(shm_path))

        frame = _wait_for_cpp_frame(shm_path)
        assert frame.seq > 0
        assert frame.seq % 2 == 0
        assert frame.timestamp_us > 0
        assert isinstance(frame.flags, int)
        assert frame.bgr.shape == (HEIGHT, WIDTH, 3)
        assert frame.bgr.dtype == np.uint8
        assert np.all(frame.bgr == np.array([7, 31, 211], dtype=np.uint8))

        pulse = client.pulse(["cross"], hold_ms=20, after_ms=20)
        assert pulse["ok"] is True
        assert isinstance(pulse["elapsed_ms"], int)
        assert pulse["elapsed_ms"] >= 20

        assert (
            client.set_state(
                ["l1"], left_x=1000, left_y=-1000, l2=10, r2=20, ttl_ms=200
            )["ok"]
            is True
        )
        assert client.sweep_stick(24000, -12000, duration_ms=30)["ok"] is True
        assert client.release_all()["ok"] is True
        assert client.emergency_close_game()["ok"] is True
        assert client.ping()["ok"] is True

        client.close()
        client = None
        proc.send_signal(signal.SIGTERM)
        try:
            returncode = proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
            pytest.fail("C++ test bridge did not exit after SIGTERM")
        assert returncode in (0, -signal.SIGTERM), (
            f"unexpected exit code after SIGTERM: {returncode}; "
            f"stderr={proc.stderr.read() if proc.stderr else ''!r}"
        )
    finally:
        if client is not None:
            client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            shm_path.unlink(missing_ok=True)
        except OSError:
            pass
