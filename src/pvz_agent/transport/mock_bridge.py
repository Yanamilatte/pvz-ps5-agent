"""In-process mock of the ``pvz-bridge`` IPC bridge.

``MockBridge`` provides the real shared-memory frame format and a real TCP
JSON-lines server on ``127.0.0.1`` so the Python transport layer can be tested
end-to-end without chiaki-ng or a PS5.

It models:

* seqlock-protected BGR frame publishing (``publish``),
* sustained virtual controller state with TTL auto-zeroing,
* atomic short pulses (``pulse``),
* timed left-stick sweeps (``sweep_stick``),
* ``release_all``,
* concurrent ``emergency_close_game`` preemption of an in-flight pulse/sweep,
* a command ``history`` and state-transition ``events`` log.
"""

from __future__ import annotations

import json
import mmap
import numbers
import os
import socket
import struct
import threading
import time
from typing import Any, Callable, Optional, Union

import numpy as np

from .shm_reader import (
    FLAGS_OFFSET,
    FLAG_STREAM_CONNECTED,
    HEADER_SIZE,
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
    default_shm_path,
    memory_barrier,
)
from .tcp_client import BUTTON_VALUES, normalize_buttons

DEFAULT_HOST = "127.0.0.1"
DEFAULT_TTL_MS = 500
MAX_TTL_MS = 5000


class HistoryEntry(dict):
    """A command history entry; supports both ``entry["cmd"]`` and ``entry.cmd``."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class MockBridge:
    """Local mock bridge with shared-memory frames and a TCP control server.

    Parameters
    ----------
    path:
        Shared-memory file path.  ``None`` uses ``$PVZ_BRIDGE_SHM_PATH`` or
        ``/tmp/pvz_ps5_frame.shm``.
    port:
        TCP port on ``127.0.0.1``; ``0`` selects an ephemeral port exposed via
        :attr:`port`.

    Use as a context manager; the TCP server, background threads, mmap and
    shared-memory file are cleaned up on exit.
    """

    def __init__(
        self,
        path: Optional[Union[str, os.PathLike[str]]] = None,
        port: int = 0,
    ) -> None:
        self.path = default_shm_path() if path is None else path
        self._path_str = os.fspath(self.path)
        self._owned_file = None
        self.port = 0
        self.history: list[HistoryEntry] = []
        self.events: list[dict[str, Any]] = []

        self._closed = False
        self._busy_until = 0.0
        self._stop_event = threading.Event()
        self._write_lock = threading.Lock()
        self._mm: Optional[mmap.mmap] = None
        self._pixels: Optional[np.ndarray] = None

        self._listener: Optional[socket.socket] = None
        self._conn_lock = threading.Lock()
        self._conns: set[socket.socket] = set()
        self._conn_threads: set[threading.Thread] = set()

        # Virtual controller state, protected by _cond.
        self._cond = threading.Condition(threading.RLock())
        self._held_buttons: set[str] = set()
        self._pulse_counts: dict[str, int] = {}
        self._sweep: Optional[tuple[int, int, int]] = None
        self._sweep_seq = 0
        self._held_left_x = 0
        self._held_left_y = 0
        self._held_right_x = 0
        self._held_right_y = 0
        self._held_l2 = 0
        self._held_r2 = 0
        self._deadline: Optional[float] = None
        self._preempt_gen = 0

        self._accept_thread: Optional[threading.Thread] = None
        self._ttl_thread: Optional[threading.Thread] = None

        try:
            self._setup_shm()
            self._setup_server(port)
        except Exception:
            self._cleanup_resources()
            raise

        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="pvz-mock-bridge-accept", daemon=True
        )
        self._ttl_thread = threading.Thread(
            target=self._ttl_loop, name="pvz-mock-bridge-ttl", daemon=True
        )
        self._accept_thread.start()
        self._ttl_thread.start()

    # ------------------------------------------------------------------ #
    # Shared memory
    # ------------------------------------------------------------------ #
    def _setup_shm(self) -> None:
        fd = os.open(
            self._path_str, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600
        )
        try:
            self._owned_file = os.fstat(fd)
            os.ftruncate(fd, TOTAL_SIZE)
            mm = mmap.mmap(fd, TOTAL_SIZE, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)

        header = HEADER_STRUCT.pack(
            MAGIC,
            PROTOCOL_VERSION,
            WIDTH,
            HEIGHT,
            STRIDE,
            PIXEL_FORMAT_BGR24,
            FLAG_STREAM_CONNECTED,
            0,
            0,
            b"\x00" * 16,
        )
        mm[0:HEADER_SIZE] = header
        self._mm = mm
        self._pixels = np.frombuffer(
            mm, dtype=np.uint8, count=PIXEL_BYTES, offset=HEADER_SIZE
        ).reshape(HEIGHT, WIDTH, 3)

    def publish(
        self,
        bgr: np.ndarray,
        flags: Optional[int] = None,
    ) -> int:
        """Publish a ``(720, 1280, 3)`` uint8 BGR frame via seqlock.

        Returns the committed (even) sequence number.
        """

        arr = np.asarray(bgr)
        if arr.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(
                f"bgr frame must have shape {(HEIGHT, WIDTH, 3)}, got {arr.shape}"
            )
        if arr.dtype != np.uint8:
            raise ValueError(f"bgr frame must have dtype uint8, got {arr.dtype}")
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)

        with self._write_lock:
            mm = self._mm
            pixels = self._pixels
            if mm is None or pixels is None:
                raise RuntimeError("MockBridge is closed")

            seq = struct.unpack_from("<Q", mm, SEQ_OFFSET)[0]
            odd_seq = seq if (seq & 1) else seq + 1
            struct.pack_into("<Q", mm, SEQ_OFFSET, odd_seq)
            memory_barrier()

            np.copyto(pixels, arr)
            timestamp_us = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000
            struct.pack_into("<Q", mm, TIMESTAMP_US_OFFSET, timestamp_us)
            if flags is not None:
                struct.pack_into("<I", mm, FLAGS_OFFSET, int(flags) & 0xFFFFFFFF)

            memory_barrier()
            even_seq = odd_seq + 1
            struct.pack_into("<Q", mm, SEQ_OFFSET, even_seq)
            memory_barrier()
            return even_seq

    def _current_seq(self) -> int:
        with self._write_lock:
            mm = self._mm
            if mm is None:
                return 0
            return int(struct.unpack_from("<Q", mm, SEQ_OFFSET)[0])

    def _current_flags(self) -> int:
        with self._write_lock:
            mm = self._mm
            if mm is None:
                return 0
            return int(struct.unpack_from("<I", mm, FLAGS_OFFSET)[0])

    # ------------------------------------------------------------------ #
    # Virtual controller state
    # ------------------------------------------------------------------ #
    def _clear_locked(self) -> None:
        self._held_buttons.clear()
        self._pulse_counts.clear()
        self._sweep = None
        self._held_left_x = 0
        self._held_left_y = 0
        self._held_right_x = 0
        self._held_right_y = 0
        self._held_l2 = 0
        self._held_r2 = 0
        self._deadline = None

    def _expire_locked(self) -> bool:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self._deadline = None
            self._held_buttons.clear()
            self._held_left_x = 0
            self._held_left_y = 0
            self._held_right_x = 0
            self._held_right_y = 0
            self._held_l2 = 0
            self._held_r2 = 0
            self.events.append(
                {"event": "ttl_expired", "time": time.monotonic()}
            )
            return True
        return False

    def _ttl_loop(self) -> None:
        with self._cond:
            while not self._stop_event.is_set():
                if self._deadline is None:
                    self._cond.wait(0.1)
                    continue
                remaining = self._deadline - time.monotonic()
                if remaining > 0:
                    self._cond.wait(remaining)
                    continue
                self._expire_locked()
                self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent snapshot of the virtual controller state."""

        with self._cond:
            self._expire_locked()
            now = time.monotonic()
            ttl_remaining_ms = 0
            if self._deadline is not None:
                ttl_remaining_ms = max(
                    0, int(round((self._deadline - now) * 1000.0))
                )
            active = set(self._held_buttons)
            active.update(
                button for button, count in self._pulse_counts.items() if count > 0
            )
            if self._sweep is not None:
                left_x, left_y = self._sweep[0], self._sweep[1]
            else:
                left_x, left_y = self._held_left_x, self._held_left_y
            return {
                "buttons": sorted(active),
                "left_x": left_x,
                "left_y": left_y,
                "right_x": self._held_right_x,
                "right_y": self._held_right_y,
                "l2": self._held_l2,
                "r2": self._held_r2,
                "ttl_remaining_ms": ttl_remaining_ms,
                "ttl_active": self._deadline is not None,
                "pulse_active": any(
                    count > 0 for count in self._pulse_counts.values()
                ),
                "sweep_active": self._sweep is not None,
            }

    @property
    def state(self) -> dict[str, Any]:
        return self.snapshot()

    # Common aliases for callers inspecting the mock.
    @property
    def current_state(self) -> dict[str, Any]:
        return self.snapshot()

    @property
    def virtual_state(self) -> dict[str, Any]:
        return self.snapshot()

    @property
    def pressed_buttons(self) -> set[str]:
        return set(self.snapshot()["buttons"])

    @property
    def active_buttons(self) -> set[str]:
        return self.pressed_buttons

    def wait_until(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        timeout: float = 1.0,
        interval: float = 0.002,
    ) -> dict[str, Any]:
        """Poll :meth:`snapshot` until ``predicate`` is true or timeout."""

        deadline = time.monotonic() + timeout
        while True:
            snap = self.snapshot()
            if predicate(snap):
                return snap
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"MockBridge condition not met within {timeout}s; "
                    f"last state={snap!r}"
                )
            time.sleep(interval)

    # ------------------------------------------------------------------ #
    # TCP server
    # ------------------------------------------------------------------ #
    def _setup_server(self, port: int) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((DEFAULT_HOST, int(port)))
            listener.listen(64)
            listener.settimeout(0.1)
        except Exception:
            listener.close()
            raise
        self._listener = listener
        self.port = int(listener.getsockname()[1])

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            listener = self._listener
            if listener is None:
                break
            try:
                conn, _addr = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            conn.settimeout(0.2)
            with self._conn_lock:
                self._conns.add(conn)
            thread = threading.Thread(
                target=self._serve_connection,
                args=(conn,),
                name="pvz-mock-bridge-conn",
                daemon=True,
            )
            with self._conn_lock:
                self._conn_threads.add(thread)
            thread.start()

    def _serve_connection(self, conn: socket.socket) -> None:
        buf = bytearray()
        try:
            while not self._stop_event.is_set():
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf.extend(chunk)
                while True:
                    newline = buf.find(b"\n")
                    if newline > 8192 or (newline < 0 and len(buf) > 8192):
                        return
                    if newline < 0:
                        break
                    line = bytes(buf[:newline])
                    del buf[: newline + 1]
                    if not line.strip():
                        continue
                    response = self._handle_request_line(line)
                    data = (
                        json.dumps(response, separators=(",", ":")) + "\n"
                    ).encode("utf-8")
                    try:
                        conn.sendall(data)
                    except OSError:
                        return
        except OSError:
            pass
        finally:
            with self._conn_lock:
                self._conns.discard(conn)
                self._conn_threads.discard(threading.current_thread())
            try:
                conn.close()
            except OSError:
                pass

    def _handle_request_line(self, line: bytes) -> dict[str, Any]:
        try:
            request = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {"id": None, "ok": False, "error": f"invalid JSON: {exc}"}
        if not isinstance(request, dict):
            return {"id": None, "ok": False, "error": "request must be a JSON object"}

        request_id = request.get("id")
        cmd = request.get("cmd")
        if not isinstance(cmd, str):
            return {"id": request_id, "ok": False, "error": "missing cmd"}

        entry = HistoryEntry(request)
        self.history.append(entry)

        try:
            response = self._dispatch(cmd, request_id, request, entry)
        except ValueError as exc:
            response = {"id": request_id, "ok": False, "error": str(exc)}
        except Exception as exc:  # pragma: no cover - defensive
            response = {"id": request_id, "ok": False, "error": f"internal error: {exc}"}

        entry["ok"] = response.get("ok") is True
        if "elapsed_ms" in response:
            entry["elapsed_ms"] = response["elapsed_ms"]
        if response.get("preempted"):
            entry["preempted"] = True
        if response.get("ok") is not True and "error" in response:
            entry["error"] = response["error"]
        return response

    def _dispatch(
        self,
        cmd: str,
        request_id: Any,
        request: dict[str, Any],
        entry: HistoryEntry,
    ) -> dict[str, Any]:
        if cmd == "ping":
            flags = self._current_flags()
            return {
                "id": request_id,
                "ok": True,
                "bridge_version": PROTOCOL_VERSION,
                "stream_connected": bool(flags & FLAG_STREAM_CONNECTED),
                "frame_seq": self._current_seq(),
                "shm_path": self._path_str,
            }

        if cmd == "set_state":
            buttons = normalize_buttons(request.get("buttons", []))
            left_x = _validated_int("left_x", request.get("left_x", 0), -32768, 32767)
            left_y = _validated_int("left_y", request.get("left_y", 0), -32768, 32767)
            right_x = _validated_int("right_x", request.get("right_x", 0), -32768, 32767)
            right_y = _validated_int("right_y", request.get("right_y", 0), -32768, 32767)
            l2 = _validated_int("l2", request.get("l2", 0), 0, 255)
            r2 = _validated_int("r2", request.get("r2", 0), 0, 255)
            ttl_ms = _validated_int(
                "ttl_ms", request.get("ttl_ms", DEFAULT_TTL_MS), 1, MAX_TTL_MS
            )
            entry.update(
                {
                    "buttons": buttons,
                    "left_x": left_x,
                    "left_y": left_y,
                    "right_x": right_x,
                    "right_y": right_y,
                    "l2": l2,
                    "r2": r2,
                    "ttl_ms": ttl_ms,
                }
            )
            with self._cond:
                if self._busy_until != float("inf") and time.monotonic() < self._busy_until:
                    raise ValueError("busy")
                self._held_buttons = set(buttons)
                self._held_left_x = left_x
                self._held_left_y = left_y
                self._held_right_x = right_x
                self._held_right_y = right_y
                self._held_l2 = l2
                self._held_r2 = r2
                self._deadline = time.monotonic() + ttl_ms / 1000.0
                self.events.append(
                    {
                        "event": "set_state",
                        "buttons": list(buttons),
                        "ttl_ms": ttl_ms,
                        "time": time.monotonic(),
                    }
                )
                self._cond.notify_all()
            return {"id": request_id, "ok": True}

        if cmd == "pulse":
            buttons = normalize_buttons(request.get("buttons", []))
            if not buttons:
                raise ValueError("missing_buttons")
            hold_ms = _validated_int(
                "hold_ms", request.get("hold_ms", 35), 1, 5000
            )
            after_ms = _validated_int(
                "after_ms", request.get("after_ms", 45), 0, 5000
            )
            entry.update(
                {"buttons": buttons, "hold_ms": hold_ms, "after_ms": after_ms}
            )
            elapsed_ms, preempted = self._do_pulse(buttons, hold_ms, after_ms)
            response: dict[str, Any] = {
                "id": request_id,
                "ok": True,
                "elapsed_ms": elapsed_ms,
            }
            if preempted:
                response.update(ok=False, error="preempted", preempted=True)
            return response

        if cmd == "sweep_stick":
            left_x = _validated_int("left_x", request.get("left_x", 0), -32768, 32767)
            left_y = _validated_int("left_y", request.get("left_y", 0), -32768, 32767)
            duration_ms = _validated_int(
                "duration_ms", request.get("duration_ms", 120), 1, 5000
            )
            entry.update(
                {
                    "left_x": left_x,
                    "left_y": left_y,
                    "duration_ms": duration_ms,
                }
            )
            preempted = self._do_sweep(left_x, left_y, duration_ms)
            response = {"id": request_id, "ok": True}
            if preempted:
                response.update(ok=False, error="preempted", preempted=True)
            return response

        if cmd == "release_all":
            with self._cond:
                self._preempt_gen += 1
                self._busy_until = 0.0
                self._clear_locked()
                self.events.append(
                    {"event": "release_all", "time": time.monotonic()}
                )
                self._cond.notify_all()
            return {"id": request_id, "ok": True}

        if cmd == "emergency_close_game":
            with self._cond:
                self._preempt_gen += 1
                self._busy_until = time.monotonic() + 1.64
                self._clear_locked()
                self.events.append(
                    {
                        "event": "emergency_close_game",
                        "steps": ["ps", "options", "close_game"],
                        "time": time.monotonic(),
                    }
                )
                self._cond.notify_all()
            return {"id": request_id, "ok": True}

        return {
            "id": request_id,
            "ok": False,
            "error": f"unknown command: {cmd}",
        }

    def _do_pulse(
        self, buttons: list[str], hold_ms: int, after_ms: int
    ) -> tuple[int, bool]:
        with self._cond:
            if time.monotonic() < self._busy_until:
                raise ValueError("busy")
            self._busy_until = float("inf")
            generation = self._preempt_gen
            for button in buttons:
                self._pulse_counts[button] = (
                    self._pulse_counts.get(button, 0) + 1
                )
            self.events.append(
                {
                    "event": "pulse_press",
                    "buttons": list(buttons),
                    "time": time.monotonic(),
                }
            )
            self._cond.notify_all()

            start = time.monotonic()
            press_end = start + hold_ms / 1000.0
            preempted = False

            while True:
                if self._preempt_gen != generation or self._stop_event.is_set():
                    preempted = True
                    break
                remaining = press_end - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)

            if not preempted:
                for button in buttons:
                    remaining_count = self._pulse_counts.get(button, 0) - 1
                    if remaining_count > 0:
                        self._pulse_counts[button] = remaining_count
                    else:
                        self._pulse_counts.pop(button, None)
                self.events.append(
                    {
                        "event": "pulse_release",
                        "buttons": list(buttons),
                        "time": time.monotonic(),
                    }
                )
                self._cond.notify_all()

                after_end = time.monotonic() + after_ms / 1000.0
                while True:
                    if (
                        self._preempt_gen != generation
                        or self._stop_event.is_set()
                    ):
                        preempted = True
                        break
                    remaining = after_end - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)

            elapsed_ms = int(round((time.monotonic() - start) * 1000.0))
            if preempted:
                self.events.append(
                    {
                        "event": "pulse_preempted",
                        "buttons": list(buttons),
                        "elapsed_ms": elapsed_ms,
                        "time": time.monotonic(),
                    }
                )
            if not preempted:
                self._busy_until = 0.0
            return elapsed_ms, preempted

    def _do_sweep(self, left_x: int, left_y: int, duration_ms: int) -> bool:
        with self._cond:
            if time.monotonic() < self._busy_until:
                raise ValueError("busy")
            self._busy_until = float("inf")
            generation = self._preempt_gen
            self._sweep_seq += 1
            sweep_id = self._sweep_seq
            self._sweep = (left_x, left_y, sweep_id)
            self.events.append(
                {
                    "event": "sweep_start",
                    "left_x": left_x,
                    "left_y": left_y,
                    "duration_ms": duration_ms,
                    "time": time.monotonic(),
                }
            )
            self._cond.notify_all()

            start = time.monotonic()
            end = start + duration_ms / 1000.0
            preempted = False
            while True:
                if self._preempt_gen != generation or self._stop_event.is_set():
                    preempted = True
                    break
                remaining = end - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)

            if not preempted:
                if self._sweep is not None and self._sweep[2] == sweep_id:
                    self._sweep = None
                self.events.append(
                    {
                        "event": "sweep_end",
                        "left_x": left_x,
                        "left_y": left_y,
                        "time": time.monotonic(),
                    }
                )
            else:
                self.events.append(
                    {
                        "event": "sweep_preempted",
                        "left_x": left_x,
                        "left_y": left_y,
                        "time": time.monotonic(),
                    }
                )
            self._cond.notify_all()
            if not preempted:
                self._busy_until = 0.0
            return preempted

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "MockBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _cleanup_resources(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._preempt_gen += 1
            self._clear_locked()
            self._cond.notify_all()

        listener = self._listener
        self._listener = None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass

        with self._conn_lock:
            conns = list(self._conns)
            threads = list(self._conn_threads)
            self._conns.clear()
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
        if self._ttl_thread is not None and self._ttl_thread.is_alive():
            self._ttl_thread.join(timeout=1.0)
        for thread in threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=1.0)

        with self._write_lock:
            mm = self._mm
            self._mm = None
            self._pixels = None
            if mm is not None:
                try:
                    seq = struct.unpack_from("<Q", mm, SEQ_OFFSET)[0]
                    odd_seq = seq if (seq & 1) else seq + 1
                    struct.pack_into("<Q", mm, SEQ_OFFSET, odd_seq)
                    memory_barrier()
                    struct.pack_into("<I", mm, FLAGS_OFFSET, 0)
                    memory_barrier()
                    struct.pack_into("<Q", mm, SEQ_OFFSET, odd_seq + 1)
                    memory_barrier()
                except (ValueError, BufferError):
                    pass
                try:
                    mm.close()
                except BufferError:
                    pass

        try:
            if self._owned_file and os.path.samestat(self._owned_file, os.lstat(self._path_str)):
                os.unlink(self._path_str)
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def close(self) -> None:
        """Stop the server/threads and remove the shared-memory file (idempotent)."""

        if self._closed:
            return
        self._closed = True
        self._cleanup_resources()


class _CommandValidationError(ValueError):
    pass


def _validated_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise _CommandValidationError(
            f"{name} must be an integer, got {value!r}"
        )
    value = int(value)
    if value < minimum or value > maximum:
        raise _CommandValidationError(
            f"{name} must be in range [{minimum}, {maximum}], got {value}"
        )
    return value


__all__ = [
    "HistoryEntry",
    "MockBridge",
]
