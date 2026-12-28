"""One guard per level. Use a dedicated, bounded-time socket and frame reader.

A latched trip inhibits the servo even when the emergency RPC fails. Do not
send release_all in that case: it can interrupt a bridge macro in progress.
"""
import ctypes
import sys
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from threading import Event, Lock, Thread, current_thread
from time import monotonic
from typing import Protocol


class EmergencyClient(Protocol):
    def emergency_close_game(self): ...


@dataclass(frozen=True)
class GuardFrame:
    seq: int
    # One horizontal center per required mower. None means confirmed loss.
    # For levels without mowers supply (). Mark uncertain screens inactive.
    mowers: tuple[float | None, ...]
    zombie_cols: tuple[float, ...] = ()
    active: bool = True


class Watchdog:
    def __init__(self, client: EmergencyClient, observe: Callable[[], GuardFrame | None],
                 *, interval: float = 0.05, displacement: float = 12):
        if not 0 < interval <= 0.05 or not 0 < displacement < float("inf"):
            raise ValueError("invalid watchdog interval/displacement")
        self.client, self.observe = client, observe
        self.interval, self.displacement = interval, displacement
        self.tripped, self._stop = Event(), Event()
        self._lock = Lock()
        self._seq = -1
        self._baseline = None
        self.reason = None
        self.error = None
        self.high_priority = False
        self._thread = Thread(target=self._run, name="pvz-guard", daemon=True)

    def check(self, frame: GuardFrame) -> bool:
        """Returns True only to the caller that claimed the one-shot RPC."""
        with self._lock:
            if self._stop.is_set() or self.tripped.is_set() or frame.seq <= self._seq:
                return False
            self._seq = frame.seq
            if not frame.active:
                return False
            if any(c <= 1 for c in frame.zombie_cols):
                reason = "breach"
            elif (any(x is None for x in frame.mowers) or
                  self._baseline is not None and len(frame.mowers) < len(self._baseline)):
                reason = "mower_lost"
            elif not all(isfinite(x) for x in frame.mowers):
                raise ValueError("invalid mower center")
            elif self._baseline is not None and any(
                    abs(x - start) >= self.displacement
                    for x, start in zip(frame.mowers, self._baseline)):
                reason = "mower_moved"
            else:
                if self._baseline is None or not self._baseline:
                    self._baseline = tuple(frame.mowers)
                return False
            self.reason = reason
            self.tripped.set()
        try:
            self.client.emergency_close_game()
        except Exception as exc:
            self.error = exc  # no blind macro replay after an ambiguous ACK
        return True

    def _run(self) -> None:
        if sys.platform == "darwin":
            # QOS_CLASS_USER_INTERACTIVE on this pthread only; not hard RT.
            try:
                self.high_priority = ctypes.CDLL(None).pthread_set_qos_class_self_np(0x21, 0) == 0
            except (AttributeError, OSError):
                pass
        deadline = monotonic()
        while not self._stop.is_set() and not self.tripped.is_set():
            try:
                frame = self.observe()
                if frame is not None:
                    self.check(frame)
            except Exception as exc:
                # A failed detector is not evidence that a mower moved.
                with self._lock:
                    if not self._stop.is_set() and not self.tripped.is_set():
                        self.error, self.reason = exc, "sensor_error"
                        self.tripped.set()
                return
            deadline = max(deadline + self.interval, monotonic())
            self._stop.wait(max(0, deadline - monotonic()))

    def start(self) -> "Watchdog":
        with self._lock:
            if self._stop.is_set() or self.tripped.is_set():
                raise RuntimeError("guard already closed")
            self._thread.start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
        if self._thread.ident is not None and self._thread is not current_thread():
            self._thread.join()
