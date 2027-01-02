"""Live bridge frame gate. Replay uses recorded times, never this clock."""
import time

from pvz_agent.transport.shm_reader import Frame, ShmReader, ShmReadError
from pvz_agent.transport.tcp_client import TcpClient


MAX_FRAME_AGE_US = 1_200_000


def current(frame: Frame) -> bool:
    # Match pvz_bridge.cpp's CLOCK_MONOTONIC (not mach_absolute_time on Darwin).
    age = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000 - frame.timestamp_us
    return frame.stream_connected and not frame.paused_or_stale and 0 <= age <= MAX_FRAME_AGE_US


class ObservationExpired(RuntimeError):
    """Abandon this decision; a future tick must recompute it from scratch."""


class FreshFrames:
    """One instance per live session; never reuse an observation across reads."""

    _stop_requested = False
    _last_seq = -1
    _observation: Frame | None = None

    def _read_fresh(self, shm: ShmReader, *, min_seq: int = 0,
                    timeout: float = 2.0) -> Frame | None:
        self._observation = None
        deadline = time.monotonic() + timeout
        can_peek = isinstance(shm, ShmReader)
        while not self._stop_requested and time.monotonic() < deadline:
            if can_peek:
                seq = shm.peek_seq()
                if (seq & 1) or seq <= self._last_seq or seq < min_seq:
                    time.sleep(0.003)
                    continue
            try:
                frame = shm.read(copy=True)
            except ShmReadError:
                time.sleep(0.003 if can_peek else 0.01)
                continue
            if frame.seq > self._last_seq and frame.seq >= min_seq and current(frame):
                self._last_seq = frame.seq
                self._observation = frame
                return frame
            time.sleep(0.003 if can_peek else 0.01)
        return None

    def _controller(self, shm: ShmReader) -> "GuardedController":
        return GuardedController(self, shm, host=self.host, port=self.port)


class GuardedController(TcpClient):
    """Require a distinct, recent observation per command, including bursts."""

    def __init__(self, owner, shm, **kwargs):
        super().__init__(**kwargs)
        self.owner = owner
        self.shm = shm
        self.sent_seq = -1

    def _check(self):
        player = self.owner
        if not player.execute or player._stop_requested:
            raise RuntimeError("input disabled")
        frame = player._observation
        if frame is None:
            raise RuntimeError("no valid observation")
        if self.sent_seq == frame.seq:
            frame = player._read_fresh(self.shm, timeout=0.8)
        if frame is None or not current(frame) or player._stop_requested:
            raise ObservationExpired("expired observation")
        if not player._input_allowed(frame):
            raise ObservationExpired("inactive screen")
        self.sent_seq = frame.seq

    def pulse(self, *args, **kwargs):
        self._check()
        return super().pulse(*args, **kwargs)

    def sweep_stick(self, *args, **kwargs):
        self._check()
        return super().sweep_stick(*args, **kwargs)
