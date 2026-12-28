"""Blocking, single-writer servo. Observation callbacks must be time bounded.

Feedback must come from a *single*, connected and non-stale video frame.
A missed detection is None; an unrecognized screen is never an active lawn.
"""
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from time import monotonic, sleep
from typing import Protocol

Cell = tuple[int, int]


class Controller(Protocol):
    def pulse(self, buttons: list[str], *, hold_ms: int, after_ms: int): ...
    def sweep_stick(self, left_x: int, left_y: int, duration_ms: int): ...


@dataclass(frozen=True)
class Feedback:
    seq: int
    cell: Cell | None = None
    slot: int | None = None
    reticle: Cell | None = None
    active: bool = True


class ServoError(RuntimeError):
    """No more input will be sent by this operation."""


class GridServo:
    def __init__(self, client: Controller, observe: Callable[[], Feedback | None],
                 rows: int = 5, slots: int = 10, *,
                 cancelled: Callable[[], bool] = lambda: False,
                 timeout: float = 0.6, max_pulses: int = 24):
        if rows not in (5, 6) or slots < 1 or timeout <= 0 or max_pulses < 1:
            raise ValueError("invalid servo geometry or bounds")
        self.client, self.observe, self.cancelled = client, observe, cancelled
        self.rows, self.slots = rows, slots
        self.timeout, self.max_pulses = timeout, max_pulses
        self._seq = -1
        self.lock = RLock()

    def _check(self) -> None:
        if self.cancelled():
            raise ServoError("input inhibited")

    def validate(self, cell: Cell) -> None:
        row, col = cell
        if type(row) is not int or type(col) is not int or not (
                1 <= row <= self.rows and 1 <= col <= 9):
            raise ValueError(f"cell outside {self.rows}x9: {cell}")

    def fresh(self, accept: Callable[[Feedback], bool] = lambda _: True) -> Feedback:
        deadline = monotonic() + self.timeout
        while monotonic() < deadline:
            self._check()
            f = self.observe()
            self._check()
            if monotonic() >= deadline:
                break
            if f is not None and f.seq > self._seq:
                self._seq = f.seq
                if not f.active:
                    raise ServoError("left active board")
                if accept(f):
                    return f
            sleep(0.003)
        raise ServoError("fresh visual feedback timed out")

    def _pulse(self, button: str) -> None:
        self._check()
        self.client.pulse([button], hold_ms=35, after_ms=45)

    def press(self, button: str, *, at: Cell | None = None) -> None:
        if button.strip().lower() == "circle":
            raise ServoError("use shovel(row, col) for circle")
        with self.lock:
            frame = self.fresh()
            if frame.reticle is not None or (at is not None and at != frame.cell):
                raise ServoError("unexpected cursor before press")
            self._pulse(button)

    def sweep(self, x: int, y: int, duration_ms: int = 120) -> None:
        if not (-32768 <= x <= 32767 and -32768 <= y <= 32767 and 0 < duration_ms <= 500):
            raise ValueError("invalid stick command")
        with self.lock:
            self.fresh()
            self._check()
            self.client.sweep_stick(left_x=x, left_y=y, duration_ms=duration_ms)

    def _seek(self, field: str, target: int | Cell) -> Feedback:
        # Never extrapolate the result of a pulse. Wait for the axis to move
        # rather than sending extra inputs during a delayed Remote Play frame.
        last = None
        for n in range(self.max_pulses + 1):
            f = self.fresh(lambda f: getattr(f, field) not in (None, last))
            if field != "reticle" and f.reticle is not None:
                raise ServoError("unexpected aiming mode")
            pos = getattr(f, field)
            if field == "slot":
                if type(pos) is not int or not 1 <= pos <= self.slots:
                    raise ServoError("invalid observed slot")
                button = "l1" if pos > target else "r1"
            else:
                try:
                    self.validate(pos)
                except ValueError as exc:
                    raise ServoError("invalid observed cursor") from exc
                if pos[0] != target[0]:
                    button = "dpad_up" if pos[0] > target[0] else "dpad_down"
                else:
                    button = "dpad_left" if pos[1] > target[1] else "dpad_right"
            if pos == target:
                return f
            if n == self.max_pulses:
                raise ServoError("servo did not converge")
            self._pulse(button)
            last = pos

    def move_to(self, row: int, col: int) -> Feedback:
        with self.lock:
            self.validate((row, col))
            return self._seek("cell", (row, col))

    def select_slot(self, slot: int) -> Feedback:
        if type(slot) is not int or not 1 <= slot <= self.slots:
            raise ValueError("slot outside tray")
        with self.lock:
            return self._seek("slot", slot)

    def plant(self, slot: int, row: int, col: int) -> None:
        with self.lock:
            self.validate((row, col))
            self.select_slot(slot)
            if self.move_to(row, col).slot != slot:
                raise ServoError("slot changed while moving")
            self._pulse("cross")

    def shovel(self, row: int, col: int) -> None:
        with self.lock:
            self.move_to(row, col)  # first positive match
            second = self.fresh()
            if second.cell != (row, col) or second.reticle is not None:
                raise ServoError("shovel target not stable")
            self._pulse("circle")
