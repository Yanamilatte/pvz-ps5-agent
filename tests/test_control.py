"""Tests for closed-loop control primitives: GridServo, CobCannon, Watchdog."""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import FrozenInstanceError

import pytest

from pvz_agent.control.cob_cannon import CobCannon
from pvz_agent.control.grid_servo import Feedback, GridServo, ServoError
from pvz_agent.control.watchdog import GuardFrame, Watchdog


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeController:
    """Records every pulse/sweep sent by a servo."""

    def __init__(self):
        self.pulses: list[tuple[list[str], int, int, str]] = []
        self.sweeps: list[tuple[int, int, int]] = []
        self.on_pulse = None

    def pulse(self, buttons, *, hold_ms, after_ms):
        self.pulses.append(
            (list(buttons), hold_ms, after_ms, threading.current_thread().name)
        )
        if self.on_pulse is not None:
            self.on_pulse(buttons)

    def sweep_stick(self, left_x, left_y, duration_ms):
        self.sweeps.append((left_x, left_y, duration_ms))


class Script:
    """Returns scripted observations, then ``None`` forever."""

    def __init__(self, frames=()):
        self.frames = deque(frames)
        self.calls = 0
        self.on_observe = None

    def __call__(self):
        self.calls += 1
        frame = self.frames.popleft() if self.frames else None
        if self.on_observe is not None:
            self.on_observe(self.calls, frame)
        return frame


def fb(seq, cell=None, slot=None, reticle=None, active=True):
    return Feedback(seq=seq, cell=cell, slot=slot, reticle=reticle, active=active)


def make_servo(observer, *, timeout=0.05, max_pulses=24, rows=5, slots=10,
               cancelled=None):
    client = FakeController()
    kwargs = dict(rows=rows, slots=slots, timeout=timeout, max_pulses=max_pulses)
    if cancelled is not None:
        kwargs["cancelled"] = cancelled
    return GridServo(client, observer, **kwargs), client


def wait_until(predicate, *, timeout=2.0, step=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def buttons_only(client):
    return [p[0] for p in client.pulses]


# ---------------------------------------------------------------------------
# Feedback / errors
# ---------------------------------------------------------------------------


def test_feedback_defaults_and_is_frozen():
    f = Feedback(seq=7)
    assert f.seq == 7
    assert f.cell is None and f.slot is None and f.reticle is None
    assert f.active is True
    with pytest.raises(FrozenInstanceError):
        f.seq = 8  # type: ignore[misc]


def test_servo_error_is_runtime_error():
    assert issubclass(ServoError, RuntimeError)


# ---------------------------------------------------------------------------
# GridServo: construction and validation
# ---------------------------------------------------------------------------


def test_constructor_defaults():
    servo, _ = make_servo(Script(), timeout=0.6)
    assert servo.rows == 5 and servo.slots == 10
    assert servo.timeout == 0.6 and servo.max_pulses == 24
    assert servo._seq == -1
    # Default cancellation predicate is always False.
    assert servo.cancelled() is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rows": 4},
        {"rows": 7},
        {"rows": 0},
        {"rows": -5},
        {"rows": True},
        {"slots": 0},
        {"slots": -1},
        {"timeout": 0},
        {"timeout": -0.1},
        {"max_pulses": 0},
        {"max_pulses": -3},
    ],
)
def test_constructor_rejects_invalid_geometry_and_bounds(kwargs):
    with pytest.raises(ValueError):
        GridServo(FakeController(), Script(), **kwargs)


@pytest.mark.parametrize("rows", [5, 6])
@pytest.mark.parametrize("slots", [1, 10])
@pytest.mark.parametrize("max_pulses", [1, 100])
def test_constructor_accepts_boundary_geometry(rows, slots, max_pulses):
    servo = GridServo(FakeController(), Script(), rows=rows, slots=slots,
                      timeout=0.01, max_pulses=max_pulses)
    assert servo.rows == rows and servo.slots == slots
    assert servo.max_pulses == max_pulses


@pytest.mark.parametrize("cell", [(1, 1), (5, 9), (3, 4), (1, 9), (5, 1)])
def test_validate_accepts_valid_cells(cell):
    servo, _ = make_servo(Script())
    servo.validate(cell)  # must not raise


def test_validate_accepts_row_six_on_six_row_lawn():
    servo, _ = make_servo(Script(), rows=6)
    servo.validate((6, 9))
    with pytest.raises(ValueError):
        servo.validate((7, 1))


def test_validate_columns_ignore_slot_count():
    servo, _ = make_servo(Script(), slots=3)
    servo.validate((1, 9))


@pytest.mark.parametrize(
    "cell",
    [
        (0, 1),
        (6, 1),
        (-1, 1),
        (1, 0),
        (1, 10),
        (1, -1),
        (True, 1),
        (1, False),
        (1.0, 1),
        (1, 1.0),
        ("1", 1),
        (1, "1"),
        (None, 1),
    ],
)
def test_validate_rejects_out_of_range_and_wrong_types(cell):
    servo, _ = make_servo(Script())
    with pytest.raises(ValueError, match="cell outside"):
        servo.validate(cell)


@pytest.mark.parametrize("cell", [(1,), (1, 2, 3)])
def test_validate_rejects_malformed_tuple(cell):
    servo, _ = make_servo(Script())
    with pytest.raises(ValueError):
        servo.validate(cell)


# ---------------------------------------------------------------------------
# GridServo: fresh()
# ---------------------------------------------------------------------------


def test_fresh_skips_none_and_returns_first_new_active_frame():
    observer = Script([None, fb(1, cell=(1, 1)), fb(2, cell=(2, 2))])
    servo, _ = make_servo(observer)
    assert servo.fresh() == fb(1, cell=(1, 1))
    assert servo._seq == 1
    assert servo.fresh() == fb(2, cell=(2, 2))
    assert servo._seq == 2


def test_fresh_ignores_stale_and_duplicate_sequences():
    observer = Script([fb(10, cell=(1, 1)), fb(10, cell=(2, 2)), fb(9, cell=(3, 3)),
                       fb(11, cell=(4, 4))])
    servo, _ = make_servo(observer, timeout=0.1)
    assert servo.fresh() == fb(10, cell=(1, 1))
    assert servo.fresh() == fb(11, cell=(4, 4))
    assert servo._seq == 11


def test_fresh_rejected_frame_consumes_its_sequence():
    # seq=1 is rejected by accept; the same seq must not be re-evaluated later.
    observer = Script([fb(1, slot=1), fb(1, slot=2), fb(2, slot=2)])
    servo, _ = make_servo(observer, timeout=0.1)
    got = servo.fresh(lambda f: f.slot == 2)
    assert got == fb(2, slot=2)
    assert servo._seq == 2


def test_fresh_times_out_when_only_rejected_frames_arrive():
    observer = Script([fb(1, slot=1), fb(2, slot=1), fb(3, slot=1)])
    servo, _ = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.fresh(lambda f: f.slot == 2)
    assert servo._seq == 3


def test_fresh_inactive_frame_raises_even_if_predicate_rejects():
    observer = Script([fb(1, slot=1, active=False)])
    servo, _ = make_servo(observer)
    with pytest.raises(ServoError, match="left active board"):
        servo.fresh(lambda f: False)
    assert servo._seq == 1


def test_fresh_times_out_with_no_frames():
    observer = Script()
    servo, _ = make_servo(observer, timeout=0.03)
    start = time.monotonic()
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.fresh()
    elapsed = time.monotonic() - start
    assert observer.calls > 1
    assert 0.02 <= elapsed < 0.5


def test_fresh_discards_frame_that_arrives_after_deadline():
    def slow_observe():
        time.sleep(0.05)
        return fb(1, cell=(1, 1))

    servo, _ = make_servo(slow_observe, timeout=0.02)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.fresh()
    assert servo._seq == -1


def test_fresh_cancelled_before_observe_makes_no_observation():
    observer = Script([fb(1)])
    servo, _ = make_servo(observer, cancelled=lambda: True)
    with pytest.raises(ServoError, match="input inhibited"):
        servo.fresh()
    assert observer.calls == 0
    assert servo._seq == -1


def test_fresh_cancelled_after_observe_rejects_frame_without_consuming_seq():
    flag = {"cancel": False}

    def on_observe(calls, frame):
        if calls == 1:
            flag["cancel"] = True

    observer = Script([fb(1, cell=(1, 1))])
    observer.on_observe = on_observe
    servo, _ = make_servo(observer, cancelled=lambda: flag["cancel"])
    with pytest.raises(ServoError, match="input inhibited"):
        servo.fresh()
    assert servo._seq == -1
    # Clearing cancellation lets the same sequence be consumed later.
    flag["cancel"] = False
    observer.frames.append(fb(1, cell=(1, 1)))
    assert servo.fresh() == fb(1, cell=(1, 1))


def test_fresh_cancellation_interrupts_waiting_loop_promptly():
    cancel = threading.Event()
    observer = Script()
    servo, _ = make_servo(observer, timeout=1.0, cancelled=cancel.is_set)
    timer = threading.Timer(0.02, cancel.set)
    timer.start()
    start = time.monotonic()
    try:
        with pytest.raises(ServoError, match="input inhibited"):
            servo.fresh()
    finally:
        timer.cancel()
    assert time.monotonic() - start < 0.5


# ---------------------------------------------------------------------------
# GridServo: press() and sweep()
# ---------------------------------------------------------------------------


def test_press_circle_rejected_before_any_io():
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="shovel"):
        servo.press("circle")
    assert observer.calls == 0
    assert client.pulses == []


def test_press_requires_fresh_frame():
    observer = Script()
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.press("cross")
    assert client.pulses == []


def test_press_uses_35ms_hold_and_45ms_after():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(1, 1))])
    servo, client = make_servo(observer)
    servo.press("cross")
    assert client.pulses == [(["cross"], 35, 45, threading.current_thread().name)]
    servo.press("square")
    assert buttons_only(client) == [["cross"], ["square"]]
    assert all(p[1] == 35 and p[2] == 45 for p in client.pulses)


@pytest.mark.parametrize("button", ["cross", "square", "triangle", "l1", "r1",
                                    "options", "dpad_up", "dpad_down", "l3"])
def test_press_passes_through_regular_buttons(button):
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    servo.press(button)
    assert buttons_only(client) == [[button]]


def test_press_inactive_board_sends_nothing():
    observer = Script([fb(1, active=False)])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="left active board"):
        servo.press("cross")
    assert client.pulses == []


def test_press_cancelled_sends_nothing_and_does_not_observe():
    observer = Script([fb(1)])
    servo, client = make_servo(observer, cancelled=lambda: True)
    with pytest.raises(ServoError, match="input inhibited"):
        servo.press("cross")
    assert observer.calls == 0
    assert client.pulses == []


@pytest.mark.parametrize(
    "x,y,duration",
    [
        (-32768, -32768, 1),
        (32767, 32767, 500),
        (0, 0, 120),
        (-32768, 32767, 250),
        (32767, -32768, 499),
    ],
)
def test_sweep_accepts_boundary_stick_commands(x, y, duration):
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    servo.sweep(x, y, duration)
    assert client.sweeps == [(x, y, duration)]


@pytest.mark.parametrize(
    "x,y,duration",
    [
        (-32769, 0, 120),
        (32768, 0, 120),
        (0, -32769, 120),
        (0, 32768, 120),
        (0, 0, 0),
        (0, 0, -1),
        (0, 0, 501),
    ],
)
def test_sweep_rejects_invalid_stick_commands(x, y, duration):
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    with pytest.raises(ValueError, match="invalid stick command"):
        servo.sweep(x, y, duration)
    assert observer.calls == 0
    assert client.sweeps == []


def test_sweep_requires_fresh_frame():
    observer = Script()
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.sweep(100, -100, 120)
    assert client.sweeps == []


def test_sweep_cancelled_after_fresh_sends_no_stick_command():
    flag = {"cancel": False}
    observer = Script([fb(1, cell=(1, 1))])
    observer.on_observe = lambda calls, frame: flag.__setitem__("cancel", True)
    servo, client = make_servo(observer, cancelled=lambda: flag["cancel"])
    with pytest.raises(ServoError, match="input inhibited"):
        servo.sweep(100, 100, 120)
    assert client.sweeps == []


def test_sweep_cancelled_before_observe():
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer, cancelled=lambda: True)
    with pytest.raises(ServoError, match="input inhibited"):
        servo.sweep(100, 100, 120)
    assert observer.calls == 0
    assert client.sweeps == []


# ---------------------------------------------------------------------------
# GridServo: move_to()
# ---------------------------------------------------------------------------


def test_move_to_returns_immediately_when_already_at_target():
    observer = Script([fb(1, cell=(3, 4), slot=2)])
    servo, client = make_servo(observer)
    result = servo.move_to(3, 4)
    assert result == fb(1, cell=(3, 4), slot=2)
    assert observer.calls == 1
    assert client.pulses == []


@pytest.mark.parametrize(
    "start,target,expected_button",
    [
        ((1, 1), (2, 1), "dpad_down"),
        ((3, 1), (2, 1), "dpad_up"),
        ((2, 1), (2, 3), "dpad_right"),
        ((2, 4), (2, 3), "dpad_left"),
    ],
)
def test_move_to_direction_mapping(start, target, expected_button):
    observer = Script([fb(1, cell=start), fb(2, cell=target)])
    servo, client = make_servo(observer)
    result = servo.move_to(*target)
    assert result.cell == target
    assert buttons_only(client) == [[expected_button]]


def test_move_to_adjusts_row_axis_before_column_axis():
    frames = [fb(i, cell=c) for i, c in enumerate(
        [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (3, 4)], start=1)]
    observer = Script(frames)
    servo, client = make_servo(observer)
    result = servo.move_to(3, 4)
    assert result.cell == (3, 4) and result.seq == 6
    assert buttons_only(client) == [
        ["dpad_down"], ["dpad_down"], ["dpad_right"], ["dpad_right"], ["dpad_right"]]
    assert len(client.pulses) == 5


def test_move_to_converges_on_last_allowed_pulse():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(2, 1)), fb(3, cell=(3, 1))])
    servo, client = make_servo(observer, max_pulses=2)
    result = servo.move_to(3, 1)
    assert result.cell == (3, 1)
    assert len(client.pulses) == 2


def test_move_to_raises_when_not_converged_within_max_pulses():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(2, 1)), fb(3, cell=(3, 1))])
    servo, client = make_servo(observer, max_pulses=2)
    with pytest.raises(ServoError, match="servo did not converge"):
        servo.move_to(4, 1)
    assert len(client.pulses) == 2
    assert observer.calls == 3


def test_move_to_never_extrapolates_repeated_cursor_position():
    # After one pulse the cursor appears not to move; servo must wait (timeout)
    # rather than firing extra pulses during a delayed Remote Play frame.
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(1, 1)), fb(3, cell=(1, 1))])
    servo, client = make_servo(observer, timeout=0.03, max_pulses=5)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.move_to(2, 1)
    assert buttons_only(client) == [["dpad_down"]]


def test_move_to_accepts_delayed_axis_change_without_extra_pulse():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(1, 1)), fb(3, cell=(1, 1)),
                       fb(4, cell=(2, 1))])
    servo, client = make_servo(observer, timeout=0.1, max_pulses=5)
    result = servo.move_to(2, 1)
    assert result == fb(4, cell=(2, 1))
    assert buttons_only(client) == [["dpad_down"]]


def test_move_to_rejects_aiming_mode_even_if_cursor_matches_target():
    observer = Script([fb(1, cell=(2, 2), reticle=(2, 3))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="unexpected aiming mode"):
        servo.move_to(2, 2)
    assert client.pulses == []


def test_move_to_rejects_aiming_mode_before_any_pulse():
    observer = Script([fb(1, cell=(1, 1), reticle=(2, 3))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="unexpected aiming mode"):
        servo.move_to(2, 3)
    assert client.pulses == []
    assert observer.calls == 1


@pytest.mark.parametrize(
    "cell",
    [(0, 1), (6, 1), (1, 0), (1, 10), (1.0, 1), (1, 1.5), ("1", 1)],
)
def test_move_to_rejects_invalid_observed_cursor(cell):
    observer = Script([fb(1, cell=cell)])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="invalid observed cursor"):
        servo.move_to(1, 1)
    assert client.pulses == []


def test_move_to_times_out_when_cursor_is_none():
    observer = Script([fb(1, cell=None)])
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.move_to(1, 1)
    assert client.pulses == []


@pytest.mark.parametrize(
    "target",
    [(0, 1), (6, 1), (1, 0), (1, 10), (-1, 5), (True, 1), (1.0, 1)],
)
def test_move_to_rejects_invalid_target_without_io(target):
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    with pytest.raises(ValueError):
        servo.move_to(*target)
    assert observer.calls == 0
    assert client.pulses == []


def test_move_to_supports_six_row_lawn():
    observer = Script([fb(1, cell=(6, 8)), fb(2, cell=(6, 9))])
    servo, client = make_servo(observer, rows=6)
    result = servo.move_to(6, 9)
    assert result.cell == (6, 9)
    assert buttons_only(client) == [["dpad_right"]]


# ---------------------------------------------------------------------------
# GridServo: select_slot()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot", [0, 11, -1, True, 1.0, "1", None])
def test_select_slot_rejects_invalid_slot_argument(slot):
    observer = Script([fb(1, slot=1)])
    servo, client = make_servo(observer, slots=10)
    with pytest.raises(ValueError, match="slot outside tray"):
        servo.select_slot(slot)
    assert observer.calls == 0
    assert client.pulses == []


def test_select_slot_returns_immediately_when_already_selected():
    observer = Script([fb(1, slot=5, cell=(2, 2))])
    servo, client = make_servo(observer)
    assert servo.select_slot(5) == fb(1, slot=5, cell=(2, 2))
    assert observer.calls == 1
    assert client.pulses == []


def test_select_slot_presses_l1_when_observed_slot_is_above_target():
    observer = Script([fb(1, slot=5), fb(2, slot=4), fb(3, slot=3)])
    servo, client = make_servo(observer)
    result = servo.select_slot(3)
    assert result.slot == 3 and result.seq == 3
    assert buttons_only(client) == [["l1"], ["l1"]]


def test_select_slot_presses_r1_when_observed_slot_is_below_target():
    observer = Script([fb(1, slot=2), fb(2, slot=3), fb(3, slot=4)])
    servo, client = make_servo(observer)
    result = servo.select_slot(4)
    assert result.slot == 4
    assert buttons_only(client) == [["r1"], ["r1"]]


def test_select_slot_converges_on_last_allowed_pulse():
    observer = Script([fb(1, slot=1), fb(2, slot=2), fb(3, slot=3)])
    servo, client = make_servo(observer, max_pulses=2)
    result = servo.select_slot(3)
    assert result.slot == 3
    assert len(client.pulses) == 2


def test_select_slot_raises_when_not_converged_within_max_pulses():
    observer = Script([fb(1, slot=1), fb(2, slot=2), fb(3, slot=3)])
    servo, client = make_servo(observer, max_pulses=2)
    with pytest.raises(ServoError, match="servo did not converge"):
        servo.select_slot(5)
    assert buttons_only(client) == [["r1"], ["r1"]]


@pytest.mark.parametrize("observed", [0, 11, -1, True, 2.0, "3"])
def test_select_slot_rejects_invalid_observed_slot(observed):
    observer = Script([fb(1, slot=observed)])
    servo, client = make_servo(observer, slots=10)
    with pytest.raises(ServoError, match="invalid observed slot"):
        servo.select_slot(3)
    assert client.pulses == []


def test_select_slot_rejects_aiming_mode():
    observer = Script([fb(1, slot=3, reticle=(1, 1))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="unexpected aiming mode"):
        servo.select_slot(3)
    assert client.pulses == []


def test_select_slot_times_out_when_slot_is_none():
    observer = Script([fb(1, slot=None)])
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.select_slot(3)
    assert client.pulses == []


def test_select_slot_single_slot_tray():
    observer = Script([fb(1, slot=1)])
    servo, client = make_servo(observer, slots=1)
    assert servo.select_slot(1) == fb(1, slot=1)
    with pytest.raises(ValueError, match="slot outside tray"):
        servo.select_slot(2)
    assert client.pulses == []


def test_select_slot_max_boundary():
    observer = Script([fb(1, slot=10)])
    servo, client = make_servo(observer, slots=10)
    assert servo.select_slot(10) == fb(1, slot=10)
    assert client.pulses == []


# ---------------------------------------------------------------------------
# GridServo: plant()
# ---------------------------------------------------------------------------


def test_plant_happy_path_pulse_order():
    frames = [
        fb(1, cell=(1, 1), slot=3),
        fb(2, cell=(1, 1), slot=3),
        fb(3, cell=(2, 1), slot=3),
        fb(4, cell=(2, 2), slot=3),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer)
    servo.plant(3, 2, 2)
    assert buttons_only(client) == [["dpad_down"], ["dpad_right"], ["cross"]]
    assert all(p[1] == 35 and p[2] == 45 for p in client.pulses)
    assert observer.calls == 4


def test_plant_selects_slot_before_moving_cursor():
    frames = [
        fb(1, cell=(1, 1), slot=5),
        fb(2, cell=(1, 1), slot=3),
        fb(3, cell=(1, 2), slot=3),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer)
    servo.plant(3, 1, 2)
    assert buttons_only(client) == [["l1"], ["cross"]]


def test_plant_already_at_target_only_presses_cross():
    frames = [fb(1, cell=(3, 3), slot=2), fb(2, cell=(3, 3), slot=2)]
    observer = Script(frames)
    servo, client = make_servo(observer)
    servo.plant(2, 3, 3)
    assert buttons_only(client) == [["cross"]]


@pytest.mark.parametrize("observed_slot", [4, None, 2])
def test_plant_blocks_cross_when_slot_changed_while_moving(observed_slot):
    frames = [
        fb(1, cell=(1, 1), slot=3),
        fb(2, cell=(1, 1), slot=observed_slot),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="slot changed while moving"):
        servo.plant(3, 1, 1)
    assert client.pulses == []


def test_plant_blocks_cross_when_slot_changes_mid_move():
    frames = [
        fb(1, cell=(1, 1), slot=3),
        fb(2, cell=(1, 1), slot=3),
        fb(3, cell=(1, 2), slot=5),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="slot changed while moving"):
        servo.plant(3, 1, 2)
    assert buttons_only(client) == [["dpad_right"]]


@pytest.mark.parametrize("cell", [(0, 1), (6, 1), (1, 0), (1, 10), (True, 1), (1.0, 1)])
def test_plant_rejects_invalid_cell_without_io(cell):
    observer = Script([fb(1, cell=(1, 1), slot=1)])
    servo, client = make_servo(observer)
    with pytest.raises(ValueError):
        servo.plant(1, *cell)
    assert observer.calls == 0
    assert client.pulses == []


@pytest.mark.parametrize("slot", [0, 11, -1, True, 1.0])
def test_plant_rejects_invalid_slot_without_io(slot):
    observer = Script([fb(1, cell=(1, 1), slot=1)])
    servo, client = make_servo(observer)
    with pytest.raises(ValueError):
        servo.plant(slot, 1, 1)
    assert observer.calls == 0
    assert client.pulses == []


def test_plant_times_out_without_frames():
    observer = Script()
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.plant(1, 1, 1)
    assert client.pulses == []


def test_plant_cancelled_midway_never_presses_cross():
    cancel = threading.Event()
    frames = [
        fb(1, cell=(1, 1), slot=1),
        fb(2, cell=(1, 1), slot=1),
        fb(3, cell=(2, 1), slot=1),
        fb(4, cell=(2, 2), slot=1),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer, cancelled=cancel.is_set)
    client.on_pulse = lambda buttons: cancel.set()
    with pytest.raises(ServoError, match="input inhibited"):
        servo.plant(1, 2, 2)
    assert buttons_only(client) == [["dpad_down"]]


# ---------------------------------------------------------------------------
# GridServo: shovel() -- two-frame mis-shovel guard
# ---------------------------------------------------------------------------


def test_shovel_requires_two_fresh_frames_then_presses_circle():
    observer = Script([fb(1, cell=(2, 3)), fb(2, cell=(2, 3))])
    servo, client = make_servo(observer)
    servo.shovel(2, 3)
    assert client.pulses == [(["circle"], 35, 45, threading.current_thread().name)]
    assert observer.calls == 2


def test_shovel_moves_then_confirms_before_circle():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(2, 1)),
                       fb(3, cell=(2, 1))])
    servo, client = make_servo(observer)
    servo.shovel(2, 1)
    assert buttons_only(client) == [["dpad_down"], ["circle"]]


@pytest.mark.parametrize("second_cell", [(2, 4), (1, 3), None, (3, 3)])
def test_shovel_blocks_circle_when_second_frame_cell_mismatches(second_cell):
    observer = Script([fb(1, cell=(2, 3)), fb(2, cell=second_cell)])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="shovel target not stable"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_blocks_circle_when_second_frame_has_reticle():
    observer = Script([fb(1, cell=(2, 3)),
                       fb(2, cell=(2, 3), reticle=(2, 4))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="shovel target not stable"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_requires_second_frame_with_newer_sequence():
    observer = Script([fb(1, cell=(2, 3))])
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_same_sequence_does_not_confirm():
    observer = Script([fb(1, cell=(2, 3)), fb(1, cell=(2, 3))])
    servo, client = make_servo(observer, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_blocks_circle_when_second_frame_inactive():
    observer = Script([fb(1, cell=(2, 3)), fb(2, cell=(2, 3), active=False)])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="left active board"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_discards_second_frame_that_arrives_after_deadline():
    def observe():
        observe.calls += 1
        if observe.calls == 1:
            return fb(1, cell=(2, 3))
        time.sleep(0.05)
        return fb(2, cell=(2, 3))

    observe.calls = 0
    servo, client = make_servo(observe, timeout=0.02)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_blocks_circle_when_first_frame_shows_aiming_mode():
    observer = Script([fb(1, cell=(2, 3), reticle=(2, 4))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="unexpected aiming mode"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_second_frame_moved_away_after_servo_reached_target():
    observer = Script([fb(1, cell=(1, 1)), fb(2, cell=(2, 1)),
                       fb(3, cell=(2, 2))])
    servo, client = make_servo(observer)
    with pytest.raises(ServoError, match="shovel target not stable"):
        servo.shovel(2, 1)
    assert buttons_only(client) == [["dpad_down"]]


@pytest.mark.parametrize("target", [(0, 1), (6, 1), (1, 0), (1, 10), (True, 1)])
def test_shovel_rejects_invalid_target_without_io(target):
    observer = Script([fb(1, cell=(1, 1))])
    servo, client = make_servo(observer)
    with pytest.raises(ValueError):
        servo.shovel(*target)
    assert observer.calls == 0
    assert client.pulses == []


def test_shovel_cancelled_before_circle_sends_nothing():
    flag = {"cancel": False}
    observer = Script([fb(1, cell=(2, 3)), fb(2, cell=(2, 3))])

    def on_observe(calls, frame):
        if calls == 2:
            flag["cancel"] = True

    observer.on_observe = on_observe
    servo, client = make_servo(observer, cancelled=lambda: flag["cancel"])
    with pytest.raises(ServoError, match="input inhibited"):
        servo.shovel(2, 3)
    assert client.pulses == []


def test_shovel_never_touches_seed_slots():
    observer = Script([fb(1, cell=(2, 3), slot=1), fb(2, cell=(2, 3), slot=9)])
    servo, client = make_servo(observer)
    servo.shovel(2, 3)
    assert buttons_only(client) == [["circle"]]


# ---------------------------------------------------------------------------
# GridServo: lock / single-writer serialization
# ---------------------------------------------------------------------------


def test_servo_lock_is_reentrant():
    servo, _ = make_servo(Script())
    with servo.lock:
        with servo.lock:
            pass


def test_concurrent_press_calls_are_serialized_by_servo_lock():
    state_lock = threading.Lock()
    seq = {"value": 0}

    def observe():
        with state_lock:
            seq["value"] += 1
            return fb(seq["value"], cell=(1, 1), slot=1)

    active = {"now": 0, "max": 0}
    client = FakeController()

    def slow_pulse(buttons):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        time.sleep(0.02)
        active["now"] -= 1

    client.on_pulse = slow_pulse
    servo = GridServo(client, observe, timeout=0.5)
    errors = []

    def worker(button):
        try:
            servo.press(button)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(b,))
               for b in ("cross", "square")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()
    assert errors == []
    assert sorted(buttons_only(client)) == [["cross"], ["square"]]
    assert active["max"] == 1


def test_plant_holds_lock_for_whole_sequence():
    # While one thread is inside plant(), another thread's press() must wait
    # until the whole select+move+cross sequence is finished.
    entered = threading.Event()
    release = threading.Event()
    frames = deque([
        fb(2, cell=(1, 1), slot=1),
        fb(3, cell=(1, 2), slot=1),
        fb(4, cell=(1, 2), slot=1),  # for the competing press
    ])

    def observe():
        if not entered.is_set():
            entered.set()
            assert release.wait(2.0)
            return fb(1, cell=(1, 1), slot=1)
        return frames.popleft() if frames else None

    client = FakeController()
    servo = GridServo(client, observe, timeout=0.5)
    results = []

    planter = threading.Thread(target=lambda: results.append(servo.plant(1, 1, 2)),
                               name="planter")
    presser = threading.Thread(target=lambda: results.append(servo.press("options")),
                               name="presser")
    planter.start()
    assert entered.wait(2.0)
    presser.start()
    time.sleep(0.05)
    assert presser.is_alive()  # blocked on servo.lock
    release.set()
    planter.join(timeout=2.0)
    presser.join(timeout=2.0)
    assert not planter.is_alive() and not presser.is_alive()
    assert len(results) == 2
    planter_pulses = [p for p in client.pulses if p[3] == "planter"]
    presser_pulses = [p for p in client.pulses if p[3] == "presser"]
    assert [p[0] for p in planter_pulses] == [["dpad_right"], ["cross"]]
    assert [p[0] for p in presser_pulses] == [["options"]]
    # All of the planter's pulses precede the presser's pulse.
    order = [p[3] for p in client.pulses]
    assert order == ["planter", "planter", "presser"]


# ---------------------------------------------------------------------------
# CobCannon (integration with real GridServo)
# ---------------------------------------------------------------------------


def make_cob(frames, **kwargs):
    observer = Script(frames)
    kwargs.setdefault("timeout", 0.05)
    servo, client = make_servo(observer, **kwargs)
    return CobCannon(servo), servo, client, observer


def test_cob_fire_full_two_stage_sequence():
    frames = [
        fb(1, cell=(1, 1)),                       # move cursor to source
        fb(2, reticle=(1, 1)),                    # aiming mode entered
        fb(3, reticle=(2, 1)),                    # dpad_right? no: row -> dpad_down
        fb(4, reticle=(2, 3)),                    # reached target
        fb(5, reticle=(2, 3)),                    # aim stability check
        fb(6, reticle=None),                      # reticle cleared after firing
        fb(7, reticle=None),                      # shot confirmation
    ]
    cob, servo, client, observer = make_cob(frames)
    cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [
        ["cross"], ["dpad_down"], ["dpad_right"], ["cross"]]
    assert all(p[1] == 35 and p[2] == 45 for p in client.pulses)
    assert observer.calls == 7


def test_cob_fire_same_source_and_target_needs_no_dpad():
    frames = [
        fb(1, cell=(2, 3)),
        fb(2, reticle=(2, 3)),
        fb(3, reticle=(2, 3)),
        fb(4, reticle=None),
        fb(5, reticle=None),
    ]
    cob, servo, client, observer = make_cob(frames)
    cob.fire((2, 3), (2, 3))
    assert buttons_only(client) == [["cross"], ["cross"]]
    assert observer.calls == 5


def test_cob_fire_validates_target_before_any_io():
    cob, servo, client, observer = make_cob([fb(1, cell=(1, 1))])
    with pytest.raises(ValueError):
        cob.fire((9, 9), (0, 1))
    assert observer.calls == 0
    assert client.pulses == []


def test_cob_fire_validates_source_before_any_io():
    cob, servo, client, observer = make_cob([fb(1, cell=(1, 1))])
    with pytest.raises(ValueError):
        cob.fire((0, 1), (2, 3))
    assert observer.calls == 0
    assert client.pulses == []


def test_cob_fire_never_fires_blindly_when_reticle_never_appears():
    frames = [fb(1, cell=(1, 1)), fb(2, reticle=None), fb(3, reticle=None)]
    cob, servo, client, observer = make_cob(frames, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"]]  # only the aim-entry press


def test_cob_fire_rejects_aiming_mode_before_moving_to_source():
    frames = [fb(1, cell=(1, 1), reticle=(2, 2))]
    cob, servo, client, observer = make_cob(frames)
    with pytest.raises(ServoError, match="unexpected aiming mode"):
        cob.fire((1, 1), (2, 3))
    assert client.pulses == []
    assert observer.calls == 1


def test_cob_fire_aborts_when_aim_not_stable():
    frames = [
        fb(1, cell=(1, 1)),
        fb(2, reticle=(2, 3)),   # seek converges immediately
        fb(3, reticle=(2, 2)),   # stability frame disagrees
    ]
    cob, servo, client, observer = make_cob(frames)
    with pytest.raises(ServoError, match="cob aim not stable"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"]]  # never fired the second cross
    assert observer.calls == 3


def test_cob_fire_rejects_invalid_observed_reticle():
    frames = [fb(1, cell=(1, 1)), fb(2, reticle=(0, 1))]
    cob, servo, client, observer = make_cob(frames)
    with pytest.raises(ServoError, match="invalid observed cursor"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"]]


def test_cob_fire_reports_shot_not_confirmed_if_reticle_reappears():
    frames = [
        fb(1, cell=(1, 1)),
        fb(2, reticle=(2, 3)),
        fb(3, reticle=(2, 3)),
        fb(4, reticle=None),
        fb(5, reticle=(2, 3)),  # reticle reappeared on confirmation frame
    ]
    cob, servo, client, observer = make_cob(frames)
    with pytest.raises(ServoError, match="cob shot not confirmed"):
        cob.fire((1, 1), (2, 3))
    # Two crosses total (aim + single fire); no retry.
    assert buttons_only(client) == [["cross"], ["cross"]]


def test_cob_fire_times_out_if_reticle_never_clears_without_retry():
    frames = [
        fb(1, cell=(1, 1)),
        fb(2, reticle=(2, 3)),
        fb(3, reticle=(2, 3)),
        fb(4, reticle=(2, 3)),
        fb(5, reticle=(2, 3)),
    ]
    cob, servo, client, observer = make_cob(frames, timeout=0.03)
    with pytest.raises(ServoError, match="fresh visual feedback timed out"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"], ["cross"]]


def test_cob_fire_cancelled_after_aim_entry_stops_before_firing():
    cancel = threading.Event()
    frames = [
        fb(1, cell=(1, 1)),
        fb(2, reticle=(2, 3)),
        fb(3, reticle=(2, 3)),
        fb(4, reticle=None),
        fb(5, reticle=None),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer, cancelled=cancel.is_set)
    client.on_pulse = lambda buttons: cancel.set()
    cob = CobCannon(servo)
    with pytest.raises(ServoError, match="input inhibited"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"]]


def test_cob_fire_cancelled_after_fire_press_does_not_retry():
    cancel = threading.Event()
    frames = [
        fb(1, cell=(1, 1)),
        fb(2, reticle=(2, 3)),
        fb(3, reticle=(2, 3)),
        fb(4, reticle=None),
        fb(5, reticle=None),
    ]
    observer = Script(frames)
    servo, client = make_servo(observer, cancelled=cancel.is_set)
    pulses = {"count": 0}

    def on_pulse(buttons):
        pulses["count"] += 1
        if pulses["count"] == 2:
            cancel.set()

    client.on_pulse = on_pulse
    cob = CobCannon(servo)
    with pytest.raises(ServoError, match="input inhibited"):
        cob.fire((1, 1), (2, 3))
    assert buttons_only(client) == [["cross"], ["cross"]]


def test_cob_fire_holds_servo_lock_for_whole_sequence():
    entered = threading.Event()
    release = threading.Event()
    frames = deque([
        fb(2, reticle=(1, 1)),
        fb(3, reticle=(2, 1)),
        fb(4, reticle=(2, 3)),
        fb(5, reticle=(2, 3)),
        fb(6, reticle=None),
        fb(7, reticle=None),
        fb(8, cell=(1, 1), slot=1),  # competing press() after cob finishes
    ])

    def observe():
        if not entered.is_set():
            entered.set()
            assert release.wait(2.0)
            return fb(1, cell=(1, 1))
        return frames.popleft() if frames else None

    client = FakeController()
    servo = GridServo(client, observe, timeout=0.5)
    cob = CobCannon(servo)
    errors = []

    def fire():
        try:
            cob.fire((1, 1), (2, 3))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def press():
        try:
            servo.press("options")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t_fire = threading.Thread(target=fire, name="cob")
    t_press = threading.Thread(target=press, name="other")
    t_fire.start()
    assert entered.wait(2.0)
    t_press.start()
    time.sleep(0.05)
    assert t_press.is_alive()  # waiting on servo.lock
    release.set()
    t_fire.join(timeout=2.0)
    t_press.join(timeout=2.0)
    assert errors == []
    assert [p[3] for p in client.pulses] == ["cob", "cob", "cob", "cob", "other"]
    assert [p[0] for p in client.pulses] == [
        ["cross"], ["dpad_down"], ["dpad_right"], ["cross"], ["options"]]


# ---------------------------------------------------------------------------
# Watchdog
# ---------------------------------------------------------------------------


class FakeEmergencyClient:
    """Emergency-only client; calling release_all is a hard failure."""

    def __init__(self, *, block=None, entered=None, error=None):
        self.calls = 0
        self._lock = threading.Lock()
        self.entered = entered or threading.Event()
        self.release = block
        self.error = error

    def emergency_close_game(self):
        with self._lock:
            self.calls += 1
        self.entered.set()
        if self.release is not None:
            assert self.release.wait(2.0)
        if self.error is not None:
            raise self.error

    def release_all(self):  # pragma: no cover - must never be called
        raise AssertionError("watchdog must never call release_all")


def gf(seq, mowers=(500.0,), zombie_cols=(), active=True):
    return GuardFrame(seq=seq, mowers=mowers, zombie_cols=zombie_cols, active=active)


def make_wd(observer=None, **kwargs):
    client = FakeEmergencyClient()
    if observer is None:
        observer = Script()
    return Watchdog(client, observer, **kwargs), client, observer


def test_guardframe_defaults_and_frozen():
    f = GuardFrame(seq=1, mowers=(100.0,))
    assert f.zombie_cols == ()
    assert f.active is True
    with pytest.raises(FrozenInstanceError):
        f.seq = 2  # type: ignore[misc]


def test_watchdog_constructor_defaults():
    wd, client, observer = make_wd()
    assert wd.interval == 0.05 and wd.displacement == 12
    assert wd.tripped.is_set() is False
    assert wd._stop.is_set() is False
    assert wd.reason is None and wd.error is None
    assert wd.high_priority is False
    assert wd._seq == -1 and wd._baseline is None
    assert wd._thread.daemon is True
    assert wd._thread.name == "pvz-guard"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"interval": 0.0500001},
        {"interval": 0.1},
        {"interval": 0},
        {"interval": -0.05},
        {"displacement": 0},
        {"displacement": -1},
        {"displacement": float("inf")},
        {"displacement": float("nan")},
    ],
)
def test_watchdog_constructor_rejects_invalid_interval_or_displacement(kwargs):
    with pytest.raises(ValueError, match="invalid watchdog"):
        Watchdog(FakeEmergencyClient(), Script(), **kwargs)


@pytest.mark.parametrize("interval", [0.001, 0.01, 0.05])
@pytest.mark.parametrize("displacement", [0.001, 12, 500.0])
def test_watchdog_constructor_accepts_valid_bounds(interval, displacement):
    wd = Watchdog(FakeEmergencyClient(), Script(), interval=interval,
                  displacement=displacement)
    assert wd.interval == interval and wd.displacement == displacement


def test_check_first_active_frame_establishes_baseline_without_trip():
    wd, client, _ = make_wd()
    assert wd.check(gf(0)) is False
    assert wd._baseline == (500.0,)
    assert wd._seq == 0
    assert not wd.tripped.is_set()
    assert client.calls == 0


def test_check_ignores_stale_and_duplicate_sequences():
    wd, client, _ = make_wd()
    assert wd.check(gf(-1, zombie_cols=(0.0,))) is False  # -1 <= initial -1
    assert wd.check(gf(5)) is False
    assert wd.check(gf(5, zombie_cols=(0.0,))) is False   # duplicate seq
    assert wd.check(gf(4, zombie_cols=(0.0,))) is False   # older seq
    assert not wd.tripped.is_set() and client.calls == 0
    assert wd.check(gf(6, zombie_cols=(0.0,))) is True
    assert wd.reason == "breach"
    assert client.calls == 1


def test_check_inactive_frame_is_ignored_but_consumes_sequence():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(None,), zombie_cols=(0.0,), active=False)) is False
    assert not wd.tripped.is_set()
    assert wd._baseline is None
    # Same sequence can no longer be processed even once the screen is active.
    assert wd.check(gf(1, zombie_cols=(0.0,))) is False
    assert not wd.tripped.is_set()
    assert wd.check(gf(2, zombie_cols=(0.0,))) is True
    assert wd.reason == "breach"
    assert client.calls == 1


@pytest.mark.parametrize(
    "col,should_trip",
    [(0.0, True), (-5.0, True), (1.0, True), (1.0001, False), (1.5, False),
     (9.0, False)],
)
def test_check_zombie_breach_boundary(col, should_trip):
    wd, client, _ = make_wd()
    assert wd.check(gf(1)) is False
    result = wd.check(gf(2, zombie_cols=(5.0, col)))
    assert result is should_trip
    if should_trip:
        assert wd.reason == "breach"
        assert wd.tripped.is_set()
        assert client.calls == 1
    else:
        assert not wd.tripped.is_set()
        assert client.calls == 0


def test_check_mower_none_trips_mower_lost():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0, 600.0))) is False
    assert wd.check(gf(2, mowers=(500.0, None))) is True
    assert wd.reason == "mower_lost"
    assert client.calls == 1


def test_check_mower_shrink_trips_mower_lost():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0, 600.0))) is False
    assert wd.check(gf(2, mowers=(500.0,))) is True
    assert wd.reason == "mower_lost"


def test_check_mower_empty_tuple_after_baseline_trips_mower_lost():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0,))) is False
    assert wd.check(gf(2, mowers=())) is True
    assert wd.reason == "mower_lost"


def test_check_mower_growth_does_not_trip_and_keeps_baseline():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0, 600.0))) is False
    assert wd.check(gf(2, mowers=(500.0, 600.0, 700.0))) is False
    assert wd._baseline == (500.0, 600.0)
    assert wd.check(gf(3, mowers=(500.0, 600.0))) is False
    assert wd.check(gf(4, mowers=(500.0,))) is True
    assert wd.reason == "mower_lost"


def test_check_mower_moved_boundary_at_exact_displacement():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0,))) is False
    assert wd.check(gf(2, mowers=(511.999,))) is False
    assert wd.check(gf(3, mowers=(488.001,))) is False
    assert wd.check(gf(4, mowers=(512.0,))) is True
    assert wd.reason == "mower_moved"
    assert client.calls == 1


def test_check_mower_moved_negative_direction_boundary():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0,))) is False
    assert wd.check(gf(2, mowers=(488.1,))) is False
    assert wd.check(gf(3, mowers=(488.0,))) is True
    assert wd.reason == "mower_moved"


def test_check_mower_moved_is_measured_against_baseline_not_previous_frame():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0,))) is False
    assert wd.check(gf(2, mowers=(505.0,))) is False
    assert wd.check(gf(3, mowers=(510.0,))) is False
    assert wd.check(gf(4, mowers=(512.0,))) is True
    assert wd.reason == "mower_moved"


def test_check_any_single_mower_moving_trips():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(100.0, 200.0, 300.0))) is False
    assert wd.check(gf(2, mowers=(100.0, 200.0, 311.9))) is False
    assert wd.check(gf(3, mowers=(100.0, 200.0, 312.0))) is True
    assert wd.reason == "mower_moved"


def test_check_precedence_breach_over_mower_lost_and_moved():
    wd, client, _ = make_wd()
    assert wd.check(gf(1)) is False
    assert wd.check(gf(2, mowers=(None,), zombie_cols=(0.5,))) is True
    assert wd.reason == "breach"

    wd2, client2, _ = make_wd()
    assert wd2.check(gf(1)) is False
    assert wd2.check(gf(2, mowers=(512.0,), zombie_cols=(1.0,))) is True
    assert wd2.reason == "breach"


def test_check_precedence_mower_lost_over_mower_moved():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(500.0, 600.0))) is False
    assert wd.check(gf(2, mowers=(None, 700.0))) is True
    assert wd.reason == "mower_lost"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_check_nonfinite_mower_raises_without_tripping_or_rpc(bad):
    wd, client, _ = make_wd()
    assert wd.check(gf(1)) is False
    with pytest.raises(ValueError, match="invalid mower center"):
        wd.check(gf(2, mowers=(bad,)))
    assert not wd.tripped.is_set()
    assert wd.reason is None and wd.error is None
    assert client.calls == 0
    # The offending frame's sequence was consumed.
    assert wd._seq == 2
    assert wd.check(gf(2, mowers=(500.0,))) is False
    assert wd.check(gf(3, mowers=(500.0,))) is False


def test_check_nonfinite_first_frame_does_not_establish_baseline():
    wd, client, _ = make_wd()
    with pytest.raises(ValueError, match="invalid mower center"):
        wd.check(gf(1, mowers=(math.nan,)))
    assert wd._baseline is None and wd._seq == 1
    assert wd.check(gf(2, mowers=(500.0,))) is False
    assert wd._baseline == (500.0,)


def test_check_breach_precedes_nonfinite_mower_check():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=(math.nan,), zombie_cols=(0.5,))) is True
    assert wd.reason == "breach"
    assert client.calls == 1


def test_check_level_without_mowers_never_trips():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=())) is False
    assert wd.check(gf(2, mowers=())) is False
    assert wd._baseline == ()
    assert not wd.tripped.is_set() and client.calls == 0
    # Breach detection still works without mowers.
    assert wd.check(gf(3, mowers=(), zombie_cols=(0.0,))) is True
    assert wd.reason == "breach"


def test_check_level_without_mowers_adopts_later_baseline():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, mowers=())) is False
    assert wd.check(gf(2, mowers=(500.0,))) is False
    assert wd._baseline == (500.0,)
    assert wd.check(gf(3, mowers=(512.0,))) is True
    assert wd.reason == "mower_moved"


def test_check_returns_true_only_to_claiming_caller():
    wd, client, _ = make_wd()
    assert wd.check(gf(1)) is False
    assert wd.check(gf(2, zombie_cols=(0.0,))) is True
    assert wd.check(gf(3, zombie_cols=(0.0,))) is False
    assert wd.check(gf(4)) is False
    assert client.calls == 1
    assert wd.reason == "breach"


def test_check_after_stop_returns_false_and_never_trips():
    wd, client, _ = make_wd()
    wd.stop()
    assert wd.check(gf(1, zombie_cols=(0.0,))) is False
    assert not wd.tripped.is_set()
    assert client.calls == 0


def test_check_emergency_rpc_failure_is_latched_without_retry():
    boom = OSError("bridge gone")
    client = FakeEmergencyClient(error=boom)
    wd = Watchdog(client, Script())
    assert wd.check(gf(1)) is False
    assert wd.check(gf(2, mowers=(None,))) is True
    assert wd.error is boom
    assert wd.reason == "mower_lost"
    assert wd.tripped.is_set()
    assert client.calls == 1
    # No blind replay of the emergency macro.
    assert wd.check(gf(3, mowers=(None,))) is False
    assert wd.check(gf(4, zombie_cols=(0.0,))) is False
    assert client.calls == 1


def test_check_sets_tripped_before_blocking_emergency_rpc():
    release = threading.Event()
    client = FakeEmergencyClient(block=release)
    wd = Watchdog(client, Script())
    assert wd.check(gf(1)) is False
    result = {}

    def tripper():
        result["value"] = wd.check(gf(2, zombie_cols=(0.0,)))

    t = threading.Thread(target=tripper)
    t.start()
    assert client.entered.wait(2.0)
    # While the RPC is still in flight the latch is already visible.
    assert wd.tripped.is_set()
    assert wd.reason == "breach"
    start = time.monotonic()
    assert wd.check(gf(3, zombie_cols=(0.0,))) is False
    assert time.monotonic() - start < 0.2
    assert client.calls == 1
    release.set()
    t.join(timeout=2.0)
    assert result["value"] is True
    assert client.calls == 1


def test_concurrent_check_claims_emergency_rpc_exactly_once():
    n = 16
    barrier = threading.Barrier(n)
    release = threading.Event()
    client = FakeEmergencyClient(block=release)
    wd = Watchdog(client, Script())
    assert wd.check(gf(1)) is False
    results = [None] * n

    def worker(i):
        barrier.wait(timeout=2.0)
        results[i] = wd.check(gf(2 + i, zombie_cols=(0.0,)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    assert client.entered.wait(2.0)
    time.sleep(0.02)
    release.set()
    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()
    assert sum(1 for r in results if r is True) == 1
    assert all(r in (True, False) for r in results)
    assert client.calls == 1
    assert wd.tripped.is_set()


def test_concurrent_non_tripping_frames_never_trip():
    n = 8
    barrier = threading.Barrier(n)
    client = FakeEmergencyClient()
    wd = Watchdog(client, Script())
    results = [None] * n

    def worker(i):
        barrier.wait(timeout=2.0)
        results[i] = wd.check(gf(1 + i, mowers=(500.0 + i,)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)
    assert results == [False] * n
    assert not wd.tripped.is_set()
    assert client.calls == 0


def test_watchdog_start_returns_self_and_runs_periodically():
    counter = {"n": 0, "lock": threading.Lock()}

    def observe():
        with counter["lock"]:
            counter["n"] += 1
            n = counter["n"]
        return gf(n, mowers=(500.0,))

    client = FakeEmergencyClient()
    wd = Watchdog(client, observe, interval=0.01)
    assert wd.start() is wd
    assert wait_until(lambda: counter["n"] >= 5, timeout=2.0)
    assert not wd.tripped.is_set()
    assert client.calls == 0
    wd.stop()
    assert wd._stop.is_set()
    assert not wd._thread.is_alive()
    after_stop = counter["n"]
    time.sleep(0.05)
    assert counter["n"] == after_stop


def test_watchdog_thread_trips_on_breach_within_50ms_cadence():
    frames = deque([
        gf(1, mowers=(500.0,)),
        gf(2, mowers=(500.0,)),
        gf(3, mowers=(500.0,), zombie_cols=(0.5,)),
    ])
    client = FakeEmergencyClient()
    wd = Watchdog(client, lambda: frames.popleft() if frames else None, interval=0.05)
    wd.start()
    assert wait_until(wd.tripped.is_set, timeout=2.0)
    assert wd.reason == "breach"
    assert client.calls == 1
    assert wait_until(lambda: not wd._thread.is_alive(), timeout=1.0)
    wd.stop()


def test_watchdog_thread_trips_on_mower_lost():
    frames = deque([gf(1, mowers=(500.0,)), gf(2, mowers=(None,))])
    client = FakeEmergencyClient()
    wd = Watchdog(client, lambda: frames.popleft() if frames else None, interval=0.01)
    wd.start()
    assert wait_until(wd.tripped.is_set, timeout=2.0)
    assert wd.reason == "mower_lost"
    assert client.calls == 1
    wd.stop()


def test_watchdog_skips_none_observations():
    calls = {"n": 0}

    def observe():
        calls["n"] += 1
        return None

    wd, client, _ = make_wd(observe, interval=0.01)
    wd.start()
    assert wait_until(lambda: calls["n"] >= 3, timeout=2.0)
    assert not wd.tripped.is_set()
    assert client.calls == 0
    wd.stop()


def test_watchdog_sensor_exception_latches_without_emergency_rpc():
    boom = RuntimeError("camera unplugged")

    def observe():
        raise boom

    wd, client, _ = make_wd(observe, interval=0.01)
    wd.start()
    assert wait_until(wd.tripped.is_set, timeout=2.0)
    assert wd.reason == "sensor_error"
    assert wd.error is boom
    assert client.calls == 0
    assert wait_until(lambda: not wd._thread.is_alive(), timeout=1.0)
    wd.stop()


def test_watchdog_invalid_mower_center_in_thread_is_sensor_error():
    frames = deque([gf(1, mowers=(math.nan,))])
    wd, client, _ = make_wd(lambda: frames.popleft() if frames else None,
                            interval=0.01)
    wd.start()
    assert wait_until(wd.tripped.is_set, timeout=2.0)
    assert wd.reason == "sensor_error"
    assert isinstance(wd.error, ValueError)
    assert client.calls == 0
    wd.stop()


def test_watchdog_stop_joins_running_thread():
    wd, client, observer = make_wd(Script(), interval=0.01)
    wd.start()
    wd.stop()
    assert wd._stop.is_set()
    assert not wd._thread.is_alive()
    assert wd._thread.ident is not None


def test_watchdog_stop_before_start_is_safe_and_idempotent():
    wd, client, observer = make_wd()
    wd.stop()
    wd.stop()
    assert wd._stop.is_set()
    assert wd._thread.ident is None
    with pytest.raises(RuntimeError, match="guard already closed"):
        wd.start()


def test_watchdog_start_after_trip_raises():
    wd, client, _ = make_wd()
    assert wd.check(gf(1, zombie_cols=(0.0,))) is True
    with pytest.raises(RuntimeError, match="guard already closed"):
        wd.start()


def test_watchdog_start_twice_raises_runtime_error():
    wd, client, observer = make_wd(Script(), interval=0.01)
    wd.start()
    try:
        with pytest.raises(RuntimeError):
            wd.start()
    finally:
        wd.stop()


def test_watchdog_stop_from_observer_callback_does_not_deadlock():
    holder = {}

    def observe():
        holder["wd"].stop()
        return None

    wd, client, _ = make_wd(observe, interval=0.01)
    holder["wd"] = wd
    wd.start()
    assert wait_until(lambda: wd._stop.is_set() and not wd._thread.is_alive(),
                      timeout=2.0)
    wd.stop()  # idempotent from the main thread
    assert not wd.tripped.is_set()
    assert client.calls == 0


def test_watchdog_trip_stops_background_loop():
    calls = {"n": 0}

    def observe():
        calls["n"] += 1
        return gf(calls["n"], zombie_cols=(0.0,))

    wd, client, _ = make_wd(observe, interval=0.01)
    wd.start()
    assert wait_until(wd.tripped.is_set, timeout=2.0)
    assert wait_until(lambda: not wd._thread.is_alive(), timeout=1.0)
    assert calls["n"] == 1
    assert client.calls == 1
    wd.stop()


def test_watchdog_high_priority_is_bool_after_start():
    wd, client, observer = make_wd(Script(), interval=0.01)
    wd.start()
    wd.stop()
    assert isinstance(wd.high_priority, bool)
