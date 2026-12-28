"""Bounded, opt-in closed-loop runner shared by the CLI and MCP."""
import json
import os
import threading
import time
from contextlib import ExitStack, closing
from dataclasses import asdict
from pathlib import Path

from .control.cob_cannon import CobCannon
from .control.grid_servo import GridServo, ServoError
from .control.watchdog import Watchdog
from .engine.observer import Observer
from .engine.campaign import campaign
from .engine.macros import PROFILES, run_profile
from .transport.shm_reader import ShmReader
from .transport.tcp_client import TcpClient

_session = threading.RLock()


def _read(reader):
    frame = reader.read()
    # On macOS Python monotonic() is mach_absolute_time, which can have a
    # different epoch from POSIX CLOCK_MONOTONIC used by the C++ publisher.
    age = time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000 - frame.timestamp_us
    if frame.flags & 3 != 1 or not 0 <= age <= 250_000:
        raise ServoError("inactive or stale stream")
    return frame


def _perform(servo, action):
    match action.kind:
        case "sweep":
            servo.sweep(*action.target)
        case "plant":
            servo.plant(action.slot, *action.cell)
        case "fire":
            CobCannon(servo).fire(action.cell, action.target)
        case "shovel":
            servo.shovel(*action.cell)
        case "cross" | "square" | "swap":
            servo.move_to(*action.cell)
            servo.press("cross" if action.kind == "swap" else action.kind, at=action.cell)
            if action.kind == "swap":
                servo.move_to(*action.target)
                servo.press("cross", at=action.target)
        case _:
            raise ServoError(f"unsupported action: {action.kind}")


class _DryEmergency:
    def emergency_close_game(self):
        pass  # report a latched trip without opening a control socket


def _client(stack, path):
    client = stack.enter_context(closing(TcpClient()))
    reply = client.ping()
    if (reply.get("bridge_version") != 1 or not reply.get("stream_connected")
            or not os.path.samefile(reply["shm_path"], path)):
        raise ServoError("control and video endpoints do not agree")
    return client


def run(profile: str, seconds: float = 30.0, execute: bool = False) -> dict:
    """Run one calibrated level; dry runs never send even a release command."""
    return _run(profile, seconds, execute, allow_campaign=True)


def _run(profile, seconds, execute, *, allow_campaign=False):
    if not 0 < seconds <= 86400 or type(execute) is not bool:
        raise ValueError("invalid duration or execution flag")
    if profile in PROFILES:
        source = Path(os.environ.get("PVZ_PROFILE_DIR", "~/.pvz_agent")).expanduser() / (profile + ".json")
    else:
        source = Path(profile).expanduser()
    config = json.loads(source.read_text(encoding="utf-8"))
    if profile in PROFILES:
        config["macro"] = profile
    path = os.environ.get("PVZ_BRIDGE_SHM_PATH", "/tmp/pvz_ps5_frame.shm")
    if "campaign" in config:
        if not allow_campaign:
            raise ValueError("nested campaigns are not allowed")
        with ExitStack() as stack:
            if not _session.acquire(blocking=False):
                raise RuntimeError("controller already in use")
            stack.callback(_session.release)
            reader = stack.enter_context(ShmReader(path)) if execute else None
            client = _client(stack, path) if execute else None
            return campaign(source.parent, config["campaign"], seconds, execute,
                            lambda: _read(reader), client, _run)
    vision = Observer(source.parent, config)
    watch = config.get("watchdog", "off")
    if watch not in ("off", "breach", "mowers") or (
            watch != "off" and vision.mode == "i_zombie"):
        raise ValueError("invalid watchdog mode")
    with ExitStack() as stack:
        if not _session.acquire(blocking=False):
            raise RuntimeError("controller already in use")
        stack.callback(_session.release)
        reader = stack.enter_context(ShmReader(path))
        client = _client(stack, path) if execute else None
        guard = None
        if watch != "off":
            sensor = stack.enter_context(ShmReader(path))
            emergency = _client(stack, path) if execute else _DryEmergency()

            def observe_guard():
                return vision.guard(_read(sensor), watch)

            guard = Watchdog(emergency, observe_guard)
            initial = observe_guard()
            if not initial.active or not all(x is not None for x in initial.mowers):
                raise ServoError("cannot arm without a verified active board and mower baseline")
            guard.check(initial)
            if not guard.tripped.is_set():
                guard.start()
            stack.callback(guard.stop)

        deadline = time.monotonic() + seconds

        def cancelled():
            return time.monotonic() >= deadline or (guard is not None and guard.tripped.is_set())

        servo = GridServo(client, lambda: vision.feedback(_read(reader)), vision.rows,
                          vision.slots, cancelled=cancelled)
        if "macro" in config:
            def sense():
                return None if cancelled() else vision.world(_read(reader).bgr)

            result = run_profile(config["macro"], sense=sense, servo=servo, seconds=seconds,
                                 execute=execute, rows=vision.rows, slots=vision.slots,
                                 params=config.get("params"))
            if guard:
                guard.stop()
                if guard.tripped.is_set():
                    result.update(status="aborted", stop=guard.reason)
                    if guard.error:
                        result["error"] = str(guard.error)
            return result
        report = {"execute": execute, "frames": 0, "actions": 0, "last": None, "stop": "duration"}
        last_seq = -1
        retry_after = 0.
        try:
            while not cancelled():
                start = time.monotonic()
                frame = _read(reader)
                if frame.seq > last_seq:
                    last_seq = frame.seq
                    if not vision.patches.active(frame.bgr):
                        report["stop"] = "inactive_screen"
                        break
                    report["frames"] += 1
                    if start >= retry_after:
                        action = vision.decide(frame.bgr)
                        if action is not None:
                            report["last"] = asdict(action)
                            if action.kind == "stop":
                                if guard:
                                    guard.check(vision.guard(frame, watch))
                                report["stop"] = action.reason
                                break
                            if execute and not cancelled():
                                _perform(servo, action)
                                report["actions"] += 1
                                retry_after = time.monotonic() + vision.settle
                time.sleep(max(0., min(deadline, start + 0.04) - time.monotonic()))
        except Exception as exc:
            # Emergency preemption can NACK an in-flight pulse. Never send
            # release_all here: it could cancel the PS macro on the other socket.
            if not (guard and guard.tripped.is_set()) and not (
                    isinstance(exc, ServoError) and time.monotonic() >= deadline):
                raise
        finally:
            if guard:
                guard.stop()
        if guard and guard.tripped.is_set():
            report["stop"] = guard.reason
            if guard.error:
                report["error"] = str(guard.error)
        return report
