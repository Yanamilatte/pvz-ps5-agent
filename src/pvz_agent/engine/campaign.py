"""Run dependency-ready trophy routes; verify each transition on the stream."""
import time
from pathlib import Path

from ..calibration import Patches
from ..planner import Scheduler, TROPHIES

MENU_BUTTONS = {"dpad_left", "dpad_right", "dpad_up", "dpad_down", "cross",
                "options", "l1", "r1", "square", "triangle"}


def campaign(root: Path, tasks: dict, seconds, execute, read, client, play):
    """Routes consist of image-gated menu presses or bounded level profiles.

    An explicit, trophy-specific postcondition is required for persistence.
    The offline planner never infers that an input succeeded.
    """
    scheduler = Scheduler()
    unknown = tasks.keys() - TROPHIES.keys()
    if unknown:
        raise ValueError(f"unknown trophies: {sorted(unknown)}")
    deadline = time.monotonic() + seconds
    completed = []

    def result(reason, trophy=None):
        return {"execute": execute, "stop": reason, "trophy": trophy, "completed": completed}

    def confirmed(anchor, timeout):
        patches = Patches(root, {"anchor": anchor}, {})
        end = min(deadline, time.monotonic() + timeout)
        last, hits = -1, 0
        while time.monotonic() < end:
            frame = read()
            if frame.seq > last:
                last = frame.seq
                hits = hits + 1 if patches.active(frame.bgr) else 0
                if hits == 2:
                    return True
            time.sleep(.012)
        return False

    while time.monotonic() < deadline:
        ready = [t["id"] for t in scheduler.next_tasks() if t["id"] in tasks]
        if not ready:
            return result("no_ready_route")
        trophy = ready[0]
        route = tasks[trophy]
        proof = route["unlocked"]
        if not execute:
            return result("dry_run", trophy)
        for step in route["steps"]:
            if not confirmed(step["before"], step.get("wait", 5)):
                return result("unconfirmed_screen", trophy)
            if "button" in step:
                if step["button"] not in MENU_BUTTONS:
                    raise ValueError("not a menu action")
                client.pulse([step["button"]], hold_ms=35, after_ms=45)
            else:
                budget = min(deadline - time.monotonic(), step["seconds"])
                if budget <= 0:
                    return result("duration", trophy)
                status = play(str(root / step["profile"]), budget, True)
                if status.get("stop") not in (None, "inactive_screen", "duration", "40_flags") or (
                        status.get("status") not in (None, "completed", "already_done")):
                    return {**result("level_stopped", trophy), "level": status}
        if not confirmed(proof, route.get("wait", 5)):
            return result("unconfirmed_trophy", trophy)
        scheduler.mark_complete(trophy, notes="Two-frame match of calibrated unlock marker")
        completed.append(trophy)
    return result("duration")
