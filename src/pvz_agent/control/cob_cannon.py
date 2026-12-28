"""Two-stage cob controller; never fire blindly, or retry a shot on timeout."""
from .grid_servo import Cell, GridServo, ServoError


class CobCannon:
    def __init__(self, servo: GridServo):
        self.servo = servo

    def fire(self, source: Cell, target: Cell) -> None:
        s = self.servo
        with s.lock:
            s.validate(target)
            s.move_to(*source)
            s._pulse("cross")
            # This uses the actual aiming marker, not the lawn cursor.
            s._seek("reticle", target)
            if s.fresh().reticle != target:
                raise ServoError("cob aim not stable")
            s._pulse("cross")
            s.fresh(lambda f: f.reticle is None)
            if s.fresh().reticle is not None:
                raise ServoError("cob shot not confirmed")
