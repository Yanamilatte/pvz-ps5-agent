"""Translate observed puzzle boards into *one* feedback-controlled move."""
from .tactical import Action
from ..solvers import i_zombie, minigames, vasebreaker


class Arcade:
    def __init__(self, config, patches, centers):
        self.cfg = config
        self.mode = config["mode"]
        self.patches = patches
        self.centers = centers
        self.previous = None

    def decide(self, frame, threats, sun, slots):
        if self.mode == "bowling":
            choice = minigames.best_bowling_lane([(z.row, round(z.col)) for z in threats])
            if choice and choice[1] >= self.cfg.get("min_hits", 5):
                return Action("cross", (choice[0], self.cfg.get("launch_col", 1)))
            return None
        if self.mode == "whack":
            prev, self.previous = self.previous, frame
            if prev is None:
                return None
            targets = minigames.whack_targets(prev, frame, roi=tuple(self.cfg["roi"]))
            for x, y in targets:
                def distance(cell):
                    cx, cy = self.centers[cell]
                    return (x - cx) ** 2 + (y - cy) ** 2

                cell = min(self.centers, key=distance)
                if distance(cell) < 60**2:
                    return Action("square", cell)
            return None

        labels = self.patches.scan(frame, "puzzle")
        if self.mode == "stars":
            required = {tuple(c) for c in self.cfg["required"]}
            if "starfruit" not in slots or not required.issubset(labels):
                return None
            target = minigames.seeing_stars(required, {k for k, v in labels.items() if v == "starfruit"})
            if target and labels[target] == "empty":
                return Action("plant", target, "starfruit", slots["starfruit"])
            return None

        if self.mode == "vasebreaker":
            vases = {k: v for k, v in labels.items() if v != "empty"}
            move = vasebreaker.decide(vases, [z.col for z in threats], "plantern" in slots,
                                      empty=set(labels) - set(vases))
            if move and move.kind == "lantern" and labels.get(move.cell) == "empty":
                return Action("plant", move.cell, "plantern", slots["plantern"])
            if move and move.kind == "break" and move.cell in vases:
                return Action("cross", move.cell)
            if move and move.kind == "emergency":
                return Action("stop", (1, 1), reason="vase breach")
            return None

        if self.mode not in ("match3", "twist", "i_zombie"):
            raise ValueError(f"unknown mode: {self.mode}")
        cols = 5 if self.mode == "i_zombie" else 8
        if any((r, c) not in labels for r in range(1, 6) for c in range(1, cols + 1)):
            return None  # partial board, e.g. a swap animation
        board = [[labels[r, c] for c in range(1, cols + 1)] for r in range(1, 6)]
        if self.mode == "twist":
            target = minigames.best_twist(board)
            return Action("cross", target) if target else None
        if self.mode == "match3":
            swap = minigames.best_swap(board)
            return Action("swap", swap[0], target=swap[1]) if swap else None

        if sun is not None:
            plants = [["" if p == "empty" else p for p in row] for row in board]
            done = {r for r, _ in self.patches.scan(frame, "cleared")}
            busy = {z.row for z in threats}
            for attack in i_zombie.plan(plants, sun, available=slots, cleared=done | busy,
                                        max_group=1):
                if attack.zombies and attack.zombies[0] in slots:
                    name = attack.zombies[0]
                    return Action("plant", (attack.row, 6), name, slots[name])
        return None
