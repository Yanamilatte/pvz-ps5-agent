"""One safe step at a time, re-detect the board after every smash."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pvz_agent.control.grid_servo import Cell


@dataclass(frozen=True)
class Move:
    kind: str
    cell: Cell | None = None


def decide(vases: Mapping[Cell, str], zombie_cols: Iterable[float] = (),
           lantern_ready: bool = False, *, empty: Iterable[Cell] | None = None) -> Move | None:
    """Use 'unknown' for opaque, 'plant' or 'zombie' for revealed vases.

    Frontmost zombie at column one overrides even an empty vase list. The
    caller must route emergency through the latched watchdog, not a second RPC.
    """
    nearest = min(zombie_cols, default=float("inf"))
    if nearest <= 1:
        return Move("emergency")
    if nearest <= 3:
        return Move("wait")
    if not vases:
        return None
    if any(not (1 <= r <= 5 and 1 <= c <= 9) for r, c in vases):
        raise ValueError("invalid vase coordinate")
    right = max(c for r, c in vases)
    frontier = [k for k in vases if k[1] == right]
    if lantern_ready and any(vases[k] == "unknown" for k in frontier):
        # Empty neighbors only. Maximize newly revealed vases in a 3x3 window.
        candidates = []
        free = set(empty) if empty is not None else None
        for r in range(1, 6):
            for c in range(max(1, right - 1), min(9, right + 1) + 1):
                if (r, c) in vases or (free is not None and (r, c) not in free):
                    continue
                revealed = [x for x in vases if vases[x] == "unknown"
                            and abs(x[0] - r) <= 1 and abs(x[1] - c) <= 1]
                if any(x[1] == right for x in revealed):
                    candidates.append((len(revealed), c, -r))
        if candidates:
            _, c, neg_r = max(candidates)
            return Move("lantern", (-neg_r, c))
    rank = {"plant": 0, "sun": 0, "unknown": 1, "zombie": 2, "gargantuar": 3}
    target = min(frontier, key=lambda k: (rank.get(vases[k], 1), k[0]))
    if nearest < float("inf") and rank.get(vases[target], 1) >= 1:
        return Move("wait")
    return Move("break", target)
