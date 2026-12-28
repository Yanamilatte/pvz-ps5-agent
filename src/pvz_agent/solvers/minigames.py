"""Puzzle geometry. Grid results are 1-based, image points are 0-based pixels."""
from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from pvz_agent.control.grid_servo import Cell


def bowling_trace(zombies: Iterable[Cell], lane: int, bounce: int,
                  *, rows: int = 5, cols: int = 9) -> tuple[Cell, ...]:
    """Horizontal until first impact, then a ±45° trajectory.

    Simulate one of the two first-bounce signs. Reverse the diagonal on
    impact or at the top/bottom edge; this is a prediction, not hit proof.
    """
    if bounce not in (-1, 1) or rows < 2 or not 1 <= lane <= rows:
        raise ValueError("invalid bowling lane or direction")
    occupied = set(zombies)
    hits = []
    r, dr = lane, 0
    for c in range(1, cols + 1):
        if (r, c) in occupied:
            hits.append((r, c))
            dr = -dr if dr else bounce
        if not 1 <= r + dr <= rows:
            dr = -dr
        r += dr
    return tuple(hits)


def best_bowling_lane(zombies: Iterable[Cell], *, rows: int = 5, cols: int = 9) -> Cell | None:
    """Return (lane, predicted best hits); use worst case to break ties."""
    cells = {(row, round(col)) for row, col in zombies}
    scores = []
    for lane in range(1, rows + 1):
        outcomes = [len(bowling_trace(cells, lane, d, rows=rows, cols=cols)) for d in (-1, 1)]
        scores.append((max(outcomes), min(outcomes), -lane))
    best, _, neg_lane = max(scores)
    return (-neg_lane, best) if best else None


def _matches(grid: list[list]) -> set[Cell]:
    hits = set()
    for r in range(5):
        for c in range(8):
            name = grid[r][c]
            if name is None or name == "":
                continue
            for dr, dc in ((1, 0), (0, 1)):
                if (r + 2 * dr < 5 and c + 2 * dc < 8 and
                        grid[r + dr][c + dc] == name == grid[r + 2 * dr][c + 2 * dc]):
                    hits.update((r + i * dr, c + i * dc) for i in range(3))
    return hits


def _best_match(board: Sequence[Sequence], twist: bool) -> tuple[Cell, ...] | None:
    if len(board) != 5 or any(len(row) != 8 for row in board):
        raise ValueError("match board must contain five rows of eight")
    grid = [list(row) for row in board]
    before = _matches(grid)
    best, best_score = None, 0
    for r in range(5):
        for c in range(8):
            right, down = (r, c + 1), (r + 1, c)
            moves = [[(r, c), right, (r + 1, c + 1), down]] if twist else [
                [(r, c), right], [(r, c), down]]
            for move in moves:
                if any(y >= 5 or x >= 8 for y, x in move):
                    continue
                pieces = [grid[y][x] for y, x in move]
                if any(p is None or p == "" for p in pieces) or len(set(pieces)) == 1:
                    continue
                for i, (y, x) in enumerate(move):
                    grid[y][x] = pieces[i - 1]
                changed = _matches(grid) - before
                for (y, x), p in zip(move, pieces):
                    grid[y][x] = p
                if len(changed) > best_score:
                    best_score = len(changed)
                    best = tuple((y + 1, x + 1) for y, x in move)
    return best


def best_swap(board: Sequence[Sequence]) -> tuple[Cell, Cell] | None:
    """Enumerate all orthogonal neighbors; ignore pre-existing matches."""
    return _best_match(board, False)


def best_twist(board: Sequence[Sequence]) -> Cell | None:
    """Top-left cell of the best clockwise 2x2 rotation."""
    move = _best_match(board, True)
    return move[0] if move else None


def whack_targets(prev: np.ndarray, frame: np.ndarray, *,
                  roi: tuple[int, int, int, int] | None = None,
                  threshold: int = 28, min_area: int = 64) -> list[tuple[int, int]]:
    """Largest changed connected regions first. Skip scene-wide transitions."""
    if prev.shape != frame.shape or frame.ndim not in (2, 3):
        raise ValueError("frames must be identical in shape")
    h, w = frame.shape[:2]
    x, y, rw, rh = roi or (0, 0, w, h)
    if x < 0 or y < 0 or rw <= 0 or rh <= 0 or x + rw > w or y + rh > h:
        raise ValueError("ROI outside frame")
    box = np.s_[y:y + rh, x:x + rw]
    diff = cv2.absdiff(prev[box], frame[box])
    if diff.ndim == 3:
        diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(mask) > 0.5 * rw * rh:
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    ranked = sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    return [(x + round(centers[i, 0]), y + round(centers[i, 1])) for i in ranked
            if stats[i, cv2.CC_STAT_AREA] >= min_area]


def seeing_stars(required: Iterable[Cell], occupied: Iterable[Cell]) -> Cell | None:
    """Prioritize unfilled outlines that cover the most distinct firing lanes."""
    missing = set(required) - set(occupied)
    def priority(cell: Cell):
        r, c = cell
        # One vertical pair, two forward diagonals and a backward shot.
        coverage = min(5 - r, 9 - c) + min(r - 1, 9 - c) + c - 1
        return (-coverage, abs(3 - r), c, r)
    return min(missing, key=priority, default=None)
