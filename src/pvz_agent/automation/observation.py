from __future__ import annotations

from dataclasses import dataclass
from pvz_agent.automation.perception import (
    detect_cursor,
    detect_mowers,
    detect_sun_orbs,
    detect_wave_progress,
    detect_zombies,
)


@dataclass(frozen=True)
class Observation:
    cursor: tuple[int, int] | None
    mowers: list[bool]
    threatened: dict[int, bool]
    earliest: dict[int, int | None]
    orbs: list[tuple[int, int]]
    wave: float


def observe(frame, ref_empty, lawn, centers, planted):
    """Pure shared observation path for live play and offline replay."""
    cursor = detect_cursor(frame, lawn, centers)
    threatened, earliest = detect_zombies(
        frame, ref_empty, lawn, centers, planted, cursor_cell=cursor
    )
    return Observation(cursor, detect_mowers(frame, lawn), threatened, earliest,
                       detect_sun_orbs(frame, centers), detect_wave_progress(frame))
