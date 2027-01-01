from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlayerState:
    planted: dict[tuple[int, int], str] = field(default_factory=dict)
    planted_at: dict[tuple[int, int], float] = field(default_factory=dict)
    eaten_rows: dict[int, float] = field(default_factory=dict)
    orb_visit_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    orb_last_visit_ts: dict[tuple[int, int], float] = field(default_factory=dict)
    orb_cooldown_until: dict[tuple[int, int], float] = field(default_factory=dict)
    blocked_cells: dict[tuple[int, int], float] = field(default_factory=dict)
    last_sun: int = 50
    sun_initialized: bool = False
    pending_sun_jump: int | None = None
    spudow_triggered: bool = False
    spudow_mine_cell: tuple[int, int] | None = None
    actions: int = 0
    last_action: str = "init"
    trophies: list[str] = field(default_factory=list)
    last_trophy_ts: float = 0.0
    sweep_idx: int = 0
    last_sweep_ts: float = 0.0
    last_status_ts: float = 0.0
    last_trophy_check_ts: float = 0.0
    last_sun_ocr_ts: float = 0.0
    anchor_lost_since: float | None = None
    turbo_enabled: bool = False
    reward_candidate: tuple[int, int] | None = None
    reward_candidate_since: float | None = None
    last_reward_click_ts: float = 0.0
