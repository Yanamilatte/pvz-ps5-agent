"""Platinum planner: 38-trophy DAG, persistent progress and card strategies.

Public API
----------
- ``TROPHIES`` / ``get_trophy`` / ``next_available`` / ``topological_order``
  (full T0-T5 dependency graph of all 38 PS5 trophies)
- ``ProgressStore`` (atomic JSON persistence)
- ``generate_card_strategy`` / ``CardConstraints`` / ``PLANTS`` (ban-aware,
  1-based seed-slot card selection)
- ``Scheduler`` (ties DAG + progress + macro profiles together)
"""

from .cards import (
    CARD_PRESETS,
    DEFAULT_PREFERENCE,
    PLANTS,
    PLANT_NAMES,
    CardConstraints,
    CardPick,
    CardStrategy,
    build_card_strategy,
    generate_card_strategy,
    is_plant_allowed,
    normalize_plant_name,
)
from .progress import (
    Progress,
    ProgressError,
    ProgressStore,
    default_progress_path,
    load_progress,
    mark_completed,
    save_progress,
)
from .scheduler import Scheduler
from .trophies import (
    ALL_TROPHIES,
    DAGError,
    TIER_ORDER,
    TROPHIES,
    TROPHY_LIST,
    TROPHY_ORDER,
    Trophy,
    get_trophy,
    next_available,
    resolve_trophy_id,
    tier_counts,
    topological_order,
    validate_dag,
)

__all__ = [
    "CARD_PRESETS",
    "ALL_TROPHIES",
    "DAGError",
    "DEFAULT_PREFERENCE",
    "PLANTS",
    "PLANT_NAMES",
    "Progress",
    "ProgressError",
    "ProgressStore",
    "Scheduler",
    "TIER_ORDER",
    "TROPHIES",
    "TROPHY_LIST",
    "TROPHY_ORDER",
    "Trophy",
    "CardConstraints",
    "CardPick",
    "CardStrategy",
    "build_card_strategy",
    "default_progress_path",
    "generate_card_strategy",
    "get_trophy",
    "is_plant_allowed",
    "load_progress",
    "mark_completed",
    "next_available",
    "normalize_plant_name",
    "resolve_trophy_id",
    "save_progress",
    "tier_counts",
    "topological_order",
    "validate_dag",
]
