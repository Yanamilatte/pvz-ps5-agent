"""Extracted *Plants vs. Zombies: Replanted* (v1.4.1461.0) structured game data.

Provides lazy, cached, zero-IO-on-import access to:
- Plant definitions (80 entries, sun costs, Cloudy Day costs, cooldowns at 120 Hz
  & Turbo/Cloudy multipliers, exact 6x8 Seed Chooser ``(row, col)`` positions)
- Zombie definitions (37 entries, wave weights, unlock levels, threat attributes)
- Level definitions (142 levels across Adventure, Cloudy Day, Minigames, Limbo,
  Puzzle, Survival, Co-op, Versus, and Great Wall) + automated counter-deck advisor
- Achievements / PS5 trophies (37 non-platinum trophies with official Sony EN/ZH
  titles, descriptions, and binary-verified unlock gates)
- Cloudy Day config, PS5 gamepad cursor timings, Sony EN/ZH localization strings,
  and 1280x720 UI/lawn geometry derived from Replanted's 4K canvas
- Visual template loader & matcher for extracted character/gameplay/background PNGs
"""

from __future__ import annotations

from .catalog import (
    DEFAULT_BASE_TICK_HZ,
    HARDER_BASE_TICK_HZ,
    TURBO_SPEEDS,
    AchievementSpec,
    CloudyDayConfig,
    GamepadCursorConfig,
    LevelAnalysis,
    LevelSpec,
    PlantSpec,
    ReplantedCatalog,
    ZombieSpec,
    analyze_level,
    clear_cache,
    cloudy_day_cost,
    cloudy_day_refresh_ticks,
    default_gamedata_dir,
    get_catalog,
    resolve_chooser_targets,
)
from .routes import adventure_unlocked_max_seed, build_level_plan, generate_campaign_routes
from .templates import PLANT_ID_TO_SPRITE, ZOMBIE_ID_TO_SPRITE, VisualTemplates, get_visual_templates

__all__ = [
    "AchievementSpec",
    "CloudyDayConfig",
    "DEFAULT_BASE_TICK_HZ",
    "GamepadCursorConfig",
    "HARDER_BASE_TICK_HZ",
    "LevelAnalysis",
    "LevelSpec",
    "PLANT_ID_TO_SPRITE",
    "PlantSpec",
    "ReplantedCatalog",
    "TURBO_SPEEDS",
    "VisualTemplates",
    "ZOMBIE_ID_TO_SPRITE",
    "ZombieSpec",
    "adventure_unlocked_max_seed",
    "analyze_level",
    "build_level_plan",
    "clear_cache",
    "cloudy_day_cost",
    "cloudy_day_refresh_ticks",
    "default_gamedata_dir",
    "generate_campaign_routes",
    "get_catalog",
    "get_visual_templates",
    "resolve_chooser_targets",
]
