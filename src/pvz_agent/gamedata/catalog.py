"""Typed loader and tactical query API for extracted PvZ: Replanted JSON data."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# Binary-verified simulation rates (Replanted v1.4.1461.0, Constants.Gameplay):
# Default mode runs at 120 ticks/s (1.2x classic PvZ1); "Harder?" runs at 100 ticks/s.
DEFAULT_BASE_TICK_HZ: float = 120.0
HARDER_BASE_TICK_HZ: float = 100.0
TURBO_SPEEDS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5)

# Mapping from Unity m_gameArea integer to canonical terrain name.
GAME_AREA_TERRAIN: dict[int, str] = {
    0: "day",
    1: "night",
    2: "pool",
    3: "fog",
    4: "roof",
    5: "boss",
    6: "zen_garden",
    7: "tree_of_wisdom",
    8: "china",
}

TERRAIN_ROWS: dict[str, int] = {
    "day": 5,
    "night": 5,
    "pool": 6,
    "fog": 6,
    "roof": 5,
    "boss": 5,
    "china": 5,
}

# Canonical snake_case plant ids aligned with pvz_agent.planner.cards.PLANTS.
SEED_TYPE_TO_ID: dict[int, str] = {
    0: "peashooter",
    1: "sunflower",
    2: "cherry_bomb",
    3: "wall_nut",
    4: "potato_mine",
    5: "snow_pea",
    6: "chomper",
    7: "repeater",
    8: "puff_shroom",
    9: "sun_shroom",
    10: "fume_shroom",
    11: "grave_buster",
    12: "hypno_shroom",
    13: "scaredy_shroom",
    14: "ice_shroom",
    15: "doom_shroom",
    16: "lily_pad",
    17: "squash",
    18: "threepeater",
    19: "tangle_kelp",
    20: "jalapeno",
    21: "spikeweed",
    22: "torchwood",
    23: "tall_nut",
    24: "sea_shroom",
    25: "plantern",
    26: "cactus",
    27: "blover",
    28: "split_pea",
    29: "starfruit",
    30: "pumpkin",
    31: "magnet_shroom",
    32: "cabbage_pult",
    33: "flower_pot",
    34: "kernel_pult",
    35: "coffee_bean",
    36: "garlic",
    37: "umbrella_leaf",
    38: "marigold",
    39: "melon_pult",
    40: "gatling_pea",
    41: "twin_sunflower",
    42: "gloom_shroom",
    43: "cattail",
    44: "winter_melon",
    45: "gold_magnet",
    46: "spikerock",
    47: "cob_cannon",
    48: "imitater",
    49: "explode_o_nut",
    50: "giant_wall_nut",
    51: "sprout",
    52: "leftpeater",
}

ZOMBIE_TYPE_TO_ID: dict[int, str] = {
    0: "zombie",
    1: "flag",
    2: "conehead",
    3: "pole_vaulting",
    4: "buckethead",
    5: "newspaper",
    6: "screen_door",
    7: "football",
    8: "dancing",
    9: "backup_dancer",
    10: "ducky_tube",
    11: "snorkel",
    12: "zomboni",
    13: "bobsled",
    14: "dolphin_rider",
    15: "jack_in_the_box",
    16: "balloon",
    17: "digger",
    18: "pogo",
    19: "yeti",
    20: "bungee",
    21: "ladder",
    22: "catapult",
    23: "gargantuar",
    24: "imp",
    25: "zomboss",
    26: "peashooter_zombie",
    27: "wall_nut_zombie",
    28: "jalapeno_zombie",
    29: "gatling_pea_zombie",
    30: "squash_zombie",
    31: "tall_nut_zombie",
    32: "giga_gargantuar",
    33: "zombatar",
    34: "target",
    35: "trash_can",
    36: "gravestone",
}

# Binary-verified achievement type (0..36) -> canonical pvz_agent trophy id.
ACHIEVEMENT_TYPE_TO_TROPHY_ID: dict[int, str] = {
    0: "home_lawn_security",
    1: "nobel_peas_prize",
    2: "better_off_dead",
    3: "china_shop",
    4: "spudow",
    5: "explodonator",
    6: "morticulturalist",
    7: "dont_pea_in_the_pool",
    8: "roll_some_heads",
    9: "grounded",
    10: "cryptozombologist",
    11: "penny_pincher",
    12: "sunny_days",
    13: "popcorn_party",
    14: "good_morning",
    15: "no_fungus_among_us",
    16: "beyond_the_grave",
    17: "immortal",
    18: "towering_wisdom",
    19: "ask_me_about_mustache_mode",
    20: "disco_is_undead",
    21: "final_rest",
    22: "life_well_lived",
    23: "cloud_cover",
    24: "pyromaniac",
    25: "alive_and_planting",
    26: "wall_not_attack",
    27: "shooting_star",
    28: "sol_invictus",
    29: "sproing_sproing",
    30: "i_win",
    31: "smashing",
    32: "last_mown_standing",
    33: "enlightened",
    34: "second_life",
    35: "life_half_empty",
    36: "life_half_full",
}

# Mechanic tags for zombies used by automated counter-deck analysis.
METALLIC_ZOMBIES: frozenset[str] = frozenset(
    {"buckethead", "screen_door", "football", "jack_in_the_box", "digger", "pogo", "ladder"}
)
VAULTING_ZOMBIES: frozenset[str] = frozenset({"pole_vaulting", "dolphin_rider", "pogo"})
AQUATIC_ZOMBIES: frozenset[str] = frozenset({"ducky_tube", "snorkel", "dolphin_rider"})
CRUSHING_ZOMBIES: frozenset[str] = frozenset({"zomboni", "catapult", "gargantuar", "giga_gargantuar"})
FLYING_ZOMBIES: frozenset[str] = frozenset({"balloon"})
SHIELDED_ZOMBIES: frozenset[str] = frozenset({"screen_door", "ladder", "newspaper"})

# Binary-verified trophy edge-case notes from IL2CPP audit (mechanics_audit.md).
VERIFIED_TROPHY_NOTES: dict[str, str] = {
    "ask_me_about_mustache_mode": (
        "Requires Adventure 5-2 (mLevel > 41) or finished Adventure to unlock toggle; "
        "must apply on active Board."
    ),
    "life_half_empty": "Available from Level 1; toggling Retro Zombie grants immediately.",
    "life_half_full": "Available from Level 1; toggling Head Crab grants immediately.",
    "cryptozombologist": "Grants immediately when Yeti spawns on Adventure 4-10 (wave >= 0); killing not required.",
    "penny_pincher": "Counts only Silver and Gold coins in a row (30); Diamonds do not increment.",
    "immortal": "Requires 20 Survival Endless flags (10 two-flag rounds).",
    "alive_and_planting": "Requires 40 Survival Endless flags (20 two-flag rounds).",
    "enlightened": "Requires 38 Zen Garden species (SeedType 0..39 excluding Flower Pot and Marigold); historical flags allow selling plants immediately.",
    "nobel_peas_prize": "Requires Adventure + 48 classic trophies (20 MiniGame + 18 Puzzle + 10 Survival); does not require Endless, Cloudy Day, R.I.P., or Limbo.",
    "life_well_lived": "Complete R.I.P. Adventure 5-10 with zero lawnmower activations (R.I.P. spawns 1 random mower per level).",
}


def _slug(text: str) -> str:
    cleaned = text.strip().lower().replace("'", "").replace("\u2019", "")
    return re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")


def cloudy_day_cost(base_cost: int, cost_scale: float = 0.5) -> int:
    """Compute exact Replanted Cloudy Day sun cost (rounds up to nearest 5)."""
    if base_cost <= 0:
        return 0
    raw = int(base_cost * cost_scale)
    return int(math.ceil(raw / 5.0) * 5)


def cloudy_day_refresh_ticks(base_ticks: int, cooldown_scale: float = 0.125) -> int:
    """Compute exact Replanted Cloudy Day recharge duration in game ticks."""
    return int(base_ticks * cooldown_scale)


def default_gamedata_dir() -> Path:
    """Resolve the extracted Replanted data directory.

    Search order:
    1. ``$PVZ_GAMEDATA_DIR`` environment variable (if set)
    2. Repo-local ``data/replanted`` (relative to this package)
    3. ``~/.pvz_agent/replanted``
    """
    env = os.environ.get("PVZ_GAMEDATA_DIR")
    if env:
        return Path(env).expanduser()
    repo_candidate = Path(__file__).resolve().parents[3] / "data" / "replanted"
    if (repo_candidate / "json").is_dir():
        return repo_candidate
    return Path.home() / ".pvz_agent" / "replanted"


@dataclass(frozen=True)
class PlantSpec:
    id: str
    seed_type: int
    unity_name: str
    sun_cost: int
    versus_cost: int
    refresh_ticks: int
    launch_rate_ticks: int
    sub_class: int
    packet_index: int
    chooser_row: int | None
    chooser_col: int | None
    en_name: str
    zh_hans_name: str
    preview_sprite: str
    packet_sprite: str

    @property
    def cloudy_cost(self) -> int:
        return cloudy_day_cost(self.sun_cost)

    @property
    def chooser_cell(self) -> tuple[int, int] | None:
        if self.chooser_row is None or self.chooser_col is None:
            return None
        return (self.chooser_row, self.chooser_col)

    def refresh_seconds(
        self,
        *,
        turbo: float = 1.0,
        cloudy: bool = False,
        harder_100hz: bool = False,
    ) -> float:
        """Wall-clock recharge duration in seconds under Replanted tick timing."""
        ticks = cloudy_day_refresh_ticks(self.refresh_ticks) if cloudy else self.refresh_ticks
        hz = HARDER_BASE_TICK_HZ if harder_100hz else DEFAULT_BASE_TICK_HZ
        return round(ticks / (hz * max(turbo, 0.1)), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "seed_type": self.seed_type,
            "unity_name": self.unity_name,
            "sun_cost": self.sun_cost,
            "cloudy_cost": self.cloudy_cost,
            "versus_cost": self.versus_cost,
            "refresh_ticks": self.refresh_ticks,
            "refresh_s_1x": self.refresh_seconds(turbo=1.0),
            "refresh_s_2x": self.refresh_seconds(turbo=2.0),
            "refresh_s_cloudy_2x": self.refresh_seconds(turbo=2.0, cloudy=True),
            "launch_rate_ticks": self.launch_rate_ticks,
            "sub_class": self.sub_class,
            "chooser_cell": list(self.chooser_cell) if self.chooser_cell else None,
            "en_name": self.en_name,
            "zh_hans_name": self.zh_hans_name,
            "preview_sprite": self.preview_sprite,
            "packet_sprite": self.packet_sprite,
        }


@dataclass(frozen=True)
class ZombieSpec:
    id: str
    zombie_type: int
    unity_name: str
    value: int
    first_level: int
    first_wave: int
    weight: int
    versus_body_hp: int
    versus_armor_hp: int
    en_name: str
    zh_hans_name: str
    preview_sprite: str

    @property
    def is_metallic(self) -> bool:
        return self.id in METALLIC_ZOMBIES

    @property
    def can_vault(self) -> bool:
        return self.id in VAULTING_ZOMBIES

    @property
    def is_aquatic(self) -> bool:
        return self.id in AQUATIC_ZOMBIES

    @property
    def is_flying(self) -> bool:
        return self.id in FLYING_ZOMBIES

    @property
    def crushes_plants(self) -> bool:
        return self.id in CRUSHING_ZOMBIES

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "zombie_type": self.zombie_type,
            "unity_name": self.unity_name,
            "value": self.value,
            "first_level": self.first_level,
            "first_wave": self.first_wave,
            "weight": self.weight,
            "versus_body_hp": self.versus_body_hp,
            "versus_armor_hp": self.versus_armor_hp,
            "en_name": self.en_name,
            "zh_hans_name": self.zh_hans_name,
            "preview_sprite": self.preview_sprite,
            "tags": sorted(
                t
                for t, cond in (
                    ("metallic", self.is_metallic),
                    ("vaulting", self.can_vault),
                    ("aquatic", self.is_aquatic),
                    ("flying", self.is_flying),
                    ("crushing", self.crushes_plants),
                    ("shielded", self.id in SHIELDED_ZOMBIES),
                )
                if cond
            ),
        }


@dataclass(frozen=True)
class LevelSpec:
    unity_name: str
    short_key: str
    order: int
    game_mode: int
    reloaded_game_mode: int
    level_number: int
    game_area: int
    terrain: str
    rows: int
    zombie_type_ids: tuple[int, ...]
    zombie_ids: tuple[str, ...]
    waves: int
    initial_sun: int
    entry_type: int
    is_special: bool
    is_limbo: bool
    en_name: str
    zh_hans_name: str

    @property
    def is_cloudy_day(self) -> bool:
        return self.reloaded_game_mode == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "unity_name": self.unity_name,
            "short_key": self.short_key,
            "order": self.order,
            "game_mode": self.game_mode,
            "reloaded_game_mode": self.reloaded_game_mode,
            "level_number": self.level_number,
            "game_area": self.game_area,
            "terrain": self.terrain,
            "rows": self.rows,
            "waves": self.waves,
            "initial_sun": self.initial_sun,
            "zombie_ids": list(self.zombie_ids),
            "is_cloudy_day": self.is_cloudy_day,
            "is_special": self.is_special,
            "is_limbo": self.is_limbo,
            "en_name": self.en_name,
            "zh_hans_name": self.zh_hans_name,
        }


@dataclass(frozen=True)
class AchievementSpec:
    trophy_id: str
    achievement_type: int
    playstation_id: int
    unity_name: str
    en_title: str
    zh_hans_title: str
    en_description: str
    zh_hans_description: str
    verified_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "trophy_id": self.trophy_id,
            "achievement_type": self.achievement_type,
            "playstation_id": self.playstation_id,
            "unity_name": self.unity_name,
            "en_title": self.en_title,
            "zh_hans_title": self.zh_hans_title,
            "en_description": self.en_description,
            "zh_hans_description": self.zh_hans_description,
            "verified_note": self.verified_note,
        }


@dataclass(frozen=True)
class CloudyDayConfig:
    num_waves_till_cloudy: int
    num_waves_till_sunny: int
    waves_variance: int
    countdown_variance: int
    weather_message_delay: int
    base_sun_chance: int
    cost_reduction_factor: float
    cooldown_reduction_factor: float
    sun_chance_reduction_factor: float
    sunflower_anim_delay_min: float
    sunflower_anim_delay_max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_waves_till_cloudy": self.num_waves_till_cloudy,
            "num_waves_till_sunny": self.num_waves_till_sunny,
            "waves_variance": self.waves_variance,
            "countdown_variance": self.countdown_variance,
            "weather_message_delay": self.weather_message_delay,
            "base_sun_chance": self.base_sun_chance,
            "cost_reduction_factor": self.cost_reduction_factor,
            "cooldown_reduction_factor": self.cooldown_reduction_factor,
            "sun_chance_reduction_factor": self.sun_chance_reduction_factor,
            "sunflower_anim_delay_min": self.sunflower_anim_delay_min,
            "sunflower_anim_delay_max": self.sunflower_anim_delay_max,
        }


@dataclass(frozen=True)
class GamepadCursorConfig:
    cursor_speed: float
    cursor_reset_time: float
    extra_coin_collect_size: int
    shovel_hold_time: float
    butter_hold_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cursor_speed": self.cursor_speed,
            "cursor_reset_time": self.cursor_reset_time,
            "extra_coin_collect_size": self.extra_coin_collect_size,
            "shovel_hold_time": self.shovel_hold_time,
            "butter_hold_time": self.butter_hold_time,
        }


@dataclass(frozen=True)
class LevelAnalysis:
    level: LevelSpec
    required_plants: tuple[str, ...]
    counter_reasons: dict[str, str]
    recommended_deck: tuple[str, ...]
    chooser_targets: tuple[tuple[int, int], ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.to_dict(),
            "required_plants": list(self.required_plants),
            "counter_reasons": dict(self.counter_reasons),
            "recommended_deck": list(self.recommended_deck),
            "chooser_targets": [list(c) for c in self.chooser_targets],
            "seed_picker_targets_arg": ";".join(f"{r},{c}" for r, c in self.chooser_targets),
            "warnings": list(self.warnings),
        }


def _short_level_key(raw: dict[str, Any]) -> str:
    name = str(raw.get("m_Name", ""))
    m = re.match(r"^Level-AdventureArea(\d+)Level(\d+)$", name)
    if m:
        return f"{int(m.group(1))}-{int(m.group(2))}"
    m = re.match(r"^Level-CloudyDayLevel(\d+)$", name)
    if m:
        return f"cloudy-{int(m.group(1))}"
    if name.startswith("Level-"):
        return _slug(name[len("Level-") :])
    return _slug(name)


class ReplantedCatalog:
    """In-memory index over extracted PvZ: Replanted JSON data."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.json_dir = self.root / "json"
        if not self.json_dir.is_dir():
            raise FileNotFoundError(
                f"Extracted Replanted JSON directory not found: {self.json_dir}. "
                "Run scripts/extract_pc_gamedata.py or set $PVZ_GAMEDATA_DIR."
            )

        self._plants: dict[str, PlantSpec] = {}
        self._plants_by_seed: dict[int, PlantSpec] = {}
        self._plant_aliases: dict[str, str] = {}
        self._zombies: dict[str, ZombieSpec] = {}
        self._zombies_by_type: dict[int, ZombieSpec] = {}
        self._zombie_aliases: dict[str, str] = {}
        self._levels: list[LevelSpec] = []
        self._levels_by_key: dict[str, LevelSpec] = {}
        self._achievements: dict[str, AchievementSpec] = {}
        self._achievements_by_psn: dict[int, AchievementSpec] = {}
        self._projectiles: list[dict[str, Any]] = []
        self._store: list[dict[str, Any]] = []
        self._localization: dict[str, dict[str, str]] | None = None
        self._ui_layouts: dict[str, Any] | None = None
        self._cloudy_day: CloudyDayConfig | None = None
        self._gamepad: GamepadCursorConfig | None = None

        self._load_core()

    def _read_json(self, path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_core(self) -> None:
        plants_raw = self._read_json(self.json_dir / "plants.json")["plants"]
        for item in plants_raw:
            st = int(item["m_seedType"])
            uname = str(item["m_Name"])
            pid = SEED_TYPE_TO_ID.get(st) or _slug(uname.removeprefix("PlantDefinition-"))
            loc = item.get("localized_name") or {}
            # Chooser 6x8 grid covers Adventure+Shop seedType 0..47.
            row = (st // 8 + 1) if 0 <= st < 48 else None
            col = (st % 8 + 1) if 0 <= st < 48 else None
            spec = PlantSpec(
                id=pid,
                seed_type=st,
                unity_name=uname,
                sun_cost=int(item.get("m_seedCost", 0)),
                versus_cost=int(item.get("m_versusCost", 0)),
                refresh_ticks=int(item.get("m_refreshTime", 750)),
                launch_rate_ticks=int(item.get("m_launchRate", 0)),
                sub_class=int(item.get("m_subClass", 0)),
                packet_index=int(item.get("m_packetIndex", -1)),
                chooser_row=row,
                chooser_col=col,
                en_name=str(loc.get("en", "")),
                zh_hans_name=str(loc.get("zh_hans", "")),
                preview_sprite=str((item.get("m_previewSprite") or {}).get("m_SubObjectName", "")),
                packet_sprite=str((item.get("m_plantImage") or {}).get("m_SubObjectName", "")),
            )
            self._plants[pid] = spec
            self._plants_by_seed[st] = spec
            for alias in (
                pid,
                _slug(uname),
                _slug(uname.removeprefix("PlantDefinition-")),
                _slug(spec.en_name),
                spec.zh_hans_name.strip(),
            ):
                if alias:
                    self._plant_aliases[alias] = pid

        zombies_raw = self._read_json(self.json_dir / "zombies.json")["zombies"]
        for item in zombies_raw:
            zt = int(item["m_zombieType"])
            uname = str(item["m_Name"])
            zid = ZOMBIE_TYPE_TO_ID.get(zt) or _slug(uname.removeprefix("ZombieDefinition-"))
            loc = item.get("localized_name") or {}
            spec = ZombieSpec(
                id=zid,
                zombie_type=zt,
                unity_name=uname,
                value=int(item.get("m_value", 0)),
                first_level=int(item.get("m_firstLevel", 1)),
                first_wave=int(item.get("m_firstWave", 1)),
                weight=int(item.get("m_weight", 0)),
                versus_body_hp=int(item.get("m_versusBodyHealth", 0)),
                versus_armor_hp=int(item.get("m_versusArmorHealth", 0)),
                en_name=str(loc.get("en", "")),
                zh_hans_name=str(loc.get("zh_hans", "")),
                preview_sprite=str((item.get("m_previewSprite") or {}).get("m_SubObjectName", "")),
            )
            self._zombies[zid] = spec
            self._zombies_by_type[zt] = spec
            for alias in (
                zid,
                _slug(uname),
                _slug(uname.removeprefix("ZombieDefinition-")),
                _slug(spec.en_name),
                spec.zh_hans_name.strip(),
            ):
                if alias:
                    self._zombie_aliases[alias] = zid

        levels_raw = self._read_json(self.json_dir / "levels.json")["levels"]
        for item in levels_raw:
            area = int(item.get("m_gameArea", 0))
            terrain = GAME_AREA_TERRAIN.get(area, f"area_{area}")
            ztypes = tuple(int(z) for z in item.get("m_zombieTypes") or ())
            zids = tuple(ZOMBIE_TYPE_TO_ID.get(z, f"zombie_{z}") for z in ztypes)
            loc = item.get("localized_name") or {}
            skey = _short_level_key(item)
            spec = LevelSpec(
                unity_name=str(item["m_Name"]),
                short_key=skey,
                order=int(item.get("m_order", 0)),
                game_mode=int(item.get("m_gameMode", 0)),
                reloaded_game_mode=int(item.get("m_reloadedGameMode", -1)),
                level_number=int(item.get("m_levelNumber", 0)),
                game_area=area,
                terrain=terrain,
                rows=TERRAIN_ROWS.get(terrain, 5),
                zombie_type_ids=ztypes,
                zombie_ids=zids,
                waves=int(item.get("m_zombieWaves", 0)),
                initial_sun=int(item.get("m_initialSun", 50)),
                entry_type=int(item.get("m_entryType", 0)),
                is_special=bool(item.get("m_isSpecial", 0)),
                is_limbo=bool(item.get("m_isLimboContent", 0)),
                en_name=str(loc.get("en", "")),
                zh_hans_name=str(loc.get("zh_hans", "")),
            )
            self._levels.append(spec)
            for alias in (
                spec.short_key,
                spec.unity_name.lower(),
                _slug(spec.unity_name),
                _slug(spec.en_name),
                spec.zh_hans_name.strip(),
            ):
                if alias and alias not in self._levels_by_key:
                    self._levels_by_key[alias] = spec
            if spec.is_cloudy_day:
                m = re.match(r"^cloudy-(\d+)$", spec.short_key)
                if m:
                    self._levels_by_key[f"cd-{m.group(1)}"] = spec
                    self._levels_by_key[f"cd{m.group(1)}"] = spec

        ach_raw = self._read_json(self.json_dir / "achievements.json")["achievements"]
        for item in ach_raw:
            atype = int(item["m_type"])
            psn_id = int(item["m_playstationId"])
            tid = ACHIEVEMENT_TYPE_TO_TROPHY_ID.get(atype) or _slug(
                str(item["m_Name"]).removeprefix("Achievements-")
            )
            title = item.get("title") or {}
            desc = item.get("description") or {}
            spec = AchievementSpec(
                trophy_id=tid,
                achievement_type=atype,
                playstation_id=psn_id,
                unity_name=str(item["m_Name"]),
                en_title=str(title.get("en", "")),
                zh_hans_title=str(title.get("zh_hans", "")),
                en_description=str(desc.get("en", "")),
                zh_hans_description=str(desc.get("zh_hans", "")),
                verified_note=VERIFIED_TROPHY_NOTES.get(tid, ""),
            )
            self._achievements[tid] = spec
            self._achievements_by_psn[psn_id] = spec

        proj_path = self.json_dir / "projectiles.json"
        if proj_path.is_file():
            self._projectiles = list(self._read_json(proj_path).get("projectiles", []))

        store_path = self.json_dir / "store.json"
        if store_path.is_file():
            self._store = list(self._read_json(store_path).get("items", []))

        modes_path = self.json_dir / "modes_and_misc.json"
        if modes_path.is_file():
            modes = self._read_json(modes_path)
            cd_list = modes.get("reloaded_mode_config") or []
            if cd_list:
                c = cd_list[0]
                self._cloudy_day = CloudyDayConfig(
                    num_waves_till_cloudy=int(c["NumWavesTillCloudyDay"]),
                    num_waves_till_sunny=int(c["NumWavesTillSunnyDay"]),
                    waves_variance=int(c["WavesVarianceFactor"]),
                    countdown_variance=int(c["CountDownVarianceFactor"]),
                    weather_message_delay=int(c["WeatherMessageDelay"]),
                    base_sun_chance=int(c["BaseSunChance"]),
                    cost_reduction_factor=float(c["CostReductionFactor"]),
                    cooldown_reduction_factor=float(c["CoolDownReductionFactor"]),
                    sun_chance_reduction_factor=float(c["SunChanceReductionFactor"]),
                    sunflower_anim_delay_min=float(c["SunflowerAnimationDelayMin"]),
                    sunflower_anim_delay_max=float(c["SunflowerAnimationDelayMax"]),
                )
            gp_list = modes.get("gamepad_cursor_definitions") or []
            if gp_list:
                g = gp_list[0]
                self._gamepad = GamepadCursorConfig(
                    cursor_speed=float(g["m_cursorSpeed"]),
                    cursor_reset_time=float(g["m_cursorResetTime"]),
                    extra_coin_collect_size=int(g["m_extraCoinCollectSize"]),
                    shovel_hold_time=float(g["m_shovelHoldTime"]),
                    butter_hold_time=float(g["m_butterHoldTime"]),
                )

    # --- Plant queries -------------------------------------------------

    def get_plant(self, key: str | int) -> PlantSpec:
        if isinstance(key, int):
            if key in self._plants_by_seed:
                return self._plants_by_seed[key]
            raise KeyError(f"unknown seed_type: {key}")
        raw = str(key).strip()
        if raw.isdigit() and int(raw) in self._plants_by_seed:
            return self._plants_by_seed[int(raw)]
        pid = self._plant_aliases.get(raw) or self._plant_aliases.get(_slug(raw))
        if pid is None:
            raise KeyError(f"unknown plant: {key!r}")
        return self._plants[pid]

    def list_plants(self, *, standard_only: bool = False) -> list[PlantSpec]:
        items = sorted(self._plants.values(), key=lambda p: p.seed_type)
        if standard_only:
            return [p for p in items if 0 <= p.seed_type <= 48]
        return items

    def chooser_cell(self, plant: str | int) -> tuple[int, int]:
        spec = self.get_plant(plant)
        if spec.chooser_cell is None:
            raise ValueError(f"plant {spec.id!r} (seed_type={spec.seed_type}) is not in the 6x8 Seed Chooser")
        return spec.chooser_cell

    # --- Zombie queries ------------------------------------------------

    def get_zombie(self, key: str | int) -> ZombieSpec:
        if isinstance(key, int):
            if key in self._zombies_by_type:
                return self._zombies_by_type[key]
            raise KeyError(f"unknown zombie_type: {key}")
        raw = str(key).strip()
        if raw.isdigit() and int(raw) in self._zombies_by_type:
            return self._zombies_by_type[int(raw)]
        zid = self._zombie_aliases.get(raw) or self._zombie_aliases.get(_slug(raw))
        if zid is None:
            raise KeyError(f"unknown zombie: {key!r}")
        return self._zombies[zid]

    def list_zombies(self) -> list[ZombieSpec]:
        return sorted(self._zombies.values(), key=lambda z: z.zombie_type)

    # --- Level queries & counter-deck analysis -------------------------

    def get_level(self, key: str) -> LevelSpec:
        raw = str(key).strip()
        # Support "3-6", "3_6", "adventure 3-6", "cloudy-1", "cd-1", etc.
        m = re.match(r"^(?:adv(?:enture)?[\s_-]*)?([1-5])[-_](\d{1,2})$", raw, re.IGNORECASE)
        if m:
            norm = f"{int(m.group(1))}-{int(m.group(2))}"
            if norm in self._levels_by_key:
                return self._levels_by_key[norm]
        for cand in (raw, raw.lower(), _slug(raw)):
            if cand in self._levels_by_key:
                return self._levels_by_key[cand]
        raise KeyError(f"unknown level: {key!r}")

    def list_levels(self, *, category: str | None = None) -> list[LevelSpec]:
        if category is None:
            return list(self._levels)
        cat = category.strip().lower()
        if cat == "adventure":
            return [lv for lv in self._levels if re.match(r"^[1-5]-\d+$", lv.short_key)]
        if cat in ("cloudy", "cloudy_day"):
            return [lv for lv in self._levels if lv.is_cloudy_day]
        if cat == "minigame":
            return [lv for lv in self._levels if lv.entry_type == 1 and not lv.is_limbo]
        if cat == "limbo":
            return [lv for lv in self._levels if lv.is_limbo]
        if cat == "puzzle":
            return [lv for lv in self._levels if lv.entry_type == 2]
        if cat == "survival":
            return [lv for lv in self._levels if lv.entry_type == 3]
        if cat == "coop":
            return [lv for lv in self._levels if lv.entry_type == 4]
        if cat == "versus":
            return [lv for lv in self._levels if lv.entry_type == 5]
        raise ValueError(f"unknown level category: {category!r}")

    def analyze_level(
        self,
        level_key: str,
        *,
        max_slots: int = 8,
        unlocked_max_seed: int = 47,
        banned_plants: tuple[str, ...] = (),
    ) -> LevelAnalysis:
        """Analyze a level's exact zombie pool and recommend a counter-deck."""
        level = self.get_level(level_key)
        zset = set(level.zombie_ids)
        banned = {self.get_plant(p).id for p in banned_plants}
        required: list[str] = []
        counters: dict[str, str] = {}
        warnings: list[str] = []

        def can_use(pid: str) -> bool:
            if pid in banned:
                return False
            spec = self._plants.get(pid)
            return spec is not None and spec.seed_type <= unlocked_max_seed

        def add_req(pid: str, reason: str) -> None:
            if can_use(pid) and pid not in required:
                required.append(pid)
                counters[pid] = reason

        terrain = level.terrain
        # 1. Economy + mandatory terrain bases.
        if terrain in ("night", "fog"):
            add_req("sun_shroom", f"{terrain}: cheap nocturnal sun producer")
            add_req("puff_shroom", f"{terrain}: 0-sun early defense & stall")
        else:
            add_req("sunflower", f"{terrain}: core sun producer")

        if terrain in ("pool", "fog"):
            add_req("lily_pad", f"{terrain}: required water base for rows 3-4")
        if terrain in ("roof", "boss"):
            add_req("flower_pot", f"{terrain}: required roof tile base")
            add_req("cabbage_pult", f"{terrain}: lobbed attacker clears roof slope")
        if terrain == "fog" and can_use("plantern"):
            add_req("plantern", "fog: permanent 5x7 visibility")

        # 2. Threat-driven counters directly from extracted m_zombieTypes.
        if "balloon" in zset:
            if can_use("blover"):
                add_req("blover", "counters Balloon Zombie full-screen + clears fog")
            elif can_use("cactus"):
                add_req("cactus", "counters Balloon Zombie")
            else:
                warnings.append("Balloon Zombie present but neither Blover nor Cactus is allowed/unlocked.")

        if "zomboni" in zset:
            if can_use("spikeweed"):
                add_req("spikeweed", "1-for-1 instant kill on Zomboni")
            if can_use("jalapeno"):
                add_req("jalapeno", "kills Zomboni and melts full-lane ice trail")
            elif can_use("squash"):
                add_req("squash", "cheap instant kill on Zomboni")

        if "digger" in zset:
            if terrain in ("night", "fog") and can_use("magnet_shroom"):
                add_req("magnet_shroom", "pulls Digger pickaxe to force early surfacing")
            elif can_use("split_pea"):
                add_req("split_pea", "double rear fire kills surfaced Digger Zombies")
            if can_use("pumpkin"):
                add_req("pumpkin", "protects col-1 backline from Digger Zombies")

        if "jack_in_the_box" in zset or "pogo" in zset or "ladder" in zset or "football" in zset:
            if terrain in ("night", "fog") and can_use("magnet_shroom"):
                add_req("magnet_shroom", "strips metallic tools/armor (Jack/Pogo/Ladder/Football)")
            elif "pogo" in zset and can_use("tall_nut"):
                add_req("tall_nut", "blocks Pogo Zombie jumps")
            elif can_use("squash"):
                add_req("squash", "emergency instant kill for fast armored/pogo threats")

        if "snorkel" in zset or "dolphin_rider" in zset:
            if can_use("tangle_kelp"):
                add_req("tangle_kelp", "instant water removal for Snorkel / Dolphin Rider")
            if "dolphin_rider" in zset and can_use("tall_nut"):
                add_req("tall_nut", "blocks Dolphin Rider vault in pool lanes")

        if "screen_door" in zset and terrain in ("night", "fog") and can_use("fume_shroom"):
            add_req("fume_shroom", "pierces Screen Door shield directly")

        if ("bungee" in zset or "catapult" in zset) and can_use("umbrella_leaf"):
            add_req("umbrella_leaf", "3x3 protection against Bungee / Catapult basketballs")

        if "gargantuar" in zset or "giga_gargantuar" in zset:
            for inst in ("cherry_bomb", "squash", "jalapeno"):
                if can_use(inst):
                    add_req(inst, "burst damage (1800) for Gargantuar")
            if can_use("kernel_pult") and terrain in ("roof", "boss"):
                add_req("kernel_pult", "butter stun stalls Gargantuar")

        if level.is_cloudy_day:
            warnings.append(
                "Cloudy Day mode: sun stops during clouds, but plants cost 50% (rounded up to 5) "
                "and recharge at 12.5% (8x faster)!"
            )
            if can_use("potato_mine"):
                add_req("potato_mine", "Cloudy Day: 15-sun ultra-cheap early stall/kill")

        if level.is_special:
            warnings.append("Special/conveyor or minigame level: seed selection may be skipped.")

        # 3. Fill remaining slots with terrain-appropriate core attackers & instants.
        fillers_by_terrain: dict[str, tuple[str, ...]] = {
            "day": ("repeater", "peashooter", "snow_pea", "wall_nut", "potato_mine", "cherry_bomb", "squash", "jalapeno"),
            "night": ("fume_shroom", "scaredy_shroom", "grave_buster", "wall_nut", "cherry_bomb", "ice_shroom", "doom_shroom"),
            "pool": ("repeater", "snow_pea", "peashooter", "squash", "wall_nut", "cherry_bomb", "jalapeno", "torchwood"),
            "fog": ("fume_shroom", "sea_shroom", "scaredy_shroom", "blover", "pumpkin", "squash", "cherry_bomb"),
            "roof": ("kernel_pult", "melon_pult", "squash", "cherry_bomb", "jalapeno", "wall_nut", "tall_nut"),
            "boss": ("kernel_pult", "melon_pult", "jalapeno", "ice_shroom", "coffee_bean", "squash"),
        }
        deck = list(required[:max_slots])
        for cand in fillers_by_terrain.get(terrain, fillers_by_terrain["day"]):
            if len(deck) >= max_slots:
                break
            if can_use(cand) and cand not in deck:
                deck.append(cand)

        targets = tuple(
            self.chooser_cell(pid)
            for pid in deck
            if self._plants[pid].chooser_cell is not None
        )
        return LevelAnalysis(
            level=level,
            required_plants=tuple(required),
            counter_reasons=counters,
            recommended_deck=tuple(deck),
            chooser_targets=targets,
            warnings=tuple(warnings),
        )

    # --- Achievements, localization, modes, UI layouts -----------------

    def get_achievement(self, key: str | int) -> AchievementSpec:
        if isinstance(key, int):
            if key in self._achievements_by_psn:
                return self._achievements_by_psn[key]
            raise KeyError(f"unknown playstation_id: {key}")
        raw = str(key).strip()
        if raw.isdigit() and int(raw) in self._achievements_by_psn:
            return self._achievements_by_psn[int(raw)]
        slug = _slug(raw)
        if slug in self._achievements:
            return self._achievements[slug]
        for ach in self._achievements.values():
            if _slug(ach.en_title) == slug or ach.zh_hans_title.strip() == raw:
                return ach
        raise KeyError(f"unknown achievement: {key!r}")

    def list_achievements(self) -> list[AchievementSpec]:
        return sorted(self._achievements.values(), key=lambda a: a.playstation_id)

    @property
    def projectiles(self) -> list[dict[str, Any]]:
        return list(self._projectiles)

    @property
    def store_items(self) -> list[dict[str, Any]]:
        return list(self._store)

    @property
    def cloudy_day(self) -> CloudyDayConfig | None:
        return self._cloudy_day

    @property
    def gamepad_cursor(self) -> GamepadCursorConfig | None:
        return self._gamepad

    def localization(self) -> dict[str, dict[str, str]]:
        if self._localization is None:
            path = self.json_dir / "localization_sony_en_zh.json"
            self._localization = self._read_json(path) if path.is_file() else {}
        return self._localization

    def get_loc(self, key: str) -> dict[str, str] | None:
        loc = self.localization()
        if key in loc:
            return loc[key]
        prefixed = key if key.startswith("$") else f"${key}"
        return loc.get(prefixed)

    def search_loc(self, query: str, *, limit: int = 20) -> list[dict[str, str]]:
        q = query.strip().lower()
        out: list[dict[str, str]] = []
        for k, v in self.localization().items():
            en = v.get("en", "")
            zh = v.get("zh_hans", "")
            if q in k.lower() or q in en.lower() or q in zh.lower():
                out.append({"key": k, "en": en, "zh_hans": zh})
                if len(out) >= limit:
                    break
        return out

    def ui_layouts(self) -> dict[str, Any]:
        if self._ui_layouts is None:
            path = self.root / "visuals" / "ui_layouts.json"
            self._ui_layouts = self._read_json(path) if path.is_file() else {}
        return self._ui_layouts

    def summary(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "plants": len(self._plants),
            "zombies": len(self._zombies),
            "levels": len(self._levels),
            "achievements": len(self._achievements),
            "projectiles": len(self._projectiles),
            "store_items": len(self._store),
            "cloudy_day_config": self._cloudy_day.to_dict() if self._cloudy_day else None,
            "ps5_gamepad_cursor": self._gamepad.to_dict() if self._gamepad else None,
            "base_tick_hz_default": DEFAULT_BASE_TICK_HZ,
            "turbo_speeds": list(TURBO_SPEEDS),
        }


@lru_cache(maxsize=4)
def _cached_catalog(root_str: str) -> ReplantedCatalog:
    return ReplantedCatalog(Path(root_str))


def get_catalog(root: Path | str | None = None) -> ReplantedCatalog:
    """Return a cached :class:`ReplantedCatalog` instance."""
    resolved = Path(root).expanduser() if root is not None else default_gamedata_dir()
    return _cached_catalog(str(resolved))


def clear_cache() -> None:
    _cached_catalog.cache_clear()


def resolve_chooser_targets(
    plants: list[str] | tuple[str, ...],
    *,
    root: Path | str | None = None,
) -> list[tuple[int, int]]:
    """Convert plant names/ids/seedTypes into 1-based ``(row, col)`` Seed Chooser coords."""
    cat = get_catalog(root)
    return [cat.chooser_cell(p) for p in plants]


def analyze_level(
    level_key: str,
    *,
    max_slots: int = 8,
    unlocked_max_seed: int = 47,
    banned_plants: tuple[str, ...] = (),
    root: Path | str | None = None,
) -> LevelAnalysis:
    """Shortcut for :meth:`ReplantedCatalog.analyze_level`."""
    return get_catalog(root).analyze_level(
        level_key,
        max_slots=max_slots,
        unlocked_max_seed=unlocked_max_seed,
        banned_plants=banned_plants,
    )
