from __future__ import annotations

# Standard Day Adventure seed costs (fallback when not found in PLANTS).
PLANT_COSTS: dict[str, int] = {
    "peashooter": 100,
    "sunflower": 50,
    "cherry_bomb": 150,
    "wall_nut": 50,
    "tall_nut": 125,
    "potato_mine": 25,
    "snow_pea": 175,
    "repeater": 200,
    "threepeater": 325,
    "squash": 50,
    "jalapeno": 125,
    "puff_shroom": 0,
    "sun_shroom": 25,
    "fume_shroom": 75,
    "grave_buster": 75,
    "hypno_shroom": 75,
    "scaredy_shroom": 25,
    "ice_shroom": 75,
    "doom_shroom": 125,
    "lily_pad": 25,
    "tangle_kelp": 25,
    "sea_shroom": 0,
    "plantern": 25,
    "cactus": 125,
    "blover": 100,
    "magnet_shroom": 100,
}

# One-shot / consumable plants excluded from "eaten by zombie" re-defense tracking.
CONSUMABLE_PLANTS: frozenset[str] = frozenset(
    {
        "cherry_bomb",
        "jalapeno",
        "potato_mine",
        "squash",
        "ice_shroom",
        "doom_shroom",
        "blover",
        "tangle_kelp",
    }
)
EATEN_REDEFENSE_WINDOW_S = 18.0
SUN_RESERVE_EMERGENCY = 150
SUN_AGGRESSIVE_SPEND_THRESHOLD = 200
SUN_ORB_PHANTOM_MAX_VISITS = 2
SUN_ORB_PHANTOM_COOLDOWN_S = 10.0
