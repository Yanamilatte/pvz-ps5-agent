"""Optional local visual template loader & sprite matcher for extracted PC assets.

Binary PNGs under ``data/replanted/visuals/`` are gitignored and generated locally
via ``scripts/extract_pc_visuals.py``.  All helpers degrade gracefully (returning
``None`` / empty dicts/lists) when PNG files are absent so offline tests and CI stay green.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .catalog import default_gamedata_dir

# Exact mapping from canonical snake_case plant id -> extracted character PNG stem.
PLANT_ID_TO_SPRITE: dict[str, str] = {
    "peashooter": "pea_shooter",
    "sunflower": "sun_flower",
    "cherry_bomb": "cherrybomb",
    "wall_nut": "wallnut",
    "potato_mine": "potato_mine",
    "snow_pea": "snow_pea",
    "chomper": "chomper",
    "repeater": "repeater",
    "puff_shroom": "puff_shroom",
    "sun_shroom": "sun_shroom",
    "fume_shroom": "fume_shroom",
    "grave_buster": "gravebuster",
    "hypno_shroom": "hypno_shroom",
    "scaredy_shroom": "scaredy_shroom",
    "ice_shroom": "ice_shroom",
    "doom_shroom": "doom_shroom",
    "lily_pad": "lily_pad",
    "squash": "squash",
    "threepeater": "three_peater",
    "tangle_kelp": "tanglekelp",
    "jalapeno": "jalapeno",
    "spikeweed": "spikeweed",
    "torchwood": "torchwood",
    "tall_nut": "tallnut",
    "sea_shroom": "sea_shroom",
    "plantern": "plantern",
    "cactus": "cactus",
    "blover": "blover",
    "split_pea": "split_pea",
    "starfruit": "star_fruit",
    "pumpkin": "pumpkin",
    "magnet_shroom": "magnet_shroom",
    "cabbage_pult": "cabbagepult",
    "flower_pot": "flower_pot",
    "kernel_pult": "kernelpult",
    "coffee_bean": "coffee_bean",
    "garlic": "garlic",
    "umbrella_leaf": "umbrellaleaf",
    "marigold": "marigold",
    "melon_pult": "melonpult",
    "gatling_pea": "gatling_pea",
    "twin_sunflower": "twin_sunflower",
    "gloom_shroom": "gloom_shroom",
    "cattail": "cattail",
    "winter_melon": "winter_melon",
    "gold_magnet": "gold_magnet",
    "spikerock": "spike_rock",
    "cob_cannon": "cob_cannon",
    "imitater": "imitater",
    "explode_o_nut": "explode_onut",
    "leftpeater": "leftpeater",
}

# Exact mapping from canonical snake_case zombie id -> extracted character PNG stem.
ZOMBIE_ID_TO_SPRITE: dict[str, str] = {
    "zombie": "zombie_normal",
    "flag": "zombie_flag",
    "conehead": "zombie_cone",
    "pole_vaulting": "zombie_polevaulter",
    "buckethead": "zombie_pail",
    "newspaper": "zombie_paper",
    "screen_door": "zombie_door",
    "football": "zombie_football",
    "dancing": "zombie_disco",
    "backup_dancer": "zombie_backup",
    "ducky_tube": "zombie_ducky_tube",
    "snorkel": "zombie_snorkle",
    "zomboni": "zombie_zamboni",
    "bobsled": "zombie_bobsled",
    "dolphin_rider": "zombie_dolphinrider",
    "jack_in_the_box": "zombie_jackbox",
    "balloon": "zombie_balloon",
    "digger": "zombie_digger",
    "pogo": "zombie_pogo",
    "yeti": "zombie_yeti",
    "bungee": "zombie_bungi",
    "ladder": "zombie_ladder",
    "catapult": "zombie_catapult",
    "gargantuar": "zombie_gargantuar",
    "imp": "zombie_imp",
    "target": "zombie_target",
    "trash_can": "trash_can",
    "gravestone": "vs_tombstone",
}

TERRAIN_TO_BACKGROUND_STEM: dict[str, str] = {
    "day": "area1_day",
    "night": "area2_night",
    "pool": "area3_pool",
    "fog": "area4_fog",
    "roof": "area5_roof",
    "boss": "area6_boss",
}


def _crop_alpha_bbox(rgba: np.ndarray, alpha_thresh: int = 24) -> np.ndarray:
    """Trim transparent border around an RGBA sprite."""
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return rgba
    ys, xs = np.where(rgba[:, :, 3] >= alpha_thresh)
    if len(xs) == 0 or len(ys) == 0:
        return rgba
    return rgba[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]


def sprite_fingerprint24(image: np.ndarray) -> np.ndarray:
    """Return a zero-mean unit-norm 24x24 grayscale vector (matches ``hud_parser.fingerprint24``)."""
    if image.ndim == 3 and image.shape[2] == 4:
        trimmed = _crop_alpha_bbox(image)
        alpha = trimmed[:, :, 3:4].astype(np.float32) / 255.0
        bgr = trimmed[:, :, :3].astype(np.float32) * alpha + 128.0 * (1.0 - alpha)
        gray = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    small = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    small -= float(small.mean())
    norm = float(np.linalg.norm(small))
    if norm > 1e-6:
        small /= norm
    return small


class VisualTemplates:
    """Lazy reader for extracted PNG templates under ``<gamedata_root>/visuals/``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.visuals_dir = self.root / "visuals"
        self._manifest: dict[str, Any] | None = None
        self._cache: dict[str, np.ndarray | None] = {}
        self._plant_fps: dict[str, np.ndarray] | None = None
        self._zombie_fps: dict[str, np.ndarray] | None = None

    @property
    def available(self) -> bool:
        return self.visuals_dir.is_dir() and (self.visuals_dir / "manifest.json").is_file()

    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            mpath = self.visuals_dir / "manifest.json"
            self._manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
        return self._manifest

    def resolve_path(self, category: str, name: str) -> Path | None:
        """Resolve a template PNG by category (``characters``/``gameplay``/``backgrounds``/``ps5_prompts``)."""
        cat_dir = self.visuals_dir / category
        if not cat_dir.is_dir():
            return None
        stem = name[:-4] if name.lower().endswith(".png") else name
        exact = cat_dir / f"{stem}.png"
        if exact.is_file():
            return exact
        low = stem.lower()
        for cand in sorted(cat_dir.glob("*.png")):
            if cand.stem.lower() == low:
                return cand
        for cand in sorted(cat_dir.glob("*.png")):
            if low in cand.stem.lower():
                return cand
        return None

    def load_image(
        self,
        category: str,
        name: str,
        *,
        unchanged: bool = True,
    ) -> np.ndarray | None:
        """Load a template image (BGRA if ``unchanged=True`` else BGR), or ``None`` if absent."""
        key = f"{category}/{name}/{'u' if unchanged else 'c'}"
        if key in self._cache:
            img = self._cache[key]
            return img.copy() if img is not None else None
        path = self.resolve_path(category, name)
        if path is None:
            self._cache[key] = None
            return None
        flags = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
        img = cv2.imread(str(path), flags)
        self._cache[key] = img
        return img.copy() if img is not None else None

    def load_background_720p(self, terrain: str) -> np.ndarray | None:
        """Load an extracted 1280x720 clean reference background for ``day``..``boss``."""
        stem = TERRAIN_TO_BACKGROUND_STEM.get(terrain.strip().lower(), terrain)
        img = self.load_image("backgrounds", stem, unchanged=False)
        if img is None:
            return None
        if img.shape[:2] != (720, 1280):
            img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        return img

    def load_plant_sprite(self, plant_id: str, *, unchanged: bool = True) -> np.ndarray | None:
        stem = PLANT_ID_TO_SPRITE.get(plant_id.strip().lower(), plant_id)
        return self.load_image("characters", stem, unchanged=unchanged)

    def load_zombie_sprite(self, zombie_id: str, *, unchanged: bool = True) -> np.ndarray | None:
        stem = ZOMBIE_ID_TO_SPRITE.get(zombie_id.strip().lower(), zombie_id)
        return self.load_image("characters", stem, unchanged=unchanged)

    def plant_fingerprints(self, candidates: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        """Return ``{canonical_plant_id: fingerprint24}`` for extracted plant preview PNGs."""
        if self._plant_fps is None:
            fps: dict[str, np.ndarray] = {}
            for pid, stem in PLANT_ID_TO_SPRITE.items():
                img = self.load_image("characters", stem, unchanged=True)
                if img is not None:
                    fps[pid] = sprite_fingerprint24(img)
            self._plant_fps = fps
        if candidates is None:
            return dict(self._plant_fps)
        wanted = {c.strip().lower() for c in candidates}
        return {k: v for k, v in self._plant_fps.items() if k in wanted}

    def zombie_fingerprints(self, candidates: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        """Return ``{canonical_zombie_id: fingerprint24}`` for extracted zombie preview PNGs."""
        if self._zombie_fps is None:
            fps: dict[str, np.ndarray] = {}
            for zid, stem in ZOMBIE_ID_TO_SPRITE.items():
                img = self.load_image("characters", stem, unchanged=True)
                if img is not None:
                    fps[zid] = sprite_fingerprint24(img)
            self._zombie_fps = fps
        if candidates is None:
            return dict(self._zombie_fps)
        wanted = {c.strip().lower() for c in candidates}
        return {k: v for k, v in self._zombie_fps.items() if k in wanted}

    def match_plant_crop(
        self,
        crop: np.ndarray,
        *,
        candidates: Iterable[str] | None = None,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Rank canonical plant IDs against a live crop by 24x24 cosine similarity."""
        fps = self.plant_fingerprints(candidates)
        if not fps:
            return []
        vec = sprite_fingerprint24(crop)
        scored = [(pid, float(np.dot(vec, fp))) for pid, fp in fps.items()]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, int(top_k))]

    def match_zombie_crop(
        self,
        crop: np.ndarray,
        *,
        candidates: Iterable[str] | None = None,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Rank canonical zombie IDs against a live crop by 24x24 cosine similarity."""
        fps = self.zombie_fingerprints(candidates)
        if not fps:
            return []
        vec = sprite_fingerprint24(crop)
        scored = [(zid, float(np.dot(vec, fp))) for zid, fp in fps.items()]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, int(top_k))]

    def match_character_crop(
        self,
        crop_bgr: np.ndarray,
        *,
        kind: str = "plant",
        candidates: Iterable[str] | None = None,
        top_k: int = 3,
    ) -> list[tuple[str, float]]:
        """Convenience dispatcher for plant or zombie matching."""
        if kind == "zombie":
            return self.match_zombie_crop(crop_bgr, candidates=candidates, top_k=top_k)
        return self.match_plant_crop(crop_bgr, candidates=candidates, top_k=top_k)


@lru_cache(maxsize=4)
def _cached_visuals(root_str: str) -> VisualTemplates:
    return VisualTemplates(Path(root_str))


def get_visual_templates(root: Path | str | None = None) -> VisualTemplates:
    resolved = Path(root).expanduser() if root is not None else default_gamedata_dir()
    return _cached_visuals(str(resolved))
