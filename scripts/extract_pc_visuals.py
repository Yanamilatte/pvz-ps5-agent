#!/usr/bin/env python3
"""Extract lightweight visual templates, backgrounds, and UI layouts from PC PvZ: Replanted.

Reads Unity Addressables AssetBundles from the unpacked PC game
(Plants vs. Zombies: Replanted v1.4.1461.0) and outputs git-friendly,
cropped/downscaled PNG templates + JSON manifests and layout specs under
`data/replanted/visuals/`.

Usage:
    /Users/minazuki/.venvs/main/bin/python3 scripts/extract_pc_visuals.py
    /Users/minazuki/.venvs/main/bin/python3 scripts/extract_pc_visuals.py --clean
    /Users/minazuki/.venvs/main/bin/python3 scripts/extract_pc_visuals.py --only backgrounds,layouts
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import UnityPy

DEFAULT_BUNDLES_DIR = (
    "third_party/pc_replanted/Plants.vs.Zombies.Replanted_v1.4.1461.0/"
    "Replanted_Data/StreamingAssets/aa/StandaloneWindows64"
)
DEFAULT_OUT_DIR = "data/replanted/visuals"
DEFAULT_PROFILES_DIR = "profiles"

GAME_VERSION = "v1.4.1461.0"
CANVAS_4K = (3840, 2160)
TARGET_720P = (1280, 720)
SCALE_4K_TO_720P = 1.0 / 3.0

# Verified visually from SPR_ControllerPrompt_Playstation5_0..29 contact sheet.
PS5_PROMPT_LABELS: dict[int, str | None] = {
    0: "cross",
    1: "circle",
    2: "square",
    3: "triangle",
    4: "dpad_up",
    5: "dpad_down",
    6: "dpad_left",
    7: "dpad_right",
    8: "dpad_all",
    9: "lstick_up",
    10: "lstick_down",
    11: "lstick_right",
    12: "lstick_left",
    13: "lstick_press_alt",
    14: "rstick_up",
    15: "rstick_right",
    16: "rstick_neutral",
    17: "rstick_right_alt",
    18: "rstick_press_alt",
    19: "l3",
    20: "r3",
    21: "l2",
    22: "r2",
    23: "l1",
    24: "r1",
    25: None,  # empty transparent slot in sprite sheet
    26: "options",
    27: None,  # empty transparent slot in sprite sheet
    28: "dpad_neutral",
    29: "lstick_neutral",
}

# Curated high-value gameplay/HUD/item sprites (avoiding dumping all 1382 raw UI sprites).
GAMEPLAY_ATLAS_KEEP: dict[str, str] = {
    "SPR_Brain": "collectibles",
    "DownArrow": "indicators",
    "zombies_won": "banners",
    "crater_0": "grid_items",
    "crater_1": "grid_items",
    "crater_fading_0": "grid_items",
    "crater_roof_center_0": "grid_items",
    "crater_water_day_0": "grid_items",
    "crater_water_night_0": "grid_items",
    "Zombie_bucket1": "zombie_gear",
    "Zombie_Screendoor1": "zombie_gear",
    "Zombie_football_helmet1": "zombie_gear",
    "Zombie_ladder1": "zombie_gear",
    "Zombie_pogo_stick1": "zombie_gear",
    "Zombie_digger_pickaxe": "zombie_gear",
    "Zombie_jackbox_box": "zombie_gear",
    "SPR_ZombieGraves_0": "grid_items",
    "SPR_ZombieGraves_1": "grid_items",
    "SPR_ZombieGraves_2": "grid_items",
    "SPR_ZombieGraves_3": "grid_items",
}

COIN_SPRITES_KEEP: dict[str, str] = {
    "Sun1": "sun_coins",
    "Sun2": "sun_coins",
    "Sun3": "sun_coins",
    "SunNeutral2": "sun_coins",
    "SunNeutral3": "sun_coins",
    "SPR_Sun_Brain_2": "sun_coins",
    "SPR_Sun_Brain_3": "sun_coins",
    "coin_gold_dollar": "sun_coins",
    "coin_silver_dollar": "sun_coins",
    "coin_black_gold_edges": "sun_coins",
    "coin_black_silver_edges": "sun_coins",
    "coin_shading": "sun_coins",
    "CoinGlow": "sun_coins",
    "moneybag": "sun_coins",
    "moneybag_hi_res": "sun_coins",
    "SPR_GoldTrophy": "pickups",
    "SPR_ShovelHiRes": "tools",
    "SPR_Present": "pickups",
    "SPR_PresentOpen": "pickups",
    "SPR_Almanac": "pickups",
    "SPR_CarKeys": "pickups",
    "SPR_Chocolate": "pickups",
    "SPR_PottedPlant": "pickups",
    "SPR_Taco": "pickups",
    "SPR_WateringCan": "pickups",
    "SPR_ZombieNoteSmall": "pickups",
    "AwardPickupGlow": "pickups",
    "SPR_Scary_Pot_0": "vasebreaker",
    "SPR_Scary_Pot_1": "vasebreaker",
    "SPR_Scary_Pot_2": "vasebreaker",
    "SPR_Scary_Pot_3": "vasebreaker",
    "SPR_Scary_Pot_4": "vasebreaker",
    "SPR_Scary_Pot_5": "vasebreaker",
    "Zombie_symbol_catapult_basketball": "indicators",
}

UI_SHARED_KEEP: dict[str, str] = {
    "Gamepad_Cursor": "cursors",
    "Gamepad_Cursor_Indicator": "cursors",
    "Gamepad_Cursor_Indicator_shadow": "cursors",
    "Virtual_Cursor": "cursors",
    "CobCannon_target": "cursors",
    "Shovel": "tools",
    "Shovel_timer": "tools",
    "Shovel_timer_fill": "tools",
    "Shovel_timer_icon": "tools",
    "hammer_1": "tools",
    "Hammer_2": "tools",
    "Hammer_3": "tools",
}

UI_SPRITES_EXACT_KEEP: dict[str, str] = {
    # Seed packet frames & special packets
    "SPR_seeds_0": "seed_packets",
    "SPR_seeds_1": "seed_packets",
    "SPR_seeds_2": "seed_packets",
    "SPR_Seedpackets_SlotMachine_Diamond": "seed_packets",
    "SPR_Seedpackets_SlotMachine_Sun": "seed_packets",
    "SPR_Store_Item_SeedBackground": "seed_packets",
    # Mowers & cleaners & rake
    "SPR_Store_Item_Lawn_Mower": "mowers",
    "SPR_Store_Item_PoolCleaner": "mowers",
    "SPR_Store_Item_RootCleaner": "mowers",
    "SPR_Store_Item_Rake": "tools",
    # Award / Dialog / Buttons / Checkboxes / GameOver
    "SPR_AwardScreen_Header": "dialogs_buttons",
    "SPR_AwardPanel_Inset": "dialogs_buttons",
    "SPR_Dialog_TOP": "dialogs_buttons",
    "SPR_Dialog_Bottom": "dialogs_buttons",
    "SPR_Dialog_Header": "dialogs_buttons",
    "SPR_BasicButtonBackground": "dialogs_buttons",
    "SPR_BasicButtonBackground_Over": "dialogs_buttons",
    "SPR_BasicButton02_Background": "dialogs_buttons",
    "SPR_BasicButton02_Background_Over": "dialogs_buttons",
    "SPR_BasicButton03_Background": "dialogs_buttons",
    "SPR_BasicButton03_Background_Over": "dialogs_buttons",
    "SPR_BasicButton03Back_Background": "dialogs_buttons",
    "SPR_BasicButton03Close_Background": "dialogs_buttons",
    "SPR_BackButton": "dialogs_buttons",
    "SPR_Checkbox": "dialogs_buttons",
    "SPR_Checkbox_Full": "dialogs_buttons",
    "SPR_Checkbox_Over": "dialogs_buttons",
    "SPR_zombieswon_EN": "banners",
    "SPR_zombieswon_CHS": "banners",
}

AREA_SPECS = [
    {
        "id": "area1_day",
        "label": "Area 1 - Day",
        "terrain": "day",
        "rows": 5,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area1-day*.bundle",
        "world_size_4k": (5260, 2160),
        "gameplay_camera_x_left_4k": 195,
    },
    {
        "id": "area2_night",
        "label": "Area 2 - Night",
        "terrain": "night",
        "rows": 5,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area2-night*.bundle",
        "world_size_4k": (5260, 2160),
        "gameplay_camera_x_left_4k": 195,
    },
    {
        "id": "area3_pool",
        "label": "Area 3 - Pool",
        "terrain": "pool",
        "rows": 6,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area3-pool*.bundle",
        "world_size_4k": (5260, 2160),
        "gameplay_camera_x_left_4k": 200,
    },
    {
        "id": "area4_fog",
        "label": "Area 4 - Fog",
        "terrain": "fog",
        "rows": 6,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area4-fog*.bundle",
        "world_size_4k": (5260, 2160),
        "gameplay_camera_x_left_4k": 200,
    },
    {
        "id": "area5_roof",
        "label": "Area 5 - Roof",
        "terrain": "roof",
        "rows": 5,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area5-roof*.bundle",
        "world_size_4k": (4825, 2160),
        "gameplay_camera_x_left_4k": 0,
    },
    {
        "id": "area6_boss",
        "label": "Area 6 - Boss (Roof Night)",
        "terrain": "boss",
        "rows": 5,
        "cols": 9,
        "prefab_pattern": "backgrounds_assets_backgroundprefabs/area6-boss*.bundle",
        "world_size_4k": (4825, 2160),
        "gameplay_camera_x_left_4k": 0,
    },
]


def find_bundle(bundles_dir: Path, pattern: str) -> Path:
    matches = sorted(glob.glob(str(bundles_dir / pattern)))
    if not matches:
        raise FileNotFoundError(f"No bundle matching '{pattern}' under {bundles_dir}")
    return Path(matches[0])


def rel_bundle_name(bundles_dir: Path, path: Path) -> str:
    return str(path.relative_to(bundles_dir))


def snake_case(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def trim_alpha(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return rgba
    return rgba.crop(bbox)


def resize_max_dim(img: Image.Image, max_dim: int) -> tuple[Image.Image, float]:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim:
        return img, 1.0
    scale = max_dim / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS), scale


def resize_by_scale(
    img: Image.Image, scale: float, max_dim: int | None = None
) -> tuple[Image.Image, float]:
    w, h = img.size
    eff_scale = scale
    if max_dim is not None and max(w * eff_scale, h * eff_scale) > max_dim:
        eff_scale = max_dim / float(max(w, h))
    if abs(eff_scale - 1.0) < 1e-4:
        return img, 1.0
    nw = max(1, int(round(w * eff_scale)))
    nh = max(1, int(round(h * eff_scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS), eff_scale


def save_png(img: Image.Image, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)
    return path.stat().st_size


def extract_characters(bundles_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    bundle = find_bundle(
        bundles_dir, "defaultlocalgroup_assets_assets/art/characters/previews_*.bundle"
    )
    env = UnityPy.load(str(bundle))
    entries: list[dict[str, Any]] = []
    seen_filenames: set[str] = set()

    sprites = []
    for obj in env.objects:
        if obj.type.name == "Sprite":
            d = obj.read()
            sprites.append((d.m_Name, d))
    sprites.sort(key=lambda x: x[0])

    char_dir = out_dir / "characters"
    char_dir.mkdir(parents=True, exist_ok=True)

    for spr_name, spr in sprites:
        raw_img = spr.image.convert("RGBA")
        orig_w, orig_h = raw_img.size
        cropped = trim_alpha(raw_img)
        resized, scale = resize_max_dim(cropped, max_dim=128)

        # Strip single leading SPR_Preview_ (preserve double Preview_ if present to avoid collisions)
        clean = spr_name
        if clean.startswith("SPR_Preview_"):
            clean = clean[len("SPR_Preview_") :]
        stem = snake_case(clean)
        fname = f"{stem}.png"
        if fname in seen_filenames:
            fname = f"{snake_case(spr_name)}.png"
        seen_filenames.add(fname)

        subcat = "zombie" if "zombie" in stem else "plant_or_item"
        out_path = char_dir / fname
        fbytes = save_png(resized, out_path)
        entries.append(
            {
                "path": f"characters/{fname}",
                "category": "characters",
                "subcategory": subcat,
                "sprite_name": spr_name,
                "source_bundle": rel_bundle_name(bundles_dir, bundle),
                "orig_size": [orig_w, orig_h],
                "trimmed_size": list(cropped.size),
                "saved_size": list(resized.size),
                "scale_factor": round(scale, 4),
                "file_bytes": fbytes,
            }
        )
    return entries


def extract_gameplay_and_ps5(
    bundles_dir: Path, out_dir: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    b_gp = find_bundle(bundles_dir, "gameplayatlases_assets_all.bundle")
    b_coins = find_bundle(bundles_dir, "defaultlocalgroup_assets_coinsprites_*.bundle")
    b_shared = find_bundle(bundles_dir, "uiatlasshared_assets_all.bundle")
    b_uigm = find_bundle(bundles_dir, "uiatlasgameplay_assets_all.bundle")
    b_uispr = find_bundle(bundles_dir, "defaultlocalgroup_assets_ui/sprites_*.bundle")

    gp_dir = out_dir / "gameplay"
    ps5_dir = out_dir / "ps5_prompts"
    gp_dir.mkdir(parents=True, exist_ok=True)
    ps5_dir.mkdir(parents=True, exist_ok=True)

    gp_entries: list[dict[str, Any]] = []
    ps5_entries: list[dict[str, Any]] = []
    skipped_empty: list[dict[str, Any]] = []
    seen_gp_names: set[str] = set()

    def record_gp(
        spr_name: str,
        raw_img: Image.Image,
        subcat: str,
        src_bundle: str,
        mode: str,
        prefix: str = "",
    ) -> None:
        orig_w, orig_h = raw_img.size
        cropped = trim_alpha(raw_img)
        if mode == "720p_native":
            resized, scale = resize_by_scale(cropped, SCALE_4K_TO_720P, max_dim=512)
        elif mode == "icon_128":
            resized, scale = resize_max_dim(cropped, max_dim=128)
        elif mode == "banner_256":
            resized, scale = resize_max_dim(cropped, max_dim=256)
        else:
            resized, scale = cropped, 1.0

        base = snake_case(spr_name)
        if prefix and not base.startswith(prefix):
            base = f"{prefix}{base}"
        fname = f"{base}.png"
        if fname in seen_gp_names:
            fname = f"{subcat}_{base}.png"
        seen_gp_names.add(fname)

        out_path = gp_dir / fname
        fbytes = save_png(resized, out_path)
        gp_entries.append(
            {
                "path": f"gameplay/{fname}",
                "category": "gameplay",
                "subcategory": subcat,
                "sprite_name": spr_name,
                "source_bundle": src_bundle,
                "orig_size": [orig_w, orig_h],
                "trimmed_size": list(cropped.size),
                "saved_size": list(resized.size),
                "scale_factor": round(scale, 4),
                "scale_mode": mode,
                "file_bytes": fbytes,
            }
        )

    # 1) coinsprites + gameplayatlases (loaded together for CoinImages_Atlas resolution)
    env_gp = UnityPy.load(str(b_coins), str(b_gp))
    seen_coin_or_gp: set[str] = set()
    for obj in env_gp.objects:
        if obj.type.name != "Sprite":
            continue
        d = obj.read()
        nm = d.m_Name
        if nm in seen_coin_or_gp:
            continue
        if nm in COIN_SPRITES_KEEP:
            seen_coin_or_gp.add(nm)
            record_gp(
                nm,
                d.image.convert("RGBA"),
                COIN_SPRITES_KEEP[nm],
                f"{rel_bundle_name(bundles_dir, b_coins)}+{rel_bundle_name(bundles_dir, b_gp)}",
                "icon_128",
            )
        elif nm in GAMEPLAY_ATLAS_KEEP:
            seen_coin_or_gp.add(nm)
            mode = "banner_256" if nm == "zombies_won" else "icon_128"
            record_gp(
                nm,
                d.image.convert("RGBA"),
                GAMEPLAY_ATLAS_KEEP[nm],
                rel_bundle_name(bundles_dir, b_gp),
                mode,
            )

    # 2) uiatlasshared (cursors & tools)
    env_shared = UnityPy.load(str(b_shared))
    seen_shared: set[str] = set()
    for obj in env_shared.objects:
        if obj.type.name != "Sprite":
            continue
        d = obj.read()
        nm = d.m_Name
        if nm in UI_SHARED_KEEP and nm not in seen_shared:
            seen_shared.add(nm)
            record_gp(
                nm,
                d.image.convert("RGBA"),
                UI_SHARED_KEEP[nm],
                rel_bundle_name(bundles_dir, b_shared),
                "icon_128",
                prefix="cursor_" if UI_SHARED_KEEP[nm] == "cursors" and "cursor" not in nm.lower() else "",
            )

    # 3) ui/sprites + uiatlasgameplay (SPR_MainHud_*, curated gameplay UI, PS5 prompts)
    env_ui = UnityPy.load(str(b_uispr), str(b_uigm))
    ui_sprites_by_name: dict[str, Any] = {}
    for obj in env_ui.objects:
        if obj.type.name == "Sprite":
            d = obj.read()
            if d.m_Name not in ui_sprites_by_name:
                ui_sprites_by_name[d.m_Name] = d

    for nm in sorted(ui_sprites_by_name):
        d = ui_sprites_by_name[nm]
        if nm.startswith("SPR_MainHud_"):
            record_gp(
                nm,
                d.image.convert("RGBA"),
                "main_hud",
                f"{rel_bundle_name(bundles_dir, b_uispr)}+{rel_bundle_name(bundles_dir, b_uigm)}",
                "720p_native",
            )
        elif nm in UI_SPRITES_EXACT_KEEP:
            subcat = UI_SPRITES_EXACT_KEEP[nm]
            mode = "icon_128" if subcat in ("mowers", "tools") else "720p_native"
            record_gp(
                nm,
                d.image.convert("RGBA"),
                subcat,
                rel_bundle_name(bundles_dir, b_uispr),
                mode,
            )
        elif nm.startswith("SPR_ControllerPrompt_Playstation5_"):
            idx = int(nm.rsplit("_", 1)[1])
            label = PS5_PROMPT_LABELS.get(idx, f"idx{idx}")
            raw_img = d.image.convert("RGBA")
            alpha = np.array(raw_img)[:, :, 3]
            if int(alpha.max()) == 0 or label is None:
                skipped_empty.append(
                    {
                        "sprite_name": nm,
                        "index": idx,
                        "reason": "empty_transparent_slot",
                    }
                )
                continue
            cropped = trim_alpha(raw_img)
            resized, scale = resize_max_dim(cropped, max_dim=96)
            fname = f"ps5_{idx:02d}_{label}.png"
            out_path = ps5_dir / fname
            fbytes = save_png(resized, out_path)
            ps5_entries.append(
                {
                    "path": f"ps5_prompts/{fname}",
                    "category": "ps5_prompts",
                    "subcategory": "dualsense",
                    "prompt_index": idx,
                    "button_label": label,
                    "sprite_name": nm,
                    "source_bundle": rel_bundle_name(bundles_dir, b_uispr),
                    "orig_size": list(raw_img.size),
                    "trimmed_size": list(cropped.size),
                    "saved_size": list(resized.size),
                    "scale_factor": round(scale, 4),
                    "file_bytes": fbytes,
                }
            )

    gp_entries.sort(key=lambda e: e["path"])
    ps5_entries.sort(key=lambda e: e["prompt_index"])
    return gp_entries, ps5_entries, skipped_empty


def _world_pos_scale(
    tr_key: tuple[str, int], transforms: dict[tuple[str, int], tuple[Any, dict]]
) -> tuple[tuple[float, float, float], tuple[float, float], bool]:
    chain = []
    cur = tr_key
    while cur and cur in transforms:
        o, t = transforms[cur]
        chain.append((o, t))
        fpid = t.get("m_Father", {}).get("m_PathID", 0)
        if fpid == 0:
            break
        cur = (o.assets_file.name, fpid)
    wx = wy = wz = 0.0
    wsx = wsy = 1.0
    for o, t in reversed(chain):
        lp = t["m_LocalPosition"]
        ls = t["m_LocalScale"]
        wx += lp["x"] * wsx
        wy += lp["y"] * wsy
        wz += lp["z"]
        wsx *= ls["x"]
        wsy *= ls["y"]
    return (wx, wy, wz), (wsx, wsy), True


def _is_clean_static_bg_layer(go_name: str, spr_name: str) -> bool:
    """Filter out RIP-mode variants, gameover door overlays, unsodded/sod rollout masks, and animated cloud shadows."""
    gl = go_name.lower()
    sl = spr_name.lower()
    exclude_terms = [
        "rip",
        "unsodded",
        "sod1",
        "sod3",
        "highcontrast",
        "gameover",
        "dooropen",
        "door_01",
        "clouds_shadow",
        "shadowmask",
        "bushes_shadow",
        "bushes shadow",
        "cloud_",
        "daytime_clouds",
        "nighttime_clouds",
        "ice",
    ]
    for term in exclude_terms:
        if term in gl or term in sl:
            return False
    return True


def extract_backgrounds_and_area_layouts(
    bundles_dir: Path, out_dir: Path, render_images: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    b_bgatlas = find_bundle(bundles_dir, "backgroundatlases_assets_all_*.bundle")
    bg_dir = out_dir / "backgrounds"
    if render_images:
        bg_dir.mkdir(parents=True, exist_ok=True)

    bg_entries: list[dict[str, Any]] = []
    area_layouts: dict[str, Any] = {}

    for spec in AREA_SPECS:
        b_prefab = find_bundle(bundles_dir, spec["prefab_pattern"])
        env = UnityPy.load(str(b_prefab), str(b_bgatlas))

        objs = {(o.assets_file.name, o.path_id): o for o in env.objects}
        transforms: dict[tuple[str, int], tuple[Any, dict]] = {}
        go_active: dict[tuple[str, int], bool] = {}
        for o in env.objects:
            if o.type.name in ("Transform", "RectTransform"):
                transforms[(o.assets_file.name, o.path_id)] = (o, o.read_typetree())
            elif o.type.name == "GameObject":
                go_active[(o.assets_file.name, o.path_id)] = bool(
                    o.read_typetree().get("m_IsActive", True)
                )

        def is_hierarchy_active(tr_key: tuple[str, int]) -> bool:
            cur = tr_key
            while cur and cur in transforms:
                o, t = transforms[cur]
                if not go_active.get((o.assets_file.name, t["m_GameObject"]["m_PathID"]), True):
                    return False
                fpid = t.get("m_Father", {}).get("m_PathID", 0)
                if fpid == 0:
                    break
                cur = (o.assets_file.name, fpid)
            return True

        # 1) Extract GridOffset, BowlingLine, Parallax bounds, BoxCollider2D ground lanes
        grid_offset_4k = None
        bowling_line_4k = None
        parallax_bounds: list[dict[str, Any]] = []
        parallax_by_go: dict[tuple[str, int], dict[str, float]] = {}
        ground_colliders: dict[str, dict[str, Any]] = {}

        for o in env.objects:
            if o.type.name == "MonoBehaviour":
                try:
                    mt = o.read_typetree()
                except Exception:
                    continue
                if "m_gridOffset" in mt:
                    for field_name, target_var in [
                        ("m_gridOffset", "grid"),
                        ("m_bowlingLine", "bowling"),
                    ]:
                        pptr = mt.get(field_name) or {}
                        pid = pptr.get("m_PathID", 0)
                        if pid != 0:
                            go_o = objs.get((o.assets_file.name, pid))
                            if go_o:
                                gt = go_o.read_typetree()
                                for c in gt.get("m_Component", []):
                                    co = objs.get((o.assets_file.name, c["component"]["m_PathID"]))
                                    if co and co.type.name in ("Transform", "RectTransform"):
                                        wpos, _, _ = _world_pos_scale(
                                            (co.assets_file.name, co.path_id), transforms
                                        )
                                        val = [round(wpos[0], 2), round(wpos[1], 2), round(wpos[2], 2)]
                                        if target_var == "grid":
                                            grid_offset_4k = val
                                        else:
                                            bowling_line_4k = val
                elif "m_cameraMin" in mt and "m_cameraMax" in mt:
                    go_key = (o.assets_file.name, mt["m_GameObject"]["m_PathID"])
                    go_o = objs.get(go_key)
                    gnm = go_o.read_typetree().get("m_Name", "?") if go_o else "?"
                    pb = {
                        "gameobject": gnm,
                        "camera_min_x": mt["m_cameraMin"],
                        "camera_max_x": mt["m_cameraMax"],
                        "object_min_x": mt["m_objectMin"],
                        "object_max_x": mt["m_objectMax"],
                    }
                    parallax_bounds.append(pb)
                    parallax_by_go[go_key] = pb
            elif o.type.name == "BoxCollider2D":
                bt = o.read_typetree()
                go_o = objs.get((o.assets_file.name, bt["m_GameObject"]["m_PathID"]))
                if not go_o:
                    continue
                gt = go_o.read_typetree()
                gnm = gt.get("m_Name", "?")
                tr_key = None
                for c in gt.get("m_Component", []):
                    co = objs.get((o.assets_file.name, c["component"]["m_PathID"]))
                    if co and co.type.name in ("Transform", "RectTransform"):
                        tr_key = (co.assets_file.name, co.path_id)
                if tr_key:
                    wpos, _, _ = _world_pos_scale(tr_key, transforms)
                    ground_colliders[gnm] = {
                        "world_pos_4k": [round(wpos[0], 2), round(wpos[1], 2)],
                        "offset": [round(bt["m_Offset"]["x"], 2), round(bt["m_Offset"]["y"], 2)],
                        "size": [round(bt["m_Size"]["x"], 2), round(bt["m_Size"]["y"], 2)],
                        "y_from_top_4k": round(-wpos[1], 2),
                        "y_from_top_720p": round(-wpos[1] * SCALE_4K_TO_720P, 2),
                    }

        world_w, world_h = spec["world_size_4k"]
        cam_x_left = spec["gameplay_camera_x_left_4k"]
        if cam_x_left + CANVAS_4K[0] > world_w:
            cam_x_left = max(0, world_w - CANVAS_4K[0])

        def parallax_dx_for_tr(tr_key: tuple[str, int]) -> float:
            dx = 0.0
            cur = tr_key
            while cur and cur in transforms:
                o, t = transforms[cur]
                gk = (o.assets_file.name, t["m_GameObject"]["m_PathID"])
                if gk in parallax_by_go:
                    pb = parallax_by_go[gk]
                    cmin, cmax = pb["camera_min_x"], pb["camera_max_x"]
                    frac = 0.0 if cmax <= cmin else max(0.0, min(1.0, (cam_x_left - cmin) / (cmax - cmin)))
                    dx += pb["object_min_x"] + frac * (pb["object_max_x"] - pb["object_min_x"])
                fpid = t.get("m_Father", {}).get("m_PathID", 0)
                if fpid == 0:
                    break
                cur = (o.assets_file.name, fpid)
            return dx

        # 2) Collect SpriteRenderers for clean static background composite
        # Sorting layer priority: background layer (-932889863) < default (0) < foreground overlay (1200598651)
        layer_rank_map = {-932889863: 0, 0: 1, 1200598651: 2}
        render_layers: list[dict[str, Any]] = []
        for o in env.objects:
            if o.type.name != "SpriteRenderer":
                continue
            d = o.read()
            t = o.read_typetree()
            if not t.get("m_Enabled", True):
                continue
            go_o = objs.get((o.assets_file.name, t["m_GameObject"]["m_PathID"]))
            if not go_o:
                continue
            gt = go_o.read_typetree()
            go_name = gt.get("m_Name", "?")
            tr_key = None
            for c in gt.get("m_Component", []):
                co = objs.get((o.assets_file.name, c["component"]["m_PathID"]))
                if co and co.type.name in ("Transform", "RectTransform"):
                    tr_key = (co.assets_file.name, co.path_id)
            if not tr_key or not is_hierarchy_active(tr_key):
                continue
            if not d.m_Sprite or d.m_Sprite.path_id == 0:
                continue
            try:
                sp = d.m_Sprite.read()
            except Exception:
                continue
            spr_name = sp.m_Name
            if not _is_clean_static_bg_layer(go_name, spr_name):
                continue
            wpos, wscale, _ = _world_pos_scale(tr_key, transforms)
            pdx = parallax_dx_for_tr(tr_key)
            wpos = (wpos[0] + pdx, wpos[1], wpos[2])
            slid = t.get("m_SortingLayerID", 0)
            sord = t.get("m_SortingOrder", 0)
            render_layers.append(
                {
                    "sort_key": (layer_rank_map.get(slid, 1), sord, go_name),
                    "sorting_layer_id": slid,
                    "sorting_order": sord,
                    "go_name": go_name,
                    "sprite_name": spr_name,
                    "sprite_obj": sp,
                    "size": (int(sp.m_Rect.width), int(sp.m_Rect.height)),
                    "ppu": float(sp.m_PixelsToUnits),
                    "pivot": (float(sp.m_Pivot.x), float(sp.m_Pivot.y)),
                    "tex_rect_offset": (
                        float(sp.m_RD.textureRectOffset.x),
                        float(sp.m_RD.textureRectOffset.y),
                    ),
                    "world_pos": wpos,
                    "world_scale": wscale,
                }
            )
        render_layers.sort(key=lambda r: r["sort_key"])

        # Deduplicate identical sprite+pos overlays (e.g. Area1 has duplicate Mid Background Sprite)
        dedup_layers = []
        seen_layer_sig = set()
        for r in render_layers:
            sig = (
                r["sprite_name"],
                round(r["world_pos"][0], 1),
                round(r["world_pos"][1], 1),
                round(r["world_scale"][0], 1),
                round(r["world_scale"][1], 1),
            )
            if sig in seen_layer_sig:
                continue
            seen_layer_sig.add(sig)
            dedup_layers.append(r)

        layer_summary = [
            {
                "go_name": r["go_name"],
                "sprite_name": r["sprite_name"],
                "sorting_layer_id": r["sorting_layer_id"],
                "sorting_order": r["sorting_order"],
                "sprite_size": list(r["size"]),
                "world_pos_4k": [round(r["world_pos"][0], 2), round(r["world_pos"][1], 2)],
                "world_scale": [round(r["world_scale"][0], 2), round(r["world_scale"][1], 2)],
            }
            for r in dedup_layers
        ]

        if render_images:
            # Composite directly in 1280x720 target viewport space (fast & exact!)
            # Mapping: x_720 = (x_world - cam_x_left) / 3.0, y_720 = (-y_world) / 3.0
            canvas = Image.new("RGBA", TARGET_720P, (0, 0, 0, 255))
            for r in dedup_layers:
                sp_img = r["sprite_obj"].image.convert("RGBA")
                rect_w, rect_h = float(r["size"][0]), float(r["size"][1])
                img_w, img_h = float(sp_img.width), float(sp_img.height)
                # Full sprite m_Rect dimensions in world units
                full_world_w = (rect_w / r["ppu"]) * abs(r["world_scale"][0])
                full_world_h = (rect_h / r["ppu"]) * abs(r["world_scale"][1])
                if full_world_w <= 0 or full_world_h <= 0:
                    continue
                # Full m_Rect world bbox (Unity +Y up, pivot from bottom-left of m_Rect)
                wx, wy, _ = r["world_pos"]
                px, py = r["pivot"]
                full_left = wx - px * full_world_w
                full_top = wy + (1.0 - py) * full_world_h

                # Account for tight atlas packing (textureRectOffset is from bottom-left of m_Rect)
                off_x, off_y = r["tex_rect_offset"]
                left_trim_px = off_x
                top_trim_px = max(0.0, rect_h - (off_y + img_h))
                w_left = full_left + (left_trim_px / r["ppu"]) * abs(r["world_scale"][0])
                w_top = full_top - (top_trim_px / r["ppu"]) * abs(r["world_scale"][1])
                world_spr_w = (img_w / r["ppu"]) * abs(r["world_scale"][0])
                world_spr_h = (img_h / r["ppu"]) * abs(r["world_scale"][1])

                # Convert to 720p pixel coordinates (top-left origin, +Y down)
                x0 = (w_left - cam_x_left) * SCALE_4K_TO_720P
                y0 = (-w_top) * SCALE_4K_TO_720P
                dw = world_spr_w * SCALE_4K_TO_720P
                dh = world_spr_h * SCALE_4K_TO_720P

                # Skip layers completely outside 1280x720 viewport
                if x0 + dw < 0 or x0 > TARGET_720P[0] or y0 + dh < 0 or y0 > TARGET_720P[1]:
                    continue

                # Clip huge stretched sky gradients before resizing so PIL doesn't allocate giant images
                if dw > 4000:
                    # Horizontal-uniform gradient (e.g. 4x512 stretched across 10520 world units)
                    # Resize vertically to dh, horizontally to viewport width, paste at x=0
                    tw = TARGET_720P[0]
                    th = max(1, int(round(dh)))
                    scaled = sp_img.resize((tw, th), Image.Resampling.BILINEAR)
                    paste_x, paste_y = 0, int(round(y0))
                else:
                    tw = max(1, int(round(dw)))
                    th = max(1, int(round(dh)))
                    scaled = sp_img.resize((tw, th), Image.Resampling.LANCZOS)
                    paste_x, paste_y = int(round(x0)), int(round(y0))

                if r["world_scale"][0] < 0:
                    scaled = scaled.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if r["world_scale"][1] < 0:
                    scaled = scaled.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

                # Alpha-composite onto canvas handling negative offsets cleanly
                src_x0 = max(0, -paste_x)
                src_y0 = max(0, -paste_y)
                dst_x0 = max(0, paste_x)
                dst_y0 = max(0, paste_y)
                copy_w = min(scaled.width - src_x0, TARGET_720P[0] - dst_x0)
                copy_h = min(scaled.height - src_y0, TARGET_720P[1] - dst_y0)
                if copy_w > 0 and copy_h > 0:
                    patch = scaled.crop((src_x0, src_y0, src_x0 + copy_w, src_y0 + copy_h))
                    canvas.alpha_composite(patch, (dst_x0, dst_y0))

            fname = f"{spec['id']}.png"
            out_path = bg_dir / fname
            fbytes = save_png(canvas.convert("RGB"), out_path)
            bg_entries.append(
                {
                    "path": f"backgrounds/{fname}",
                    "category": "backgrounds",
                    "subcategory": spec["terrain"],
                    "area_id": spec["id"],
                    "label": spec["label"],
                    "composition_type": "multi_layered_prefab_composite",
                    "layer_count": len(dedup_layers),
                    "source_bundle": (
                        f"{rel_bundle_name(bundles_dir, b_prefab)}+"
                        f"{rel_bundle_name(bundles_dir, b_bgatlas)}"
                    ),
                    "world_size_4k": list(spec["world_size_4k"]),
                    "viewport_crop_4k": [cam_x_left, 0, CANVAS_4K[0], CANVAS_4K[1]],
                    "saved_size": list(TARGET_720P),
                    "scale_factor": round(SCALE_4K_TO_720P, 4),
                    "file_bytes": fbytes,
                }
            )

        area_layouts[spec["id"]] = {
            "label": spec["label"],
            "terrain": spec["terrain"],
            "grid_dimensions": {"rows": spec["rows"], "cols": spec["cols"]},
            "composition_type": "multi_layered_prefab",
            "world_size_4k": list(spec["world_size_4k"]),
            "gameplay_viewport_4k": {
                "x_left": cam_x_left,
                "y_top": 0,
                "width": CANVAS_4K[0],
                "height": CANVAS_4K[1],
            },
            "grid_offset_world_4k": grid_offset_4k,
            "bowling_line_world_4k": bowling_line_4k,
            "parallax_camera_bounds": parallax_bounds,
            "ground_colliders": dict(sorted(ground_colliders.items())),
            "static_layers_composited": layer_summary,
        }

    return bg_entries, area_layouts


def _rect_info(t: dict[str, Any]) -> dict[str, Any]:
    return {
        "anchor_min": [round(t["m_AnchorMin"]["x"], 4), round(t["m_AnchorMin"]["y"], 4)],
        "anchor_max": [round(t["m_AnchorMax"]["x"], 4), round(t["m_AnchorMax"]["y"], 4)],
        "pivot": [round(t["m_Pivot"]["x"], 4), round(t["m_Pivot"]["y"], 4)],
        "anchored_pos": [round(t["m_AnchoredPosition"]["x"], 2), round(t["m_AnchoredPosition"]["y"], 2)],
        "size_delta": [round(t["m_SizeDelta"]["x"], 2), round(t["m_SizeDelta"]["y"], 2)],
        "local_scale": [round(t["m_LocalScale"]["x"], 4), round(t["m_LocalScale"]["y"], 4)],
    }


def _rect_to_screen_4k(
    rect: dict[str, Any], parent_box: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Compute [x, y, w, h] in 3840x2160 top-left origin space from a Unity RectTransform."""
    px, py, pw, ph = parent_box
    ax0, ay0 = rect["anchor_min"]
    ax1, ay1 = rect["anchor_max"]
    piv_x, piv_y = rect["pivot"]
    ap_x, ap_y = rect["anchored_pos"]
    sd_x, sd_y = rect["size_delta"]
    sc_x, sc_y = rect["local_scale"]

    # Anchor rect in Unity bottom-left coordinates (relative to parent bottom-left)
    a_left = ax0 * pw
    a_right = ax1 * pw
    a_bottom = ay0 * ph
    a_top = ay1 * ph

    w = ((a_right - a_left) + sd_x) * sc_x
    h = ((a_top - a_bottom) + sd_y) * sc_y

    # Pivot point in parent bottom-left space
    anchor_ref_x = a_left + (a_right - a_left) * piv_x
    anchor_ref_y = a_bottom + (a_top - a_bottom) * piv_y
    piv_pos_x = anchor_ref_x + ap_x
    piv_pos_y = anchor_ref_y + ap_y

    # Element bounds in parent bottom-left space
    el_left = piv_pos_x - piv_x * w
    el_bottom = piv_pos_y - piv_y * h
    el_top = el_bottom + h

    # Convert parent bottom-left -> top-left screen coords (y increases downward)
    screen_x = px + el_left
    screen_y = py + (ph - el_top)
    return (screen_x, screen_y, w, h)


def _box_4k_and_720p(box_4k: tuple[float, float, float, float]) -> dict[str, list[float]]:
    x, y, w, h = box_4k
    s = SCALE_4K_TO_720P
    return {
        "rect_4k": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
        "rect_720p": [round(x * s, 2), round(y * s, 2), round(w * s, 2), round(h * s, 2)],
    }


def extract_ui_layouts(
    bundles_dir: Path,
    profiles_dir: Path,
    area_layouts: dict[str, Any],
) -> dict[str, Any]:
    b_gs = find_bundle(bundles_dir, "defaultlocalgroup_scenes_gameplayscene_*.bundle")
    b_up = find_bundle(bundles_dir, "uipanels_assets_all_*.bundle")

    env_gs = UnityPy.load(str(b_gs))
    env_up = UnityPy.load(str(b_up))

    def index_env(env: Any) -> tuple[dict, dict, dict]:
        objs = {(o.assets_file.name, o.path_id): o for o in env.objects}
        transforms = {}
        for o in env.objects:
            if o.type.name in ("Transform", "RectTransform"):
                transforms[(o.assets_file.name, o.path_id)] = (o, o.read_typetree())

        def get_path(tr_key: tuple[str, int]) -> str:
            parts = []
            cur = tr_key
            depth = 0
            while cur and cur in transforms and depth < 20:
                o, t = transforms[cur]
                go = objs.get((o.assets_file.name, t["m_GameObject"]["m_PathID"]))
                nm = go.read_typetree().get("m_Name", "?") if go else "?"
                parts.append(nm)
                fpid = t.get("m_Father", {}).get("m_PathID", 0)
                if fpid == 0:
                    break
                cur = (o.assets_file.name, fpid)
                depth += 1
            return "/".join(reversed(parts))

        by_path = {}
        for k, (o, t) in transforms.items():
            p = get_path(k)
            by_path[p] = (k, o, t)
        return objs, transforms, by_path

    gs_objs, gs_tr, gs_paths = index_env(env_gs)
    up_objs, up_tr, up_paths = index_env(env_up)

    def get_layout_components(
        objs: dict, o: Any, t: dict
    ) -> dict[str, Any]:
        go = objs.get((o.assets_file.name, t["m_GameObject"]["m_PathID"]))
        if not go:
            return {}
        out: dict[str, Any] = {}
        for c in go.read_typetree().get("m_Component", []):
            co = objs.get((o.assets_file.name, c["component"]["m_PathID"]))
            if not co or co.type.name != "MonoBehaviour":
                continue
            try:
                mt = co.read_typetree()
            except Exception:
                continue
            if "m_ReferenceResolution" in mt:
                out["canvas_scaler"] = {
                    "ui_scale_mode": mt.get("m_UiScaleMode"),
                    "reference_resolution": [
                        mt["m_ReferenceResolution"]["x"],
                        mt["m_ReferenceResolution"]["y"],
                    ],
                    "match_width_or_height": mt.get("m_MatchWidthOrHeight"),
                }
            if "m_Spacing" in mt and "m_Padding" in mt:
                out["layout_group"] = {
                    "padding": {
                        "left": mt["m_Padding"]["m_Left"],
                        "right": mt["m_Padding"]["m_Right"],
                        "top": mt["m_Padding"]["m_Top"],
                        "bottom": mt["m_Padding"]["m_Bottom"],
                    },
                    "spacing": mt["m_Spacing"],
                    "cell_size": mt.get("m_CellSize"),
                }
            if "m_PreferredWidth" in mt and "m_PreferredHeight" in mt:
                out["layout_element"] = {
                    "min_width": mt.get("m_MinWidth"),
                    "min_height": mt.get("m_MinHeight"),
                    "preferred_width": mt.get("m_PreferredWidth"),
                    "preferred_height": mt.get("m_PreferredHeight"),
                }
        return out

    # Extract Main Camera from GameplayScene
    camera_info = {}
    for o in env_gs.objects:
        if o.type.name == "Camera":
            ct = o.read_typetree()
            go = gs_objs.get((o.assets_file.name, ct["m_GameObject"]["m_PathID"]))
            gnm = go.read_typetree().get("m_Name", "?") if go else "?"
            tr_key = None
            if go:
                for c in go.read_typetree().get("m_Component", []):
                    co = gs_objs.get((o.assets_file.name, c["component"]["m_PathID"]))
                    if co and co.type.name in ("Transform", "RectTransform"):
                        tr_key = (co.assets_file.name, co.path_id)
            wpos, _, _ = _world_pos_scale(tr_key, gs_tr) if tr_key else ((0, 0, 0), (1, 1), True)
            camera_info[gnm] = {
                "orthographic": bool(ct.get("orthographic")),
                "orthographic_size": ct.get("orthographic size"),
                "world_position": [round(wpos[0], 2), round(wpos[1], 2), round(wpos[2], 2)],
            }

    # Screen root for all 16:9 HUD panels is the Center container (3840x2160)
    center_box = (0.0, 0.0, float(CANVAS_4K[0]), float(CANVAS_4K[1]))

    def extract_rect_node(by_path: dict, objs: dict, path: str) -> dict[str, Any]:
        if path not in by_path:
            return {"missing_path": path}
        _, o, t = by_path[path]
        res: dict[str, Any] = {"scene_path": path}
        if o.type.name == "RectTransform":
            res["rect_transform"] = _rect_info(t)
        else:
            res["transform_local_pos"] = [
                round(t["m_LocalPosition"]["x"], 2),
                round(t["m_LocalPosition"]["y"], 2),
                round(t["m_LocalPosition"]["z"], 2),
            ]
        res.update(get_layout_components(objs, o, t))
        return res

    # --- SeedBank & Sun Counter (TopLeftLayout) ---
    p_hud = "Panels/P_Gameplay_MainHUD/Canvas/Layout/Center"
    tl_node = extract_rect_node(gs_paths, gs_objs, f"{p_hud}/TopLeftLayout")
    sun_bg_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/TopLeftLayout/SeedBankContainer/SeedBank/SunAmount_Background"
    )
    sun_lbl_node = extract_rect_node(
        gs_paths,
        gs_objs,
        f"{p_hud}/TopLeftLayout/SeedBankContainer/SeedBank/SunAmount_Background/SunAmountLabel",
    )
    packs_layout_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/TopLeftLayout/SeedBankContainer/SeedBank/SeedPacks_Layout"
    )
    pack_item_node = extract_rect_node(
        gs_paths,
        gs_objs,
        f"{p_hud}/TopLeftLayout/SeedBankContainer/SeedBank/SeedPacks_Layout/P_GamePlay_SeedChooser_Item",
    )
    shovel_bank_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/TopLeftLayout/ShovelContainer/ShovelBank"
    )

    # Resolve exact 4K -> 720p SeedBank & Sun coordinates from TopLeftLayout HorizontalLayoutGroup:
    # TopLeftLayout anchored top-left (35, -35), SeedBank children laid out left-to-right:
    #   [SunAmount_Background (w=275, h=314)] + [SeedPacks_Layout (pad_left=30, spacing=20, item=188.5x260.5)]
    tl_x = tl_node["rect_transform"]["anchored_pos"][0]  # 35.0
    tl_y = -tl_node["rect_transform"]["anchored_pos"][1]  # 35.0 from top
    sun_w = sun_bg_node["layout_element"]["preferred_width"]  # 275.0
    sun_h = sun_bg_node["rect_transform"]["size_delta"][1]  # 314.0
    sun_bg_box = (tl_x, tl_y, sun_w, sun_h)
    sun_lbl_box = _rect_to_screen_4k(sun_lbl_node["rect_transform"], sun_bg_box)

    pad_left = packs_layout_node["layout_group"]["padding"]["left"]  # 30
    slot_gap_4k = float(packs_layout_node["layout_group"]["spacing"])  # 20.0
    slot_w_4k = float(pack_item_node["layout_element"]["preferred_width"])  # 188.5
    slot_h_4k = float(pack_item_node["layout_element"]["preferred_height"])  # 260.5
    slot0_x_4k = tl_x + sun_w + pad_left  # 340.0
    slot0_y_4k = tl_y + (sun_h - slot_h_4k) / 2.0  # 61.75
    slot0_box = (slot0_x_4k, slot0_y_4k, slot_w_4k, slot_h_4k)

    # --- Conveyor SeedBank ---
    conv_node = extract_rect_node(gs_paths, gs_objs, f"{p_hud}/ConveyorSeedBank")
    conv_box = _rect_to_screen_4k(conv_node["rect_transform"], center_box)

    # --- FlagMeter (Progress bar, BottomRight) ---
    br_node = extract_rect_node(gs_paths, gs_objs, f"{p_hud}/BottomRight")
    fm_node = extract_rect_node(gs_paths, gs_objs, f"{p_hud}/BottomRight/FlagMeter")
    fm_fill_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/BottomRight/FlagMeter/ProgressFill"
    )
    fm_head_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/BottomRight/FlagMeter/ZombieHead"
    )
    fm_lvl_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/BottomRight/FlagMeter/LevelLabel"
    )
    accel_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/BottomRight/AccelerationVisibilityContainer/P_Acceleration"
    )

    br_box = _rect_to_screen_4k(br_node["rect_transform"], center_box)
    fm_box = _rect_to_screen_4k(fm_node["rect_transform"], br_box)
    fm_fill_box = _rect_to_screen_4k(fm_fill_node["rect_transform"], fm_box)
    fm_lvl_box = _rect_to_screen_4k(fm_lvl_node["rect_transform"], fm_box)
    accel_box = _rect_to_screen_4k(accel_node["rect_transform"], br_box)

    # --- CoinBank (bottom-left in GameplayLegend, or standalone P_CoinBank prefab) ---
    coin_prefab_node = extract_rect_node(up_paths, up_objs, "P_CoinBank")
    coin_box_standalone = _rect_to_screen_4k(coin_prefab_node["rect_transform"], center_box)

    # --- SeedChooser ---
    p_sc = "Panels/SeedChooserPanels/P_SeedChooser/Canvas/Layout/Center"
    sc_panel_node = extract_rect_node(gs_paths, gs_objs, f"{p_sc}/Panel/SeedChooser")
    sc_grid_node = extract_rect_node(gs_paths, gs_objs, f"{p_sc}/Panel/SeedChooser/Grid")
    sc_letsrock_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_sc}/Panel/SeedChooser/P_BasicButton02_LetsRock"
    )
    sc_imitator_node = extract_rect_node(gs_paths, gs_objs, f"{p_sc}/Panel/SeedChooser/Imitator")
    # Panel parent has pos=(10,0) anchored at bottom-left (0,0) of Center
    sc_outer_pos = (10.0, 2160.0, 0.0, 0.0)
    sc_box = _rect_to_screen_4k(sc_panel_node["rect_transform"], sc_outer_pos)
    sc_grid_box = _rect_to_screen_4k(sc_grid_node["rect_transform"], sc_box)
    sc_letsrock_box = _rect_to_screen_4k(sc_letsrock_node["rect_transform"], sc_box)

    # --- Pause Dialog, Options Panel, GameOver, Award Screen, Restart Popup ---
    pause_win_node = extract_rect_node(
        gs_paths, gs_objs, f"{p_hud}/P_PopUp_GamePaused/Canvas/Window"
    )
    pause_box = _rect_to_screen_4k(pause_win_node["rect_transform"], center_box)

    opts_panel_node = extract_rect_node(
        gs_paths,
        gs_objs,
        "Panels/P_GamePlay_OptionsPanel/P_OptionsPanel_Canvas/Layout/Center/Panel",
    )
    opts_box = _rect_to_screen_4k(opts_panel_node["rect_transform"], center_box)

    gameover_fg_node = extract_rect_node(
        gs_paths, gs_objs, "Panels/P_Zombies_Won/Canvas/ZombiesWon/Foreground"
    )
    # Foreground has scale=(0,0) at rest (animated to 1,1 on trigger); report unscaled size
    go_rt = dict(gameover_fg_node["rect_transform"])
    go_rt["local_scale"] = [1.0, 1.0]
    gameover_box = _rect_to_screen_4k(go_rt, center_box)

    award_header_node = extract_rect_node(
        up_paths, up_objs, "P_AwardScreen/Canvas/Layout/Center/Panel/Header"
    )
    award_inset_node = extract_rect_node(
        up_paths, up_objs, "P_AwardScreen/Canvas/Layout/Center/Panel/Inset"
    )
    award_menu_node = extract_rect_node(
        up_paths, up_objs, "P_AwardScreen/Canvas/Layout/Center/Panel/MainMenu"
    )
    award_header_box = _rect_to_screen_4k(award_header_node["rect_transform"], center_box)
    award_inset_box = _rect_to_screen_4k(award_inset_node["rect_transform"], center_box)
    award_menu_box = _rect_to_screen_4k(award_menu_node["rect_transform"], center_box)

    restart_win_node = extract_rect_node(
        up_paths, up_objs, "P_PopUp_RestartGame/Canvas/Layout/Center/Window"
    )
    rsp_node = extract_rect_node(
        gs_paths, gs_objs, "Panels/ReadySetPlantPanel/P_Message_ReadySetPlant"
    )
    rsp_box = _rect_to_screen_4k(rsp_node["rect_transform"], center_box)

    hud_panels = {
        "seed_bank": {
            "top_left_layout": tl_node,
            "sun_amount_background": {**sun_bg_node, **_box_4k_and_720p(sun_bg_box)},
            "sun_amount_label": {**sun_lbl_node, **_box_4k_and_720p(sun_lbl_box)},
            "seed_packs_layout": packs_layout_node,
            "slot_0": {
                **_box_4k_and_720p(slot0_box),
                "slot_gap_4k": slot_gap_4k,
                "slot_gap_720p": round(slot_gap_4k * SCALE_4K_TO_720P, 2),
                "slot_pitch_4k": round(slot_w_4k + slot_gap_4k, 2),
                "slot_pitch_720p": round((slot_w_4k + slot_gap_4k) * SCALE_4K_TO_720P, 2),
            },
            "shovel_bank": shovel_bank_node,
        },
        "conveyor_seed_bank": {
            **conv_node,
            **_box_4k_and_720p(conv_box),
        },
        "flag_meter": {
            "container": {**fm_node, **_box_4k_and_720p(fm_box)},
            "progress_fill": {**fm_fill_node, **_box_4k_and_720p(fm_fill_box)},
            "zombie_head": fm_head_node,
            "level_label": {**fm_lvl_node, **_box_4k_and_720p(fm_lvl_box)},
            "acceleration_bar": {**accel_node, **_box_4k_and_720p(accel_box)},
        },
        "coin_bank": {
            "prefab_standalone": {**coin_prefab_node, **_box_4k_and_720p(coin_box_standalone)},
            "notes": (
                "In GameplayScene MainHUD, P_CoinBank is placed inside "
                "GameplayLegend/Bottom Layout (bottom-left corner, y_720p ~ 670..713), "
                "not top-right. Standalone prefab sits at (140, 20) from bottom-left in 4K."
            ),
        },
        "seed_chooser": {
            "panel": {**sc_panel_node, **_box_4k_and_720p(sc_box)},
            "grid": {**sc_grid_node, **_box_4k_and_720p(sc_grid_box)},
            "lets_rock_button": {**sc_letsrock_node, **_box_4k_and_720p(sc_letsrock_box)},
            "imitator_addon": sc_imitator_node,
        },
        "pause_dialog": {
            "window": {**pause_win_node, **_box_4k_and_720p(pause_box)},
        },
        "options_panel": {
            "panel": {**opts_panel_node, **_box_4k_and_720p(opts_box)},
        },
        "game_over": {
            "zombies_won_foreground_at_scale_1": {
                **gameover_fg_node,
                **_box_4k_and_720p(gameover_box),
            },
        },
        "award_screen": {
            "header": {**award_header_node, **_box_4k_and_720p(award_header_box)},
            "inset": {**award_inset_node, **_box_4k_and_720p(award_inset_box)},
            "main_menu_button": {**award_menu_node, **_box_4k_and_720p(award_menu_box)},
        },
        "restart_popup": {
            "window": restart_win_node,
        },
        "ready_set_plant": {
            "message": {**rsp_node, **_box_4k_and_720p(rsp_box)},
        },
    }

    # --- Quantitative comparison against existing PS5 1280x720 profiles/*.json ---
    loaded_profiles: dict[str, Any] = {}
    for pname in ("day_1_7_calibrated.json", "night_7slot_calibrated.json", "pool_calibrated.json"):
        ppath = profiles_dir / pname
        if ppath.exists():
            loaded_profiles[pname] = json.loads(ppath.read_text(encoding="utf-8"))

    comparison: dict[str, Any] = {
        "target_resolution": list(TARGET_720P),
        "pc_canvas_to_720p_scale": round(SCALE_4K_TO_720P, 6),
        "hud_comparison": {},
        "lawn_comparison": {},
        "key_notes": [],
    }

    if "day_1_7_calibrated.json" in loaded_profiles:
        dp = loaded_profiles["day_1_7_calibrated.json"]
        hud = dp["hud"]
        s_lbl_720 = _box_4k_and_720p(sun_lbl_box)["rect_720p"]
        s_bg_720 = _box_4k_and_720p(sun_bg_box)["rect_720p"]
        sl0_720 = _box_4k_and_720p(slot0_box)["rect_720p"]
        fm_720 = _box_4k_and_720p(fm_box)["rect_720p"]
        fm_fill_720 = _box_4k_and_720p(fm_fill_box)["rect_720p"]
        cb_720 = _box_4k_and_720p(coin_box_standalone)["rect_720p"]

        comparison["hud_comparison"] = {
            "sun_roi": {
                "profile_day_1_7": hud["sun_roi"],
                "pc_sun_label_720p": s_lbl_720,
                "pc_sun_bank_bg_720p": s_bg_720,
                "note": "Exact Y match (86.3..109.7 vs 85..111); profile ROI widens X left to 14..88 covering the full SunAmountLabel digits (32.7..83.3).",
            },
            "seed_slots": {
                "profile_origin_size_gap": {
                    "slot_origin": hud["slot_origin"],
                    "slot_size": hud["slot_size"],
                    "slot_gap": hud["slot_gap"],
                    "pitch": hud["slot_size"][0] + hud["slot_gap"],
                },
                "pc_derived_720p": {
                    "slot_origin": [sl0_720[0], sl0_720[1]],
                    "slot_size": [sl0_720[2], sl0_720[3]],
                    "slot_gap": round(slot_gap_4k * SCALE_4K_TO_720P, 2),
                    "pitch": round((slot_w_4k + slot_gap_4k) * SCALE_4K_TO_720P, 2),
                },
                "delta_px": {
                    "origin_dx": round(hud["slot_origin"][0] - sl0_720[0], 2),
                    "origin_dy": round(hud["slot_origin"][1] - sl0_720[1], 2),
                    "pitch_delta": round(
                        (hud["slot_size"][0] + hud["slot_gap"])
                        - (slot_w_4k + slot_gap_4k) * SCALE_4K_TO_720P,
                        2,
                    ),
                },
                "note": "Profile slot_size [59,83] is inset ~2px from the 62.8x86.8 outer seed packet frame (pitch matches within 0.5px!).",
            },
            "wave_roi_vs_flag_meter": {
                "profile_wave_roi": hud["wave_roi"],
                "pc_flag_meter_720p": fm_720,
                "pc_progress_fill_720p": fm_fill_720,
                "note": "FlagMeter container spans x=1043.7..1233.3, y=684..713.3 in 720p (progress fill bar at y=693..703, x=1140..1225). Profile wave_roi [920,676,300,18] sits ~8px above the bar center.",
            },
            "coin_roi": {
                "profile_coin_roi": hud["coin_roi"],
                "pc_coin_bank_standalone_720p": cb_720,
                "note": "Profile coin_roi [1090,12,170,46] points to top-right (legacy default), whereas Replanted MainHUD places P_CoinBank at bottom-left inside GameplayLegend (approx x=47..189, y=676..713).",
            },
        }

        day_grounds = area_layouts["area1_day"]["ground_colliders"]
        day_ground_y_720 = [
            day_grounds[f"Ground{i}"]["y_from_top_720p"]
            for i in range(1, 6)
            if f"Ground{i}" in day_grounds
        ]
        prof_day_bottoms = [
            round(r + dp["lawn"]["cell_height"] / 2.0, 2) for r in dp["lawn"]["row_centers"]
        ]
        comparison["lawn_comparison"]["day_5x9"] = {
            "profile_row_centers": dp["lawn"]["row_centers"],
            "profile_row_bottoms": prof_day_bottoms,
            "pc_ground_colliders_y_720p": day_ground_y_720,
            "profile_col_centers": dp["lawn"]["col_centers"],
            "profile_cell_size": [dp["lawn"]["cell_width"], dp["lawn"]["cell_height"]],
            "pc_grid_offset_world_4k": area_layouts["area1_day"]["grid_offset_world_4k"],
            "inferred_gameplay_camera_x_left_4k": 195,
            "note": (
                "Day ground colliders (Ground1..5) at y_720p=[281.3, 381.3, 473.7, 569.3, 666.0] "
                "match calibrated row bottoms [279.5, 374.5, 469.5, 564.5, 659.5] within 2-7px "
                "(lane floor line sits slightly below cell bottom). Calibrated 9-col lawn center "
                "636px (=1908 in 4K) vs Area1_Lawn art center 2103 gives gameplay camera_x_left ≈ 195."
            ),
        }

    if "pool_calibrated.json" in loaded_profiles:
        pp = loaded_profiles["pool_calibrated.json"]
        pool_grounds = area_layouts["area3_pool"]["ground_colliders"]
        pool_ground_y_720 = [
            pool_grounds[f"Ground{i}"]["y_from_top_720p"]
            for i in range(1, 7)
            if f"Ground{i}" in pool_grounds
        ]
        prof_pool_bottoms = [
            round(r + pp["lawn"]["cell_height"] / 2.0, 2) for r in pp["lawn"]["row_centers"]
        ]
        comparison["lawn_comparison"]["pool_6x9"] = {
            "profile_row_centers": pp["lawn"]["row_centers"],
            "profile_row_bottoms": prof_pool_bottoms,
            "pc_ground_colliders_y_720p": pool_ground_y_720,
            "profile_col_centers": pp["lawn"]["col_centers"],
            "profile_cell_size": [pp["lawn"]["cell_width"], pp["lawn"]["cell_height"]],
            "pc_grid_offset_world_4k": area_layouts["area3_pool"]["grid_offset_world_4k"],
            "inferred_gameplay_camera_x_left_4k": 200,
            "note": (
                "Pool ground colliders (Ground1..6) at y_720p=[291.7, 375.7, 467.3, 538.7, 622.3, 709.3] "
                "align with calibrated 6-row pool layout (row_centers=[237..640], cell_height=84). "
                "Pool water art (x_world=1057.5..3105.5, center=2081.5) vs calibrated center 627*3=1881 "
                "gives gameplay camera_x_left ≈ 200."
            ),
        }

    # Also summarize Roof/Boss slope geometry from BoxCollider2Ds for future roof profile calibration
    roof_grounds = area_layouts["area5_roof"]["ground_colliders"]
    comparison["lawn_comparison"]["roof_5x9_derived"] = {
        "flat_right_ground_y_720p": [
            roof_grounds[f"Ground{i}"]["y_from_top_720p"]
            for i in range(1, 6)
            if f"Ground{i}" in roof_grounds
        ],
        "sloped_left_ground_y_720p": [
            roof_grounds[f"Ground{i}Slope"]["y_from_top_720p"]
            for i in range(1, 6)
            if f"Ground{i}Slope" in roof_grounds
        ],
        "note": (
            "Roof/Boss has 5 lanes split into sloped left half (cols 1-5, lower by ~68.3px in 720p) "
            "and flat right half (cols 6-9, Ground1..5 at y_720p=[281.3, 362.3, 446.7, 515.7, 597.7])."
        ),
    }

    comparison["key_notes"] = [
        "Replanted uses a 4K-height (2160px) CanvasScaler with matchWidthOrHeight=1.0 and a 3840px-wide Center container; 1280x720 PS5 Remote Play captures are an exact 1/3 scale.",
        "Main Camera is orthographic with orthoSize=1080 (vertical span = 2160 world units, 1 world unit = 1 pixel at 4K).",
        "All 6 backgrounds (Day, Night, Pool, Fog, Roof, Boss) are multi-layered prefabs compositing sky gradients, parallax mid-ground, lawn/roof sprite, pool water overlays, and foreground props.",
        "SeedBank slot pitch (69.5px in 720p) and sun label Y (86.3..109.7px) match the live-calibrated PS5 profiles to within ~1-2px.",
        "PS5 DualSense button prompts are packed in SPR_ControllerPrompt_Playstation5_0..29 (28 active icons + 2 blank slots #25/#27); <sprite=0>=Cross, <sprite=1>=Circle (Shovel), <sprite=2>=Square, <sprite=3>=Triangle, <sprite=19>=L3 (Speed/Pause), <sprite=26>=Options.",
    ]

    return {
        "game_version": GAME_VERSION,
        "source_bundles": {
            "gameplay_scene": rel_bundle_name(bundles_dir, b_gs),
            "ui_panels": rel_bundle_name(bundles_dir, b_up),
        },
        "coordinate_system": {
            "canvas_4k_center": list(CANVAS_4K),
            "target_ps5_capture": list(TARGET_720P),
            "scale_4k_to_720p": round(SCALE_4K_TO_720P, 6),
            "cameras": camera_info,
        },
        "areas": area_layouts,
        "hud_panels": hud_panels,
        "profile_comparison_1280x720": comparison,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract lightweight visual templates, backgrounds, and UI layouts from PC PvZ: Replanted."
    )
    parser.add_argument(
        "--bundles-dir",
        default=DEFAULT_BUNDLES_DIR,
        help="Path to unpacked StandaloneWindows64 Addressables bundle directory.",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help="Output directory for extracted visuals and JSON manifests.",
    )
    parser.add_argument(
        "--profiles-dir",
        default=DEFAULT_PROFILES_DIR,
        help="Read-only PS5 calibration profiles directory for layout comparison.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing output directory before extracting.",
    )
    parser.add_argument(
        "--only",
        default="characters,gameplay,ps5_prompts,backgrounds,layouts",
        help="Comma-separated stages to run (default: all).",
    )
    args = parser.parse_args()

    bundles_dir = Path(args.bundles_dir)
    out_dir = Path(args.out_dir)
    profiles_dir = Path(args.profiles_dir)
    stages = {s.strip().lower() for s in args.only.split(",") if s.strip()}

    if not bundles_dir.exists():
        print(f"ERROR: bundles directory not found: {bundles_dir}", file=sys.stderr)
        return 1

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_assets: list[dict[str, Any]] = []
    skipped_ps5: list[dict[str, Any]] = []

    if "characters" in stages:
        print("[1/5] Extracting character preview sprites...")
        chars = extract_characters(bundles_dir, out_dir)
        all_assets.extend(chars)
        print(f"      -> {len(chars)} character sprites")

    if "gameplay" in stages or "ps5_prompts" in stages:
        print("[2/5] Extracting curated gameplay UI/item sprites & PS5 DualSense prompts...")
        gp, ps5, skipped_ps5 = extract_gameplay_and_ps5(bundles_dir, out_dir)
        if "gameplay" in stages:
            all_assets.extend(gp)
            print(f"      -> {len(gp)} gameplay sprites")
        if "ps5_prompts" in stages:
            all_assets.extend(ps5)
            print(f"      -> {len(ps5)} PS5 prompt icons ({len(skipped_ps5)} blank slots skipped)")

    area_layouts: dict[str, Any] = {}
    if "backgrounds" in stages or "layouts" in stages:
        render_bg = "backgrounds" in stages
        print(f"[3/5] Extracting 6 area prefabs (render_backgrounds={render_bg})...")
        bgs, area_layouts = extract_backgrounds_and_area_layouts(
            bundles_dir, out_dir, render_images=render_bg
        )
        all_assets.extend(bgs)
        if render_bg:
            print(f"      -> {len(bgs)} 1280x720 background composites")

    if "layouts" in stages:
        print("[4/5] Extracting GameplayScene & UIPanels RectTransform layouts...")
        ui_layouts = extract_ui_layouts(bundles_dir, profiles_dir, area_layouts)
        layouts_path = out_dir / "ui_layouts.json"
        layouts_path.write_text(
            json.dumps(ui_layouts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"      -> wrote {layouts_path} ({layouts_path.stat().st_size:,} bytes)")

    # Write manifest.json
    print("[5/5] Writing manifest.json...")
    cat_summary: dict[str, dict[str, int]] = {}
    for item in all_assets:
        cat = item["category"]
        if cat not in cat_summary:
            cat_summary[cat] = {"count": 0, "total_bytes": 0}
        cat_summary[cat]["count"] += 1
        cat_summary[cat]["total_bytes"] += item["file_bytes"]

    manifest = {
        "game_version": GAME_VERSION,
        "bundles_dir": str(bundles_dir),
        "target_resolution": list(TARGET_720P),
        "scale_4k_to_720p": round(SCALE_4K_TO_720P, 6),
        "total_images": len(all_assets),
        "total_image_bytes": sum(a["file_bytes"] for a in all_assets),
        "categories": cat_summary,
        "ps5_prompts_skipped_empty_slots": skipped_ps5,
        "assets": all_assets,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Compute total directory size
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(
        f"Done! {len(all_assets)} PNGs + JSONs written to {out_dir} "
        f"(total size: {total_bytes / (1024 * 1024):.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
