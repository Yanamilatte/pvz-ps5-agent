#!/usr/bin/env python3
"""Extract structured game data from unpacked PC Plants vs. Zombies: Replanted AssetBundles.

Reads Unity Addressables AssetBundles with unstripped TypeTrees via UnityPy and writes
clean, deterministic, localized JSON files to ``data/replanted/json/``.

Usage:
    python3 scripts/extract_pc_gamedata.py
    python3 scripts/extract_pc_gamedata.py --bundles-dir <path> --output-dir <path>
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any

import UnityPy

DEFAULT_BUNDLES_REL = (
    "third_party/pc_replanted/Plants.vs.Zombies.Replanted_v1.4.1461.0/"
    "Replanted_Data/StreamingAssets/aa/StandaloneWindows64"
)
DEFAULT_OUTPUT_REL = "data/replanted/json"

UNITY_INTERNAL_KEYS = frozenset({"m_GameObject", "m_Enabled", "m_Script"})


def find_bundle(bundles_dir: Path, pattern: str) -> Path:
    matches = sorted(glob.glob(str(bundles_dir / pattern)))
    if not matches:
        raise FileNotFoundError(f"No bundle matched {pattern!r} in {bundles_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Multiple bundles matched {pattern!r}: {matches}")
    return Path(matches[0])


def clean_float(val: float) -> float:
    if not math.isfinite(val):
        return val
    # Eliminate IEEE-754 float32 -> float64 representation noise (e.g. 1.7999999523162842 -> 1.8)
    rounded = round(val, 6)
    if abs(val - rounded) < 1e-6:
        return rounded
    return val


def is_empty_pptr(obj: dict[str, Any]) -> bool:
    return (
        set(obj.keys()) == {"m_FileID", "m_PathID"}
        and obj["m_FileID"] == 0
        and obj["m_PathID"] == 0
    )


def is_asset_reference(obj: dict[str, Any]) -> bool:
    return set(obj.keys()) == {"m_AssetGUID", "m_SubObjectName", "m_SubObjectType"}


def clean_value(val: Any) -> Any:
    if isinstance(val, float):
        return clean_float(val)
    if isinstance(val, list):
        return [clean_value(item) for item in val]
    if isinstance(val, dict):
        if is_empty_pptr(val):
            return None
        if is_asset_reference(val):
            guid = val.get("m_AssetGUID", "")
            sub = val.get("m_SubObjectName", "")
            if not guid and not sub:
                return None
            cleaned_ref: dict[str, Any] = {"m_AssetGUID": guid}
            if sub:
                cleaned_ref["m_SubObjectName"] = sub
            return cleaned_ref
        cleaned: dict[str, Any] = {}
        for k, v in val.items():
            if k in UNITY_INTERNAL_KEYS:
                continue
            cv = clean_value(v)
            if cv is None and isinstance(v, dict) and (is_empty_pptr(v) or is_asset_reference(v)):
                continue
            cleaned[k] = cv
        return cleaned
    return val


def load_monobehaviours(bundle_path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Load all MonoBehaviour objects from a bundle as ``(path_id, cleaned_typetree)`` pairs."""
    env = UnityPy.load(str(bundle_path))
    items: list[tuple[int, dict[str, Any]]] = []
    for obj in env.objects:
        if obj.type.name != "MonoBehaviour":
            continue
        tree = obj.read_typetree()
        cleaned = clean_value(tree)
        items.append((obj.path_id, cleaned))
    return items


def load_localization_sony(bundle_path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Extract English and Simplified Chinese localization from the Sony localization bundle."""
    env = UnityPy.load(str(bundle_path))
    languages: list[str] = []
    en_map: dict[str, tuple[str, str | None]] = {}
    zh_map: dict[str, tuple[str, str | None]] = {}

    for obj in env.objects:
        if obj.type.name != "MonoBehaviour":
            continue
        tree = obj.read_typetree()
        name = tree.get("m_Name", "")
        languages.append(name)
        if name not in ("Sony_Loc_English", "Sony_Loc_Chinese_Simplified"):
            continue
        target = en_map if name == "Sony_Loc_English" else zh_map
        for entry in tree.get("Strings", []):
            key = entry["Id"]
            fmt = entry["Format"]
            gp_override = None
            for ov in entry.get("Overrides", []):
                if ov.get("Value") == 1:
                    gp_override = ov.get("Format")
                    break
            target[key] = (fmt, gp_override)

    all_keys = sorted(set(en_map.keys()) | set(zh_map.keys()))
    loc: dict[str, dict[str, str]] = {}
    for key in all_keys:
        en_val, en_gp = en_map.get(key, ("", None))
        zh_val, zh_gp = zh_map.get(key, ("", None))
        row: dict[str, str] = {"en": en_val, "zh_hans": zh_val}
        if en_gp is not None:
            row["en_gamepad"] = en_gp
        if zh_gp is not None:
            row["zh_hans_gamepad"] = zh_gp
        loc[key] = row
    return loc, sorted(languages)


def resolve_loc(loc: dict[str, dict[str, str]], key: str | None) -> dict[str, str] | None:
    if not key:
        return None
    lookup = key if key.startswith("$") else f"${key}"
    entry = loc.get(lookup)
    if entry is None:
        return None
    result = {"en": entry["en"], "zh_hans": entry["zh_hans"]}
    if "en_gamepad" in entry:
        result["en_gamepad"] = entry["en_gamepad"]
    if "zh_hans_gamepad" in entry:
        result["zh_hans_gamepad"] = entry["zh_hans_gamepad"]
    return result


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def extract_all(bundles_dir: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # 1. Localization (Sony: EN + ZH-Hans)
    loc_bundle = find_bundle(bundles_dir, "localization_sony_assets_all_*.bundle")
    loc, languages = load_localization_sony(loc_bundle)
    write_json(output_dir / "localization_sony_en_zh.json", loc)
    summary["localization_sony_en_zh"] = {
        "keys": len(loc),
        "available_languages": languages,
        "gamepad_overrides": sum(1 for v in loc.values() if "en_gamepad" in v),
    }

    # 2. Plants
    plants_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_plantdefinitiondata_*.bundle")
    plant_pairs = load_monobehaviours(plants_bundle)
    plant_by_path_id = {pid: item["m_Name"] for pid, item in plant_pairs}
    plants = []
    for _, item in plant_pairs:
        loc_name = resolve_loc(loc, item.get("m_plantName"))
        if loc_name:
            item["localized_name"] = loc_name
        loc_tip = resolve_loc(loc, item.get("m_plantToolTip"))
        if loc_tip:
            item["localized_tooltip"] = loc_tip
        plants.append(item)
    plants.sort(key=lambda x: (x.get("m_seedType", 0), x.get("m_Name", "")))
    write_json(
        output_dir / "plants.json",
        {"source_bundle": plants_bundle.name, "count": len(plants), "plants": plants},
    )
    summary["plants"] = len(plants)

    # 3. Zombies
    zombies_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_zombiedefinitiondata_*.bundle")
    zombie_pairs = load_monobehaviours(zombies_bundle)
    zombies = []
    zombie_type_to_name: dict[int, str] = {}
    for _, item in zombie_pairs:
        loc_name = resolve_loc(loc, item.get("m_zombieName"))
        if loc_name:
            item["localized_name"] = loc_name
        zombies.append(item)
        if "m_zombieType" in item:
            zombie_type_to_name[item["m_zombieType"]] = item.get("m_Name", "")
    zombies.sort(key=lambda x: (x.get("m_zombieType", 0), x.get("m_Name", "")))
    write_json(
        output_dir / "zombies.json",
        {"source_bundle": zombies_bundle.name, "count": len(zombies), "zombies": zombies},
    )
    summary["zombies"] = len(zombies)

    # 4. Projectiles
    proj_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_projectiledefinitions_*.bundle")
    projectiles = [item for _, item in load_monobehaviours(proj_bundle)]
    projectiles.sort(key=lambda x: (x.get("m_projectileType", 0), x.get("m_Name", "")))
    write_json(
        output_dir / "projectiles.json",
        {"source_bundle": proj_bundle.name, "count": len(projectiles), "projectiles": projectiles},
    )
    summary["projectiles"] = len(projectiles)

    # 5. Levels
    levels_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_leveldata_*.bundle")
    levels = []
    for _, item in load_monobehaviours(levels_bundle):
        loc_name = resolve_loc(loc, item.get("m_levelName"))
        if loc_name:
            item["localized_name"] = loc_name
        ztypes = item.get("m_zombieTypes", [])
        item["zombie_type_names"] = [
            zombie_type_to_name.get(zt, f"Unknown({zt})") for zt in ztypes if zt >= 0
        ]
        levels.append(item)
    levels.sort(key=lambda x: (x.get("m_order", 0), x.get("m_levelNumber", 0), x.get("m_Name", "")))
    write_json(
        output_dir / "levels.json",
        {"source_bundle": levels_bundle.name, "count": len(levels), "levels": levels},
    )
    summary["levels"] = len(levels)

    # 6. Achievements
    ach_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_achievementdata_*.bundle")
    achievements = []
    for _, item in load_monobehaviours(ach_bundle):
        title = resolve_loc(loc, item.get("m_entryTitle"))
        if title:
            item["title"] = title
        desc = resolve_loc(loc, item.get("m_entrySubheader"))
        if desc:
            item["description"] = desc
        achievements.append(item)
    achievements.sort(
        key=lambda x: (x.get("m_order", 0), x.get("m_playstationId", 0), x.get("m_Name", ""))
    )
    write_json(
        output_dir / "achievements.json",
        {
            "source_bundle": ach_bundle.name,
            "localization_bundle": loc_bundle.name,
            "count": len(achievements),
            "achievements": achievements,
        },
    )
    summary["achievements"] = len(achievements)

    # 7. Store
    store_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_storedata_*.bundle")
    store_items = []
    for _, item in load_monobehaviours(store_bundle):
        name_loc = resolve_loc(loc, item.get("m_entryName"))
        if name_loc:
            item["name"] = name_loc
        desc_loc = resolve_loc(loc, item.get("m_entryDescription"))
        if desc_loc:
            item["description"] = desc_loc
        store_items.append(item)
    store_items.sort(
        key=lambda x: (
            x.get("m_pageIndex", 0),
            x.get("m_order", 0),
            x.get("m_entryIndex", 0),
            x.get("m_Name", ""),
        )
    )
    write_json(
        output_dir / "store.json",
        {
            "source_bundle": store_bundle.name,
            "localization_bundle": loc_bundle.name,
            "count": len(store_items),
            "items": store_items,
        },
    )
    summary["store"] = len(store_items)

    # 8. Almanac
    almanac_bundle = find_bundle(bundles_dir, "defaultlocalgroup_assets_almanacdata_*.bundle")
    almanac_entries = []
    for _, item in load_monobehaviours(almanac_bundle):
        key = item.get("m_entryName", "")
        name_loc = resolve_loc(loc, key)
        if name_loc:
            item["name"] = name_loc
        header_loc = resolve_loc(loc, f"{key}_DESCRIPTION_HEADER") if key else None
        if header_loc:
            item["header"] = header_loc
        desc_loc = resolve_loc(loc, f"{key}_DESCRIPTION") if key else None
        if desc_loc:
            item["description_localized"] = desc_loc
        recharge_loc = resolve_loc(loc, item.get("m_entryRecharge"))
        if recharge_loc:
            item["recharge"] = recharge_loc
        almanac_entries.append(item)
    almanac_entries.sort(
        key=lambda x: (x.get("m_entryType", 0), x.get("m_order", 0), x.get("m_Name", ""))
    )
    write_json(
        output_dir / "almanac.json",
        {
            "source_bundle": almanac_bundle.name,
            "localization_bundle": loc_bundle.name,
            "count": len(almanac_entries),
            "entries": almanac_entries,
        },
    )
    summary["almanac"] = len(almanac_entries)

    # 9. Modes and Misc
    misc_specs = {
        "reloaded_mode_config": (
            "defaultlocalgroup_assets_assets/data/reloadedmodeconfig_*.bundle",
            lambda x: (x.get("m_Name", ""),),
        ),
        "gamepad_cursor_definitions": (
            "defaultlocalgroup_assets_gamepadcursordefinitions_*.bundle",
            lambda x: (x.get("m_playerIndex", 0), x.get("m_Name", "")),
        ),
        "controller_data": (
            "defaultlocalgroup_assets_controllerdata_*.bundle",
            lambda x: (x.get("m_order", 0), x.get("m_Name", "")),
        ),
        "lawn_mower_definitions": (
            "defaultlocalgroup_assets_assets/data/lawnmowerdefinitions_*.bundle",
            lambda x: (x.get("m_lawnMowerType", 0), x.get("m_Name", "")),
        ),
        "grid_item_definitions": (
            "defaultlocalgroup_assets_assets/data/griditemdefinitions_*.bundle",
            lambda x: (x.get("m_gridItemType", 0), x.get("m_Name", "")),
        ),
        "magnet_item_data": (
            "defaultlocalgroup_assets_assets/data/magnetitemdata_*.bundle",
            lambda x: (x.get("m_magnetItemType", 0), x.get("m_order", 0), x.get("m_Name", "")),
        ),
        "board_tool_definitions": (
            "defaultlocalgroup_assets_boardtooldefinitions_*.bundle",
            lambda x: (x.get("m_order", 0), x.get("m_toolType", 0), x.get("m_Name", "")),
        ),
        "seed_bank_data": (
            "defaultlocalgroup_assets_seedbankdata_*.bundle",
            lambda x: (x.get("m_order", 0), x.get("m_Name", "")),
        ),
        "award_screen_data": (
            "defaultlocalgroup_assets_awardscreendata_*.bundle",
            lambda x: (
                int(x["m_id"]) if str(x.get("m_id", "")).isdigit() else 9999,
                x.get("m_Name", ""),
            ),
        ),
    }

    modes_and_misc: dict[str, Any] = {"source_bundles": {}}
    misc_counts: dict[str, int] = {}
    for section, (pattern, sort_key) in misc_specs.items():
        bpath = find_bundle(bundles_dir, pattern)
        modes_and_misc["source_bundles"][section] = str(bpath.relative_to(bundles_dir))
        entries = [item for _, item in load_monobehaviours(bpath)]

        if section == "board_tool_definitions":
            for item in entries:
                action_loc = resolve_loc(loc, item.get("m_toolAction"))
                if action_loc:
                    item["tool_action_localized"] = action_loc
        elif section == "seed_bank_data":
            for item in entries:
                pdef = item.get("m_plantDefinition")
                if isinstance(pdef, dict) and pdef.get("m_PathID") in plant_by_path_id:
                    item["m_plantDefinitionName"] = plant_by_path_id[pdef["m_PathID"]]
        elif section == "award_screen_data":
            for item in entries:
                for src_field, dst_field in (
                    ("m_entryTitle", "title_localized"),
                    ("m_entryName", "name_localized"),
                    ("m_entryDescription", "description_localized"),
                ):
                    resolved = resolve_loc(loc, item.get(src_field))
                    if resolved:
                        item[dst_field] = resolved

        entries.sort(key=sort_key)
        modes_and_misc[section] = entries
        misc_counts[section] = len(entries)

    write_json(output_dir / "modes_and_misc.json", modes_and_misc)
    summary["modes_and_misc"] = misc_counts

    return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Extract structured game data JSONs from PC PvZ: Replanted AssetBundles."
    )
    parser.add_argument(
        "--bundles-dir",
        type=Path,
        default=repo_root / DEFAULT_BUNDLES_REL,
        help="Path to StandaloneWindows64 Addressables bundle directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / DEFAULT_OUTPUT_REL,
        help="Directory to write extracted JSON files.",
    )
    args = parser.parse_args()

    summary = extract_all(args.bundles_dir, args.output_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
