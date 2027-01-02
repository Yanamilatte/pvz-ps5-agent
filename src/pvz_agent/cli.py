"""``pvz-ctl`` command line interface.

``pvz-ctl run <profile> [--seconds 30] [--execute]`` forwards to
``pvz_agent.runtime.run(profile, seconds, execute)`` using a delayed import.
The default is always a dry run (``execute=False``); controller input requires
an explicit ``--execute`` opt-in.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

from pvz_agent.planner import (
    CARD_PRESETS,
    ProgressStore,
    Scheduler,
    generate_card_strategy,
)


def run(profile: str, seconds: float = 30.0, execute: bool = False) -> dict:
    """Forward to ``pvz_agent.runtime.run(profile, seconds, execute)``.

    ``pvz_agent.runtime`` is imported lazily so importing the CLI/planner never
    opens a bridge connection.  ``execute=False`` (the default) is a dry run.
    """
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("profile must be a non-empty string")
    if not isinstance(execute, bool):
        raise TypeError("execute must be a bool")
    try:
        seconds_value = float(seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("seconds must be a finite non-negative number") from exc
    if not math.isfinite(seconds_value) or seconds_value < 0:
        raise ValueError("seconds must be a finite non-negative number")

    runtime = importlib.import_module("pvz_agent.runtime")
    runtime_run = getattr(runtime, "run")
    result = runtime_run(profile, seconds_value, execute)
    if not isinstance(result, dict):
        raise TypeError("pvz_agent.runtime.run must return a dict")
    return result


def _progress_store(args: argparse.Namespace) -> ProgressStore:
    path = getattr(args, "progress", None)
    return ProgressStore(path) if path else ProgressStore()


def _comma_list(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _dispatch(args: argparse.Namespace) -> Any:
    command = args.command
    if command == "record":
        from .automation.replay import record
        return record(args.session, args.seconds, args.fps, args.shm_path)
    if command in ("replay", "benchmark"):
        from .automation.replay import replay
        return replay(args.session, args.profile, args.ref_empty, mode=args.mode,
                      fps=args.fps, sun=args.sun, deck=args.deck,
                      benchmark=command == "benchmark", repeat=getattr(args, "repeat", 1))
    if command == "run":
        return run(args.profile, args.seconds, args.execute)
    if command in ("profiles", "list-profiles"):
        from pvz_agent.engine.macros import list_profiles

        return list_profiles()
    if command in ("validate", "check-profile"):
        from pvz_agent.calibration import validate_profile

        return validate_profile(args.profile, frame_path=args.frame)
    if command == "crop":
        from pvz_agent.calibration import crop_patch

        return crop_patch(args.frame, args.output, rect=args.rect, cell=args.cell,
                          offset=args.offset, terrain=args.terrain, profile=args.profile)
    if command == "overlay":
        from pvz_agent.calibration import draw_overlay

        return draw_overlay(args.frame, args.output, terrain=args.terrain, profile=args.profile)
    if command == "probe":
        from pvz_agent.live import probe_bridge

        return probe_bridge(
            host=args.host,
            port=args.port,
            shm_path=args.shm,
            timeout=args.timeout,
        )
    if command == "grab":
        from pvz_agent.live import grab_frame

        return grab_frame(
            args.output,
            shm_path=args.shm,
            wait_seconds=args.wait_seconds,
            allow_stale=args.allow_stale,
            overwrite=args.overwrite,
            inspect=args.inspect,
        )
    if command == "pulse":
        from pvz_agent.live import pulse_button

        return pulse_button(
            args.button,
            hold_ms=args.hold_ms,
            after_ms=args.after_ms,
            execute=args.execute,
            host=args.host,
            port=args.port,
            timeout=args.timeout,
        )
    if command in ("trophies", "list-trophies"):
        return Scheduler(_progress_store(args)).list_trophies(
            tier=args.tier, status=args.status
        )
    if command == "status":
        return _progress_store(args).status()
    if command in ("next", "next-trophies"):
        return Scheduler(_progress_store(args)).next_tasks(limit=args.limit)
    if command == "complete":
        return Scheduler(_progress_store(args)).mark_complete(
            args.trophy, notes=args.notes
        )
    if command == "uncomplete":
        return Scheduler(_progress_store(args)).mark_incomplete(args.trophy)
    if command == "recommend":
        return Scheduler(_progress_store(args)).recommend(args.trophy)
    if command == "plan":
        return Scheduler(_progress_store(args)).plan()
    if command == "reset":
        if not args.yes:
            raise ValueError("reset requires --yes")
        return Scheduler(_progress_store(args)).reset()
    if command in ("cards", "card-strategy"):
        return generate_card_strategy(
            preset=args.preset,
            banned_plants=args.ban,
            banned_categories=args.ban_category,
            allowed_plants=args.allow,
            only_categories=args.only_category,
            required_plants=args.require,
            preferred_plants=args.prefer,
            seeds=_comma_list(args.seeds) if args.seeds is not None else None,
            max_slots=args.max_slots,
            sun_budget=args.sun_budget,
        ).to_dict()
    if command == "gamedata":
        from pvz_agent.gamedata import get_catalog

        cat = get_catalog(args.gamedata_dir)
        kind = args.gd_kind
        if kind == "summary":
            return cat.summary()
        if kind == "plant":
            return cat.get_plant(args.query).to_dict() if args.query else [p.to_dict() for p in cat.list_plants(standard_only=True)]
        if kind == "zombie":
            return cat.get_zombie(args.query).to_dict() if args.query else [z.to_dict() for z in cat.list_zombies()]
        if kind == "level":
            return cat.get_level(args.query).to_dict() if args.query else [lv.to_dict() for lv in cat.list_levels(category=args.category)]
        if kind == "deck":
            if not args.query:
                raise ValueError("gamedata deck requires a level key, e.g. '3-6' or 'cloudy-1'")
            return cat.analyze_level(
                args.query,
                max_slots=args.max_slots,
                unlocked_max_seed=args.unlocked_max_seed,
                banned_plants=tuple(args.ban),
            ).to_dict()
        if kind == "trophy":
            return cat.get_achievement(args.query).to_dict() if args.query else [a.to_dict() for a in cat.list_achievements()]
        if kind == "loc":
            if not args.query:
                raise ValueError("gamedata loc requires a search query or localization key")
            exact = cat.get_loc(args.query)
            if exact is not None:
                return {"key": args.query, **exact}
            return cat.search_loc(args.query, limit=args.limit)
        if kind == "layout":
            layouts = cat.ui_layouts()
            if args.query:
                areas = layouts.get("areas", {})
                if args.query in areas:
                    return areas[args.query]
                return layouts.get(args.query, {})
            return layouts.get("profile_comparison_1280x720", layouts)
        if kind == "route":
            from pvz_agent.gamedata.routes import build_level_plan, generate_campaign_routes

            if args.query:
                routes = generate_campaign_routes(args.gamedata_dir)
                q = args.query.strip().lower()
                if q in routes["campaigns"]:
                    return routes["campaigns"][q]
                return build_level_plan(
                    args.query,
                    campaign=args.category or "adventure",
                    max_slots=args.max_slots if args.max_slots != 8 else None,
                    catalog=cat,
                )
            return generate_campaign_routes(args.gamedata_dir)
        raise ValueError(f"unknown gamedata query kind: {kind!r}")
    raise ValueError(f"unknown command: {command!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pvz-ctl",
        description=(
            "Plants vs. Zombies: Replanted automation CLI "
            "(dry-run by default; pass --execute to opt in to control)."
        ),
    )
    parser.add_argument(
        "--progress",
        metavar="PATH",
        default=None,
        help="progress JSON path (default: $PVZ_PROGRESS_PATH or ~/.pvz_agent/progress.json)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from .automation.replay import add_commands
    add_commands(sub)

    def add_progress_option(target: argparse.ArgumentParser) -> None:
        # Also accepted after the subcommand without clobbering the global value.
        target.add_argument(
            "--progress",
            metavar="PATH",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )

    p_run = sub.add_parser(
        "run", help="run a macro profile through pvz_agent.runtime.run (dry-run unless --execute)"
    )
    p_run.add_argument("profile", help="calibration JSON path or macro name under PVZ_PROFILE_DIR")
    p_run.add_argument(
        "-s", "--seconds", type=float, default=30.0, help="time budget in seconds (default: 30)"
    )
    p_run.add_argument(
        "--execute",
        action="store_true",
        help="explicitly opt in to real controller input (default: dry-run)",
    )

    p_profiles = sub.add_parser(
        "profiles", aliases=["list-profiles"], help="list executable macro profiles"
    )

    p_validate = sub.add_parser(
        "validate",
        aliases=["check-profile"],
        help="validate a level profile JSON offline (optionally check against a 1280x720 BGR PNG)",
    )
    p_validate.add_argument("profile", help="path to level calibration JSON")
    p_validate.add_argument(
        "--frame",
        metavar="PNG",
        default=None,
        help="optional 1280x720 SDR BGR image to test anchor, UI markers, and cell patches",
    )

    p_crop = sub.add_parser("crop", help="crop an anchor, UI or cell template offline")
    p_overlay = sub.add_parser("overlay", help="preview HUD regions and the lawn grid offline")
    for target in (p_crop, p_overlay):
        target.add_argument("frame", help="1280x720 SDR BGR PNG")
        target.add_argument("output", help="new PNG path (never overwritten)")
        geometry = target.add_mutually_exclusive_group()
        geometry.add_argument(
            "--terrain", choices=("day", "night", "pool", "fog", "roof"),
            help="default grid for overlay or cell crop (default: day)",
        )
        geometry.add_argument("--profile", help="level JSON with geometry overrides; no anchor needed")
    area = p_crop.add_mutually_exclusive_group(required=True)
    area.add_argument("--rect", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                      help="anchor/UI rectangle from top left, minimum 3x3")
    area.add_argument("--cell", nargs=4, type=int, metavar=("ROW", "COL", "W", "H"),
                      help="patch around a one-based grid cell center, minimum 3x3")
    p_crop.add_argument("--offset", nargs=2, type=int, metavar=("DX", "DY"),
                        help="shift cell patch in pixels (default: 0 0)")

    p_probe = sub.add_parser(
        "probe",
        help="probe pvz-bridge TCP ping and SHM header status without failing if one side is down",
    )
    p_probe.add_argument(
        "--host",
        default=None,
        help="bridge TCP host (default: $PVZ_BRIDGE_HOST or 127.0.0.1)",
    )
    p_probe.add_argument(
        "--port",
        type=int,
        default=None,
        help="bridge TCP port (default: $PVZ_BRIDGE_PORT or 1718)",
    )
    p_probe.add_argument(
        "--shm",
        default=None,
        help="shared-memory path (default: $PVZ_BRIDGE_SHM_PATH or /tmp/pvz_ps5_frame.shm)",
    )
    p_probe.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="TCP probe timeout in seconds (default: 2.0)",
    )

    p_grab = sub.add_parser(
        "grab",
        help="grab a consistent 1280x720 SDR BGR frame from SHM and save as PNG",
    )
    p_grab.add_argument("output", help="output .png path (refuses overwrite unless --overwrite)")
    p_grab.add_argument(
        "--wait-seconds",
        type=float,
        default=2.0,
        help="seconds to wait for a fresh connected frame (default: 2.0)",
    )
    p_grab.add_argument(
        "--allow-stale",
        action="store_true",
        help="allow grabbing a disconnected, paused, or stale frame",
    )
    p_grab.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite output PNG if it already exists",
    )
    p_grab.add_argument(
        "--inspect",
        action="store_true",
        help="include screen/HUD inspection summary in the JSON output",
    )
    p_grab.add_argument(
        "--shm",
        default=None,
        help="shared-memory path (default: $PVZ_BRIDGE_SHM_PATH or /tmp/pvz_ps5_frame.shm)",
    )

    p_pulse = sub.add_parser(
        "pulse",
        help="send one atomic DualSense button pulse for timing calibration (dry-run unless --execute)",
    )
    p_pulse.add_argument(
        "button",
        help="DualSense button name (e.g. cross, circle, dpad_right, l1, r1, options)",
    )
    p_pulse.add_argument(
        "--hold-ms",
        type=int,
        default=35,
        help="button hold duration in ms (default: 35)",
    )
    p_pulse.add_argument(
        "--after-ms",
        type=int,
        default=80,
        help="post-release wait duration in ms (default: 80)",
    )
    p_pulse.add_argument(
        "--execute",
        action="store_true",
        help="explicitly send the pulse via TCP bridge (default: dry-run)",
    )
    p_pulse.add_argument(
        "--host",
        default=None,
        help="bridge TCP host (default: $PVZ_BRIDGE_HOST or 127.0.0.1)",
    )
    p_pulse.add_argument(
        "--port",
        type=int,
        default=None,
        help="bridge TCP port (default: $PVZ_BRIDGE_PORT or 1718)",
    )
    p_pulse.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="TCP timeout in seconds (default: 3.0)",
    )

    p_trophies = sub.add_parser(
        "trophies",
        aliases=["list-trophies"],
        help="list all 38 trophies with progress state",
    )
    p_trophies.add_argument(
        "--tier", type=str.upper, choices=["T0", "T1", "T2", "T3", "T4", "T5"], default=None
    )
    p_trophies.add_argument(
        "--status", choices=["completed", "available", "locked"], default=None
    )

    p_status = sub.add_parser("status", help="progress summary (per tier, percent, next available)")

    p_next = sub.add_parser(
        "next", aliases=["next-trophies"], help="trophies currently available to work on"
    )
    p_next.add_argument("--limit", type=int, default=None)

    p_complete = sub.add_parser("complete", help="mark a trophy completed and persist progress")
    p_complete.add_argument("trophy", help="trophy id or canonical name")
    p_complete.add_argument("--notes", default="")

    p_uncomplete = sub.add_parser("uncomplete", help="remove a trophy from completed progress")
    p_uncomplete.add_argument("trophy", help="trophy id or canonical name")

    p_recommend = sub.add_parser(
        "recommend", help="show profiles and card strategy for one trophy"
    )
    p_recommend.add_argument("trophy", help="trophy id or canonical name")

    p_plan = sub.add_parser("plan", help="full ordered trophy plan with current status")

    p_reset = sub.add_parser("reset", help="reset progress (requires --yes)")
    p_reset.add_argument("--yes", action="store_true")

    p_cards = sub.add_parser(
        "cards",
        aliases=["card-strategy"],
        help="generate a ban-constrained seed-slot card strategy",
    )
    p_cards.add_argument("--preset", choices=sorted(CARD_PRESETS), default=None)
    p_cards.add_argument("--ban", action="append", default=[], metavar="PLANT")
    p_cards.add_argument("--ban-category", action="append", default=[], metavar="CATEGORY")
    p_cards.add_argument("--allow", action="append", default=[], metavar="PLANT")
    p_cards.add_argument("--only-category", action="append", default=[], metavar="CATEGORY")
    p_cards.add_argument("--require", action="append", default=[], metavar="PLANT")
    p_cards.add_argument("--prefer", action="append", default=[], metavar="PLANT")
    p_cards.add_argument("--seeds", default=None, metavar="PLANT1,PLANT2,...")
    p_cards.add_argument("--max-slots", type=int, default=None)
    p_cards.add_argument("--sun-budget", type=int, default=None)

    p_gd = sub.add_parser(
        "gamedata",
        help="query extracted PvZ: Replanted PC game data (plants, zombies, levels, counter-decks, trophies, loc, layouts)",
    )
    p_gd.add_argument(
        "gd_kind",
        choices=["summary", "plant", "zombie", "level", "deck", "trophy", "loc", "layout", "route"],
        help="type of extracted game data to query",
    )
    p_gd.add_argument("query", nargs="?", default=None, help="id, name, level key (e.g. 3-6, cloudy-1), or search term")
    p_gd.add_argument("--category", default=None, help="filter levels by category (adventure, cloudy, minigame, limbo, puzzle, survival, coop, versus)")
    p_gd.add_argument("--max-slots", type=int, default=8, help="seed slot count for deck recommendation (default: 8)")
    p_gd.add_argument("--unlocked-max-seed", type=int, default=47, help="highest unlocked seedType for deck recommendation (default: 47)")
    p_gd.add_argument("--ban", action="append", default=[], metavar="PLANT", help="plant id to exclude from deck recommendation")
    p_gd.add_argument("--limit", type=int, default=20, help="max search results for loc query")
    p_gd.add_argument("--gamedata-dir", default=None, help="override extracted data/replanted directory")

    for target in (
        p_run,
        p_profiles,
        p_validate,
        p_crop,
        p_overlay,
        p_probe,
        p_grab,
        p_pulse,
        p_trophies,
        p_status,
        p_next,
        p_complete,
        p_uncomplete,
        p_recommend,
        p_plan,
        p_reset,
        p_cards,
        p_gd,
    ):
        add_progress_option(target)

    return parser


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = _dispatch(args)
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports JSON errors
        print(
            json.dumps(
                {"error": _error_text(exc), "type": type(exc).__name__},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
