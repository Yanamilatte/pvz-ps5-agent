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
    if command == "run":
        return run(args.profile, args.seconds, args.execute)
    if command in ("profiles", "list-profiles"):
        from pvz_agent.engine.macros import list_profiles

        return list_profiles()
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

    for target in (
        p_run,
        p_profiles,
        p_trophies,
        p_status,
        p_next,
        p_complete,
        p_uncomplete,
        p_recommend,
        p_plan,
        p_reset,
        p_cards,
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
