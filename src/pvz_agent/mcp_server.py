"""``pvz-mcp`` FastMCP server exposing macros, planner and progress tools.

Works with both mcp 1.x (``mcp.server.fastmcp.FastMCP``) and mcp 2.x
(``mcp.server.mcpserver.MCPServer``, where FastMCP was renamed).

``run(profile, seconds=30.0, execute=False)`` forwards to
``pvz_agent.runtime.run(profile, seconds, execute)`` with a lazy import and is
a dry run unless ``execute=True`` is explicitly requested.
"""

from __future__ import annotations

import os
from typing import Any

from pvz_agent.planner import (
    CARD_PRESETS,
    ProgressStore,
    Scheduler,
    generate_card_strategy as _generate_card_strategy,
)


def _load_server_class() -> Any:
    try:  # mcp < 2
        from mcp.server.fastmcp import FastMCP  # type: ignore

        return FastMCP
    except Exception:
        # mcp >= 2 renamed FastMCP to MCPServer.
        from mcp.server.mcpserver import MCPServer  # type: ignore

        return MCPServer


def _scheduler() -> Scheduler:
    override = os.environ.get("PVZ_PROGRESS_PATH")
    return Scheduler(ProgressStore(override) if override else ProgressStore())


def _forward_run(profile: str, seconds: float, execute: bool) -> dict:
    from pvz_agent.cli import run as cli_run

    return cli_run(profile, seconds, execute)


def run(profile: str, seconds: float = 30.0, execute: bool = False) -> dict:
    """Run a macro profile via pvz_agent.runtime.run; dry-run unless execute=True."""
    return _forward_run(profile, seconds, execute)


def list_profiles() -> list[dict]:
    """List executable T0/T1 macro profiles with their trophy mapping."""
    from pvz_agent.engine.macros import list_profiles as _list_profiles

    return _list_profiles()


def list_trophies(tier: str | None = None, status: str | None = None) -> list[dict]:
    """List all 38 trophies with completion state; filter by tier or status."""
    return _scheduler().list_trophies(tier=tier, status=status)


def trophy_status() -> dict:
    """Return progress summary: per-tier counts, percent and next trophies."""
    return _scheduler().status()


def next_trophies(limit: int = 10) -> list[dict]:
    """Return trophies whose dependencies are satisfied, in tier order."""
    return _scheduler().next_tasks(limit=limit)


def complete_trophy(trophy: str, notes: str = "") -> dict:
    """Mark a trophy completed and persist progress atomically."""
    return _scheduler().mark_complete(trophy, notes=notes)


def uncomplete_trophy(trophy: str) -> dict:
    """Remove a trophy from completed progress."""
    return _scheduler().mark_incomplete(trophy)


def recommend_trophy(trophy: str) -> dict:
    """Show prerequisites, macro profiles and card strategy for one trophy."""
    return _scheduler().recommend(trophy)


def reset_progress(confirm: bool = False) -> dict:
    """Reset all progress (requires confirm=True)."""
    if not confirm:
        raise ValueError("reset_progress requires confirm=True")
    return _scheduler().reset()


def card_strategy(
    preset: str | None = None,
    banned_plants: list[str] | None = None,
    banned_categories: list[str] | None = None,
    allowed_plants: list[str] | None = None,
    only_categories: list[str] | None = None,
    required_plants: list[str] | None = None,
    preferred_plants: list[str] | None = None,
    seeds: list[str] | None = None,
    max_slots: int | None = None,
    sun_budget: int | None = None,
) -> dict:
    """Generate a ban-aware, 1-based seed-slot card strategy (snake_case plants)."""
    return _generate_card_strategy(
        preset=preset,
        banned_plants=banned_plants or (),
        banned_categories=banned_categories or (),
        allowed_plants=allowed_plants or (),
        only_categories=only_categories or (),
        required_plants=required_plants or (),
        preferred_plants=preferred_plants or (),
        seeds=seeds,
        max_slots=max_slots,
        sun_budget=sun_budget,
    ).to_dict()


def generate_card_strategy(
    preset: str | None = None,
    banned_plants: list[str] | None = None,
    banned_categories: list[str] | None = None,
    allowed_plants: list[str] | None = None,
    only_categories: list[str] | None = None,
    required_plants: list[str] | None = None,
    preferred_plants: list[str] | None = None,
    seeds: list[str] | None = None,
    max_slots: int | None = None,
    sun_budget: int | None = None,
) -> dict:
    """Alias of ``card_strategy`` for planner-oriented callers."""
    return card_strategy(
        preset=preset,
        banned_plants=banned_plants,
        banned_categories=banned_categories,
        allowed_plants=allowed_plants,
        only_categories=only_categories,
        required_plants=required_plants,
        preferred_plants=preferred_plants,
        seeds=seeds,
        max_slots=max_slots,
        sun_budget=sun_budget,
    )


def get_progress() -> dict:
    """Alias of ``trophy_status``."""
    return trophy_status()


def mark_trophy_complete(trophy: str, notes: str = "") -> dict:
    """Alias of ``complete_trophy``."""
    return complete_trophy(trophy, notes=notes)


def list_card_presets() -> dict:
    """List level/trophy card presets and their notes."""
    return {
        name: {
            "notes": constraints.notes,
            "banned_plants": list(constraints.banned_plants),
            "banned_categories": list(constraints.banned_categories),
            "allowed_plants": list(constraints.allowed_plants),
            "only_categories": list(constraints.only_categories),
            "required_plants": list(constraints.required_plants),
            "preferred_plants": list(constraints.preferred_plants),
        }
        for name, constraints in sorted(CARD_PRESETS.items())
    }


def create_server() -> Any:
    """Create the FastMCP/MCPServer instance with all tools registered."""
    server_class = _load_server_class()
    server = server_class("pvz-mcp")
    for tool in (
        run,
        list_profiles,
        list_trophies,
        trophy_status,
        next_trophies,
        complete_trophy,
        mark_trophy_complete,
        uncomplete_trophy,
        recommend_trophy,
        reset_progress,
        get_progress,
        card_strategy,
        generate_card_strategy,
        list_card_presets,
    ):
        server.tool()(tool)
    return server


mcp = create_server()


def main() -> None:
    """Run the MCP server over stdio (``pvz-mcp`` console entry point)."""
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
