"""Executable T0/T1 macros for *Plants vs. Zombies: Replanted*.

Design
------
* Every macro receives a :class:`MacroContext` carrying a ``sense`` callable
  (returning :class:`WorldState`, a dict or any duck-typed object with the
  same fields) and a controller.  Controller input goes exclusively through
  ``GridServo`` (``move_to`` / ``select_slot`` / ``plant`` / ``shovel`` /
  ``press`` / ``sweep``) or the ``TcpClient`` passed by the runtime.
* ``execute=False`` is a strict dry-run: no method is ever called on the
  controller or servo; only the planned action log is produced.
* Coordinates are 1-based ``(row, col)``; all plant names are snake_case.
* ``run_profile`` (alias ``run_macro``) builds a ``GridServo`` lazily from
  ``pvz_agent.control.grid_servo`` when ``execute=True`` and returns a plain
  JSON-serialisable ``dict`` suitable for ``pvz_agent.runtime.run``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any

from pvz_agent.planner.cards import (
    EXPLOSIVE_PLANTS,
    MUSHROOM_PLANTS,
    PLANTS,
    is_plant_allowed,
    normalize_plant_name,
)
from pvz_agent.planner.trophies import resolve_trophy_id

# ---------------------------------------------------------------------------
# Observation model
# ---------------------------------------------------------------------------

LEVEL_SCREENS = frozenset({"level", "adventure", "gameplay", "game", "playing"})
MENU_SCREENS = frozenset({"pause", "retro_glasses", "options", "menu"})
TREE_SCREENS = frozenset({"tree_of_wisdom", "tree"})
ZEN_SCREENS = frozenset({"zen_garden", "zen"})


def _norm(value: Any) -> str:
    """Best-effort snake_case normalization for names from vision/OCR."""
    if value is None:
        return ""
    try:
        return normalize_plant_name(str(value))
    except ValueError:
        return str(value).strip().lower()


@dataclass(frozen=True)
class Zombie:
    row: int
    col: float
    kind: str = "normal"
    hp: float | None = None
    flagged: bool = False


@dataclass(frozen=True)
class PlantedPlant:
    row: int
    col: int
    plant: str
    sleeping: bool = False


@dataclass(frozen=True)
class GardenPlant:
    index: int  # 1-based garden slot
    plant: str
    needs: tuple[str, ...] = ()
    duplicate: bool = False
    value: int = 0


@dataclass
class WorldState:
    """Structured observation consumed by the macros.

    Only fields relevant to the active macro need to be populated.  ``screen``
    should be ``"unknown"`` (default) when vision cannot recognize the screen;
    macros never assume an unknown screen is an active lawn.
    """

    screen: str = "unknown"
    sun: int | None = None
    coins: int | None = None
    level: str | None = None
    zombies: tuple[Zombie, ...] = ()
    seeds: tuple[str, ...] = ()  # slot i+1 holds seeds[i]
    ready_slots: tuple[int, ...] = ()  # 1-based; empty means "all ready"
    plants: tuple[PlantedPlant, ...] = ()
    coins_collected: int = 0
    coins_on_lawn: int = 0
    sun_collected: int = 0
    level_cleared: bool | None = None
    mowers_used: int = 0
    unlocked_trophies: tuple[str, ...] = ()
    menu_selection: str | None = None
    retro_flags: Mapping[str, bool] = field(default_factory=dict)
    tree_height: float | None = None
    tree_food: int | None = None
    garden: tuple[GardenPlant, ...] = ()
    garden_selection: int | None = None
    inventory: Mapping[str, int] = field(default_factory=dict)
    sweep_targets: tuple[tuple[int, int], ...] = ()
    raw: Any = None


def _coerce_zombie(item: Any) -> Zombie | None:
    if isinstance(item, Zombie):
        return item
    if isinstance(item, Mapping):
        try:
            return Zombie(
                row=int(item["row"]),
                col=float(item["col"]),
                kind=str(item.get("kind", "normal")),
                hp=item.get("hp"),
                flagged=bool(item.get("flagged", False)),
            )
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        try:
            return Zombie(
                row=int(item[0]),
                col=float(item[1]),
                kind=str(item[2]) if len(item) > 2 else "normal",
            )
        except (TypeError, ValueError):
            return None
    return None


def _coerce_plant(item: Any) -> PlantedPlant | None:
    if isinstance(item, PlantedPlant):
        return item
    if isinstance(item, Mapping):
        try:
            return PlantedPlant(
                row=int(item["row"]),
                col=int(item["col"]),
                plant=_norm(item.get("plant", "")),
                sleeping=bool(item.get("sleeping", False)),
            )
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(item, (tuple, list)) and len(item) >= 3:
        try:
            return PlantedPlant(
                row=int(item[0]),
                col=int(item[1]),
                plant=_norm(item[2]),
                sleeping=bool(item[3]) if len(item) > 3 else False,
            )
        except (TypeError, ValueError):
            return None
    return None


def _coerce_garden(item: Any) -> GardenPlant | None:
    if isinstance(item, GardenPlant):
        return item
    if isinstance(item, Mapping):
        try:
            needs = item.get("needs", ())
            if isinstance(needs, str):
                needs = (needs,)
            return GardenPlant(
                index=int(item["index"]),
                plant=_norm(item.get("plant", "")),
                needs=tuple(_norm(n) for n in needs),
                duplicate=bool(item.get("duplicate", False)),
                value=int(item.get("value", 0)),
            )
        except (KeyError, TypeError, ValueError):
            return None
    return None


_STATE_FIELDS = (
    "screen",
    "sun",
    "coins",
    "level",
    "zombies",
    "seeds",
    "ready_slots",
    "plants",
    "coins_collected",
    "coins_on_lawn",
    "sun_collected",
    "level_cleared",
    "mowers_used",
    "unlocked_trophies",
    "menu_selection",
    "retro_flags",
    "tree_height",
    "tree_food",
    "garden",
    "garden_selection",
    "inventory",
    "sweep_targets",
)


def coerce_state(value: Any) -> WorldState | None:
    """Convert a dict / duck-typed observation into :class:`WorldState`."""
    if value is None:
        return None
    if isinstance(value, WorldState):
        return value
    if isinstance(value, Mapping):
        data = {key: value[key] for key in _STATE_FIELDS if key in value}
        data["raw"] = value
        if "trophies" in value and "unlocked_trophies" not in data:
            data["unlocked_trophies"] = value["trophies"]
        if "garden_plants" in value and "garden" not in data:
            data["garden"] = value["garden_plants"]
    else:
        data = {}
        for key in _STATE_FIELDS:
            if hasattr(value, key):
                data[key] = getattr(value, key)
        if not data and hasattr(value, "to_dict"):
            return coerce_state(value.to_dict())
        data["raw"] = value

    zombies = tuple(
        z for z in (_coerce_zombie(item) for item in (data.get("zombies") or ())) if z is not None
    )
    plants = tuple(
        p for p in (_coerce_plant(item) for item in (data.get("plants") or ())) if p is not None
    )
    garden = tuple(
        g for g in (_coerce_garden(item) for item in (data.get("garden") or ())) if g is not None
    )
    seeds_raw = data.get("seeds") or ()
    seeds = tuple(_norm(name) for name in seeds_raw)
    ready_raw = data.get("ready_slots") or ()
    try:
        ready = tuple(int(x) for x in ready_raw)
    except (TypeError, ValueError):
        ready = ()
    trophies_raw = data.get("unlocked_trophies") or ()
    if isinstance(trophies_raw, str):
        trophies_raw = (trophies_raw,)
    trophies = tuple(str(t) for t in trophies_raw)
    screen = str(data.get("screen", "unknown") or "unknown").strip().lower()
    return WorldState(
        screen=screen,
        sun=_opt_int(data.get("sun")),
        coins=_opt_int(data.get("coins")),
        level=str(data["level"]) if data.get("level") is not None else None,
        zombies=zombies,
        seeds=seeds,
        ready_slots=ready,
        plants=plants,
        coins_collected=int(data.get("coins_collected") or 0),
        coins_on_lawn=int(data.get("coins_on_lawn") or 0),
        sun_collected=int(data.get("sun_collected") or 0),
        level_cleared=(
            bool(data["level_cleared"]) if data.get("level_cleared") is not None else None
        ),
        mowers_used=int(data.get("mowers_used") or 0),
        unlocked_trophies=trophies,
        menu_selection=(
            str(data["menu_selection"]) if data.get("menu_selection") is not None else None
        ),
        retro_flags=dict(data.get("retro_flags") or {}),
        tree_height=_opt_float(data.get("tree_height")),
        tree_food=_opt_int(data.get("tree_food")),
        garden=garden,
        garden_selection=_opt_int(data.get("garden_selection")),
        inventory=dict(data.get("inventory") or {}),
        sweep_targets=tuple(
            (int(item[0]), int(item[1]))
            for item in (data.get("sweep_targets") or ())
            if isinstance(item, (tuple, list)) and len(item) >= 2
        ),
        raw=value,
    )


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------

DEFAULT_SWEEP_PATTERN: tuple[tuple[int, int], ...] = (
    (24000, -16000),
    (0, -24000),
    (-24000, -16000),
    (-24000, 0),
    (24000, 0),
    (-24000, 16000),
    (0, 24000),
    (24000, 16000),
    (0, 0),
)


@dataclass
class MacroContext:
    """Execution context shared by all macros."""

    execute: bool = False
    servo: Any = None
    client: Any = None
    sense: Callable[[], Any] | None = None
    deadline: float | None = None
    clock: Callable[[], float] = monotonic
    sleep_fn: Callable[[float], None] = sleep
    rows: int = 5
    slots: int = 10
    params: Mapping[str, Any] = field(default_factory=dict)
    max_action_log: int = 200
    actions: list[dict] = field(default_factory=list, repr=False)
    steps: int = 0
    action_count: int = 0

    # -- time -----------------------------------------------------------
    def now(self) -> float:
        return float(self.clock())

    def remaining(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - self.now())

    def expired(self) -> bool:
        return self.deadline is not None and self.now() >= self.deadline

    def wait(self, seconds: float) -> None:
        if not self.execute:
            return
        delay = max(0.0, float(seconds))
        remaining = self.remaining()
        if remaining is not None:
            delay = min(delay, remaining)
        if delay > 0:
            self.sleep_fn(delay)

    # -- sensing --------------------------------------------------------
    def observe(self) -> WorldState | None:
        if self.sense is None:
            return None
        self.steps += 1
        return coerce_state(self.sense())

    # -- actuation ------------------------------------------------------
    def _record(self, action: str, **detail: Any) -> None:
        self.action_count += 1
        if len(self.actions) < self.max_action_log:
            self.actions.append({"action": action, **detail})

    def _require_servo(self) -> Any:
        if self.servo is None:
            raise RuntimeError("execute=True requires a GridServo/controller")
        return self.servo

    def press(self, button: str) -> bool:
        self._record("press", button=button)
        if not self.execute:
            return False
        self._require_servo().press(button)
        return True

    def press_many(self, buttons: Sequence[str]) -> bool:
        for button in buttons:
            self.press(button)
        return self.execute

    def move_to(self, row: int, col: int) -> Any:
        self._record("move_to", row=row, col=col)
        if not self.execute:
            return None
        return self._require_servo().move_to(row, col)

    def select_slot(self, slot: int) -> Any:
        self._record("select_slot", slot=slot)
        if not self.execute:
            return None
        return self._require_servo().select_slot(slot)

    def plant(self, slot: int, row: int, col: int) -> bool:
        self._record("plant", slot=slot, row=row, col=col)
        if not self.execute:
            return False
        self._require_servo().plant(slot, row, col)
        return True

    def shovel(self, row: int, col: int) -> bool:
        self._record("shovel", row=row, col=col)
        if not self.execute:
            return False
        self._require_servo().shovel(row, col)
        return True

    def sweep(self, x: int, y: int, duration_ms: int = 120) -> bool:
        self._record("sweep", x=x, y=y, duration_ms=duration_ms)
        if not self.execute:
            return False
        self._require_servo().sweep(x, y, duration_ms)
        return True

    # -- result ---------------------------------------------------------
    def result(self, status: str, **extra: Any) -> dict:
        payload = {
            "status": status,
            "execute": self.execute,
            "steps": self.steps,
            "action_count": self.action_count,
            "actions": [dict(a) for a in self.actions],
        }
        payload.update(extra)
        return payload


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _screen(state: WorldState) -> str:
    return (state.screen or "unknown").strip().lower()


def _trophy_unlocked(state: WorldState, trophy: str) -> bool:
    wanted = resolve_trophy_id(trophy)
    for item in state.unlocked_trophies:
        try:
            if resolve_trophy_id(item) == wanted:
                return True
        except KeyError:
            if _norm(item) == wanted:
                return True
    return False


def _seed_slot(state: WorldState, plant: str, *, require_ready: bool = True) -> int | None:
    wanted = _norm(plant)
    for index, name in enumerate(state.seeds, start=1):
        if _norm(name) != wanted:
            continue
        if require_ready and state.ready_slots and index not in state.ready_slots:
            continue
        return index
    return None


def _has_any_seed(state: WorldState, plants: Sequence[str] | frozenset[str]) -> bool:
    return any(_seed_slot(state, name) is not None for name in plants)


def _find_plant(state: WorldState, plant: str) -> PlantedPlant | None:
    wanted = _norm(plant)
    for item in state.plants:
        if _norm(item.plant) == wanted:
            return item
    return None


def _planted_at(state: WorldState, row: int, col: int) -> PlantedPlant | None:
    for item in state.plants:
        if item.row == row and item.col == col:
            return item
    return None


def _affordable(state: WorldState, plant: str) -> bool:
    if state.sun is None:
        return True
    return state.sun >= PLANTS[_norm(plant)].cost


def _first_empty(
    state: WorldState,
    ctx: MacroContext,
    cols: Sequence[int],
    rows: Sequence[int] | None = None,
) -> tuple[int, int] | None:
    occupied = {(p.row, p.col) for p in state.plants}
    row_range = rows if rows is not None else range(1, ctx.rows + 1)
    for col in cols:
        for row in row_range:
            if not 1 <= row <= ctx.rows:
                continue
            if (row, col) not in occupied:
                return (row, col)
    return None


def _sweep_pattern(ctx: MacroContext, state: WorldState | None = None) -> tuple[tuple[int, int], ...]:
    if state is not None and state.sweep_targets:
        return state.sweep_targets
    custom = ctx.params.get("sweep_pattern")
    if custom:
        pattern: list[tuple[int, int]] = []
        for item in custom:
            if isinstance(item, Mapping):
                pattern.append((int(item["x"]), int(item["y"])))
            elif len(item) >= 2:
                pattern.append((int(item[0]), int(item[1])))
        if pattern:
            return tuple(pattern)
    return DEFAULT_SWEEP_PATTERN


def _sweep_step(ctx: MacroContext, state: WorldState | None, index: int) -> tuple[int, int]:
    pattern = _sweep_pattern(ctx, state)
    x, y = pattern[index % len(pattern)]
    duration = int(ctx.params.get("sweep_duration_ms", 120))
    ctx.sweep(x, y, duration)
    return x, y


def _poll_interval(ctx: MacroContext) -> float:
    return float(ctx.params.get("poll_interval", 0.05))


def _max_iterations(ctx: MacroContext) -> int:
    return max(1, int(ctx.params.get("max_iterations", 2000)))


def _mine_col(zombie_col: float) -> int:
    return max(1, min(8, int(math.floor(zombie_col)) - 2))


# ---------------------------------------------------------------------------
# T0: pause-menu retro glasses easter eggs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EasterEggSpec:
    key: str
    option: str
    aliases: tuple[str, ...]
    trophy: str
    label: str
    fallback_buttons: tuple[str, ...]


EASTER_EGGS: dict[str, EasterEggSpec] = {
    "mustache": EasterEggSpec(
        key="mustache",
        option="mustache",
        aliases=("mustache", "mustache_mode", "ask_me_about_mustache_mode"),
        trophy="ask_me_about_mustache_mode",
        label="Mustache Mode",
        fallback_buttons=("dpad_down", "cross"),
    ),
    "retro_zombies": EasterEggSpec(
        key="retro_zombies",
        option="retro_zombies",
        aliases=("retro_zombies", "retro_zombie", "retro_zombie_skin", "life_half_empty"),
        trophy="life_half_empty",
        label="Retro Zombie skin",
        fallback_buttons=("dpad_down", "dpad_down", "cross"),
    ),
    "crab_head": EasterEggSpec(
        key="crab_head",
        option="crab_head",
        aliases=("crab_head", "crab_head_zombie", "crab_head_zombies", "life_half_full"),
        trophy="life_half_full",
        label="Crab Head Zombie skin",
        fallback_buttons=("dpad_down", "dpad_down", "dpad_down", "cross"),
    ),
}


def _egg_enabled(state: WorldState, key: str) -> bool:
    spec = EASTER_EGGS[key]
    aliases = {_norm(a) for a in spec.aliases}
    for flag_key, value in state.retro_flags.items():
        if _norm(flag_key) in aliases and bool(value):
            return True
    return _trophy_unlocked(state, spec.trophy)


def _egg_selection_matches(selection: str | None, key: str) -> bool:
    if selection is None:
        return False
    spec = EASTER_EGGS[key]
    return _norm(selection) in {_norm(a) for a in spec.aliases}


def macro_easter_egg(ctx: MacroContext) -> dict:
    """Toggle one or more retro-glasses easter eggs from the pause menu."""
    raw_targets = ctx.params.get("targets", ("mustache", "retro_zombies", "crab_head"))
    if isinstance(raw_targets, str):
        raw_targets = (raw_targets,)
    targets: list[str] = []
    for item in raw_targets:
        key = _norm(item)
        if key not in EASTER_EGGS:
            raise ValueError(f"unknown easter egg target: {item!r}")
        if key not in targets:
            targets.append(key)

    confirm_polls = max(1, int(ctx.params.get("confirm_polls", 2)))
    max_menu_items = max(1, int(ctx.params.get("max_menu_items", 16)))
    keep_menu_open = bool(ctx.params.get("keep_menu_open", False))
    opened_menu = False
    toggled_any = False
    pressed_for = {key: 0 for key in targets}
    nav_attempts = {key: 0 for key in targets}

    for _ in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback", targets=targets)
        pending = [key for key in targets if not _egg_enabled(state, key)]
        if not pending:
            status = "completed" if (toggled_any or opened_menu) else "already_done"
            if (
                ctx.execute
                and opened_menu
                and not keep_menu_open
                and _screen(state) in MENU_SCREENS
            ):
                ctx.press("options")
            return ctx.result(
                status,
                targets=targets,
                enabled=[key for key in targets if _egg_enabled(state, key)],
            )

        screen = _screen(state)
        is_menu = screen in MENU_SCREENS or state.menu_selection is not None or bool(state.retro_flags)
        if not is_menu:
            if screen not in LEVEL_SCREENS:
                return ctx.result("wrong_screen", screen=state.screen, targets=targets)
            ctx.press("options")
            opened_menu = True
            if not ctx.execute:
                return ctx.result("dry_run", targets=targets, pending=pending)
            ctx.wait(_poll_interval(ctx))
            continue

        target = pending[0]
        spec = EASTER_EGGS[target]

        if pressed_for[target] > 0:
            if pressed_for[target] >= confirm_polls:
                return ctx.result(
                    "failed",
                    reason="toggle_not_confirmed",
                    target=target,
                    targets=targets,
                )
            pressed_for[target] += 1
            if not ctx.execute:
                return ctx.result("dry_run", targets=targets, pending=pending)
            if ctx.expired():
                break
            ctx.wait(_poll_interval(ctx))
            continue

        if state.menu_selection is not None:
            if _egg_selection_matches(state.menu_selection, target):
                ctx.press("cross")
                pressed_for[target] = 1
                toggled_any = True
            else:
                if nav_attempts[target] >= max_menu_items:
                    return ctx.result(
                        "failed",
                        reason="menu_option_not_found",
                        target=target,
                        targets=targets,
                    )
                ctx.press("dpad_down")
                nav_attempts[target] += 1
        else:
            ctx.press_many(spec.fallback_buttons)
            pressed_for[target] = 1
            toggled_any = True

        if not ctx.execute:
            return ctx.result("dry_run", targets=targets, pending=pending)
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result("timeout", targets=targets)


# ---------------------------------------------------------------------------
# T1: single-level 1-1 strategies
# ---------------------------------------------------------------------------


def macro_spudow(ctx: MacroContext) -> dict:
    """SPUDOW!: plant a Potato Mine in front of the first zombie in 1-1."""
    row = int(ctx.params.get("row", 3))
    saw_zombie = False
    mine_seen = False
    mine_cell: tuple[int, int] | None = None

    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if _trophy_unlocked(state, "spudow") or state.level_cleared is True:
            return ctx.result(
                "completed",
                zombie_seen=saw_zombie,
                potato_mine=list(mine_cell) if mine_cell else None,
            )
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        zombies = [z for z in state.zombies if 1 <= z.row <= ctx.rows]
        if zombies:
            saw_zombie = True
        mine = _find_plant(state, "potato_mine")
        if mine is not None:
            mine_seen = True
        if saw_zombie and not zombies and (
            state.level_cleared is True or (mine_seen and mine is None)
        ):
            return ctx.result(
                "completed",
                zombie_seen=True,
                potato_mine=list(mine_cell) if mine_cell else None,
                reason="first_zombie_cleared",
            )

        if zombies and mine is None:
            slot = _seed_slot(state, "potato_mine")
            if slot is None:
                return ctx.result(
                    "missing_seed",
                    plant="potato_mine",
                    seeds=list(state.seeds),
                )
            if not _affordable(state, "potato_mine"):
                _sweep_step(ctx, state, iteration)
            else:
                target = min(zombies, key=lambda z: z.col)
                col = _mine_col(target.col)
                ctx.plant(slot, row, col)
                mine_cell = (row, col)

        if not ctx.execute:
            return ctx.result(
                "dry_run",
                zombie_seen=saw_zombie,
                planned_plant="potato_mine" if mine_cell else None,
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result(
        "timeout",
        zombie_seen=saw_zombie,
        potato_mine=list(mine_cell) if mine_cell else None,
    )


def macro_last_mown_standing(ctx: MacroContext) -> dict:
    """Last Mown Standing: plant nothing and let the mower kill the last zombie."""
    saw_zombie = False
    for _ in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if _trophy_unlocked(state, "last_mown_standing"):
            return ctx.result("completed", mowers_used=state.mowers_used)
        if state.level_cleared is True:
            if state.mowers_used >= 1:
                return ctx.result("completed", mowers_used=state.mowers_used)
            return ctx.result("failed", reason="mower_not_used", mowers_used=state.mowers_used)
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)
        if state.zombies:
            saw_zombie = True
        if not ctx.execute:
            return ctx.result(
                "dry_run",
                strategy="hold_fire_until_mower",
                zombie_seen=saw_zombie,
                zombies=len(state.zombies),
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))
    return ctx.result("timeout", zombie_seen=saw_zombie, mowers_used=0)


def _best_cluster_cell(
    state: WorldState,
    ctx: MacroContext,
    zombies: Sequence[Zombie],
    radius: int = 1,
) -> tuple[tuple[int, int], int] | None:
    if not zombies:
        return None
    occupied = {(p.row, p.col) for p in state.plants}
    centroid_row = sum(z.row for z in zombies) / len(zombies)
    centroid_col = sum(z.col for z in zombies) / len(zombies)
    best: tuple[int, int] | None = None
    best_key: tuple[int, float, int, int] | None = None
    for row in range(1, ctx.rows + 1):
        for col in range(1, 10):
            if (row, col) in occupied:
                continue
            count = sum(
                1
                for z in zombies
                if abs(z.row - row) <= radius and abs(z.col - col) <= radius
            )
            if count == 0:
                continue
            distance = (row - centroid_row) ** 2 + (col - centroid_col) ** 2
            key = (-count, distance, row, col)
            if best_key is None or key < best_key:
                best_key = key
                best = (row, col)
    if best is None:
        return None
    assert best_key is not None
    return best, -best_key[0]


def _plan_explosive(
    state: WorldState,
    ctx: MacroContext,
    zombies: Sequence[Zombie],
    slots: Mapping[str, int],
) -> tuple[str, int, int, int] | None:
    """Return ``(plant, slot, row, col)`` for the best explosive response."""
    occupied = {(p.row, p.col) for p in state.plants}
    cluster = _best_cluster_cell(state, ctx, zombies, radius=1)

    # Cherry Bomb: best against a 3x3 cluster of 2+ zombies.
    if "cherry_bomb" in slots and cluster is not None and cluster[1] >= 2:
        (row, col), _ = cluster
        return ("cherry_bomb", slots["cherry_bomb"], row, col)

    # Jalapeno: best when 2+ zombies share a row.
    row_counts: dict[int, int] = {}
    for z in zombies:
        if 1 <= z.row <= ctx.rows:
            row_counts[z.row] = row_counts.get(z.row, 0) + 1
    if "jalapeno" in slots and row_counts:
        best_row, best_count = max(row_counts.items(), key=lambda kv: (kv[1], -kv[0]))
        if best_count >= 2:
            for col in (8, 7, 6, 5, 4, 3, 2, 1, 9):
                if (best_row, col) not in occupied:
                    return ("jalapeno", slots["jalapeno"], best_row, col)

    # Potato Mine: cheap single-target trap in front of the lead zombie.
    if "potato_mine" in slots:
        for target in sorted(zombies, key=lambda z: z.col):
            if not 1 <= target.row <= ctx.rows:
                continue
            start = _mine_col(target.col)
            for col in range(start, 0, -1):
                if (target.row, col) not in occupied:
                    return ("potato_mine", slots["potato_mine"], target.row, col)

    # Cherry Bomb on any single zombie if nothing cheaper is available.
    if "cherry_bomb" in slots and cluster is not None:
        (row, col), _ = cluster
        return ("cherry_bomb", slots["cherry_bomb"], row, col)

    # Jalapeno on the row of the lead zombie.
    if "jalapeno" in slots:
        target = min(zombies, key=lambda z: z.col)
        for col in (8, 7, 6, 5, 4, 3, 2, 1, 9):
            if (target.row, col) not in occupied:
                return ("jalapeno", slots["jalapeno"], target.row, col)

    # Doom-shroom as a last resort (3x3 cluster).
    if "doom_shroom" in slots and cluster is not None:
        (row, col), _ = cluster
        return ("doom_shroom", slots["doom_shroom"], row, col)
    return None


def macro_pyromaniac(ctx: MacroContext) -> dict:
    """Pyromaniac: clear 1-1 using only explosive plants."""
    planted: list[dict] = []
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if _trophy_unlocked(state, "pyromaniac") or state.level_cleared is True:
            return ctx.result("completed", plants_planted=planted)
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        zombies = [z for z in state.zombies if 1 <= z.row <= ctx.rows]
        if zombies:
            slots: dict[str, int] = {}
            for name in ("cherry_bomb", "jalapeno", "potato_mine", "doom_shroom"):
                slot = _seed_slot(state, name)
                if slot is not None and _affordable(state, name):
                    slots[name] = slot
            if not slots:
                if not _has_any_seed(state, EXPLOSIVE_PLANTS):
                    return ctx.result(
                        "missing_seed",
                        plants=sorted(EXPLOSIVE_PLANTS),
                        seeds=list(state.seeds),
                    )
                _sweep_step(ctx, state, iteration)
            else:
                plan = _plan_explosive(state, ctx, zombies, slots)
                if plan is None:
                    _sweep_step(ctx, state, iteration)
                else:
                    plant_name, slot, row, col = plan
                    if not is_plant_allowed(
                        plant_name,
                        only_categories=("explosive",),
                    ):
                        raise AssertionError(f"non-explosive plant selected: {plant_name}")
                    ctx.plant(slot, row, col)
                    planted.append(
                        {"plant": plant_name, "slot": slot, "row": row, "col": col}
                    )
        else:
            _sweep_step(ctx, state, iteration)

        if not ctx.execute:
            return ctx.result("dry_run", plants_planted=planted)
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result("timeout", plants_planted=planted)


_MUSHROOM_PREFERENCE = (
    "sun_shroom",
    "puff_shroom",
    "fume_shroom",
    "scaredy_shroom",
    "ice_shroom",
    "gloom_shroom",
    "doom_shroom",
    "hypno_shroom",
    "magnet_shroom",
    "sea_shroom",
)


def macro_good_morning(ctx: MacroContext) -> dict:
    """Good Morning: clear a day level using only mushrooms + Coffee Bean."""
    planted: list[dict] = []
    allowed = tuple(sorted(MUSHROOM_PLANTS))
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if _trophy_unlocked(state, "good_morning") or state.level_cleared is True:
            return ctx.result("completed", plants_planted=planted)
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        sleeping = [
            p
            for p in state.plants
            if p.sleeping and _norm(p.plant) != "coffee_bean"
        ]
        if sleeping:
            target = sleeping[0]
            slot = _seed_slot(state, "coffee_bean")
            if slot is None:
                return ctx.result(
                    "missing_seed",
                    plant="coffee_bean",
                    seeds=list(state.seeds),
                )
            if not _affordable(state, "coffee_bean"):
                _sweep_step(ctx, state, iteration)
            else:
                ctx.plant(slot, target.row, target.col)
                planted.append(
                    {
                        "plant": "coffee_bean",
                        "slot": slot,
                        "row": target.row,
                        "col": target.col,
                    }
                )
        else:
            choice: tuple[str, int] | None = None
            for name in _MUSHROOM_PREFERENCE:
                if name not in MUSHROOM_PLANTS:
                    continue
                slot = _seed_slot(state, name)
                if slot is not None and _affordable(state, name):
                    choice = (name, slot)
                    break
            if choice is None:
                if not _has_any_seed(state, MUSHROOM_PLANTS):
                    return ctx.result(
                        "missing_seed",
                        plants=sorted(MUSHROOM_PLANTS),
                        seeds=list(state.seeds),
                    )
                _sweep_step(ctx, state, iteration)
            else:
                name, slot = choice
                cols = (1, 2, 3) if name == "sun_shroom" else (4, 5, 6, 7, 8, 9)
                cell = _first_empty(state, ctx, cols) or _first_empty(
                    state, ctx, (1, 2, 3, 4, 5, 6, 7, 8, 9)
                )
                if cell is None:
                    _sweep_step(ctx, state, iteration)
                else:
                    if not is_plant_allowed(name, allowed_plants=allowed):
                        raise AssertionError(f"non-mushroom plant selected: {name}")
                    ctx.plant(slot, cell[0], cell[1])
                    planted.append(
                        {"plant": name, "slot": slot, "row": cell[0], "col": cell[1]}
                    )

        if not ctx.execute:
            return ctx.result("dry_run", plants_planted=planted)
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result("timeout", plants_planted=planted)


def macro_standard_level(ctx: MacroContext) -> dict:
    """Generic 1-1-style single level: sunflowers, shooters and sun sweeps."""
    row = int(ctx.params.get("row", 3))
    planted: list[dict] = []
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if state.level_cleared is True or _trophy_unlocked(state, "home_lawn_security"):
            return ctx.result("completed", plants_planted=planted)
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        plan: tuple[str, int, int, int] | None = None
        threatened = [z for z in state.zombies if z.row == row and z.col <= 4.5]
        if threatened:
            for name in ("snow_pea", "repeater", "peashooter", "fume_shroom", "puff_shroom"):
                slot = _seed_slot(state, name)
                if slot is None or not _affordable(state, name):
                    continue
                cell = _first_empty(state, ctx, (4, 3, 2, 1), rows=(row,))
                if cell is not None:
                    plan = (name, slot, cell[0], cell[1])
                    break
        if plan is None:
            for name, cols in (
                ("sunflower", (1, 2)),
                ("sun_shroom", (1, 2)),
                ("peashooter", (3, 4, 5)),
                ("snow_pea", (3, 4, 5)),
                ("repeater", (3, 4, 5)),
            ):
                slot = _seed_slot(state, name)
                if slot is None or not _affordable(state, name):
                    continue
                cell = _first_empty(state, ctx, cols)
                if cell is not None:
                    plan = (name, slot, cell[0], cell[1])
                    break
        if plan is not None:
            name, slot, r, c = plan
            ctx.plant(slot, r, c)
            planted.append({"plant": name, "slot": slot, "row": r, "col": c})
        else:
            _sweep_step(ctx, state, iteration)

        if not ctx.execute:
            return ctx.result("dry_run", plants_planted=planted)
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result("timeout", plants_planted=planted)


def macro_single_level(ctx: MacroContext) -> dict:
    """Dispatch ``t1_single_level`` via ``params['strategy']``."""
    strategy = _norm(ctx.params.get("strategy", "spudow"))
    handlers = {
        "spudow": macro_spudow,
        "last_mown_standing": macro_last_mown_standing,
        "pyromaniac": macro_pyromaniac,
        "good_morning": macro_good_morning,
        "standard": macro_standard_level,
    }
    if strategy not in handlers:
        raise ValueError(
            f"unknown single-level strategy: {strategy!r} "
            f"(available: {', '.join(sorted(handlers))})"
        )
    return handlers[strategy](ctx)


# ---------------------------------------------------------------------------
# T1: money farming, sun hoarding, Tree of Wisdom and Zen Garden idle
# ---------------------------------------------------------------------------


def macro_penny_pincher(ctx: MacroContext) -> dict:
    """Penny Pincher: collect 30 coins in a row (Marigold + Gold Magnet + sweep)."""
    target = int(ctx.params.get("target_coins", 30))
    best = 0
    sweeps = 0
    planted: list[dict] = []
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        best = max(best, state.coins_collected)
        if _trophy_unlocked(state, "penny_pincher") or best >= target:
            return ctx.result(
                "completed",
                coins_collected=best,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        # Plant coin/sun economy in the protected back columns.
        for name, cols in (
            ("marigold", (1, 2, 3, 4)),
            ("gold_magnet", (1, 2, 3, 4)),
        ):
            slot = _seed_slot(state, name)
            if slot is None or not _affordable(state, name):
                continue
            cell = _first_empty(state, ctx, cols)
            if cell is not None:
                ctx.plant(slot, cell[0], cell[1])
                planted.append(
                    {"plant": name, "slot": slot, "row": cell[0], "col": cell[1]}
                )
                break

        _sweep_step(ctx, state, sweeps)
        sweeps += 1

        if not ctx.execute:
            return ctx.result(
                "dry_run",
                coins_collected=best,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result(
        "timeout",
        coins_collected=best,
        sweeps=sweeps,
        plants_planted=planted,
    )


def macro_sunny_days(ctx: MacroContext) -> dict:
    """Sunny Days: hoard 8,000 sun in a single level."""
    target = int(ctx.params.get("target_sun", 8000))
    defense_col = float(ctx.params.get("defense_col", 3))
    peak_sun = 0
    sweeps = 0
    planted: list[dict] = []
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if state.sun is not None:
            peak_sun = max(peak_sun, state.sun)
        if _trophy_unlocked(state, "sunny_days") or peak_sun >= target:
            return ctx.result(
                "completed",
                peak_sun=peak_sun,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        plan: tuple[str, int, int, int] | None = None
        # Back-line sun economy first.
        for name, cols in (
            ("twin_sunflower", (1, 2, 3, 4)),
            ("sunflower", (1, 2, 3, 4)),
        ):
            slot = _seed_slot(state, name)
            if slot is None or not _affordable(state, name):
                continue
            cell = _first_empty(state, ctx, cols)
            if cell is not None:
                plan = (name, slot, cell[0], cell[1])
                break
        # Emergency defence only when a zombie is close to the house.
        if plan is None and state.zombies:
            nearest = min(z.col for z in state.zombies)
            if nearest <= defense_col:
                for name in ("kernel_pult", "winter_melon", "snow_pea", "peashooter", "wall_nut"):
                    slot = _seed_slot(state, name)
                    if slot is None or not _affordable(state, name):
                        continue
                    cell = _first_empty(state, ctx, (3, 4, 5, 6))
                    if cell is not None:
                        plan = (name, slot, cell[0], cell[1])
                        break
        if plan is not None:
            name, slot, row, col = plan
            ctx.plant(slot, row, col)
            planted.append({"plant": name, "slot": slot, "row": row, "col": col})

        _sweep_step(ctx, state, sweeps)
        sweeps += 1

        if not ctx.execute:
            return ctx.result(
                "dry_run",
                peak_sun=peak_sun,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result(
        "timeout",
        peak_sun=peak_sun,
        sweeps=sweeps,
        plants_planted=planted,
    )


def macro_money_farm(ctx: MacroContext) -> dict:
    """Last Stand money printer: coins + sun economy toward Sol Invictus."""
    target_sun = int(ctx.params.get("target_sun", 2000))
    reserve = int(ctx.params.get("reserve_sun", 0))
    defense_col = float(ctx.params.get("defense_col", 4))
    peak_sun = 0
    peak_coins = 0
    sweeps = 0
    planted: list[dict] = []
    for iteration in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if state.sun is not None:
            peak_sun = max(peak_sun, state.sun)
        peak_coins = max(peak_coins, state.coins_collected)
        if _trophy_unlocked(state, "sol_invictus") or (
            state.level_cleared is True
            and (state.sun is None or state.sun >= target_sun)
        ):
            return ctx.result(
                "completed",
                peak_sun=peak_sun,
                peak_coins=peak_coins,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if (
            state.level_cleared is True
            and state.sun is not None
            and state.sun < target_sun
        ):
            return ctx.result(
                "failed",
                reason="insufficient_sun_remaining",
                sun=state.sun,
                target_sun=target_sun,
            )
        if _screen(state) not in LEVEL_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        _sweep_step(ctx, state, sweeps)
        sweeps += 1

        plan: tuple[str, int, int, int] | None = None
        for name, cols in (
            ("twin_sunflower", (1, 2)),
            ("marigold", (1, 2, 3)),
            ("gold_magnet", (1, 2, 3, 4)),
            ("sunflower", (1, 2)),
        ):
            slot = _seed_slot(state, name)
            if slot is None:
                continue
            if state.sun is not None and state.sun < PLANTS[name].cost + reserve:
                continue
            cell = _first_empty(state, ctx, cols)
            if cell is not None:
                plan = (name, slot, cell[0], cell[1])
                break
        if plan is None and state.zombies:
            nearest = min(z.col for z in state.zombies)
            if nearest <= defense_col:
                for name in (
                    "winter_melon",
                    "gloom_shroom",
                    "kernel_pult",
                    "snow_pea",
                    "peashooter",
                    "wall_nut",
                ):
                    slot = _seed_slot(state, name)
                    if slot is None:
                        continue
                    if state.sun is not None and state.sun < PLANTS[name].cost + reserve:
                        continue
                    cell = _first_empty(state, ctx, (3, 4, 5, 6, 7))
                    if cell is not None:
                        plan = (name, slot, cell[0], cell[1])
                        break
        if plan is not None:
            name, slot, row, col = plan
            ctx.plant(slot, row, col)
            planted.append({"plant": name, "slot": slot, "row": row, "col": col})

        if not ctx.execute:
            return ctx.result(
                "dry_run",
                peak_sun=peak_sun,
                peak_coins=peak_coins,
                sweeps=sweeps,
                plants_planted=planted,
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result(
        "timeout",
        peak_sun=peak_sun,
        peak_coins=peak_coins,
        sweeps=sweeps,
        plants_planted=planted,
    )


def macro_towering_wisdom(ctx: MacroContext) -> dict:
    """Towering Wisdom: buy tree food when needed and feed the Tree of Wisdom."""
    target = float(ctx.params.get("target_height", 100))
    food_cost = int(ctx.params.get("food_cost", 2500))
    buy_buttons = tuple(ctx.params.get("buy_buttons", ("cross",)))
    feed_buttons = tuple(ctx.params.get("feed_buttons", ("cross",)))
    max_stalls = max(1, int(ctx.params.get("max_stalls", 3)))
    last_height: float | None = None
    stalls = 0
    fed_pending = False
    feedings = 0
    purchases = 0
    peak_height = 0.0

    for _ in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        height = state.tree_height
        if height is not None:
            peak_height = max(peak_height, height)
        if _trophy_unlocked(state, "towering_wisdom") or (
            height is not None and height >= target
        ):
            return ctx.result(
                "completed",
                height=peak_height,
                feedings=feedings,
                purchases=purchases,
            )
        if _screen(state) not in TREE_SCREENS and _screen(state) != "shop":
            return ctx.result("wrong_screen", screen=state.screen)

        if height is not None:
            if last_height is None or height > last_height:
                last_height = height
                stalls = 0
                fed_pending = False
            elif fed_pending:
                # A feed was issued but the observed height has not moved yet.
                stalls += 1
                if stalls >= max_stalls:
                    return ctx.result(
                        "stalled",
                        height=height,
                        feedings=feedings,
                        purchases=purchases,
                    )

        food = state.tree_food
        if food is None:
            food = int(state.inventory.get("tree_food", 0))
        if food > 0:
            ctx.press_many(feed_buttons)
            feedings += 1
            fed_pending = True
            action = "feed"
        else:
            if state.coins is not None and state.coins < food_cost:
                return ctx.result(
                    "failed",
                    reason="insufficient_funds",
                    coins=state.coins,
                    required=food_cost,
                )
            ctx.press_many(buy_buttons)
            purchases += 1
            action = "buy"

        if not ctx.execute:
            return ctx.result(
                "dry_run",
                planned_action=action,
                height=peak_height,
                feedings=feedings,
                purchases=purchases,
            )
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result(
        "timeout",
        height=peak_height,
        feedings=feedings,
        purchases=purchases,
    )


DEFAULT_ZEN_CARE_BUTTONS: dict[str, tuple[str, ...]] = {
    "water": ("dpad_left", "cross"),
    "fertilizer": ("dpad_left", "dpad_down", "cross"),
    "bug_spray": ("dpad_left", "dpad_down", "dpad_down", "cross"),
    "pizza": ("dpad_right", "cross"),
    "phonograph": ("dpad_right", "dpad_down", "cross"),
    "chocolate": ("dpad_right", "dpad_down", "dpad_down", "cross"),
}
DEFAULT_ZEN_SELL_BUTTONS: tuple[str, ...] = ("square",)

_ZEN_NEED_ALIASES = {
    "water": "water",
    "thirsty": "water",
    "fertilizer": "fertilizer",
    "hungry": "fertilizer",
    "food": "fertilizer",
    "bug_spray": "bug_spray",
    "bugs": "bug_spray",
    "bug": "bug_spray",
    "spray": "bug_spray",
    "pizza": "pizza",
    "phonograph": "phonograph",
    "music": "phonograph",
    "chocolate": "chocolate",
}


def _norm_need(value: Any) -> str:
    key = _norm(value)
    return _ZEN_NEED_ALIASES.get(key, key)


def macro_zen_garden(ctx: MacroContext) -> dict:
    """Zen Garden idle loop: care for plants and auto-sell duplicates."""
    care_map = dict(DEFAULT_ZEN_CARE_BUTTONS)
    custom = ctx.params.get("care_buttons") or {}
    for key, buttons in custom.items():
        care_map[_norm_need(key)] = tuple(buttons)
    sell_buttons = tuple(ctx.params.get("sell_buttons", DEFAULT_ZEN_SELL_BUTTONS))
    cared = 0
    sold = 0
    log: list[dict] = []

    for _ in range(_max_iterations(ctx)):
        state = ctx.observe()
        if state is None:
            return ctx.result("no_feedback")
        if _trophy_unlocked(state, "enlightened"):
            return ctx.result("completed", cared=cared, sold=sold, events=log)
        if _screen(state) not in ZEN_SCREENS:
            return ctx.result("wrong_screen", screen=state.screen)

        actionable: tuple[GardenPlant, list[str]] | None = None
        for plant in state.garden:
            needs = [_norm_need(n) for n in plant.needs]
            if needs or plant.duplicate:
                actionable = (plant, needs)
                break
        if actionable is None:
            if not ctx.execute:
                return ctx.result(
                    "dry_run",
                    cared=cared,
                    sold=sold,
                    events=log,
                    reason="nothing_to_do",
                )
            if ctx.expired():
                break
            ctx.wait(_poll_interval(ctx))
            continue

        plant, needs = actionable
        if state.garden_selection is not None and state.garden_selection != plant.index:
            if plant.index > state.garden_selection:
                for _ in range(plant.index - state.garden_selection):
                    ctx.press("dpad_right")
            else:
                for _ in range(state.garden_selection - plant.index):
                    ctx.press("dpad_left")
        elif state.garden_selection is None and plant.index > 1:
            for _ in range(plant.index - 1):
                ctx.press("dpad_right")

        if needs:
            for need in needs:
                buttons = care_map.get(need)
                if buttons is None:
                    return ctx.result(
                        "failed",
                        reason="unknown_need",
                        need=need,
                        cared=cared,
                        sold=sold,
                    )
                ctx.press_many(buttons)
                cared += 1
                log.append({"plant": plant.plant, "index": plant.index, "care": need})
        elif plant.duplicate:
            ctx.press_many(sell_buttons)
            sold += 1
            log.append({"plant": plant.plant, "index": plant.index, "sell": True})

        if not ctx.execute:
            return ctx.result("dry_run", cared=cared, sold=sold, events=log)
        if ctx.expired():
            break
        ctx.wait(_poll_interval(ctx))

    return ctx.result("timeout", cared=cared, sold=sold, events=log)


# ---------------------------------------------------------------------------
# Profile registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroProfile:
    name: str
    tier: str
    title: str
    trophies: tuple[str, ...]
    description: str
    handler: Callable[[MacroContext], dict]
    default_params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "tier": self.tier,
            "title": self.title,
            "trophies": list(self.trophies),
            "description": self.description,
            "default_params": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in self.default_params.items()
            },
        }


_PROFILE_LIST: tuple[MacroProfile, ...] = (
    # ---- T0 ----
    MacroProfile(
        "t0_mustache_mode",
        "T0",
        "Mustache Mode easter egg",
        ("ask_me_about_mustache_mode",),
        "Open the pause menu and enable Mustache Mode in retro glasses.",
        macro_easter_egg,
        {"targets": ("mustache",)},
    ),
    MacroProfile(
        "t0_retro_zombies",
        "T0",
        "Retro Zombie skin easter egg",
        ("life_half_empty",),
        "Open the pause menu and enable the Retro Zombie skin.",
        macro_easter_egg,
        {"targets": ("retro_zombies",)},
    ),
    MacroProfile(
        "t0_crab_head",
        "T0",
        "Crab Head Zombie skin easter egg",
        ("life_half_full",),
        "Open the pause menu and enable the Crab Head Zombie skin.",
        macro_easter_egg,
        {"targets": ("crab_head",)},
    ),
    MacroProfile(
        "t0_easter_eggs",
        "T0",
        "All three retro-glasses easter eggs",
        ("ask_me_about_mustache_mode", "life_half_empty", "life_half_full"),
        "Enable Mustache Mode, Retro Zombie skin and Crab Head skin in one pass.",
        macro_easter_egg,
        {"targets": ("mustache", "retro_zombies", "crab_head")},
    ),
    # ---- T1 single level ----
    MacroProfile(
        "t1_spudow",
        "T1",
        "SPUDOW! (1-1 Potato Mine)",
        ("spudow",),
        "Plant a Potato Mine in front of the first zombie on 1-1.",
        macro_spudow,
    ),
    MacroProfile(
        "t1_last_mown_standing",
        "T1",
        "Last Mown Standing (1-1 lawn mower)",
        ("last_mown_standing",),
        "Plant nothing and let the lawn mower kill the last zombie.",
        macro_last_mown_standing,
    ),
    MacroProfile(
        "t1_pyromaniac",
        "T1",
        "Pyromaniac (1-1 explosive only)",
        ("pyromaniac",),
        "Clear 1-1 using only Potato Mine, Cherry Bomb, Jalapeno and Doom-shroom.",
        macro_pyromaniac,
    ),
    MacroProfile(
        "t1_good_morning",
        "T1",
        "Good Morning (1-1 mushrooms + Coffee Bean)",
        ("good_morning",),
        "Clear a day level with mushrooms only, waking each one with Coffee Bean.",
        macro_good_morning,
    ),
    MacroProfile(
        "t1_single_level",
        "T1",
        "Generic 1-1 single-level runner",
        ("spudow", "last_mown_standing", "pyromaniac", "good_morning"),
        "Run one of the 1-1 strategies via params['strategy'] "
        "(spudow / last_mown_standing / pyromaniac / good_morning / standard).",
        macro_single_level,
        {"strategy": "standard"},
    ),
    # ---- T1 idle / economy ----
    MacroProfile(
        "t1_penny_pincher",
        "T1",
        "Penny Pincher coin sweep",
        ("penny_pincher",),
        "Plant Marigold/Gold Magnet and sweep the left stick for 30 coins in a row.",
        macro_penny_pincher,
    ),
    MacroProfile(
        "t1_money_farm",
        "T1",
        "Last Stand money farm (Sol Invictus)",
        ("sol_invictus", "penny_pincher", "morticulturalist"),
        "Run the Last Stand economy: Twin Sunflowers, Marigolds, Gold Magnet and coin sweeps.",
        macro_money_farm,
    ),
    MacroProfile(
        "t1_sunny_days",
        "T1",
        "Sunny Days sun hoarding",
        ("sunny_days",),
        "Fill the back line with Twin Sunflowers and hoard 8,000 sun.",
        macro_sunny_days,
    ),
    MacroProfile(
        "t1_towering_wisdom",
        "T1",
        "Towering Wisdom Tree of Wisdom feeder",
        ("towering_wisdom",),
        "Buy tree food and feed the Tree of Wisdom until it reaches 100 ft.",
        macro_towering_wisdom,
    ),
    MacroProfile(
        "t1_zen_garden",
        "T1",
        "Zen Garden idle care loop",
        ("enlightened",),
        "Unattended Zen Garden loop: water/fertilize/spray/music and auto-sell duplicates.",
        macro_zen_garden,
    ),
)

PROFILES: dict[str, MacroProfile] = {profile.name: profile for profile in _PROFILE_LIST}


def list_profiles() -> list[dict]:
    """Return JSON-serialisable metadata for every executable profile."""
    return [profile.to_dict() for profile in _PROFILE_LIST]


def get_profile(name: str) -> MacroProfile:
    """Look up a profile by snake_case name."""
    key = _norm(name)
    if key not in PROFILES:
        raise KeyError(
            f"unknown profile: {name!r} (available: {', '.join(PROFILES)})"
        )
    return PROFILES[key]


def _sense_as_feedback(
    sense: Callable[[], Any] | None,
) -> Callable[[], Any] | None:
    """Adapt a sense callback that already returns GridServo Feedback."""
    if sense is None:
        return None

    def observe() -> Any:
        value = sense()
        if value is None:
            return None
        if hasattr(value, "seq") and (hasattr(value, "cell") or hasattr(value, "slot")):
            return value
        if isinstance(value, Mapping) and "seq" in value:
            cell = value.get("cell")
            if isinstance(cell, list):
                cell = tuple(cell)
            return SimpleNamespace(
                seq=int(value["seq"]),
                cell=cell,
                slot=value.get("slot"),
                reticle=value.get("reticle"),
                active=bool(value.get("active", True)),
            )
        return None

    return observe


def run_profile(
    profile: str,
    client: Any = None,
    sense: Callable[[], Any] | None = None,
    *,
    feedback: Callable[[], Any] | None = None,
    servo: Any = None,
    seconds: float | None = None,
    execute: bool = False,
    rows: int = 5,
    slots: int = 10,
    params: Mapping[str, Any] | None = None,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict:
    """Run one profile and always return a JSON-serialisable result dict.

    ``execute=False`` (default) never constructs a servo and never sends input.
    With ``execute=True`` a ``GridServo`` is built lazily from
    ``pvz_agent.control.grid_servo.GridServo(client, feedback, rows, slots)``
    unless an explicit ``servo`` is supplied.  If ``feedback`` is omitted, a
    ``sense`` callback returning GridServo Feedback / a feedback dict is
    adapted automatically.
    """
    spec = get_profile(profile)
    now_fn = clock or monotonic
    sleep_cb = sleep_fn or sleep
    merged_params: dict[str, Any] = dict(spec.default_params)
    if params:
        merged_params.update(params)

    if not isinstance(execute, bool):
        execute = bool(execute)
    if seconds is not None:
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be a finite non-negative number")

    try:
        active_servo = servo
        if execute and active_servo is None:
            if client is None:
                raise ValueError("execute=True requires a TcpClient or GridServo")
            feedback_cb = feedback if feedback is not None else _sense_as_feedback(sense)
            if feedback_cb is None:
                raise ValueError(
                    "execute=True requires a feedback observer for GridServo"
                )
            from pvz_agent.control.grid_servo import GridServo

            active_servo = GridServo(client, feedback_cb, rows=rows, slots=slots)

        deadline = now_fn() + seconds if seconds is not None else None
        ctx = MacroContext(
            execute=execute,
            servo=active_servo,
            client=client,
            sense=sense,
            deadline=deadline,
            clock=now_fn,
            sleep_fn=sleep_cb,
            rows=rows,
            slots=slots,
            params=merged_params,
        )
        result = dict(spec.handler(ctx))
    except Exception as exc:  # noqa: BLE001 - runtime must receive a dict
        active_ctx = locals().get("ctx")
        timed_out = bool(
            active_ctx is not None
            and (
                active_ctx.expired()
                or "input inhibited" in str(exc).lower()
            )
        )
        result = {
            "status": "timeout" if timed_out else "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "execute": execute,
            "steps": getattr(active_ctx, "steps", 0),
            "action_count": getattr(active_ctx, "action_count", 0),
            "actions": [dict(a) for a in getattr(active_ctx, "actions", [])],
        }

    result.setdefault("profile", spec.name)
    result.setdefault("tier", spec.tier)
    result.setdefault("trophies", list(spec.trophies))
    result.setdefault("execute", execute)
    result.setdefault("steps", 0)
    result.setdefault("action_count", len(result.get("actions", [])))
    result.setdefault("actions", [])
    return result


# Friendly alias for runtime/agent callers.
run_macro = run_profile


__all__ = [
    "DEFAULT_SWEEP_PATTERN",
    "DEFAULT_ZEN_CARE_BUTTONS",
    "DEFAULT_ZEN_SELL_BUTTONS",
    "EASTER_EGGS",
    "LEVEL_SCREENS",
    "MacroContext",
    "MacroProfile",
    "PROFILES",
    "GardenPlant",
    "PlantedPlant",
    "WorldState",
    "Zombie",
    "coerce_state",
    "get_profile",
    "list_profiles",
    "run_macro",
    "run_profile",
]
