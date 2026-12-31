#!/Users/minazuki/.venvs/main/bin/python3
"""Helper auto-player for Level 1-1 Tier 1 trophies in PvZ: Replanted (PS5).

Reuses the verified detectors and actuators from ``play_day.py`` for the
single-row Day lawn (row 3):

- ``--mode pyromaniac`` (Pyromaniac): clear 1-1 using ONLY explosive plants
  (``potato_mine`` and ``cherry_bomb``). Never plants sunflowers, shooters, or
  wall-nuts.
- ``--mode last_mown`` (Last Mown Standing): zero-shovel strategy that uses
  ONLY ``potato_mine`` (up to ``--max-mines``) for early zombies, watches wave
  progress / final-wave OCR, and stops planting once the final wave starts (or
  the mine cap is reached) so the row-3 lawn mower kills the last zombie.

Dry-run by default; pass ``--execute`` to send PS5 controller inputs.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = "/Users/minazuki/.pvz_agent/scripts"
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from play_day import (  # noqa: E402
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_MAX,
    DEFAULT_DECK,
    DEFAULT_PROFILE,
    DEFAULT_REF_EMPTY,
    DayAutoPlayer,
    _save_frame,
    anchor_rmse,
    detect_cursor,
    detect_mowers,
    detect_sun_orbs,
    detect_zombies,
)
from pvz_agent.transport.shm_reader import ShmReader  # noqa: E402
from pvz_agent.transport.tcp_client import TcpClient  # noqa: E402
from pvz_agent.vision import Rect  # noqa: E402

TARGET_ROW = 3
PYROMANIAC_MINE_CELLS: tuple[tuple[int, int], ...] = ((3, 3), (3, 4), (3, 5))
PYROMANIAC_CHERRY_COLS: tuple[int, ...] = (3, 2, 4, 1)
LAST_MOWN_MINE_CELLS: tuple[tuple[int, int], ...] = ((3, 3), (3, 4), (3, 5))

POTATO_MINE_ARM_S = 14.5
FINAL_WAVE_CHECK_INTERVAL = 2.0
FINAL_WAVE_PROGRESS_DEFAULT = 0.80
FINAL_WAVE_KEYWORDS = (
    "最后一波",
    "最终波",
    "FINAL WAVE",
)

ALLOWED_PLANTS: dict[str, frozenset[str]] = {
    "pyromaniac": frozenset({"potato_mine", "cherry_bomb"}),
    "last_mown": frozenset({"potato_mine"}),
}


class Level11TrophyPlayer(DayAutoPlayer):
    """Single-row (row 3) trophy player built on top of ``DayAutoPlayer``."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        deck: list[str],
        mode: str,
        seconds: float,
        execute: bool,
        max_mines: int = 3,
        final_wave_progress: float = FINAL_WAVE_PROGRESS_DEFAULT,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        if mode not in ALLOWED_PLANTS:
            raise ValueError(f"unsupported mode: {mode!r}")
        super().__init__(
            profile_path=profile_path,
            ref_empty_path=ref_empty_path,
            deck=deck,
            mode=mode,
            seconds=seconds,
            execute=execute,
            shm_path=shm_path,
            host=host,
            port=port,
        )
        self.allowed_plants = ALLOWED_PLANTS[mode]
        self.max_mines = max(1, int(max_mines))
        self.final_wave_progress = float(final_wave_progress)
        self.mines_planted = 0
        self.cherries_planted = 0
        self.final_wave_started = False
        self.stop_planting = False
        self.wave_progress: float | None = None
        self.last_wave_check_ts = 0.0
        self.mower_r3_seen = False
        self.mower_r3_fired = False

    def plant(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        plant_name: str,
        row: int,
        col: int,
    ) -> bool:
        """Hard safety guard: refuse any plant outside ``self.allowed_plants``."""
        if plant_name not in self.allowed_plants:
            self.state.last_action = f"blocked_plant:{plant_name}"
            return False
        if row != TARGET_ROW:
            self.state.last_action = f"blocked_row:{row}"
            return False
        if self.mode == "last_mown" and self.stop_planting:
            self.state.last_action = "last_mown_hold_planting"
            return False

        ok = super().plant(shm, tcp, frame, plant_name, row, col)
        if ok:
            if plant_name == "potato_mine":
                self.mines_planted += 1
                if self.mode == "last_mown" and self.mines_planted >= self.max_mines:
                    self.stop_planting = True
                    self.state.last_action = f"last_mown_mine_cap:{self.mines_planted}"
            elif plant_name == "cherry_bomb":
                self.cherries_planted += 1
        return ok

    def _has_armed_mine_ahead(self, zombie_col: int, now: float) -> bool:
        """Return True if an armed Potato Mine sits on row 3 at col <= ``zombie_col``."""
        for (r, c), name in self.state.planted.items():
            if r != TARGET_ROW or name != "potato_mine":
                continue
            age = now - self.state.planted_at.get((r, c), now)
            if c <= zombie_col and age >= POTATO_MINE_ARM_S:
                return True
        return False

    def _update_wave_state(self, frame: np.ndarray, now: float) -> None:
        """Track wave progress bar and final-wave OCR banner for ``last_mown``."""
        if self.mode != "last_mown" or self.final_wave_started:
            return
        if now - self.last_wave_check_ts < FINAL_WAVE_CHECK_INTERVAL:
            return
        self.last_wave_check_ts = now

        try:
            wp = self.hud.wave_progress(frame)
        except Exception:
            wp = None
        if wp is not None:
            self.wave_progress = round(float(wp), 3)
            if wp >= self.final_wave_progress:
                self.final_wave_started = True
                self.stop_planting = True
                print(
                    json.dumps(
                        {
                            "event": "final_wave",
                            "source": "progress",
                            "wave_progress": self.wave_progress,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                return

        # Center banner OCR check for final-wave announcement.
        banner = Rect(240, 180, 800, 220)
        tokens = self.classifier.ocr(frame, banner)
        joined = " ".join(t.text for t in tokens)
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in FINAL_WAVE_KEYWORDS):
            self.final_wave_started = True
            self.stop_planting = True
            print(
                json.dumps(
                    {
                        "event": "final_wave",
                        "source": "ocr",
                        "text": joined,
                        "wave_progress": self.wave_progress,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    def choose_action(
        self,
        frame: np.ndarray,
        row_has_zombie: dict[int, bool],
        earliest_col: dict[int, int | None],
        now: float | None = None,
    ) -> tuple[str, int, int] | None:
        """Choose the next safe explosive action on row 3, or ``None``."""
        if now is None:
            now = time.monotonic()

        r3_has_zombie = bool(row_has_zombie.get(TARGET_ROW, False))
        r3_ec = earliest_col.get(TARGET_ROW)

        if self.mode == "pyromaniac":
            # 1. Cherry Bomb if a row-3 zombie reaches col <= 5 with
            #    no armed Potato Mine ahead of it (guaranteeing mower never fires).
            if (
                r3_has_zombie
                and r3_ec is not None
                and r3_ec <= 5
                and not self._has_armed_mine_ahead(r3_ec, now)
                and self._is_ready(frame, "cherry_bomb")
            ):
                cell = self._free_cell(TARGET_ROW, (4, 3, 2, 5, 1))
                if cell is not None:
                    return ("cherry_bomb", cell[0], cell[1])

            # 2. Keep Potato Mines planted along row 3 ((3,3), (3,4), (3,5)).
            if self._is_ready(frame, "potato_mine"):
                for cell in PYROMANIAC_MINE_CELLS:
                    if cell not in self.state.planted:
                        return ("potato_mine", cell[0], cell[1])
            return None

        # mode == "last_mown": zero-shovel, potato_mine only until final wave / cap.
        if self.stop_planting or self.final_wave_started:
            return None
        if self.mines_planted >= self.max_mines:
            self.stop_planting = True
            return None

        if self._is_ready(frame, "potato_mine"):
            for cell in LAST_MOWN_MINE_CELLS:
                if cell not in self.state.planted:
                    return ("potato_mine", cell[0], cell[1])
        return None

    def _emit_1_1_status(
        self,
        elapsed: float,
        mower_r3: bool,
        r3_ec: int | None,
        orbs: list[tuple[int, int]],
    ) -> None:
        payload: dict[str, Any] = {
            "t": round(elapsed, 1),
            "mode": self.mode,
            "sun": self.state.last_sun,
            "orbs": orbs,
            "r3_zombie_col": r3_ec,
            "mower_r3": mower_r3,
            "mower_r3_fired": self.mower_r3_fired,
            "planted": len(self.state.planted),
            "mines_planted": self.mines_planted,
            "cherries_planted": self.cherries_planted,
            "wave_progress": self.wave_progress,
            "final_wave": self.final_wave_started,
            "stop_planting": self.stop_planting,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def run(self) -> dict[str, Any]:
        """Run the closed-loop Level 1-1 trophy player."""
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

        start = time.monotonic()
        stop_reason = "timeout"
        stop_detail = ""
        saved_stop_frame: str | None = None

        try:
            with ShmReader(self.shm_path) as shm, TcpClient(
                host=self.host, port=self.port
            ) as tcp:
                if self.execute:
                    tcp.ping()

                while not self._stop_requested:
                    now = time.monotonic()
                    elapsed = now - start
                    if elapsed >= self.seconds:
                        stop_reason = "timeout"
                        break

                    fr = self._read_fresh(shm, timeout=1.5)
                    if fr is None:
                        time.sleep(0.1)
                        continue

                    rmse = anchor_rmse(fr.bgr, self.anchor)
                    if rmse >= ANCHOR_RMSE_MAX:
                        if self.state.anchor_lost_since is None:
                            self.state.anchor_lost_since = now
                        elif now - self.state.anchor_lost_since >= ANCHOR_LOST_SECONDS:
                            stop_reason, stop_detail = self._classify_anchor_loss(fr.bgr)
                            saved_stop_frame = str(_save_frame(f"stop_1_1_{stop_reason}", fr.bgr))
                            break
                        time.sleep(0.15)
                        continue
                    self.state.anchor_lost_since = None

                    # Active lawn perceptions (strictly focused on row 3).
                    self._check_trophy_popup(fr.bgr, now)
                    self._read_sun(fr.bgr)
                    self._reconcile_planted(fr.bgr, now)
                    self._update_wave_state(fr.bgr, now)

                    mowers = detect_mowers(fr.bgr, self.lawn)
                    mower_r3 = mowers[TARGET_ROW - 1] if len(mowers) >= TARGET_ROW else False
                    if mower_r3:
                        self.mower_r3_seen = True
                    elif self.mower_r3_seen and not self.mower_r3_fired:
                        self.mower_r3_fired = True
                        print(
                            json.dumps(
                                {"event": "mower_r3_fired", "t": round(elapsed, 1)},
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )

                    cursor_cell = detect_cursor(fr.bgr, self.lawn, self.centers)
                    all_has, all_ec = detect_zombies(
                        fr.bgr,
                        self.ref_empty,
                        self.lawn,
                        self.centers,
                        self.state.planted,
                        cursor_cell=cursor_cell,
                    )
                    # Ignore unpaved rows 1, 2, 4, 5 on 1-1.
                    row_has_zombie = {TARGET_ROW: bool(all_has.get(TARGET_ROW, False))}
                    earliest_col = {TARGET_ROW: all_ec.get(TARGET_ROW)}
                    orbs = detect_sun_orbs(fr.bgr, self.centers)

                    action = self.choose_action(fr.bgr, row_has_zombie, earliest_col, now=now)
                    if action is not None:
                        plant_name, r, c = action
                        self.plant(shm, tcp, fr.bgr, plant_name, r, c)

                    # Once last_mown stops planting, stay passive so nothing interferes
                    # with the final zombie walking into the row-3 mower.
                    if not (self.mode == "last_mown" and self.stop_planting):
                        if orbs:
                            self.collect_sun_orbs(shm, tcp, orbs[:2], now)
                        elif action is None:
                            self.sweep_sun(tcp, now)

                    if now - self.state.last_status_ts >= 5.0:
                        self.state.last_status_ts = now
                        self._emit_1_1_status(
                            elapsed, mower_r3, earliest_col[TARGET_ROW], orbs
                        )

                    if not self.execute and elapsed >= min(self.seconds, 5.0):
                        stop_reason = "dry_run"
                        break

                    time.sleep(0.15)

                if self._stop_requested:
                    stop_reason = "interrupted"

                if self.execute:
                    try:
                        tcp.release_all()
                    except Exception:
                        pass
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

        summary = {
            "stop": stop_reason,
            "detail": stop_detail,
            "elapsed_s": round(time.monotonic() - start, 2),
            "mode": self.mode,
            "execute": self.execute,
            "sun": self.state.last_sun,
            "mines_planted": self.mines_planted,
            "cherries_planted": self.cherries_planted,
            "wave_progress": self.wave_progress,
            "final_wave_started": self.final_wave_started,
            "mower_r3_fired": self.mower_r3_fired,
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
        }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Level 1-1 Trophy Helper for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--mode",
        choices=("pyromaniac", "last_mown"),
        required=True,
        help="Trophy mode: pyromaniac (explosives only) or last_mown (row-3 mower finish)",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Calibrated Day profile JSON (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_REF_EMPTY,
        help=f"Clean empty Day lawn 1280x720 BGR PNG (default: {DEFAULT_REF_EMPTY})",
    )
    parser.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        help=f"Comma-separated seed slot names (default: {DEFAULT_DECK})",
    )
    parser.add_argument(
        "--max-mines",
        type=int,
        default=3,
        help="Max potato mines to plant in last_mown mode before stopping (default: 3)",
    )
    parser.add_argument(
        "--final-wave-progress",
        type=float,
        default=FINAL_WAVE_PROGRESS_DEFAULT,
        help=f"Wave progress threshold to stop planting in last_mown mode (default: {FINAL_WAVE_PROGRESS_DEFAULT})",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=300.0,
        help="Max run duration in seconds (default: 300)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live PS5 controller inputs (dry-run if omitted)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = [part.strip() for part in args.deck.split(",") if part.strip()]
    player = Level11TrophyPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        deck=deck,
        mode=args.mode,
        seconds=args.seconds,
        execute=args.execute,
        max_mines=args.max_mines,
        final_wave_progress=args.final_wave_progress,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
