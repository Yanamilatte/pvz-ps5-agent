from __future__ import annotations

import argparse
import cv2
import json
import numpy as np
from pathlib import Path
from pvz_agent.automation.day import DayAutoPlayer, _save_frame
from pvz_agent.automation.observation import Observation
from pvz_agent.automation.perception import (
    PLANT_GONE_DIFF_FRAC,
    REWARD_FINAL_WAVE_PROGRESS,
    REWARD_FINAL_WAVE_STATIONARY_S,
    cell_diff_fraction,
)
from pvz_agent.automation.pool_strategy import INSTANT_VANISH_PLANTS, PoolStrategy
from pvz_agent.automation.rules import CONSUMABLE_PLANTS
from pvz_agent.planner.cards import normalize_plant_name
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision import LawnPerception, Rect
from pvz_agent.vision.common import to_hsv, validate_frame


DEFAULT_PROFILE = "~/.pvz_agent/profiles/pool_calibrated.json"
DEFAULT_REF_EMPTY = "~/.pvz_agent/frames/pool_empty.png"
DEFAULT_DECK = "sunflower,lily_pad,peashooter,snow_pea,wall_nut,cherry_bomb,squash"

POOL_TROPHY_KEYWORDS: tuple[str, ...] = (
    "赢得奖杯",
    "已获得奖杯",
    "奖杯",
    "TROPHY",
)

# End-of-level reward seed-card detection on cols 4..8.
REWARD_NO_ZOMBIE_SECONDS = 8.0
REWARD_STATIONARY_SECONDS = 1.0
REWARD_CLICK_COOLDOWN = 3.0
REWARD_COLS: tuple[int, ...] = (4, 5, 6, 7, 8)
REWARD_DIFF_THRESH = 35
REWARD_WHITE_V_MIN = 220
REWARD_WHITE_S_MAX = 65
REWARD_MIN_WHITE_FRAC = 0.14
REWARD_MAX_SUN_HALO_FRAC = 0.20


def detect_reward_card(
    frame: np.ndarray,
    ref_empty: np.ndarray,
    lawn: LawnPerception,
    centers: dict[tuple[int, int], tuple[int, int]],
    *,
    hsv: np.ndarray | None = None,
) -> tuple[int, int] | None:
    """Detect a bright white end-of-level reward seed card sitting on cols 4..8.

    Rejects yellow-halo sun orbs and returns the best matching ``(row, col)``
    cell, or ``None`` if no reward card is visible.
    """
    validate_frame(frame)
    validate_frame(ref_empty)

    cw = int(round(lawn.calibration.cell_width))
    ch = int(round(lawn.calibration.cell_height))

    boxes: list[tuple[int, int, int, int, int, int]] = []
    for r in range(1, lawn.rows + 1):
        for c in REWARD_COLS:
            if c > lawn.cols:
                continue
            cx, cy = centers[(r, c)]
            x0 = max(0, cx - cw // 2)
            x1 = min(frame.shape[1], cx + cw // 2)
            y0 = max(0, cy - ch // 2)
            y1 = min(frame.shape[0], cy + ch // 2)
            if x1 > x0 and y1 > y0:
                boxes.append((r, c, x0, x1, y0, y1))

    if not boxes:
        return None

    rx0 = min(b[2] for b in boxes)
    rx1 = max(b[3] for b in boxes)
    ry0 = min(b[4] for b in boxes)
    ry1 = max(b[5] for b in boxes)

    db, dg, dr = cv2.split(
        cv2.absdiff(frame[ry0:ry1, rx0:rx1], ref_empty[ry0:ry1, rx0:rx1])
    )
    diff_roi = cv2.max(cv2.max(db, dg), dr)
    hsv_roi = to_hsv(frame[ry0:ry1, rx0:rx1]) if hsv is None else hsv[ry0:ry1, rx0:rx1]
    h, s, v = hsv_roi[:, :, 0], hsv_roi[:, :, 1], hsv_roi[:, :, 2]

    white_card = (diff_roi > REWARD_DIFF_THRESH) & (v >= REWARD_WHITE_V_MIN) & (s <= REWARD_WHITE_S_MAX)
    sun_halo = (h >= 18) & (h <= 38) & (s >= 100) & (v >= 200)

    best_cell: tuple[int, int] | None = None
    best_frac = 0.0

    for r, c, x0, x1, y0, y1 in boxes:
        sub_white = white_card[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
        if sub_white.size == 0:
            continue
        sub_halo = sun_halo[y0 - ry0 : y1 - ry0, x0 - rx0 : x1 - rx0]
        if float(sub_halo.mean()) > REWARD_MAX_SUN_HALO_FRAC:
            continue
        frac = float(sub_white.mean())
        if frac >= REWARD_MIN_WHITE_FRAC and frac > best_frac:
            best_frac = frac
            best_cell = (r, c)

    return best_cell


class PoolAutoPlayer(PoolStrategy, DayAutoPlayer):
    """Closed-loop 6-row Pool & Fog auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        deck: list[str],
        mode: str = "pool",
        seconds: float = 600.0,
        execute: bool = False,
        turbo: bool = True,
        turbo_steps: int = 1,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        super().__init__(
            profile_path=profile_path,
            ref_empty_path=ref_empty_path,
            deck=deck,
            mode=mode,
            seconds=seconds,
            execute=execute,
            turbo=turbo,
            turbo_steps=turbo_steps,
            shm_path=shm_path,
            host=host,
            port=port,
        )
        self.water_rows: tuple[int, ...] = tuple(self.lawn.water_rows) or (3, 4)
        self.land_rows: tuple[int, ...] = tuple(
            r for r in range(1, self.lawn.rows + 1) if r not in self.water_rows
        )
        self.lily_pads: set[tuple[int, int]] = set()
        self.lily_pad_at: dict[tuple[int, int], float] = {}
        self.no_zombie_since: float | None = None
        self.reward_candidate: tuple[int, int] | None = None
        self.reward_candidate_since: float | None = None
        self.last_reward_click_ts: float = 0.0

    # -------------------------------------------------------------- overrides
    def _read_sun(self, frame: np.ndarray) -> int:
        """Daytime Pool sun is always a multiple of 25 (rejects '75'->'15' OCR glitch)."""
        prev = self.state.last_sun
        val = super()._read_sun(frame)
        if self.mode != "fog" and val % 25 != 0:
            self.state.last_sun = prev
            gate = getattr(self, "_sun_ocr_gate", None)
            if gate is not None:
                gate.invalidate()
            return prev
        return val

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        if now - self.state.last_trophy_check_ts < 8.0:
            return
        self.state.last_trophy_check_ts = now
        if now - self.state.last_trophy_ts < 8.0:
            return
        gate = getattr(self, "_trophy_ocr_gate", None)
        if gate is not None and not gate.has_changed(frame):
            return
        banner = Rect(640, 0, 640, 140)
        tokens = self.classifier.ocr(frame, banner)
        if gate is not None:
            gate.commit(frame)
        joined = " ".join(t.text for t in tokens)
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in POOL_TROPHY_KEYWORDS):
            saved = _save_frame("trophy", frame)
            self.state.last_trophy_ts = now
            self.state.trophies.append(str(saved))
            print(
                json.dumps(
                    {"event": "trophy", "text": joined, "screenshot": str(saved)},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    def _reconcile_planted(self, frame: np.ndarray, now: float) -> None:
        """Drop vanished top plants and bare lily pads, recording eaten rows."""
        to_remove: list[tuple[int, int]] = []
        for cell, name in list(self.state.planted.items()):
            age = now - self.state.planted_at.get(cell, now)
            if name in INSTANT_VANISH_PLANTS and age >= 2.5:
                to_remove.append(cell)
                if cell[0] in self.water_rows:
                    self.lily_pads.discard(cell)
                    self.lily_pad_at.pop(cell, None)
                continue
            if age < 4.0:
                continue
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                to_remove.append(cell)
                if name not in CONSUMABLE_PLANTS:
                    self.state.eaten_rows[cell[0]] = now
                if cell[0] in self.water_rows:
                    self.lily_pads.discard(cell)
                    self.lily_pad_at.pop(cell, None)
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)

        for cell in list(self.lily_pads):
            if cell in self.state.planted:
                continue
            age = now - self.lily_pad_at.get(cell, now)
            if age < 4.0:
                continue
            df = cell_diff_fraction(
                frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1]
            )
            if df < PLANT_GONE_DIFF_FRAC:
                self.lily_pads.discard(cell)
                self.lily_pad_at.pop(cell, None)
                self.state.eaten_rows[cell[0]] = now

    def plant(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        frame: np.ndarray,
        plant_name: str,
        row: int,
        col: int,
    ) -> bool:
        """Enforce dont_pea & water/lily-pad guards, then execute planting."""
        name = normalize_plant_name(plant_name)
        allowed, reason = self._can_plant_on(name, row, col)
        if not allowed:
            self.state.last_action = f"{reason}:{name}@({row},{col})"
            return False

        return super().plant(shm, tcp, frame, name, row, col)

    def _record_plant(self, name, row, col, now):
        if name == "lily_pad":
            self.lily_pads.add((row, col))
            self.lily_pad_at[(row, col)] = now
        else:
            super()._record_plant(name, row, col, now)

    def collect_reward_card(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        row: int,
        col: int,
        now: float,
    ) -> bool:
        """Move cursor onto the stationary reward seed card and press cross."""
        self.last_reward_click_ts = now
        if not self.execute:
            self.state.last_action = f"dry_collect_reward:@({row},{col})"
            return False
        if not self.move_cursor(shm, tcp, row, col):
            self.state.last_action = f"reward_move_fail:@({row},{col})"
            return False
        tcp.pulse(["cross"], hold_ms=80, after_ms=300)
        self.state.actions += 1
        self.state.last_action = f"collect_reward:@({row},{col})"
        return True

    # ------------------------------------------------------------ main loop
    def _emit_status(
        self,
        elapsed: float,
        mowers: list[bool],
        earliest_col: dict[int, int | None],
        orbs: list[tuple[int, int]] | None = None,
    ) -> None:
        threats = {f"r{r}": c for r, c in earliest_col.items() if c is not None}
        payload = {
            "t": round(elapsed, 1),
            "mode": self.mode,
            "sun": self.state.last_sun,
            "orbs": orbs or [],
            "mowers": sum(mowers),
            "planted": len(self.state.planted),
            "lily_pads": len(self.lily_pads),
            "threats": threats,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def _tick(self, fr, shm, tcp, now, elapsed, obs: Observation):
        mowers, row_has_zombie, earliest_col = obs.mowers, obs.threatened, obs.earliest
        orbs = self._filter_sun_orbs(obs.orbs, now)
        orbs = [o for o in orbs if self.state.planted.get(o)
                not in {"wall_nut", "tall_nut", "potato_mine"}]
        # Auto reward-card pickup on final wave or after >8s with no zombies.
        wave_prog = obs.wave
        final_wave_ready = wave_prog >= REWARD_FINAL_WAVE_PROGRESS
        if any(row_has_zombie.values()) and not final_wave_ready:
            self.no_zombie_since = None
            self.reward_candidate = None
            self.reward_candidate_since = None
        else:
            if not any(row_has_zombie.values()) and self.no_zombie_since is None:
                self.no_zombie_since = now
            quiet_ready = (
                self.no_zombie_since is not None
                and now - self.no_zombie_since >= REWARD_NO_ZOMBIE_SECONDS
            )
            if final_wave_ready or quiet_ready:
                rcell = detect_reward_card(
                    fr.bgr, self.ref_empty, self.lawn, self.centers
                )
                if rcell is not None:
                    if rcell == self.reward_candidate:
                        req_wait = (
                            REWARD_FINAL_WAVE_STATIONARY_S
                            if final_wave_ready
                            else REWARD_STATIONARY_SECONDS
                        )
                        if (
                            self.reward_candidate_since is not None
                            and now - self.reward_candidate_since >= req_wait
                            and now - self.last_reward_click_ts
                            >= REWARD_CLICK_COOLDOWN
                        ):
                            self.collect_reward_card(
                                shm, tcp, rcell[0], rcell[1], now
                            )
                            return
                    else:
                        self.reward_candidate = rcell
                        self.reward_candidate_since = now
                else:
                    self.reward_candidate = None
                    self.reward_candidate_since = None

        # 1. Execute ready plant action first so sun orbs never starve defense.
        action = self.choose_action(fr.bgr, row_has_zombie, earliest_col)
        planted_ok = False
        if action is not None:
            plant_name, r, c = action
            planted_ok = self.plant(shm, tcp, fr.bgr, plant_name, r, c)
            # After laying a lily pad, reobserve immediately so the follow-up
            # attacker is placed on it before chasing sun orbs.
            if planted_ok and plant_name == "lily_pad":
                if now - self.state.last_status_ts >= 5.0:
                    self.state.last_status_ts = now
                    self._emit_status(elapsed, mowers, earliest_col, orbs)
                return

        # 2. Pick up up to 2 nearby sun orbs (col <= 5) via D-pad, sorted by
        #    distance to current cursor, and let fast left-stick sweep_sun scoop
        #    far-right sky suns (cols 6..9) or act as fallback when idle/collection fails.
        near = [cell for cell in orbs if cell[1] <= 5]
        far = [cell for cell in orbs if cell[1] > 5]
        if near:
            if obs.cursor:
                r, c = obs.cursor
                near.sort(key=lambda cell: abs(cell[0] - r) + abs(cell[1] - c))
            collected = self.collect_sun_orbs(shm, tcp, near[:2], now)
            if collected == 0 and self.mode != "fog":
                self.sweep_sun(tcp, now, shm=shm)
        elif (far or not planted_ok) and self.mode != "fog":
            self.sweep_sun(tcp, now, shm=shm)

        if now - self.state.last_status_ts >= 5.0:
            self.state.last_status_ts = now
            self._emit_status(elapsed, mowers, earliest_col, orbs)


    def _summary_fields(self):
        return {"lily_pads": len(self.lily_pads)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live 6-Row Pool & Fog Auto-Player for PvZ: Replanted (PS5)."
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=f"Calibrated 6-row Pool/Fog profile JSON (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--ref-empty",
        default=DEFAULT_REF_EMPTY,
        help=f"Clean empty Pool/Fog lawn 1280x720 BGR PNG (default: {DEFAULT_REF_EMPTY})",
    )
    parser.add_argument(
        "--deck",
        default=DEFAULT_DECK,
        help=f"Comma-separated seed slot names (default: {DEFAULT_DECK})",
    )
    parser.add_argument(
        "--mode",
        choices=("pool", "dont_pea", "fog"),
        default="pool",
        help="Strategy mode: pool, dont_pea, or fog (default: pool)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=600.0,
        help="Max run duration in seconds (default: 600)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send live PS5 controller inputs (dry-run if omitted)",
    )
    parser.add_argument(
        "--turbo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pulse L3 at level start for turbo speed (default: True; --no-turbo to disable)",
    )
    parser.add_argument(
        "--turbo-steps",
        type=int,
        default=1,
        choices=(0, 1, 2),
        help="L3 presses at start: 1=1.5x, 2=2.0x (default: 1)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = [part.strip() for part in args.deck.split(",") if part.strip()]
    player = PoolAutoPlayer(
        profile_path=Path(args.profile),
        ref_empty_path=Path(args.ref_empty),
        deck=deck,
        mode=args.mode,
        seconds=args.seconds,
        execute=args.execute,
        turbo=args.turbo,
        turbo_steps=args.turbo_steps,
        shm_path=args.shm_path,
        host=args.host,
        port=args.port,
    )
    player.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
