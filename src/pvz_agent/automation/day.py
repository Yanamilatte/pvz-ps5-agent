from __future__ import annotations

import argparse
import cv2
import json
import numpy as np
import signal
import time
from pathlib import Path
from pvz_agent.automation.actions import LawnActions
from pvz_agent.automation.day_strategy import DayStrategy
from pvz_agent.automation.frames import FreshFrames, ObservationExpired, current
from pvz_agent.automation.observation import Observation, observe
from pvz_agent.automation.ocr_gate import (
    RoiDiffGate,
    SUN_OCR_GATE_MAD,
    SUN_OCR_ROI,
    TROPHY_BANNER_ROI,
    TROPHY_OCR_GATE_MAD,
)
from pvz_agent.automation.perception import (
    ANCHOR_LOST_SECONDS,
    ANCHOR_RMSE_ACTION_MAX,
    ANCHOR_RMSE_MAX,
    PLANT_GONE_DIFF_FRAC,
    REWARD_CLICK_COOLDOWN_S,
    REWARD_FINAL_WAVE_PROGRESS,
    REWARD_FINAL_WAVE_STATIONARY_S,
    REWARD_MIN_ELAPSED_S,
    REWARD_STATIONARY_S,
    SUN_OCR_INTERVAL,
    anchor_occluded_by_fx,
    anchor_rmse,
    cell_diff_fraction,
    detect_reward_card,
    filter_sun_reading,
    load_anchor_template,
    read_sun,
)
from pvz_agent.automation.rules import (
    CONSUMABLE_PLANTS,
    PLANT_COSTS,
    SUN_ORB_PHANTOM_COOLDOWN_S,
    SUN_ORB_PHANTOM_MAX_VISITS,
)
from pvz_agent.automation.state import PlayerState
from pvz_agent.calibration import load_frame_720p, profile_geometry
from pvz_agent.planner.cards import PLANTS, normalize_plant_name
from pvz_agent.transport.shm_reader import Frame, ShmReader
from pvz_agent.vision import HudParser, Rect
from pvz_agent.vision.screen_classifier import Screen, ScreenClassifier
from typing import Any


DEFAULT_PROFILE = "~/.pvz_agent/profiles/day_1_7_calibrated.json"
DEFAULT_REF_EMPTY = "~/.pvz_agent/frames/live_019_1_7_active.png"
DEFAULT_DECK = "peashooter,sunflower,cherry_bomb,wall_nut,potato_mine,snow_pea"
FRAMES_DIR = Path("~/.pvz_agent/frames").expanduser()

# Victory / Game Over / Trophy OCR keywords.
VICTORY_KEYWORDS = (
    "关卡完成",
    "你赢了",
    "获得新植物",
    "胜利",
    "完美通关",
    "下一关",
    "LEVEL COMPLETE",
    "YOU WIN",
    "YOU GOT A NEW PLANT",
    "VICTORY",
    "NEXT LEVEL",
)
GAME_OVER_KEYWORDS = (
    "游戏结束",
    "僵尸吃掉了你的脑子",
    "再来一次",
    "你输了",
    "GAME OVER",
    "THE ZOMBIES ATE YOUR BRAINS",
)
TROPHY_KEYWORDS = ("赢得奖杯", "已获得奖杯", "奖杯", "TROPHY EARNED")

def _save_frame(prefix: str, frame: np.ndarray) -> Path:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = FRAMES_DIR / f"{prefix}_{ts}.png"
    cv2.imwrite(str(out), frame)
    return out


# --------------------------------------------------------------------------- #
# Auto-player engine
# --------------------------------------------------------------------------- #
class DayAutoPlayer(DayStrategy, LawnActions, FreshFrames):
    """Closed-loop Day-level auto-player."""

    def __init__(
        self,
        *,
        profile_path: Path,
        ref_empty_path: Path,
        deck: list[str],
        mode: str,
        seconds: float,
        execute: bool,
        turbo: bool = True,
        turbo_steps: int = 2,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
    ) -> None:
        self.profile_path = profile_path.expanduser().resolve()
        self.clock = time.monotonic
        self.config = json.loads(self.profile_path.read_text(encoding="utf-8"))
        self.deck = [normalize_plant_name(n) for n in deck]
        self.slot_of: dict[str, int] = {name: i + 1 for i, name in enumerate(self.deck)}
        self.mode = mode
        self.seconds = float(seconds)
        self.execute = bool(execute)
        self.turbo = bool(turbo)
        # Replanted TimeCycler supports 4 steps: 1.0x -> 1.5x -> 2.0x -> 2.5x.
        self.turbo_steps = max(0, min(3, int(turbo_steps)))

        # Sync config slots/deck with CLI deck override if needed.
        cfg = dict(self.config)
        cfg["deck"] = list(self.deck)
        cfg["slots"] = max(len(self.deck), int(cfg.get("slots", len(self.deck))))
        self.hud_cal, self.lawn, self.centers = profile_geometry(cfg)
        self.lang = cfg.get("lang", "zh_CN")
        self.classifier = ScreenClassifier(lang=self.lang)
        self.hud = HudParser(
            lang=self.lang,
            calibration=self.hud_cal,
            classifier=self.classifier,
        )
        self.anchor = load_anchor_template(self.profile_path, self.config)
        self.ref_empty = self._load_ref_empty(ref_empty_path, terrain=cfg.get("terrain", "day"))

        self.shm_path = shm_path
        self.host = host
        self.port = port
        self.state = PlayerState()
        self._stop_requested = False
        self._sun_ocr_gate = RoiDiffGate(SUN_OCR_ROI, mad_threshold=SUN_OCR_GATE_MAD)
        self._trophy_ocr_gate = RoiDiffGate(
            TROPHY_BANNER_ROI, mad_threshold=TROPHY_OCR_GATE_MAD
        )

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _load_ref_empty(ref_empty_path: Path | None, *, terrain: str = "day") -> np.ndarray:
        """Load calibrated empty-lawn reference, falling back to extracted PC 720p terrain background."""
        if ref_empty_path is not None:
            resolved = Path(ref_empty_path).expanduser()
            if resolved.is_file():
                return load_frame_720p(resolved)
        from pvz_agent.gamedata import get_visual_templates

        fallback = get_visual_templates().load_background_720p(terrain)
        if fallback is not None:
            return fallback
        if ref_empty_path is not None:
            return load_frame_720p(ref_empty_path)
        raise FileNotFoundError(
            f"empty-lawn reference missing and no extracted background found for terrain={terrain!r}"
        )

    def _cost(self, plant_name: str) -> int:
        if plant_name in PLANT_COSTS:
            return PLANT_COSTS[plant_name]
        plant = PLANTS.get(plant_name)
        return plant.cost if plant is not None else 100

    def _input_allowed(self, frame: Frame) -> bool:
        if self.anchor is None:
            return True
        if anchor_rmse(frame.bgr, self.anchor) < ANCHOR_RMSE_ACTION_MAX:
            return True
        return anchor_occluded_by_fx(frame.bgr, self.anchor)

    def _read_sun(self, frame: np.ndarray) -> int:
        gate = getattr(self, "_sun_ocr_gate", None)
        if (
            gate is not None
            and self.state.sun_initialized
            and self.state.pending_sun_jump is None
            and self.state.last_sun_ocr_ts > 0.0
            and not gate.has_changed(frame)
        ):
            return self.state.last_sun
        raw_val = read_sun(frame, self.classifier._get_engine())
        prev = self.state.last_sun if self.state.sun_initialized else None
        accepted, pending = filter_sun_reading(raw_val, prev, self.state.pending_sun_jump)
        self.state.pending_sun_jump = pending
        if accepted is not None:
            self.state.last_sun = accepted
            self.state.sun_initialized = True
        if gate is not None and raw_val is not None and accepted is not None and pending is None:
            gate.commit(frame)
        return self.state.last_sun

    def _check_trophy_popup(self, frame: np.ndarray, now: float) -> None:
        if now - self.state.last_trophy_check_ts < 8.0:
            return
        self.state.last_trophy_check_ts = now
        if now - self.state.last_trophy_ts < 8.0:
            return
        # PS5 trophy toast appears in the top-right corner banner area.
        gate = getattr(self, "_trophy_ocr_gate", None)
        if gate is not None and not gate.has_changed(frame):
            return
        banner = Rect(640, 0, 640, 140)
        tokens = self.classifier.ocr(frame, banner)
        if gate is not None:
            gate.commit(frame)
        joined = " ".join(t.text for t in tokens)
        if any(kw in joined for kw in TROPHY_KEYWORDS):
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

    def _classify_anchor_loss(self, frame: np.ndarray) -> tuple[str, str]:
        tokens = self.classifier.ocr(frame)
        joined = " ".join(t.text for t in tokens)
        upper = joined.upper()
        if any(kw in joined or kw in upper for kw in VICTORY_KEYWORDS):
            return "victory", joined
        if any(kw in joined or kw in upper for kw in GAME_OVER_KEYWORDS):
            return "game_over", joined
        screen = self.classifier.classify(frame)
        if screen is Screen.VICTORY:
            return "victory", joined
        if screen is Screen.GAME_OVER:
            return "game_over", joined
        return "anchor_lost", joined

    def _reconcile_planted(self, frame: np.ndarray, now: float) -> None:
        """Drop vanished plants (eaten or exploded), record eaten rows, and detect SPUDOW."""
        to_remove: list[tuple[int, int]] = []
        for cell, name in list(self.state.planted.items()):
            age = now - self.state.planted_at.get(cell, now)
            if name in ("cherry_bomb", "jalapeno", "ice_shroom", "doom_shroom", "blover") and age >= 2.5:
                to_remove.append(cell)
                continue
            if age < 4.0:
                continue
            df = cell_diff_fraction(frame, self.ref_empty, self.lawn, self.centers, cell[0], cell[1])
            if df < PLANT_GONE_DIFF_FRAC:
                to_remove.append(cell)
                if name not in CONSUMABLE_PLANTS:
                    self.state.eaten_rows[cell[0]] = now
                if name == "potato_mine" and age >= 12.0:
                    self.state.spudow_triggered = True
                    if self.state.spudow_mine_cell == cell:
                        self.state.spudow_mine_cell = None
        for cell in to_remove:
            self.state.planted.pop(cell, None)
            self.state.planted_at.pop(cell, None)

    def _filter_sun_orbs(
        self,
        orbs: list[tuple[int, int]],
        now: float,
    ) -> list[tuple[int, int]]:
        """Filter out phantom sun orbs that persist after 2 visits (10s cooldown)."""
        # Expire finished cooldowns.
        for cell, until in list(self.state.orb_cooldown_until.items()):
            if now >= until:
                self.state.orb_cooldown_until.pop(cell, None)
                self.state.orb_visit_counts.pop(cell, None)
                self.state.orb_last_visit_ts.pop(cell, None)

        # Keep visit counters sticky across brief flickers; expire only after
        # SUN_ORB_PHANTOM_COOLDOWN_S without a visit so flickering false orbs
        # still hit SUN_ORB_PHANTOM_MAX_VISITS and enter cooldown.
        orb_set = set(orbs)
        for cell in list(self.state.orb_visit_counts.keys()):
            if cell not in orb_set:
                last_ts = self.state.orb_last_visit_ts.get(cell)
                if last_ts is None:
                    self.state.orb_last_visit_ts[cell] = now
                elif now - last_ts >= SUN_ORB_PHANTOM_COOLDOWN_S:
                    self.state.orb_visit_counts.pop(cell, None)
                    self.state.orb_last_visit_ts.pop(cell, None)

        filtered: list[tuple[int, int]] = []
        for cell in orbs:
            if now < self.state.orb_cooldown_until.get(cell, 0.0):
                continue
            if self.state.orb_visit_counts.get(cell, 0) >= SUN_ORB_PHANTOM_MAX_VISITS:
                self.state.orb_cooldown_until[cell] = now + SUN_ORB_PHANTOM_COOLDOWN_S
                self.state.orb_visit_counts.pop(cell, None)
                self.state.orb_last_visit_ts.pop(cell, None)
                continue
            filtered.append(cell)
        return filtered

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
            "threats": threats,
            "spudow": self.state.spudow_triggered,
            "actions": self.state.actions,
            "last": self.state.last_action,
            "trophies": len(self.state.trophies),
        }
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    def _tick(self, fr, shm, tcp, now, elapsed, obs: Observation):
        mowers, row_has_zombie, earliest_col = obs.mowers, obs.threatened, obs.earliest
        orbs = self._filter_sun_orbs(obs.orbs, now)
        # Auto reward-card / zombie-note pickup to trigger Victory immediately.
        wave_prog = obs.wave
        final_wave_ready = wave_prog >= REWARD_FINAL_WAVE_PROGRESS
        quiet_late = elapsed >= REWARD_MIN_ELAPSED_S and not any(
            row_has_zombie.values()
        )
        if final_wave_ready or quiet_late:
            rcell = detect_reward_card(
                fr.bgr,
                self.ref_empty,
                self.lawn,
                self.centers,
                self.state.planted,
            )
            if rcell is not None:
                if rcell == self.state.reward_candidate:
                    required_wait = (
                        REWARD_FINAL_WAVE_STATIONARY_S
                        if final_wave_ready
                        else REWARD_STATIONARY_S
                    )
                    if (
                        self.state.reward_candidate_since is not None
                        and now - self.state.reward_candidate_since
                        >= required_wait
                        and now - self.state.last_reward_click_ts
                        >= REWARD_CLICK_COOLDOWN_S
                    ):
                        self.collect_reward_card(
                            shm, tcp, rcell[0], rcell[1], now
                        )
                        return
                else:
                    self.state.reward_candidate = rcell
                    self.state.reward_candidate_since = now
            else:
                self.state.reward_candidate = None
                self.state.reward_candidate_since = None
        else:
            self.state.reward_candidate = None
            self.state.reward_candidate_since = None

        # 1. Always execute a ready plant action first (emergency, urgent defense,
        #    economy, or proactive 5-lane build) so sun orbs never starve planting!
        action = self.choose_action(fr.bgr, row_has_zombie, earliest_col)
        if action is not None:
            plant_name, r, c = action
            self.plant(shm, tcp, fr.bgr, plant_name, r, c)

        # 2. Then pick up up to 2 detected sun orbs (or occasional fallback sweep).
        if orbs:
            collected = self.collect_sun_orbs(shm, tcp, orbs[:2], now)
            if collected == 0 and action is None:
                self.sweep_sun(tcp, now, shm=shm)
        elif action is None:
            self.sweep_sun(tcp, now, shm=shm)

        if now - self.state.last_status_ts >= 5.0:
            self.state.last_status_ts = now
            self._emit_status(elapsed, mowers, earliest_col, orbs)


    def _summary_fields(self):
        return {"spudow_triggered": self.state.spudow_triggered}

    def run(self) -> dict[str, Any]:
        """Run the closed-loop player until victory, timeout, or anchor loss."""
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

        start = time.monotonic()
        stop_reason = "timeout"
        expired_ticks = 0
        stop_detail = ""
        saved_stop_frame: str | None = None

        try:
            with ShmReader(self.shm_path) as shm, self._controller(shm) as tcp:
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
                    if rmse >= ANCHOR_RMSE_MAX and not anchor_occluded_by_fx(fr.bgr, self.anchor):
                        if self.state.anchor_lost_since is None:
                            self.state.anchor_lost_since = now
                        elif now - self.state.anchor_lost_since >= ANCHOR_LOST_SECONDS:
                            stop_reason, stop_detail = self._classify_anchor_loss(fr.bgr)
                            saved_stop_frame = str(_save_frame(f"stop_{stop_reason}", fr.bgr))
                            break
                        time.sleep(0.15)
                        continue
                    self.state.anchor_lost_since = None

                    # Pulse L3 once (1.5x) or twice (2.0x) on the first verified active lawn frame.
                    if self.turbo and not self.state.turbo_enabled:
                        self.state.turbo_enabled = True
                        if self.execute and self.turbo_steps > 0:
                            for _ in range(self.turbo_steps):
                                tcp.pulse(["l3"], hold_ms=80, after_ms=220)
                            self.state.last_action = f"turbo_{self.turbo_steps}"
                            continue

                    # Active lawn frame: update perceptions (never run sun OCR and
                    # trophy OCR on the same tick so we stay within the freshness budget).
                    interval = SUN_OCR_INTERVAL if self.state.sun_initialized else 0.5
                    if now - self.state.last_sun_ocr_ts >= interval:
                        self._read_sun(fr.bgr)
                        self.state.last_sun_ocr_ts = time.monotonic()
                    else:
                        self._check_trophy_popup(fr.bgr, now)
                    # OCR can take longer than the bridge freshness budget; refresh
                    # the frame instead of throwing away the entire tick.
                    if not current(fr):
                        fr = self._read_fresh(shm, timeout=1.0)
                        if fr is None or not self._input_allowed(fr):
                            expired_ticks += 1
                            now = time.monotonic()
                            if now - self.state.last_status_ts >= 5.0:
                                self.state.last_status_ts = now
                                print(
                                    json.dumps(
                                        {
                                            "t": round(now - start, 1),
                                            "event": "expired_tick",
                                            "expired_ticks": expired_ticks,
                                            "sun": self.state.last_sun,
                                            "planted": len(self.state.planted),
                                            "actions": self.state.actions,
                                            "last": self.state.last_action,
                                        },
                                        ensure_ascii=False,
                                    ),
                                    flush=True,
                                )
                            continue
                        now = time.monotonic()
                    self._reconcile_planted(fr.bgr, now)
                    obs = observe(fr.bgr, self.ref_empty, self.lawn, self.centers,
                                  self.state.planted)
                    try:
                        self._tick(fr, shm, tcp, now, elapsed, obs)
                    except ObservationExpired:
                        expired_ticks += 1
                        now = time.monotonic()
                        if now - self.state.last_status_ts >= 5.0:
                            self.state.last_status_ts = now
                            self._emit_status(now - start, obs.mowers, obs.earliest, obs.orbs)
                        continue

                    if not self.execute:
                        # Single clean dry-run observation cycle unless user wants full watch.
                        if elapsed >= min(self.seconds, 5.0):
                            stop_reason = "dry_run"
                            break

                    time.sleep(0.04)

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
            "turbo": self.turbo,
            "sun": self.state.last_sun,
            "planted": len(self.state.planted),
            "actions": self.state.actions,
            "trophies": self.state.trophies,
            "stop_screenshot": saved_stop_frame,
            "expired_ticks": expired_ticks,
        }
        summary.update(self._summary_fields())
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Day-Level Auto-Player for PvZ: Replanted (PS5)."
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
        "--mode",
        choices=("clear", "spudow", "sunny_days", "last_mown", "night_no_shroom", "night"),
        default="spudow",
        help="Strategy mode (default: spudow)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=360.0,
        help="Max run duration in seconds (default: 360)",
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
        default=2,
        choices=(0, 1, 2),
        help="Number of L3 presses at start: 1=1.5x, 2=2.0x (default: 2)",
    )
    parser.add_argument("--shm-path", default=None, help="Override pvz-bridge SHM path")
    parser.add_argument("--host", default=None, help="Override pvz-bridge TCP host")
    parser.add_argument("--port", type=int, default=None, help="Override pvz-bridge TCP port")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deck = [part.strip() for part in args.deck.split(",") if part.strip()]
    player = DayAutoPlayer(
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
