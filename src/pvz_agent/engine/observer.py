"""Assemble single-frame observations. No OCR, disk or network in the guard."""
from math import hypot
from pathlib import Path

import cv2
import numpy as np

from ..calibration import Patches, profile_geometry
from ..control.grid_servo import Feedback
from ..control.watchdog import GuardFrame
from ..planner.cards import constraints_for_trophy, is_plant_allowed
from ..vision.common import Rect
from ..vision.hud_parser import HudParser, Weather, fingerprint24
from .arcade import Arcade
from .tactical import COSTS, Action, Board, Card, Tactics, Threat, Tile


class Observer:
    def __init__(self, root: Path, config: dict):
        self.cfg = config
        self.mode = config.get("mode", "lawn")
        hud, self.lawn, self.centers = profile_geometry(config)
        self.terrain = self.lawn.terrain.value
        self.rows = self.lawn.rows
        self.settle = float(config.get("settle_ms", 350)) / 1000
        if not 0.05 <= self.settle <= 10:
            raise ValueError("settle_ms outside 50..10000")
        self.deck = config.get("deck", [])
        self.belt = {name: fingerprint24(Patches._image(root / filename))
                     for name, filename in config.get("conveyor", {}).items()}
        if not self.belt and config.get("conveyor_plants"):
            from ..gamedata import get_visual_templates

            self.belt = get_visual_templates().plant_fingerprints(config["conveyor_plants"])
        self._classify_zombies = bool(config.get("classify_zombies", False))
        self._zombie_candidates = tuple(config.get("level_zombies") or ())
        self._zombie_min_score = float(config.get("zombie_match_threshold", 0.55))
        self._visual_templates = None
        if self._classify_zombies:
            from ..gamedata import get_visual_templates

            vt = get_visual_templates()
            if vt.available:
                self._visual_templates = vt
        self.slots = hud.slot_count
        self.hud = HudParser(lang=config.get("lang", "zh_CN"), calibration=hud)
        self.patches = Patches(root, config, self.centers)
        self.arcade = Arcade(config, self.patches, self.centers) if self.mode != "lawn" else None
        policy = dict(config.get("policy", {}))
        if "trophy" in config:
            rules = constraints_for_trophy(config["trophy"])
            policy["forbidden"] = set(policy.get("forbidden", ())) | {
                name for name in COSTS if not is_plant_allowed(name, rules)}
        self.tactics = Tactics(**policy)
        self._sun_roi = self._sun = None

    def guard(self, frame, watch):
        bgr = frame.bgr
        if not self.patches.active(bgr):
            return GuardFrame(frame.seq, (), active=False)
        mowers = self.lawn.mowers(bgr) if watch == "mowers" else ()
        return GuardFrame(frame.seq, mowers, tuple(t.col for t in self.lawn.threats(bgr)))

    def feedback(self, frame):
        bgr = frame.bgr
        if not self.patches.active(bgr):
            return Feedback(frame.seq, active=False)
        return Feedback(frame.seq, self.lawn.cursor(bgr), self.hud.selected_slot(bgr),
                        self.patches.reticle(bgr))

    def _balance(self, bgr):
        # Counter OCR only on change. Do not carry an old value past a failed read.
        roi = self.hud.calibration.sun_roi.crop(bgr)
        if self._sun is None or cv2.norm(roi, self._sun_roi, cv2.NORM_INF) > 8:
            self._sun = self.hud.sun(bgr)
            self._sun_roi = roi.copy()
        return self._sun

    def _cards(self, bgr):
        if self.belt:
            for i, icon in enumerate(self.hud.conveyor_icons(bgr)[:self.slots], 1):
                scores = sorted((float(np.sum(icon.fingerprint * ref)), name)
                                for name, ref in self.belt.items())
                if scores[-1][0] >= .92 and (len(scores) == 1 or scores[-2][0] < .90):
                    yield Card(scores[-1][1], i, 0)
        else:
            for i, name in enumerate(self.deck, 1):
                yield Card(name, i, COSTS.get(name, 0), self.hud.slot_ready(bgr, i))

    def _tiles(self, bgr):
        plants = self.patches.scan(bgr, "plant")
        bases = self.patches.scan(bgr, "base")
        asleep = self.patches.scan(bgr, "asleep")
        ready = self.patches.scan(bgr, "cob_ready") if "reticle" in self.patches.layers else {}
        shells = {(p.row, p.col): 1 - p.damage for p in self.lawn.pumpkins(bgr)}
        return {k: Tile("" if plants.get(k) == "empty" else plants.get(k, "unknown"),
                        bases.get(k, ""), k in asleep, shells.get(k), k in ready)
                for k in self.centers}

    def _collect(self, bgr):
        cell = self.lawn.cursor(bgr)
        if not cell:
            return None
        cx, cy = self.centers[cell]
        targets = self.lawn.coin_centroids(bgr) + self.lawn.sun_centroids(bgr)
        if targets:
            x, y = min(targets, key=lambda p: hypot(p[0] - cx, p[1] - cy))
            factor = 24000 / max(20., hypot(x - cx, y - cy))
            return Action("sweep", cell, target=(round((x - cx) * factor), round((y - cy) * factor)))
        return None

    def _classify_threat_kind(self, bgr: np.ndarray, row: int, col: int) -> str:
        if self._visual_templates is None:
            return "zombie"
        cx, cy = self.centers[(row, col)]
        half_w = int(round(self.lawn.calibration.cell_width * 0.5))
        half_h = int(round(self.lawn.calibration.cell_height * 0.65))
        x0 = max(0, cx - half_w)
        x1 = min(bgr.shape[1], cx + half_w)
        y0 = max(0, cy - half_h)
        y1 = min(bgr.shape[0], cy + half_h)
        if x1 <= x0 or y1 <= y0:
            return "zombie"
        matches = self._visual_templates.match_zombie_crop(
            bgr[y0:y1, x0:x1],
            candidates=self._zombie_candidates or None,
            top_k=1,
        )
        if matches and matches[0][1] >= self._zombie_min_score:
            return matches[0][0]
        return "zombie"

    def decide(self, bgr):
        threats = tuple(
            Threat(
                t.row,
                t.col,
                kind=self._classify_threat_kind(bgr, t.row, t.col),
                hp=t.score,
            )
            for t in self.lawn.zombies(bgr)
        )
        cards = tuple(self._cards(bgr))
        if self.arcade:
            slots = {c.name: c.slot for c in cards if c.ready}
            sun = self._balance(bgr) if self.mode == "i_zombie" else None
            return self.arcade.decide(bgr, threats, sun, slots)
        cloudy = None
        if self.cfg.get("cloudy_day"):
            weather = self.hud.weather(bgr)
            if weather == Weather.UNKNOWN:
                return None
            cloudy = weather == Weather.CLOUDY
        sun = 0 if self.belt else self._balance(bgr)
        if sun is not None:
            flags = self.cfg.get("flags", 0)
            if "flags_roi" in self.cfg:
                flags = self.hud._read_counter(bgr, Rect(*self.cfg["flags_roi"]), ())
                if flags is None:
                    return None
            if self.tactics.endless and flags >= 40:
                return Action("stop", (1, 1), reason="40_flags")
            board = Board(self.terrain, sun, cards, self._tiles(bgr), threats, cloudy,
                          bool(self.belt), flags)
            action = self.tactics.decide(board)
            if action:
                return action
        return self._collect(bgr) if self.cfg.get("collect") else None

    def world(self, bgr):
        """Adapt a verified macro frame; unknown screens never authorize input."""
        from .macros import GardenPlant, PlantedPlant, WorldState, Zombie

        if not self.patches.active(bgr):
            return None
        markers = self.patches.markers
        screens = markers(bgr, "screen:")
        if not screens and not any(k.startswith("screen:") for k in self.patches.ui):
            screens = [self.hud.classifier.classify(bgr).value]
        if len(screens) != 1 or screens[0] == "unknown":
            return None
        screen = "level" if screens[0] == "lawn" else screens[0]
        state = WorldState(screen=screen, level_cleared=screen == "victory",
                           unlocked_trophies=tuple(markers(bgr, "trophy:")))
        selections = markers(bgr, "selected:")
        if len(selections) == 1:
            state.menu_selection = selections[0]
        state.retro_flags = {name: True for name in markers(bgr, "enabled:")}
        if screen == "level":
            cards = tuple(self._cards(bgr))
            tray = [""] * self.slots
            for card in cards:
                if card.ready and card.name not in self.tactics.forbidden:
                    tray[card.slot - 1] = card.name
            state.seeds = tuple(tray)
            state.zombies = tuple(Zombie(t.row, t.col) for t in self.lawn.zombies(bgr))
            state.plants = tuple(PlantedPlant(r, c, tile.plant, tile.asleep)
                                 for (r, c), tile in self._tiles(bgr).items() if tile.plant)
            state.coins_on_lawn = len(self.lawn.coin_centroids(bgr))
            if not self.cfg["macro"].startswith("t0_"):
                state.sun = self._balance(bgr)
                if state.sun is None:
                    return None
        if screen in ("shop", "tree", "tree_of_wisdom"):
            state.coins = self.hud.coins(bgr)
        for key, roi in self.cfg.get("counters", {}).items():
            if key not in ("tree_height", "tree_food", "coins_collected", "mowers_used"):
                raise ValueError(f"unsupported counter: {key}")
            value = self.hud._read_counter(bgr, Rect(*roi), ())
            if value is None:
                return None
            setattr(state, key, value)
        if screen in ("tree", "tree_of_wisdom", "shop") and (
                state.tree_food is None or state.coins is None):
            return None  # missing OCR is not a request to buy food
        if screen in ("zen", "zen_garden"):
            if not state.menu_selection:
                return None
            state.garden_selection = int(state.menu_selection)
            garden = []
            for i, name in enumerate(self.cfg.get("garden", []), 1):
                needs = markers(bgr, f"need:{i}:")
                sell = self.cfg.get("sell_duplicates") is True and str(i) in markers(bgr, "duplicate:")
                garden.append(GardenPlant(i, name, tuple(needs), sell))
            state.garden = tuple(garden)
        return state
