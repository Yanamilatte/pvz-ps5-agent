#!/usr/bin/env python3
"""Closed-loop Seed Picker & Level Chainer for PvZ: Replanted (PS5, 1280x720).

Pure-OpenCV (<2ms) detectors calibrated on real PS5 1280x720 seed-select frames:
- ``count_filled_slots(frame, max_slots=7)``: counts filled cards in the top
  seed bank.
- ``detect_chooser_cursor(frame)``: locates the 1-based ``(row, col)``
  (rows 1..6, cols 1..8) of the hovered plant in the brown seed-chooser grid via
  the bright yellow top-center pointer triangle.
- ``is_rock_button_ready(frame)``: detects the lit ``□ 躁起来吧！`` button at
  the bottom of the chooser across both Day and Night backgrounds.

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

import cv2
import numpy as np

from pvz_agent.automation.frames import FreshFrames
from pvz_agent.transport.shm_reader import Frame, ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision.common import validate_frame
from pvz_agent.vision.screen_classifier import ScreenClassifier

# ---------------------------------------------------------------------------
# Calibrated 1280x720 seed-select geometry constants
# ---------------------------------------------------------------------------

# Top seed bank: slots 1..10 start at x=114 with stride 69.5px, card width 62px.
TOP_BANK_X0 = 114.0
TOP_BANK_STRIDE_X = 69.5
TOP_BANK_CARD_W = 62
TOP_BANK_Y0 = 18
TOP_BANK_Y1 = 104
TOP_BANK_HDR_Y0 = 20
TOP_BANK_HDR_Y1 = 30

# Chooser grid: 6 rows x 8 cols of seed cards inside the brown panel.
CHOOSER_ROWS = 6
CHOOSER_COLS = 8
CHOOSER_COL1_CX = 67.0
CHOOSER_STRIDE_X = 66.6
CHOOSER_ROW1_Y0 = 169.0
CHOOSER_STRIDE_Y = 84.0
CHOOSER_POINTER_HALF_W = 12
CHOOSER_POINTER_DY_TOP = -2
CHOOSER_POINTER_DY_BOT = 10
CHOOSER_POINTER_MIN_PX = 15

# Yellow pointer HSV thresholds (bright yellow downward triangle on white header).
POINTER_H_MIN = 22
POINTER_H_MAX = 34
POINTER_S_MIN = 170
POINTER_V_MIN = 210

# Bottom "□ 躁起来吧！" rock button region.
ROCK_X0, ROCK_X1 = 212, 424
ROCK_Y0, ROCK_Y1 = 670, 716
# Relative offsets inside the cropped rock-button ROI:
ROCK_TOP_SLICE = (slice(2, 16), slice(8, 203))      # y=672..686, x=220..415
ROCK_MID_SLICE = (slice(10, 36), slice(43, 198))    # y=680..706, x=255..410
ROCK_ICON_SLICE = (slice(10, 36), slice(10, 36))    # y=680..706, x=222..248

# Chooser dark-brown interior reference BGR (used for fast screen check).
CHOOSER_BG_BGR = np.array([11.1, 27.0, 67.0], dtype=np.float32)

# OCR keywords for screen transitions & dialogs.
SEED_SELECT_KEYWORDS: tuple[str, ...] = ("选择你的植物", "躁起来")
WARNING_DIALOG_KEYWORDS: tuple[str, ...] = (
    "没有选择",
    "你确定",
    "确定要",
    "警告",
    "不使用",
    "没有带",
    "没带",
)
LAWN_BLOCK_KEYWORDS: tuple[str, ...] = (
    "开种",
    "选择你的植物",
    "载入中",
    "准备",
    "安放",
    "躁起来",
)


# ---------------------------------------------------------------------------
# Pure-OpenCV (<2ms) detectors
# ---------------------------------------------------------------------------


def count_filled_slots(frame: np.ndarray, max_slots: int = 7) -> int:
    """Return the exact integer count of filled seed cards in the top bank.

    Inspects slots ``1..max_slots`` from left to right.  Filled cards have high
    internal value contrast (``std_v >= 35``), high bright-pixel fraction
    (``V > 140`` >= 0.30), and a low-saturation white/cream top header strip
    (``hdr_s <= 105``, ``hdr_v >= 115``), cleanly distinguishing them from both
    empty brown slots and Day/Night backgrounds beyond the right edge of the
    seed bank.
    """
    validate_frame(frame)
    slots = max(0, min(int(max_slots), 10))
    if slots == 0:
        return 0

    x_start = int(TOP_BANK_X0)
    x_end = min(
        frame.shape[1],
        int(round(TOP_BANK_X0 + (slots - 1) * TOP_BANK_STRIDE_X)) + TOP_BANK_CARD_W,
    )
    roi = frame[TOP_BANK_Y0:TOP_BANK_Y1, x_start:x_end]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    hdr_y0 = TOP_BANK_HDR_Y0 - TOP_BANK_Y0
    hdr_y1 = TOP_BANK_HDR_Y1 - TOP_BANK_Y0

    filled = 0
    for idx in range(slots):
        sx0 = int(round(idx * TOP_BANK_STRIDE_X))
        sx1 = sx0 + TOP_BANK_CARD_W
        if sx1 > v_ch.shape[1]:
            break
        slot_v = v_ch[:, sx0:sx1]
        std_v = float(slot_v.std())
        if std_v < 35.0:
            continue
        bright_frac = float((slot_v > 140).mean())
        if bright_frac < 0.30:
            continue
        hdr_s = float(s_ch[hdr_y0:hdr_y1, sx0 + 6 : sx1 - 6].mean())
        hdr_v = float(v_ch[hdr_y0:hdr_y1, sx0 + 6 : sx1 - 6].mean())
        if hdr_s <= 105.0 and hdr_v >= 115.0:
            filled += 1

    return filled


def detect_chooser_cursor(frame: np.ndarray) -> tuple[int, int] | None:
    """Return 1-based ``(row, col)`` (rows 1..6, cols 1..8) of the hovered card.

    Detects the bright yellow downward pointer triangle at the top-center of
    the currently hovered seed card in the brown chooser grid.  Returns ``None``
    if no pointer triangle is visible (e.g. not on seed select).
    """
    validate_frame(frame)

    # Crop only the chooser grid header bands (rows 1..6, cols 1..8).
    gx0 = int(round(CHOOSER_COL1_CX - CHOOSER_POINTER_HALF_W))
    gx1 = int(
        round(
            CHOOSER_COL1_CX
            + (CHOOSER_COLS - 1) * CHOOSER_STRIDE_X
            + CHOOSER_POINTER_HALF_W
        )
    )
    gy0 = int(round(CHOOSER_ROW1_Y0 + CHOOSER_POINTER_DY_TOP))
    gy1 = int(
        round(
            CHOOSER_ROW1_Y0
            + (CHOOSER_ROWS - 1) * CHOOSER_STRIDE_Y
            + CHOOSER_POINTER_DY_BOT
        )
    )

    roi = frame[gy0:gy1, gx0:gx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    yel = (
        (h >= POINTER_H_MIN)
        & (h <= POINTER_H_MAX)
        & (s >= POINTER_S_MIN)
        & (v >= POINTER_V_MIN)
    )

    best_count = 0
    best_pos: tuple[int, int] | None = None

    for r in range(1, CHOOSER_ROWS + 1):
        py0 = int(round(CHOOSER_ROW1_Y0 + (r - 1) * CHOOSER_STRIDE_Y + CHOOSER_POINTER_DY_TOP)) - gy0
        py1 = py0 + (CHOOSER_POINTER_DY_BOT - CHOOSER_POINTER_DY_TOP)
        for c in range(1, CHOOSER_COLS + 1):
            pcx = int(round(CHOOSER_COL1_CX + (c - 1) * CHOOSER_STRIDE_X)) - gx0
            px0 = pcx - CHOOSER_POINTER_HALF_W
            px1 = pcx + CHOOSER_POINTER_HALF_W
            cnt = int(yel[py0:py1, px0:px1].sum())
            if cnt > best_count:
                best_count = cnt
                best_pos = (r, c)

    if best_count >= CHOOSER_POINTER_MIN_PX:
        return best_pos
    return None


def is_rock_button_ready(frame: np.ndarray) -> bool:
    """Return ``True`` when the ``□ 躁起来吧！`` button is lit at the bottom."""
    validate_frame(frame)
    roi = frame[ROCK_Y0:ROCK_Y1, ROCK_X0:ROCK_X1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    warm = (h >= 4) & (h <= 24) & (s >= 100) & (v >= 105)
    top_warm = float(warm[ROCK_TOP_SLICE].mean())
    if top_warm < 0.70:
        return False

    mid_warm = float(warm[ROCK_MID_SLICE].mean())
    if mid_warm < 0.55:
        return False

    mid_bgr = roi[ROCK_MID_SLICE]
    mean_b, mean_g, mean_r = mid_bgr.mean(axis=(0, 1))
    if float(mean_r - mean_g) < 52.0 or float(mean_r - mean_b) < 75.0:
        return False

    icon_s = s[ROCK_ICON_SLICE]
    icon_v = v[ROCK_ICON_SLICE]
    icon_white = float(((icon_v > 200) & (icon_s < 60)).mean())
    return icon_white >= 0.15


def is_seed_select_screen(frame: np.ndarray) -> bool:
    """Fast (<0.5ms) OpenCV check for whether the seed-chooser panel is open."""
    validate_frame(frame)
    if detect_chooser_cursor(frame) is not None:
        return True
    # Check chooser dark-brown panel interior (bottom-right area, empty on early levels).
    patch = frame[560:630, 420:520].mean(axis=(0, 1))
    if float(np.max(np.abs(patch - CHOOSER_BG_BGR))) < 14.0:
        return True
    return False


# ---------------------------------------------------------------------------
# Closed-loop Seed Picker & Level Chainer
# ---------------------------------------------------------------------------


def parse_targets(spec: str) -> list[tuple[int, int]]:
    """Parse ``"1,1;1,2;2,3"`` into a list of 1-based ``(row, col)`` tuples."""
    targets: list[tuple[int, int]] = []
    for raw in spec.split(";"):
        token = raw.strip()
        if not token:
            continue
        parts = [p.strip() for p in token.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Invalid target '{token}'; expected 'row,col'")
        r, c = int(parts[0]), int(parts[1])
        if not (1 <= r <= CHOOSER_ROWS and 1 <= c <= CHOOSER_COLS):
            raise ValueError(
                f"Target ({r},{c}) out of range (rows 1..{CHOOSER_ROWS}, cols 1..{CHOOSER_COLS})"
            )
        targets.append((r, c))
    if not targets:
        raise ValueError("No valid targets parsed from --targets")
    return targets


class SeedPicker(FreshFrames):
    """Closed-loop PS5 seed picker and level-start chainer."""

    def __init__(
        self,
        *,
        execute: bool = False,
        shm_path: str | None = None,
        host: str | None = None,
        port: int | None = None,
        lang: str = "zh_CN",
    ) -> None:
        self.execute = execute
        self.shm_path = shm_path
        self.host = host
        self.port = port
        self.lang = lang
        self._classifier: ScreenClassifier | None = None
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _get_classifier(self) -> ScreenClassifier:
        if self._classifier is None:
            self._classifier = ScreenClassifier(lang=self.lang)
        return self._classifier

    def _ocr_text(self, frame: np.ndarray) -> str:
        tokens = self._get_classifier().ocr(frame)
        return " ".join(t.text for t in tokens)

    def _input_allowed(self, frame: Frame) -> bool:
        return (is_seed_select_screen(frame.bgr) or is_rock_button_ready(frame.bgr)
                or frame.seq == getattr(self, "_warning_seq", None))

    def _emit(self, event: str, **payload: Any) -> None:
        print(json.dumps({"event": event, **payload}, ensure_ascii=False), flush=True)

    def move_cursor_to(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        target_row: int,
        target_col: int,
        *,
        max_steps: int = 24,
    ) -> tuple[bool, Frame | None]:
        """Move chooser cursor closed-loop via D-pad until ``cur == (tr, tc)``."""
        last_seq = 0
        stuck_axis: str | None = None

        for step in range(max_steps):
            if self._stop_requested:
                return False, None
            fr = self._read_fresh(shm, min_seq=last_seq, timeout=1.5)
            if fr is None:
                return False, None
            last_seq = fr.seq
            cur = detect_chooser_cursor(fr.bgr)
            if cur == (target_row, target_col):
                return True, fr

            if not self.execute:
                self._emit(
                    "dry_run_move",
                    step=step,
                    cur=cur,
                    target=[target_row, target_col],
                )
                return False, fr

            if cur is None:
                # Brief settle or nudge if cursor temporarily faded during animation.
                time.sleep(0.12)
                fr2 = self._read_fresh(shm, min_seq=last_seq + 1, timeout=1.0)
                if fr2 is None:
                    return False, None
                last_seq = fr2.seq
                cur = detect_chooser_cursor(fr2.bgr)
                if cur == (target_row, target_col):
                    return True, fr2
                if cur is None:
                    tcp.pulse(["dpad_left"], hold_ms=65, after_ms=180)
                    last_seq += 1
                    continue

            r, c = cur
            dr = target_row - r
            dc = target_col - c

            # When moving DOWN to a possibly ragged lower row, align column first
            # unless horizontal movement just failed to move.
            if dr > 0 and dc != 0 and stuck_axis != "h":
                btn = "dpad_right" if dc > 0 else "dpad_left"
                axis = "h"
            elif dr != 0 and stuck_axis != "v":
                btn = "dpad_down" if dr > 0 else "dpad_up"
                axis = "v"
            elif dc != 0:
                btn = "dpad_right" if dc > 0 else "dpad_left"
                axis = "h"
            else:
                btn = "dpad_down" if dr > 0 else "dpad_up"
                axis = "v"

            tcp.pulse([btn], hold_ms=60, after_ms=190)
            last_seq += 1

            fr_after = self._read_fresh(shm, min_seq=last_seq, timeout=1.2)
            if fr_after is not None:
                last_seq = fr_after.seq
                new_cur = detect_chooser_cursor(fr_after.bgr)
                if new_cur == (target_row, target_col):
                    return True, fr_after
                if new_cur == cur:
                    stuck_axis = axis
                else:
                    stuck_axis = None

        fr = self._read_fresh(shm, min_seq=last_seq, timeout=1.0)
        ok = fr is not None and detect_chooser_cursor(fr.bgr) == (target_row, target_col)
        return ok, fr

    def pick_target(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        target_row: int,
        target_col: int,
        slots: int,
    ) -> bool:
        """Move to ``(target_row, target_col)``, press ``cross``, verify slot count rises."""
        ok, fr = self.move_cursor_to(shm, tcp, target_row, target_col)
        if not ok or fr is None:
            self._emit(
                "pick_move_failed",
                target=[target_row, target_col],
                cur=detect_chooser_cursor(fr.bgr) if fr is not None else None,
            )
            return False

        before = count_filled_slots(fr.bgr, max_slots=slots)
        if not self.execute:
            self._emit(
                "dry_run_pick",
                target=[target_row, target_col],
                before_slots=before,
            )
            return True

        last_seq = fr.seq
        for attempt in range(1, 5):
            tcp.pulse(["cross"], hold_ms=110, after_ms=320)
            last_seq += 1

            # Poll 4x (~0.48s total) for the flying card to land in the top seed bank
            # (avoids double-pressing cross while the card is mid-flight).
            after = before
            for poll_idx in range(4):
                if self._stop_requested:
                    break
                if poll_idx > 0:
                    time.sleep(0.12)
                fr_post = self._read_fresh(shm, min_seq=last_seq, timeout=0.5)
                if fr_post is None:
                    continue
                last_seq = fr_post.seq + 1
                after = count_filled_slots(fr_post.bgr, max_slots=slots)
                if after > before:
                    self._emit(
                        "picked",
                        target=[target_row, target_col],
                        before=before,
                        after=after,
                        attempt=attempt,
                    )
                    return True

            self._emit(
                "pick_retry",
                target=[target_row, target_col],
                before=before,
                after=after,
                attempt=attempt,
            )
            # Re-verify cursor is still on target before retrying cross, and
            # check whether the card finished landing in the meantime so we
            # never double-toggle (unpick) an already-picked card.
            ok, fr_re = self.move_cursor_to(shm, tcp, target_row, target_col)
            if not ok or fr_re is None:
                return False
            after_re = count_filled_slots(fr_re.bgr, max_slots=slots)
            if after_re > before:
                self._emit(
                    "picked",
                    target=[target_row, target_col],
                    before=before,
                    after=after_re,
                    attempt=attempt,
                )
                return True
            last_seq = fr_re.seq

        return False

    def _is_warning_dialog(self, ocr_text: str) -> bool:
        if any(kw in ocr_text for kw in WARNING_DIALOG_KEYWORDS):
            return True
        if "是" in ocr_text and ("否" in ocr_text or "取消" in ocr_text or "确定" in ocr_text):
            return True
        return False

    def _still_on_seed_select(self, frame: np.ndarray, ocr_text: str | None = None) -> bool:
        if is_seed_select_screen(frame):
            return True
        txt = ocr_text if ocr_text is not None else self._ocr_text(frame)
        return any(kw in txt for kw in SEED_SELECT_KEYWORDS)

    def press_rock_and_confirm(
        self,
        shm: ShmReader,
        tcp: TcpClient,
        *,
        confirm_warning: bool = False,
        ready_timeout: float = 1.5,
        max_attempts: int = 3,
    ) -> bool:
        """Wait up to 1.5s for ``□ 躁起来吧！``, press ``square``, verify exit."""
        deadline = time.monotonic() + ready_timeout
        ready = False
        last_seq = 0
        while time.monotonic() < deadline and not self._stop_requested:
            fr = self._read_fresh(shm, min_seq=last_seq, timeout=0.5)
            if fr is None:
                continue
            last_seq = fr.seq
            if is_rock_button_ready(fr.bgr):
                ready = True
                break
            time.sleep(0.05)

        self._emit("rock_ready_check", ready=ready)
        if not self.execute or not ready:
            return ready

        for attempt in range(1, max_attempts + 1):
            tcp.pulse(["square"], hold_ms=140, after_ms=1200)
            last_seq += 1

            fr = self._read_fresh(shm, min_seq=last_seq, timeout=2.0)
            if fr is None:
                return False
            last_seq = fr.seq

            txt = self._ocr_text(fr.bgr)
            if confirm_warning and self._is_warning_dialog(txt):
                self._emit("warning_dialog_confirm", attempt=attempt, ocr=txt[:120])
                self._warning_seq = fr.seq
                tcp.pulse(["cross"], hold_ms=80, after_ms=900)
                last_seq += 1
                fr2 = self._read_fresh(shm, min_seq=last_seq, timeout=2.0)
                if fr2 is None:
                    return False
                last_seq = fr2.seq
                fr = fr2
                txt = self._ocr_text(fr.bgr)

            if not self._still_on_seed_select(fr.bgr, txt):
                self._emit("left_seed_select", attempt=attempt, ocr=txt[:120])
                return True

            if not is_rock_button_ready(fr.bgr):
                return False
            self._emit("rock_retry", attempt=attempt, ocr=txt[:120])

        return False

    def wait_for_active_lawn(
        self,
        shm: ShmReader,
        *,
        out_path: Path,
        timeout: float = 25.0,
    ) -> bool:
        """Wait until active lawn appears (``菜单`` without seed/loading/RSP) and save."""
        deadline = time.monotonic() + timeout
        last_seq = 0
        consecutive_ok = 0

        while time.monotonic() < deadline and not self._stop_requested:
            fr = self._read_fresh(shm, min_seq=last_seq, timeout=1.5)
            if fr is None:
                time.sleep(0.1)
                continue
            last_seq = fr.seq + 1

            if is_seed_select_screen(fr.bgr):
                consecutive_ok = 0
                time.sleep(0.2)
                continue

            txt = self._ocr_text(fr.bgr)
            has_menu = "菜单" in txt
            blocked = any(kw in txt for kw in LAWN_BLOCK_KEYWORDS)
            if has_menu and not blocked:
                consecutive_ok += 1
                if consecutive_ok >= 2:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_path), fr.bgr)
                    self._emit(
                        "active_lawn_saved",
                        path=str(out_path),
                        ocr=txt[:120],
                    )
                    return True
                time.sleep(0.2)
            else:
                consecutive_ok = 0
                time.sleep(0.25)

        self._emit("wait_lawn_timeout", timeout=timeout)
        return False

    def run(
        self,
        *,
        targets: list[tuple[int, int]],
        slots: int,
        confirm_warning: bool = False,
        wait_lawn_out: Path | None = None,
        wait_lawn_timeout: float = 25.0,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "ok": False,
            "execute": self.execute,
            "targets": [[r, c] for r, c in targets],
            "slots": slots,
            "picked": 0,
            "rock_confirmed": False,
            "lawn_saved": None,
        }

        with ShmReader(self.shm_path) as shm, self._controller(shm) as tcp:
            if self.execute:
                tcp.ping()

            for tr, tc in targets:
                if self._stop_requested:
                    break
                if not self.pick_target(shm, tcp, tr, tc, slots):
                    if not self.execute:
                        # In dry-run mode, report initial state once and stop cleanly.
                        break
                    return result
                result["picked"] += 1

            rock_ok = self.press_rock_and_confirm(
                shm,
                tcp,
                confirm_warning=confirm_warning,
            )
            result["rock_confirmed"] = rock_ok
            if not self.execute:
                result["ok"] = True
                return result
            if not rock_ok:
                return result

            if wait_lawn_out is not None:
                lawn_ok = self.wait_for_active_lawn(
                    shm,
                    out_path=wait_lawn_out,
                    timeout=wait_lawn_timeout,
                )
                if not lawn_ok:
                    return result
                result["lawn_saved"] = str(wait_lawn_out)

            result["ok"] = True
            return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Closed-loop Seed Picker & Level Chainer for PvZ: Replanted (PS5). "
            "Dry-run by default; pass --execute to send PS5 inputs."
        )
    )
    p.add_argument(
        "--targets",
        type=str,
        default=None,
        help='Semicolon-separated 1-based "row,col" targets, e.g. "1,1;1,2;1,3;1,4;2,1;2,2;2,3"',
    )
    p.add_argument(
        "--plants",
        type=str,
        default=None,
        help='Comma-separated plant names/ids/Chinese names resolved via Replanted gamedata, e.g. "sunflower,peashooter,wall_nut"',
    )
    p.add_argument(
        "--level",
        type=str,
        default=None,
        help='Auto-recommend counter-deck targets from Replanted level data, e.g. "3-6" or "cloudy-1"',
    )
    p.add_argument(
        "--slots",
        type=int,
        default=7,
        help="Expected top seed-bank slot count (default: 7)",
    )
    p.add_argument(
        "--confirm-warning",
        action="store_true",
        help="If a no-mushroom/missing-plant warning dialog pops after pressing square, press cross on 是",
    )
    p.add_argument(
        "--wait-lawn-out",
        type=Path,
        default=None,
        help="Wait until active lawn appears after Ready-Set-Plant and save empty-lawn PNG here",
    )
    p.add_argument(
        "--wait-lawn-timeout",
        type=float,
        default=25.0,
        help="Timeout in seconds while waiting for active lawn (default: 25.0)",
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Actually send PS5 controller inputs (required; dry-run otherwise)",
    )
    p.add_argument("--shm", type=str, default=None, help="Optional SHM frame path override")
    p.add_argument("--host", type=str, default=None, help="Optional TCP controller host override")
    p.add_argument("--port", type=int, default=None, help="Optional TCP controller port override")
    p.add_argument(
        "--check-frame",
        type=Path,
        default=None,
        help="Offline mode: run the 3 OpenCV detectors on a local PNG frame and exit (no PS5 connection)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_frame is not None:
        img = cv2.imread(str(args.check_frame.expanduser()))
        if img is None:
            print(f"ERROR: failed to read image: {args.check_frame}", file=sys.stderr)
            return 2
        t0 = time.perf_counter()
        filled = count_filled_slots(img, max_slots=args.slots)
        t1 = time.perf_counter()
        cursor = detect_chooser_cursor(img)
        t2 = time.perf_counter()
        rock = is_rock_button_ready(img)
        t3 = time.perf_counter()
        out = {
            "frame": str(args.check_frame),
            "filled_slots": filled,
            "chooser_cursor": list(cursor) if cursor is not None else None,
            "rock_button_ready": rock,
            "seed_select_screen": is_seed_select_screen(img),
            "ms": {
                "count_filled_slots": round((t1 - t0) * 1000.0, 3),
                "detect_chooser_cursor": round((t2 - t1) * 1000.0, 3),
                "is_rock_button_ready": round((t3 - t2) * 1000.0, 3),
            },
        }
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if args.targets:
        targets = parse_targets(args.targets)
    elif args.plants:
        from pvz_agent.gamedata import resolve_chooser_targets

        plant_list = [p.strip() for p in args.plants.split(",") if p.strip()]
        targets = resolve_chooser_targets(plant_list)
    elif args.level:
        from pvz_agent.gamedata import analyze_level

        analysis = analyze_level(args.level, max_slots=args.slots)
        targets = list(analysis.chooser_targets)
    else:
        parser.error("one of --targets, --plants, or --level is required unless --check-frame is provided")
    picker = SeedPicker(
        execute=args.execute,
        shm_path=args.shm,
        host=args.host,
        port=args.port,
    )

    def _on_signal(signum: int, _frame: Any) -> None:
        picker.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    summary = picker.run(
        targets=targets,
        slots=args.slots,
        confirm_warning=args.confirm_warning,
        wait_lawn_out=args.wait_lawn_out.expanduser() if args.wait_lawn_out else None,
        wait_lawn_timeout=args.wait_lawn_timeout,
    )
    print(json.dumps({"event": "summary", **summary}, ensure_ascii=False), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
