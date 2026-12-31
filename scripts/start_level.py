#!/usr/bin/env python3
"""Recognise known transitions. Dry-run never sends input or writes a reference."""
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import cv2

from pvz_agent.automation.perception import (
    ANCHOR_RMSE_MAX,
    anchor_rmse,
    detect_cursor,
    load_anchor_template,
)
from pvz_agent.automation.frames import FreshFrames, current
from pvz_agent.calibration import profile_geometry
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision.screen_classifier import ScreenClassifier


def transition(text, active):
    if "继续" in text or "载入" in text:
        return "wait"
    if active:
        return "capture" if "游戏结束" not in text else "wait"
    if "游戏结束" in text and "再来一次" in text:
        return "cross"
    if "开始游戏" in text and "泳池" in text:
        return "square"
    return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("profile", type=Path, nargs="?",
                    default=Path("~/.pvz_agent/profiles/night_7slot_calibrated.json"))
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    path = args.profile.expanduser()
    cfg = json.loads(path.read_text())
    _, lawn, centers = profile_geometry(cfg)
    anchor = load_anchor_template(path, cfg)
    clf = ScreenClassifier(lang=cfg.get("lang", "zh_CN"))
    gate = FreshFrames()
    unknown = 0
    out = args.out.expanduser()
    if args.execute and out.exists():
        raise FileExistsError(out)
    with ShmReader() as shm, (TcpClient() if args.execute else nullcontext()) as tcp:
        for _ in range(40):
            fr = gate._read_fresh(shm)
            if fr is None:
                return 1
            txt = " ".join(t.text for t in clf.ocr(fr.bgr))
            cur = detect_cursor(fr.bgr, lawn, centers)
            active = cur is not None and anchor_rmse(fr.bgr, anchor) < ANCHOR_RMSE_MAX
            action = transition(txt, active)
            print(json.dumps({"action": action, "execute": args.execute, "seq": fr.seq}))
            if not args.execute:
                return 0
            unknown = unknown + 1 if action == "unknown" else 0
            if unknown >= 3:
                debug = out.with_name(f"unknown_{time.time_ns()}.png")
                if not cv2.imwrite(str(debug), fr.bgr):
                    raise OSError(debug)
                return 1
            if action in {"wait", "unknown"} or not current(fr):
                time.sleep(0.15)
                continue
            if action != "capture":
                tcp.pulse([action], hold_ms=120, after_ms=2500)
                continue

            dest = "dpad_up" if cur[0] == lawn.rows else "dpad_down"
            tcp.pulse([dest], hold_ms=50, after_ms=200)
            post = gate._read_fresh(shm)
            if post is None or anchor_rmse(post.bgr, anchor) >= ANCHOR_RMSE_MAX:
                return 1
            moved = detect_cursor(post.bgr, lawn, centers)
            if moved is None or moved == cur:
                return 1
            img = fr.bgr.copy()
            cx, cy = centers[cur]
            dx = round(lawn.calibration.cell_width / 2)
            dy = round(lawn.calibration.cell_height / 2)
            area = (slice(max(0, cy-dy), cy+dy), slice(max(0, cx-dx), cx+dx))
            img[area] = post.bgr[area]
            if not cv2.imwrite(str(out), img):
                raise OSError(out)
            return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
