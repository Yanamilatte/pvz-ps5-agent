#!/usr/bin/env python3
"""Passive read-only SHM recorder for studying human PS5 gameplay.

NEVER connects to TCP 1718 or sends any controller inputs.
Samples 1280x720 frames from /tmp/pvz_ps5_frame.shm at --fps (default 5),
logs cursor cell & action changes, and writes an MP4 + JSONL trace.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import cv2

from pvz_agent.automation import perception as pd
from pvz_agent.calibration import profile_geometry
from pvz_agent.transport.shm_reader import ShmReader


def main() -> int:
    ap = argparse.ArgumentParser(description="Passive read-only PS5 gameplay recorder.")
    ap.add_argument("--out-dir", type=Path, default=Path("~/.pvz_agent/recordings/human_demo"))
    ap.add_argument("--profile", type=Path, default=Path("~/.pvz_agent/profiles/night_7slot_calibrated.json"))
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=180.0)
    args = ap.parse_args()

    if not 0 < args.fps <= 60:
        ap.error("--fps must be in (0, 60]")
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    mp4_path = out_dir / f"demo_{ts}.mp4"
    log_path = out_dir / f"demo_{ts}.jsonl"

    cfg = json.loads(args.profile.expanduser().read_text(encoding="utf-8"))
    _, lawn, centers = profile_geometry(cfg)

    stop = False

    def _sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (1280, 720),
    )

    if not writer.isOpened():
        raise OSError(mp4_path)
    interval = 1.0 / args.fps
    t0 = time.monotonic()
    frames = 0
    last_cur = None

    with ShmReader() as shm, log_path.open("w", encoding="utf-8") as logf:
        while not stop and (time.monotonic() - t0) < args.seconds:
            tick = time.monotonic()
            try:
                fr = shm.read(copy=True)
            except Exception:
                time.sleep(0.1)
                continue
            if not fr.stream_connected or fr.paused_or_stale:
                time.sleep(0.1)
                continue
            writer.write(fr.bgr)
            cur = pd.detect_cursor(fr.bgr, lawn, centers)
            if cur != last_cur:
                rec = {"t": round(tick - t0, 2), "seq": fr.seq, "cursor": list(cur) if cur else None}
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                last_cur = cur
            frames += 1
            if frames % max(1, int(args.fps * 5)) == 0:
                print(json.dumps({"t": round(tick - t0, 1), "frames": frames, "cursor": last_cur}), flush=True)
            dt = time.monotonic() - tick
            if dt < interval:
                time.sleep(interval - dt)

    writer.release()
    print(json.dumps({"done": True, "frames": frames, "mp4": str(mp4_path), "log": str(log_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
