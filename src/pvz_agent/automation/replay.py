"""Lossless passive recordings and deterministic, input-free decision replay."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pvz_agent.calibration import load_frame_720p, profile_geometry
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.vision.common import validate_frame

from .frames import FreshFrames
from .observation import observe
from .perception import anchor_rmse, ANCHOR_RMSE_MAX

POOL_MODES = ("pool", "dont_pea", "fog")
MODES = ("clear", "night", "night_no_shroom", "spudow", "sunny_days", *POOL_MODES)


def record(session: Path, seconds: float, fps: float, shm_path=None):
    if not (0 < fps <= 60 and math.isfinite(seconds) and seconds > 0):
        raise ValueError("require 0 < fps <= 60 and finite positive duration")
    directory = session.expanduser()
    gate = FreshFrames()
    count = 0
    with ShmReader(shm_path) as shm:
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "frames.jsonl").open("x") as log:
            start = time.monotonic()
            while (remaining := start + seconds - time.monotonic()) > 0:
                tick = time.monotonic()
                frame = gate._read_fresh(shm, timeout=min(remaining, 1.0))
                if frame is None:
                    continue
                path = directory / f"{count:08d}.png"
                if not cv2.imwrite(str(path), frame.bgr):
                    raise OSError(f"cannot save {path}")
                log.write(json.dumps({"index": count, "seq": frame.seq,
                                      "timestamp_us": frame.timestamp_us}) + "\n")
                log.flush()
                count += 1
                time.sleep(max(0, min(tick + 1 / fps, start + seconds) - time.monotonic()))
    if not count:
        raise ValueError("no connected, fresh frames")
    return {"session": str(directory), "frames": count}


def samples(path: Path, fps: float):
    """Yield (seconds, seq, BGR). Legacy PNG and MP4 sources lack bridge seq."""
    path = path.expanduser()
    manifest = path / "frames.jsonl"
    if manifest.is_file():
        previous, last_time = -1, -1
        with manifest.open() as log:
            for i, line in enumerate(log):
                item = json.loads(line)
                seq, ts = item["seq"], item["timestamp_us"]
                if (type(seq) is not int or type(ts) is not int or item["index"] != i
                        or seq <= previous or ts < last_time or ts < 0):
                    raise ValueError(f"invalid recording sequence at index {i}")
                if i == 0:
                    origin = ts
                previous, last_time = seq, ts
                yield (ts - origin) / 1e6, seq, load_frame_720p(path / f"{i:08d}.png")
    elif path.is_dir():
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive")
        for i, file in enumerate(sorted(path.glob("*.png"))):
            yield i / fps, None, load_frame_720p(file)
    elif path.is_file() and path.suffix.lower() == ".mp4":
        cap = cv2.VideoCapture(str(path))
        try:
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not (0 < rate < math.inf):
                raise ValueError("invalid video")
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                yield i / rate, None, validate_frame(bgr)
                i += 1
        finally:
            cap.release()
    else:
        raise ValueError("expected a recording directory, PNG directory or local MP4")


def replay(session: Path, profile: Path, ref_empty: Path, *, mode=None, sun=50,
           fps=5.0, benchmark=False, repeat=1, deck=None):
    if not 1 <= repeat <= 100 or (not benchmark and repeat != 1):
        raise ValueError("repeat is for benchmarks only (1..100)")
    if not 0 <= sun <= 9990 or sun % 5:
        raise ValueError("invalid fixed sun value")
    profile = profile.expanduser()
    cfg = json.loads(profile.read_text())
    _, lawn, centers = profile_geometry(cfg)
    ref = load_frame_720p(ref_empty.expanduser())
    records, vision_ms, decision_ms = [], [], []
    for _ in range(repeat):
        player = None
        if mode:
            from .day import DayAutoPlayer
            from .pool import PoolAutoPlayer
            if mode not in MODES or (mode in POOL_MODES) != (lawn.rows == 6):
                raise ValueError("strategy and profile mismatch")
            cls = PoolAutoPlayer if mode in POOL_MODES else DayAutoPlayer
            cards = deck.split(",") if deck else cfg["deck"]
            if len(cards) != int(cfg["slots"]):
                raise ValueError("deck length must match profile slots")
            player = cls(profile_path=profile, ref_empty_path=ref_empty.expanduser(),
                         deck=cards, mode=mode, execute=False, turbo=False, seconds=0)
            player.state.last_sun = sun
            player.state.sun_initialized = True
        for t, seq, bgr in samples(session, fps):
            start = time.perf_counter_ns()
            obs = observe(bgr, ref, lawn, centers, {})
            vision_ms.append((time.perf_counter_ns() - start) / 1e6)
            active = None
            action = None
            if player:
                active = anchor_rmse(bgr, player.anchor) < ANCHOR_RMSE_MAX
                if active:
                    player.clock = lambda now=t: now
                    start = time.perf_counter_ns()
                    action = player.choose_action(bgr, obs.threatened, obs.earliest)
                    decision_ms.append((time.perf_counter_ns() - start) / 1e6)
            if not benchmark:
                records.append({"t": t, "seq": seq, **asdict(obs), "active": active,
                                "proposal": action})
    if not vision_ms:
        raise ValueError("no replay frames")
    result = {"frames": len(vision_ms), "mode": mode, "fixed_sun": sun if mode else None}
    if benchmark:
        result["backend"] = "rust" if os.environ.get("PVZ_VISION_LIB") else "numpy"
        result["repeat"] = repeat
        for key, values in (("vision_ms", vision_ms), ("decision_ms", decision_ms)):
            if values:
                result[key] = dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).round(3).tolist()))
    else:
        result["observations"] = records
    return result


def add_commands(sub):
    rec = sub.add_parser("record", help="Passively capture lossless frames to a new directory")
    rec.add_argument("--session", required=True, type=Path)
    rec.add_argument("--shm-path")
    rec.add_argument("--seconds", type=float, default=10)
    rec.add_argument("--fps", type=float, default=5)
    for name in ("replay", "benchmark"):
        cmd = sub.add_parser(name, help="Offline vision and optional strategy proposals (no IPC)")
        cmd.add_argument("--session", type=Path, required=True)
        cmd.add_argument("--profile", type=Path, required=True)
        cmd.add_argument("--ref-empty", type=Path, required=True)
        cmd.add_argument("--fps", type=float, default=5, help="FPS for unindexed PNGs")
        cmd.add_argument("--mode", choices=MODES)
        cmd.add_argument("--sun", type=int, default=50)
        cmd.add_argument("--deck", help="Comma-separated seed slot order, overriding profile")
        if name == "benchmark":
            cmd.add_argument("--repeat", type=int, default=1)
