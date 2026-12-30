"""Live PS5 debugging helpers for ``pvz-bridge`` (probe, frame grab, pulse)."""

from __future__ import annotations

import math
import mmap
import numbers
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .transport.shm_reader import (
    FLAG_PAUSED_OR_STALE,
    FLAG_STREAM_CONNECTED,
    FLAGS_OFFSET,
    HEADER_SIZE,
    HEADER_STRUCT,
    HEIGHT,
    MAGIC,
    MAX_READ_RETRIES,
    PIXEL_FORMAT_BGR24,
    PROTOCOL_VERSION,
    SEQ_OFFSET,
    STRIDE,
    TIMESTAMP_US_OFFSET,
    TOTAL_SIZE,
    WIDTH,
    ShmReadError,
    ShmReader,
    _read_u32,
    _read_u64,
    _retry_pause,
    default_shm_path,
    memory_barrier,
)
from .transport.tcp_client import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ENV_HOST,
    ENV_PORT,
    TcpClient,
    normalize_buttons,
)

DEFAULT_PROBE_TIMEOUT = 2.0
DEFAULT_GRAB_WAIT_SECONDS = 2.0
DEFAULT_PULSE_HOLD_MS = 35
DEFAULT_PULSE_AFTER_MS = 80
STALE_AGE_MS = 250.0


def _check_int(name: str, value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    int_value = int(value)
    if int_value < minimum or int_value > maximum:
        raise ValueError(
            f"{name} must be in range [{minimum}, {maximum}], got {int_value}"
        )
    return int_value


def _check_nonneg_float(name: str, value: Any, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {bound} number")
    return result


def _resolve_tcp_endpoint(
    host: str | None = None, port: int | None = None
) -> tuple[str, int]:
    resolved_host = host if host is not None else (os.environ.get(ENV_HOST) or DEFAULT_HOST)
    if not isinstance(resolved_host, str) or not resolved_host.strip():
        raise ValueError("host must be a non-empty string")
    if port is None:
        env_port = os.environ.get(ENV_PORT)
        resolved_port = int(env_port) if env_port else DEFAULT_PORT
    else:
        resolved_port = port
    resolved_port = _check_int("port", resolved_port, 1, 65535)
    return resolved_host.strip(), resolved_port


def _monotonic_us() -> int:
    # Matches pvz_bridge.cpp and runtime.py (POSIX CLOCK_MONOTONIC).
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000


def _frame_age_ms(timestamp_us: int, now_us: int | None = None) -> float | None:
    if timestamp_us <= 0:
        return None
    now = _monotonic_us() if now_us is None else now_us
    return round((now - timestamp_us) / 1000.0, 2)


def _is_frame_stale(
    flags: int, age_ms: float | None, *, max_age_ms: float = STALE_AGE_MS
) -> bool:
    if flags & FLAG_PAUSED_OR_STALE:
        return True
    if age_ms is None:
        return True
    return age_ms < 0 or age_ms > max_age_ms


def _inspect_shm_header(
    path: str | os.PathLike[str], *, max_age_ms: float = STALE_AGE_MS
) -> dict[str, Any]:
    shm_path = os.fspath(path)
    try:
        fd = os.open(shm_path, os.O_RDONLY)
    except OSError as exc:
        return {
            "ok": False,
            "path": shm_path,
            "exists": False if isinstance(exc, FileNotFoundError) else os.path.exists(shm_path),
            "error": str(exc),
            "error_type": type(exc).__name__,
        }

    mm: mmap.mmap | None = None
    try:
        size = os.fstat(fd).st_size
        if size < HEADER_SIZE:
            return {
                "ok": False,
                "path": shm_path,
                "exists": True,
                "size_bytes": size,
                "error": (
                    f"shared-memory file {shm_path!r} is too small: "
                    f"{size} bytes < {TOTAL_SIZE}"
                ),
                "error_type": "ShmFormatError",
            }
        mm = mmap.mmap(fd, HEADER_SIZE, access=mmap.ACCESS_READ)
    except OSError as exc:
        return {
            "ok": False,
            "path": shm_path,
            "exists": True,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
    finally:
        os.close(fd)

    try:
        (
            magic,
            version,
            width,
            height,
            stride,
            pixel_format,
            _flags,
            _seq,
            _timestamp_us,
            _reserved,
        ) = HEADER_STRUCT.unpack_from(mm, 0)

        format_error: str | None = None
        if magic != MAGIC:
            format_error = f"bad shared-memory magic {magic!r}; expected {MAGIC!r}"
        elif version != PROTOCOL_VERSION:
            format_error = (
                f"unsupported shared-memory protocol version {version}; "
                f"expected {PROTOCOL_VERSION}"
            )
        elif (width, height, stride) != (WIDTH, HEIGHT, STRIDE):
            format_error = (
                f"unsupported frame geometry: {width}x{height} stride={stride}; "
                f"expected {WIDTH}x{HEIGHT} stride={STRIDE}"
            )
        elif pixel_format != PIXEL_FORMAT_BGR24:
            format_error = (
                f"unsupported pixel format {pixel_format}; "
                f"expected {PIXEL_FORMAT_BGR24} (BGR24)"
            )
        elif size < TOTAL_SIZE:
            format_error = (
                f"shared-memory file {shm_path!r} is too small: "
                f"{size} bytes < {TOTAL_SIZE}"
            )

        if format_error is not None:
            info: dict[str, Any] = {
                "ok": False,
                "path": shm_path,
                "exists": True,
                "size_bytes": size,
                "error": format_error,
                "error_type": "ShmFormatError",
            }
            if magic == MAGIC:
                info.update(
                    version=version,
                    width=width,
                    height=height,
                    resolution=f"{width}x{height}",
                    stride=stride,
                    pixel_format=pixel_format,
                )
            return info

        snapshot: tuple[int, int, int] | None = None
        last_seqs: tuple[int, int] | None = None
        for attempt in range(MAX_READ_RETRIES + 1):
            seq1 = _read_u64(mm, SEQ_OFFSET)
            if seq1 & 1:
                if attempt < MAX_READ_RETRIES:
                    _retry_pause(attempt)
                continue
            memory_barrier()
            flags = _read_u32(mm, FLAGS_OFFSET)
            timestamp_us = _read_u64(mm, TIMESTAMP_US_OFFSET)
            memory_barrier()
            seq2 = _read_u64(mm, SEQ_OFFSET)
            if seq1 == seq2:
                snapshot = (seq1, flags, timestamp_us)
                break
            last_seqs = (seq1, seq2)
            if attempt < MAX_READ_RETRIES:
                _retry_pause(attempt)

        if snapshot is None:
            return {
                "ok": False,
                "path": shm_path,
                "exists": True,
                "size_bytes": size,
                "width": width,
                "height": height,
                "resolution": f"{width}x{height}",
                "error": (
                    "failed to read a consistent SHM header after "
                    f"{MAX_READ_RETRIES} retries (last seq pair={last_seqs})"
                ),
                "error_type": "ShmReadError",
            }

        seq, flags, timestamp_us = snapshot
        age_ms = _frame_age_ms(timestamp_us)
        stream_connected = bool(flags & FLAG_STREAM_CONNECTED)
        paused_or_stale = bool(flags & FLAG_PAUSED_OR_STALE)
        stale = _is_frame_stale(flags, age_ms, max_age_ms=max_age_ms)
        return {
            "ok": True,
            "path": shm_path,
            "exists": True,
            "size_bytes": size,
            "version": version,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "stride": stride,
            "pixel_format": pixel_format,
            "flags": flags,
            "stream_connected": stream_connected,
            "paused_or_stale": paused_or_stale,
            "seq": seq,
            "timestamp_us": timestamp_us,
            "age_ms": age_ms,
            "stale": stale,
            "error": None,
        }
    finally:
        mm.close()


def probe_bridge(
    *,
    host: str | None = None,
    port: int | None = None,
    shm_path: str | os.PathLike[str] | None = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
) -> dict[str, Any]:
    """Probe both the TCP control bridge (``ping``) and the SHM frame header.

    Returns a structured dict with ``tcp`` and ``shm`` sections even when only
    one (or neither) side is currently up.
    """
    timeout_s = _check_nonneg_float("timeout", timeout, allow_zero=False)
    resolved_host, resolved_port = _resolve_tcp_endpoint(host, port)
    resolved_shm = (
        default_shm_path() if shm_path is None else os.fspath(Path(shm_path).expanduser())
    )

    started = time.monotonic()
    try:
        with TcpClient(host=resolved_host, port=resolved_port, timeout=timeout_s) as client:
            reply = client.ping()
        latency_ms = round((time.monotonic() - started) * 1000.0, 2)
        tcp_info: dict[str, Any] = {
            "ok": True,
            "host": resolved_host,
            "port": resolved_port,
            "latency_ms": latency_ms,
            "bridge_version": reply.get("bridge_version"),
            "stream_connected": reply.get("stream_connected"),
            "frame_seq": reply.get("frame_seq"),
            "shm_path": reply.get("shm_path"),
            "response": reply,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - report TCP errors inside structured result
        tcp_info = {
            "ok": False,
            "host": resolved_host,
            "port": resolved_port,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }

    shm_info = _inspect_shm_header(resolved_shm)

    shm_path_matches: bool | None = None
    tcp_shm = tcp_info.get("shm_path")
    if tcp_info["ok"] and isinstance(tcp_shm, str) and shm_info.get("exists"):
        try:
            shm_path_matches = os.path.samefile(tcp_shm, resolved_shm)
        except OSError:
            shm_path_matches = False

    ready = bool(
        tcp_info["ok"]
        and shm_info["ok"]
        and tcp_info.get("stream_connected") is True
        and shm_info.get("stream_connected") is True
        and not shm_info.get("stale", True)
        and shm_path_matches is not False
    )

    return {
        "ready": ready,
        "shm_path_matches": shm_path_matches,
        "tcp": tcp_info,
        "shm": shm_info,
    }


def inspect_frame(
    bgr: np.ndarray,
    *,
    ocr_engine: Callable[[np.ndarray], Any] | None = None,
) -> dict[str, Any]:
    """Produce a screen/HUD inspection summary for a 1280x720 uint8 BGR frame."""
    from .vision import HudParser, Screen, ScreenClassifier

    mean_bgr = [round(float(v), 1) for v in bgr.mean(axis=(0, 1))]
    is_blank = bool(int(bgr.max()) == 0)

    classifier = ScreenClassifier(ocr_engine=ocr_engine)
    hud = HudParser(classifier=classifier)

    selected_slot = hud.selected_slot(bgr)
    wave = hud.wave_info(bgr)
    weather = hud.weather(bgr).value

    screen = Screen.UNKNOWN
    ocr_text = ""
    sun: int | None = None
    coins: int | None = None
    ocr_error: str | None = None
    try:
        screen, ocr_text = classifier.classify_detail(bgr)
        values = hud.hud_values(bgr)
        sun, coins = values.sun, values.coins
    except Exception as exc:  # noqa: BLE001 - preserve non-OCR inspection fields
        ocr_error = f"{type(exc).__name__}: {exc}"

    summary: dict[str, Any] = {
        "screen": screen.value,
        "ocr_text": ocr_text,
        "sun": sun,
        "coins": coins,
        "selected_slot": selected_slot,
        "wave_progress": None if wave is None else round(wave.progress, 4),
        "weather": weather,
        "mean_bgr": mean_bgr,
        "is_blank": is_blank,
    }
    if ocr_error is not None:
        summary["ocr_error"] = ocr_error
    return summary


def grab_frame(
    output: str | os.PathLike[str],
    *,
    shm_path: str | os.PathLike[str] | None = None,
    wait_seconds: float = DEFAULT_GRAB_WAIT_SECONDS,
    allow_stale: bool = False,
    overwrite: bool = False,
    inspect: bool = False,
    ocr_engine: Callable[[np.ndarray], Any] | None = None,
) -> dict[str, Any]:
    """Grab one consistent 1280x720 SDR BGR frame from SHM and save as PNG."""
    wait_s = _check_nonneg_float("wait_seconds", wait_seconds, allow_zero=True)
    if not isinstance(allow_stale, bool):
        raise TypeError("allow_stale must be a bool")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    if not isinstance(inspect, bool):
        raise TypeError("inspect must be a bool")

    out_path = Path(output).expanduser()
    if out_path.suffix.lower() != ".png":
        raise ValueError("output must be a .png file")
    if not overwrite and out_path.exists():
        raise FileExistsError(
            f"output already exists: {out_path} (pass --overwrite to replace)"
        )

    resolved_shm = (
        default_shm_path() if shm_path is None else os.fspath(Path(shm_path).expanduser())
    )
    deadline = time.monotonic() + wait_s

    reader: ShmReader | None = None
    try:
        while True:
            if reader is None:
                try:
                    candidate = ShmReader(resolved_shm)
                    candidate.__enter__()
                    reader = candidate
                except FileNotFoundError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                    continue

            try:
                frame = reader.read(copy=True)
            except ShmReadError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
                continue

            age_ms = _frame_age_ms(frame.timestamp_us)
            connected = frame.stream_connected
            paused_or_stale = frame.paused_or_stale
            stale = _is_frame_stale(frame.flags, age_ms)
            if allow_stale or (connected and not stale):
                break

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out after {wait_s:g}s waiting for a fresh connected frame "
                    f"from {resolved_shm!r} (connected={connected}, "
                    f"paused_or_stale={paused_or_stale}, seq={frame.seq}, age_ms={age_ms})"
                )
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
    finally:
        if reader is not None:
            reader.close()

    ok, encoded = cv2.imencode(".png", frame.bgr)
    if not ok:
        raise ValueError(f"failed to encode PNG: {out_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.stem}.", suffix=".tmp", dir=str(out_path.parent)
        )
        try:
            with os.fdopen(tmp_fd, "wb") as stream:
                stream.write(encoded)
            os.replace(tmp_name, out_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    else:
        with out_path.open("xb") as stream:
            stream.write(encoded)

    result: dict[str, Any] = {
        "output": str(out_path),
        "shm_path": resolved_shm,
        "width": int(frame.bgr.shape[1]),
        "height": int(frame.bgr.shape[0]),
        "seq": frame.seq,
        "timestamp_us": frame.timestamp_us,
        "age_ms": age_ms,
        "connected": connected,
        "paused_or_stale": paused_or_stale,
        "stale": stale,
        "flags": frame.flags,
    }
    if inspect:
        result["inspect"] = inspect_frame(frame.bgr, ocr_engine=ocr_engine)
    return result


def pulse_button(
    button: str,
    *,
    hold_ms: int = DEFAULT_PULSE_HOLD_MS,
    after_ms: int = DEFAULT_PULSE_AFTER_MS,
    execute: bool = False,
    host: str | None = None,
    port: int | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Plan (dry-run) or send one atomic DualSense ``pulse`` via ``pvz-bridge``."""
    if not isinstance(button, str) or not button.strip():
        raise ValueError("button must be a non-empty string")
    if not isinstance(execute, bool):
        raise TypeError("execute must be a bool")

    buttons = normalize_buttons([button])
    hold = _check_int("hold_ms", hold_ms, 1, 5000)
    after = _check_int("after_ms", after_ms, 0, 5000)
    timeout_s = (
        None
        if timeout is None
        else _check_nonneg_float("timeout", timeout, allow_zero=False)
    )
    resolved_host, resolved_port = _resolve_tcp_endpoint(host, port)

    planned = {
        "cmd": "pulse",
        "buttons": buttons,
        "hold_ms": hold,
        "after_ms": after,
    }
    if not execute:
        return {
            "execute": False,
            "sent": False,
            "host": resolved_host,
            "port": resolved_port,
            "command": planned,
        }

    with TcpClient(host=resolved_host, port=resolved_port, timeout=timeout_s) as client:
        response = client.pulse(buttons, hold_ms=hold, after_ms=after)

    return {
        "execute": True,
        "sent": True,
        "host": resolved_host,
        "port": resolved_port,
        "command": planned,
        "response": response,
    }


__all__ = [
    "DEFAULT_GRAB_WAIT_SECONDS",
    "DEFAULT_PROBE_TIMEOUT",
    "DEFAULT_PULSE_AFTER_MS",
    "DEFAULT_PULSE_HOLD_MS",
    "STALE_AGE_MS",
    "grab_frame",
    "inspect_frame",
    "probe_bridge",
    "pulse_button",
]
