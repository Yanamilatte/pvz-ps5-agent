"""Shared-memory BGR frame reader for the ``pvz-bridge`` IPC protocol (v1).

The layout implemented here is defined in ``docs/IPC_PROTOCOL.md``:

* 64-byte little-endian header (``magic``, dimensions, flags, seqlock ``seq``,
  monotonic ``timestamp_us``).
* 1280x720 BGR24 pixels (stride 3840, 2,764,800 bytes) immediately after the
  header.

``ShmReader.read(copy=True)`` implements the seqlock reader side: it copies the
pixels and only accepts the copy if the sequence number stayed the same and
even.  ``read(copy=False)`` returns a live zero-copy NumPy view backed by the
``mmap``; it is intentionally unsafe and does not retry.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import platform
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

MAGIC = b"PVZFRM01"
PROTOCOL_VERSION = 1
WIDTH = 1280
HEIGHT = 720
STRIDE = WIDTH * 3
PIXEL_FORMAT_BGR24 = 1
PIXEL_BYTES = STRIDE * HEIGHT  # 2,764,800
HEADER_SIZE = 64
TOTAL_SIZE = HEADER_SIZE + PIXEL_BYTES  # 2,764,864

DEFAULT_SHM_PATH = "/tmp/pvz_ps5_frame.shm"
ENV_SHM_PATH = "PVZ_BRIDGE_SHM_PATH"

# Header offsets (little-endian).
MAGIC_OFFSET = 0
VERSION_OFFSET = 8
WIDTH_OFFSET = 12
HEIGHT_OFFSET = 16
STRIDE_OFFSET = 20
PIXEL_FORMAT_OFFSET = 24
FLAGS_OFFSET = 28
SEQ_OFFSET = 32
TIMESTAMP_US_OFFSET = 40
RESERVED_OFFSET = 48

FLAG_STREAM_CONNECTED = 1 << 0
FLAG_PAUSED_OR_STALE = 1 << 1

# magic, version, width, height, stride, pixel_format, flags, seq, ts, reserved
HEADER_STRUCT = struct.Struct("<8sIIIIIIQQ16s")
assert HEADER_STRUCT.size == HEADER_SIZE

MAX_READ_RETRIES = 5


class ShmError(RuntimeError):
    """Base error for shared-memory frame reading."""


class ShmFormatError(ShmError, ValueError):
    """The shared-memory file is too small or has an invalid header."""


class ShmReadError(ShmError):
    """A consistent frame could not be obtained within the retry budget."""


def default_shm_path() -> str:
    """Return the configured shared-memory path (environment or default)."""

    return os.environ.get(ENV_SHM_PATH) or DEFAULT_SHM_PATH


@dataclass(frozen=True, slots=True)
class Frame:
    """A decoded shared-memory frame.

    ``bgr`` is a ``(720, 1280, 3)`` uint8 NumPy array.  With
    ``read(copy=True)`` it owns its memory; with ``read(copy=False)`` it is a
    live view into the mapped file.
    """

    seq: int
    timestamp_us: int
    flags: int
    bgr: np.ndarray

    @property
    def stream_connected(self) -> bool:
        return bool(self.flags & FLAG_STREAM_CONNECTED)

    @property
    def paused_or_stale(self) -> bool:
        return bool(self.flags & FLAG_PAUSED_OR_STALE)


def _noop_barrier() -> None:
    return None


def _load_memory_barrier():
    """Return a callable performing a real CPU memory barrier on arm64.

    On macOS/arm64 ``OSMemoryBarrier`` is literally ``dmb ish; ret``.  If that
    symbol is unavailable we try common compiler barrier symbols and finally a
    pthread mutex lock/unlock pair, which provides acquire/release ordering on
    POSIX platforms.  x86-64 has TSO, so no explicit fence is required for the
    seqlock pattern.
    """

    machine = platform.machine().lower()
    if machine not in ("arm64", "aarch64"):
        return _noop_barrier

    try:
        lib = ctypes.CDLL(None)
    except OSError:
        lib = None

    if lib is not None:
        # macOS libSystem: `dmb ish; ret` (verified on Apple Silicon).
        for name in ("OSMemoryBarrier", "__sync_synchronize"):
            try:
                fn = getattr(lib, name)
            except AttributeError:
                continue
            try:
                fn.restype = None
                fn.argtypes = []
            except (AttributeError, TypeError):
                pass
            return fn

        # Fallback: a pthread mutex lock/unlock pair is a full barrier.
        try:
            init = lib.pthread_mutex_init
            lock = lib.pthread_mutex_lock
            unlock = lib.pthread_mutex_unlock
            init.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            init.restype = ctypes.c_int
            lock.argtypes = [ctypes.c_void_p]
            lock.restype = ctypes.c_int
            unlock.argtypes = [ctypes.c_void_p]
            unlock.restype = ctypes.c_int
            mutex = ctypes.create_string_buffer(128)
            if init(mutex, None) == 0:
                # Keep the mutex buffer alive for the lifetime of the process.
                _BARRIER_KEEPALIVE.append(mutex)

                def _pthread_barrier() -> None:
                    lock(mutex)
                    unlock(mutex)

                return _pthread_barrier
        except (AttributeError, OSError):
            pass

    # Last resort: a syscall/yield still prevents compiler reordering, though
    # it is not a hardware fence.  This path should not be reached on macOS.
    def _yield_barrier() -> None:
        os.sched_yield()

    return _yield_barrier


_BARRIER_KEEPALIVE: list[object] = []
_MEMORY_BARRIER = _load_memory_barrier()


def memory_barrier() -> None:
    """Execute the platform memory barrier (``dmb ish`` on arm64 macOS)."""

    _MEMORY_BARRIER()


# Backwards/forwards friendly aliases for callers/tests that look for an
# explicit arm64 barrier name.
arm64_barrier = memory_barrier
_memory_barrier = memory_barrier


def _read_u32(mm: mmap.mmap, offset: int) -> int:
    return struct.unpack_from("<I", mm, offset)[0]


def _read_u64(mm: mmap.mmap, offset: int) -> int:
    return struct.unpack_from("<Q", mm, offset)[0]


def _retry_pause(attempt: int) -> None:
    """Short, bounded backoff between seqlock read attempts."""

    if attempt < MAX_READ_RETRIES:
        # 0.5ms, 1.0ms, 1.5ms, ... — short enough to stay responsive while
        # giving a writer time to finish a 2.7MB memcpy.
        time.sleep(0.0005 * (attempt + 1))


class ShmReader:
    """Reader for the ``pvz-bridge`` shared-memory frame buffer.

    Parameters
    ----------
    path:
        Path to the shared-memory file.  ``None`` uses
        ``$PVZ_BRIDGE_SHM_PATH`` or ``/tmp/pvz_ps5_frame.shm``.

    The reader can be used as a context manager::

        with ShmReader() as reader:
            frame = reader.read()
            pixels = frame.bgr
    """

    def __init__(self, path: Optional[Union[str, os.PathLike[str]]] = None) -> None:
        self.path = default_shm_path() if path is None else path
        self._mm: Optional[mmap.mmap] = None
        self._live_view: Optional[np.ndarray] = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "ShmReader":
        if self._closed:
            raise ShmError("ShmReader is closed")
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def _ensure_open(self) -> None:
        if self._closed:
            raise ShmError("ShmReader is closed")
        if self._mm is not None:
            return
        path_str = os.fspath(self.path)
        fd = os.open(path_str, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size < TOTAL_SIZE:
                raise ShmFormatError(
                    f"shared-memory file {path_str!r} is too small: "
                    f"{size} bytes < {TOTAL_SIZE}"
                )
            mm = mmap.mmap(fd, TOTAL_SIZE, access=mmap.ACCESS_READ)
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
            if magic != MAGIC:
                raise ShmFormatError(
                    f"bad shared-memory magic {magic!r}; expected {MAGIC!r}"
                )
            if version != PROTOCOL_VERSION:
                raise ShmFormatError(
                    f"unsupported shared-memory protocol version {version}; "
                    f"expected {PROTOCOL_VERSION}"
                )
            if (width, height, stride) != (WIDTH, HEIGHT, STRIDE):
                raise ShmFormatError(
                    "unsupported frame geometry: "
                    f"{width}x{height} stride={stride}; "
                    f"expected {WIDTH}x{HEIGHT} stride={STRIDE}"
                )
            if pixel_format != PIXEL_FORMAT_BGR24:
                raise ShmFormatError(
                    f"unsupported pixel format {pixel_format}; "
                    f"expected {PIXEL_FORMAT_BGR24} (BGR24)"
                )
            live = np.frombuffer(
                mm, dtype=np.uint8, count=PIXEL_BYTES, offset=HEADER_SIZE
            ).reshape(HEIGHT, WIDTH, 3)
        except Exception:
            mm.close()
            raise

        self._mm = mm
        self._live_view = live

    def close(self) -> None:
        """Unmap the shared-memory file (idempotent)."""

        self._closed = True
        mm = self._mm
        self._mm = None
        self._live_view = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                # A caller still holds a live NumPy view; drop our reference
                # and let Python close the mapping once the view is released.
                pass

    def peek_seq(self) -> int:
        """Return the current seqlock counter without copying pixel data."""

        self._ensure_open()
        mm = self._mm
        assert mm is not None
        return _read_u64(mm, SEQ_OFFSET)

    def read(self, copy: bool = True) -> Frame:
        """Read the latest frame.

        ``copy=True`` (default) performs a seqlock-safe copy with at most
        ``MAX_READ_RETRIES`` (5) retries and raises :class:`ShmReadError` if no
        consistent frame could be obtained.  ``copy=False`` returns a live
        zero-copy view into the mmap without any consistency checks.
        """

        self._ensure_open()
        mm = self._mm
        assert mm is not None

        if not copy:
            seq = _read_u64(mm, SEQ_OFFSET)
            timestamp_us = _read_u64(mm, TIMESTAMP_US_OFFSET)
            flags = _read_u32(mm, FLAGS_OFFSET)
            live = self._live_view
            assert live is not None
            return Frame(
                seq=seq, timestamp_us=timestamp_us, flags=flags, bgr=live
            )

        last_seqs: Optional[tuple[int, int]] = None
        # Initial attempt plus MAX_READ_RETRIES retries.
        for attempt in range(MAX_READ_RETRIES + 1):
            seq1 = _read_u64(mm, SEQ_OFFSET)
            if seq1 & 1:
                if attempt < MAX_READ_RETRIES:
                    _retry_pause(attempt)
                continue

            # Acquire barrier: ensure the sequence load is ordered before the
            # pixel/header loads (important on weakly ordered arm64).
            memory_barrier()
            flags = _read_u32(mm, FLAGS_OFFSET)
            timestamp_us = _read_u64(mm, TIMESTAMP_US_OFFSET)
            live = self._live_view
            assert live is not None
            bgr = live.copy()
            # Release-side barrier before re-reading the sequence number.
            memory_barrier()
            seq2 = _read_u64(mm, SEQ_OFFSET)

            if seq1 == seq2:
                return Frame(
                    seq=seq1,
                    timestamp_us=timestamp_us,
                    flags=flags,
                    bgr=bgr,
                )

            last_seqs = (seq1, seq2)
            if attempt < MAX_READ_RETRIES:
                _retry_pause(attempt)

        raise ShmReadError(
            "failed to read a consistent frame after "
            f"{MAX_READ_RETRIES} retries (last seq pair={last_seqs})"
        )


__all__ = [
    "DEFAULT_SHM_PATH",
    "ENV_SHM_PATH",
    "FLAG_PAUSED_OR_STALE",
    "FLAG_STREAM_CONNECTED",
    "Frame",
    "HEADER_SIZE",
    "HEADER_STRUCT",
    "HEIGHT",
    "MAGIC",
    "MAX_READ_RETRIES",
    "PIXEL_BYTES",
    "PIXEL_FORMAT_BGR24",
    "PROTOCOL_VERSION",
    "STRIDE",
    "ShmError",
    "ShmFormatError",
    "ShmReadError",
    "ShmReader",
    "TOTAL_SIZE",
    "WIDTH",
    "arm64_barrier",
    "default_shm_path",
    "memory_barrier",
]
