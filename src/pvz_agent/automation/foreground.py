"""Reference mask plus opt-in, versioned Rust kernel. No automatic library search."""
import ctypes
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pvz_agent.vision.common import validate_frame


@lru_cache(maxsize=1)
def _kernel(path):
    if not Path(path).is_absolute():
        raise ValueError("PVZ_VISION_LIB must be an absolute path")
    fn = ctypes.CDLL(path).pvz_foreground_v1
    image = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, shape=(720, 1280, 3),
                                  flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, shape=(720, 1280),
                                 flags=("C_CONTIGUOUS", "WRITEABLE"))
    fn.argtypes = [image, image, image, mask, ctypes.c_size_t, ctypes.c_uint8]
    fn.restype = ctypes.c_int
    return fn


def foreground(frame, ref_empty, hsv, threshold):
    for array in (frame, ref_empty, hsv):
        validate_frame(array)
    if not 0 <= threshold <= 255:
        raise ValueError("threshold outside uint8 range")
    path = os.environ.get("PVZ_VISION_LIB")
    if path:
        out = np.empty(frame.shape[:2], dtype=np.uint8)
        status = _kernel(path)(np.ascontiguousarray(frame), np.ascontiguousarray(ref_empty),
                               np.ascontiguousarray(hsv), out, out.size, threshold)
        if status:
            raise RuntimeError(f"foreground kernel failed: {status}")
        return out.view(np.bool_)

    # OpenCV uint8 SIMD absdiff + channel max + inRange masks (bit-exact with
    # the Rust kernel while avoiding ~24 MB of int16 temporary allocations).
    b, g, r = cv2.split(cv2.absdiff(frame, ref_empty))
    diff = cv2.max(cv2.max(b, g), r)

    # Mask out bright yellow suns/coins, saturated green grass/peas/previews,
    # and animated cyan-blue pool water shimmer (H in 82..125, S >= 35) so
    # empty pool lanes (rows 3..4) NEVER false-trigger as zombies!
    excluded = cv2.inRange(hsv, (18, 90, 175), (40, 255, 255))
    cv2.bitwise_or(excluded, cv2.inRange(hsv, (0, 0, 240), (255, 49, 255)), dst=excluded)
    cv2.bitwise_or(excluded, cv2.inRange(hsv, (38, 110, 40), (82, 255, 255)), dst=excluded)
    cv2.bitwise_or(excluded, cv2.inRange(hsv, (82, 35, 95), (125, 255, 255)), dst=excluded)
    return (diff > threshold) & (excluded == 0)
