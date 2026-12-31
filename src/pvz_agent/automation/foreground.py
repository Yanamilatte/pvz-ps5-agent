"""Reference mask plus opt-in, versioned Rust kernel. No automatic library search."""
import ctypes
import os
from functools import lru_cache
from pathlib import Path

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

    diff = np.max(
        np.abs(frame.astype(np.int16) - ref_empty.astype(np.int16)), axis=2
    )
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mask out bright yellow suns/coins, saturated green grass/peas/previews,
    # and animated cyan-blue pool water shimmer (H in 82..125, S >= 35) so
    # empty pool lanes (rows 3..4) NEVER false-trigger as zombies!
    is_sun = (
        ((h >= 18) & (h <= 40) & (s >= 90) & (v >= 175))
        | ((s < 50) & (v >= 240))
    )
    is_green = (h >= 38) & (h <= 82) & (s >= 110) & (v >= 40)
    is_water = (h >= 82) & (h <= 125) & (s >= 35) & (v >= 95)
    return (diff > threshold) & (~is_sun) & (~is_green) & (~is_water)
