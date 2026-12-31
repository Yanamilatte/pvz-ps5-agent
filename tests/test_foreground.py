import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pvz_agent.automation.foreground import foreground


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    if path := os.environ.get("PVZ_VISION_LIB"):
        return path
    if not shutil.which("rustc"):
        pytest.skip("optional Rust kernel: set PVZ_VISION_LIB or install rustc")
    ext = "dylib" if sys.platform == "darwin" else "so"
    path = tmp_path_factory.mktemp("rust") / f"libpvz.{ext}"
    source = Path(__file__).parents[1] / "native/foreground.rs"
    subprocess.run(["rustc", "--edition=2021", "--crate-type=cdylib", "-O",
                    str(source), "-o", str(path)], check=True)
    return str(path)


@pytest.mark.parametrize("threshold", [0, 32, 255])
def test_mask_bit_exact_on_noncontiguous_input(native, monkeypatch, threshold):
    rng = np.random.default_rng(777)
    shape = (720, 1280, 3)
    image, ref, hsv = [rng.integers(0, 256, shape, dtype=np.uint8)[:, ::-1]
                       for _ in range(3)]
    hsv[0, :6] = [(18,90,175), (40,90,175), (38,110,40), (82,35,95),
                  (125,35,95), (0,49,240)]
    ref[0, :8] = 0
    image[0, :8] = 255
    hsv[0, 6:8] = 0
    image[0, 6], image[0, 7] = 32, 33
    monkeypatch.delenv("PVZ_VISION_LIB", raising=False)
    expected = foreground(image, ref, hsv, threshold)
    monkeypatch.setenv("PVZ_VISION_LIB", native)
    result = foreground(image, ref, hsv, threshold)
    assert result.dtype == np.bool_
    assert np.array_equal(result, expected)
    if threshold == 32:
        assert not result[0, :7].any() and result[0, 7]


def test_bad_library_is_not_silently_benchmarked(monkeypatch):
    image = np.zeros((720, 1280, 3), np.uint8)
    monkeypatch.setenv("PVZ_VISION_LIB", "untrusted-relative.so")
    with pytest.raises(ValueError, match="absolute"):
        foreground(image, image, image, 32)
    with pytest.raises(ValueError, match="shape"):
        foreground(image[1:], image, image, 32)
