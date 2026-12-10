#!/usr/bin/env python3
"""Regenerate the C++/Python preprocessing parity fixtures.

  parity_input.ppm           37x29 RGB image with a fixed random pattern
  parity_expected_nchw.f32   scripts/common/preprocess.py output at 20x16 (W x H),
                             ImageNet mean/std, raw little-endian float32, NCHW

Run from the repo root:  python tests/test_data/generate_fixtures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from common.preprocess import preprocess, write_ppm  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def main() -> None:
    rng = np.random.default_rng(1234)
    img = rng.integers(0, 256, size=(29, 37, 3), dtype=np.uint8)
    write_ppm(str(HERE / "parity_input.ppm"), img)
    x = preprocess(img, height=16, width=20, mean=MEAN, std=STD)
    x.astype("<f4").tofile(HERE / "parity_expected_nchw.f32")
    print(f"wrote fixtures: input {img.shape}, expected {x.shape}")


if __name__ == "__main__":
    main()
