"""Tests of the NumPy reference preprocessing (the C++ side is checked against
the same fixture in tests/unit/test_preprocessing.cpp)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from common.preprocess import preprocess, read_ppm, resize_bilinear, write_ppm  # noqa: E402

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def test_fixture_is_current():
    """Fails if preprocess.py changed without regenerating the C++ parity fixture."""
    d = ROOT / "tests" / "test_data"
    img = read_ppm(str(d / "parity_input.ppm"))
    expected = np.fromfile(d / "parity_expected_nchw.f32", dtype="<f4").reshape(1, 3, 16, 20)
    np.testing.assert_allclose(preprocess(img, 16, 20, MEAN, STD), expected, atol=1e-6)


def test_resize_matches_torch_bilinear():
    torch = pytest.importorskip("torch")
    img = np.random.default_rng(0).integers(0, 256, (29, 37, 3), dtype=np.uint8)
    ours = resize_bilinear(img, 16, 20)
    t = torch.from_numpy(img.astype(np.float32)).permute(2, 0, 1)[None]
    ref = torch.nn.functional.interpolate(t, size=(16, 20), mode="bilinear", align_corners=False,
                                          antialias=False)[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(ours, ref, atol=1e-3)


def test_ppm_roundtrip(tmp_path):
    img = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    write_ppm(str(tmp_path / "a.ppm"), img)
    np.testing.assert_array_equal(read_ppm(str(tmp_path / "a.ppm")), img)


def test_rejects_non_rgb():
    with pytest.raises(ValueError):
        preprocess(np.zeros((4, 4), np.uint8), 4, 4, MEAN, STD)
