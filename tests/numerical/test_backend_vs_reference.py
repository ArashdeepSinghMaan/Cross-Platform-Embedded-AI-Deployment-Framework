"""Target numerical test: compiled backend (via inference_app) vs the PyTorch reference.

Runs on the target after building with the backend enabled, e.g. on a Jetson:

    cmake -S . -B build -DENABLE_TENSORRT=ON && cmake --build build -j
    EDGEAI_BACKEND=tensorrt EDGEAI_PRECISION=fp16 pytest tests/numerical -v

Environment:
    EDGEAI_BACKEND     backend name (default: tensorrt)
    EDGEAI_PRECISION   fp32 | fp16 | int8 (default: fp32)
    EDGEAI_MODEL       ONNX model (default: models/onnx/model.onnx)
    EDGEAI_APP         path to inference_app (default: build/inference_app)

Skipped automatically when the app or the backend is not available, so it is
safe to run in CPU-only CI.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = Path(os.environ.get("EDGEAI_APP", ROOT / "build" / "inference_app"))
BACKEND = os.environ.get("EDGEAI_BACKEND", "tensorrt")
PRECISION = os.environ.get("EDGEAI_PRECISION", "fp32")
MODEL = Path(os.environ.get("EDGEAI_MODEL", ROOT / "models" / "onnx" / "model.onnx"))

# Starting points only — tune per model and record the values you settle on.
TOLERANCES = {
    "fp32": {"atol": 1e-3, "min_cosine": 0.99999, "min_top1": 1.0},
    "fp16": {"atol": 5e-2, "min_cosine": 0.999, "min_top1": 1.0},
    "int8": {"atol": None, "min_cosine": 0.98, "min_top1": 0.9},
}


def _backend_available() -> bool:
    if not APP.exists():
        return False
    out = subprocess.run([str(APP), "--list-backends"], capture_output=True, text=True).stdout
    return f" {BACKEND}" in out


pytestmark = pytest.mark.skipif(not _backend_available(), reason=f"{APP} without backend '{BACKEND}'")


def test_backend_matches_reference(tmp_path: Path):
    ref_path = MODEL.with_suffix(".reference.npz")
    if not ref_path.exists():
        pytest.skip(f"{ref_path} missing — run scripts/export_onnx.py first")
    ref = np.load(ref_path)
    tol = TOLERANCES[PRECISION]
    cache = tmp_path / f"model_{PRECISION}.engine"

    outs = []
    for i, x in enumerate(ref["inputs"]):
        xin, yout = tmp_path / f"x{i}.f32", tmp_path / f"y{i}.f32"
        x[None].astype("<f4").tofile(xin)
        r = subprocess.run([str(APP), "--backend", BACKEND, "--model", str(MODEL), "--precision", PRECISION,
                            "--cache", str(cache), "--input-tensor", str(xin), "--dump-output", str(yout)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        outs.append(np.fromfile(yout, dtype="<f4"))
    got = np.stack(outs).reshape(ref["outputs"].shape)
    want = ref["outputs"]

    max_abs = float(np.abs(got - want).max())
    cos = float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want)))
    top1 = float(np.mean(got.argmax(-1) == want.argmax(-1)))
    print(f"{BACKEND}/{PRECISION}: max_abs={max_abs:.3g} cosine={cos:.6f} top1={top1:.3f}")

    if tol["atol"] is not None:
        assert max_abs <= tol["atol"]
    assert cos >= tol["min_cosine"]
    assert top1 >= tol["min_top1"]
