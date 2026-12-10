"""End-to-end tests of the Python tooling: export -> validate -> benchmark -> package -> verify.

Uses a small input size so the suite runs in seconds on a CPU-only CI runner.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("export") / "model.onnx"
    r = run("scripts/export_onnx.py", "--output", str(out), "--height", "32", "--width", "48")
    assert r.returncode == 0, r.stderr
    return out


def test_export_writes_metadata_and_reference(exported: Path):
    meta = json.loads(exported.with_suffix(".export.json").read_text())
    assert meta["input"]["shape"] == [1, 3, 32, 48]
    assert meta["onnx_sha256"] and meta["tool_versions"]["torch"]
    import onnx

    m = onnx.load(str(exported))
    actual = next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    assert actual == meta["opset"] == 17  # configs/model.yaml; TensorRT 8.6 supports <= 17
    ref = np.load(exported.with_suffix(".reference.npz"))
    assert ref["inputs"].shape[1:] == (3, 32, 48)
    assert ref["outputs"].shape[0] == ref["inputs"].shape[0]


def test_validation_passes(exported: Path):
    r = run("scripts/validate_onnx.py", "--model", str(exported))
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads(exported.with_suffix(".validation.json").read_text())
    num = rep["checks"]["numerical_pytorch_vs_onnxruntime"]
    assert num["passed"] and num["top1_agreement"] == 1.0
    assert rep["inputs"][0]["static"]


def test_validation_detects_numerical_mismatch(exported: Path, tmp_path: Path):
    ref = np.load(exported.with_suffix(".reference.npz"))
    bad = tmp_path / "bad.npz"
    np.savez(bad, inputs=ref["inputs"], outputs=ref["outputs"] + 1.0)
    r = run("scripts/validate_onnx.py", "--model", str(exported), "--reference", str(bad),
            "--report", str(tmp_path / "rep.json"))
    assert r.returncode == 1


def test_benchmark_and_report(exported: Path, tmp_path: Path):
    res = tmp_path / "r.json"
    r = run("scripts/benchmark.py", "run", "--model", str(exported), "--warmup", "2", "--iterations", "20",
            "--output", str(res))
    assert r.returncode == 0, r.stderr
    d = json.loads(res.read_text())
    lat = d["latency_ms"]
    assert d["iterations"] == 20 and lat["count"] == 20
    assert lat["min"] <= lat["p50"] <= lat["p90"] <= lat["p99"] <= lat["max"]
    assert d["accuracy"]["max_abs_error"] < 1e-4
    md = tmp_path / "s.md"
    assert run("scripts/benchmark.py", "report", str(res), "--output", str(md)).returncode == 0
    assert "| Platform |" in md.read_text()


def test_package_verify_and_tamper_detection(exported: Path, tmp_path: Path):
    run("scripts/validate_onnx.py", "--model", str(exported))
    pkg = tmp_path / "pkg"
    r = run("scripts/package_artifact.py", "--model", str(exported), "--runtime-config", "configs/tensorrt.yaml",
            "--target", "ci", "--precision", "fp32", "--output", str(pkg))
    assert r.returncode == 0, r.stderr
    for f in ("model.onnx", "model_metadata.json", "runtime_config.json", "validation_report.json",
              "version_manifest.json"):
        assert (pkg / f).exists(), f
    assert run("scripts/package_artifact.py", "--verify", str(pkg)).returncode == 0
    (pkg / "model.onnx").write_bytes(b"tampered")
    assert run("scripts/package_artifact.py", "--verify", str(pkg)).returncode == 1


def test_latency_stats_match_cpp_definition():
    from benchmark import latency_stats

    s = latency_stats([5, 1, 4, 2, 3, 10, 7, 6, 9, 8])  # same data as tests/unit/test_latency_stats.cpp
    assert s["p50"] == pytest.approx(5.5) and s["p90"] == pytest.approx(9.1) and s["p99"] == pytest.approx(9.91)
