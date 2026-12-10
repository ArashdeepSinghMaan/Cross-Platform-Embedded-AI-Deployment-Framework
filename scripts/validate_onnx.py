#!/usr/bin/env python3
"""Validate an exported ONNX model before deploying it to a target.

Checks:
  1. onnx.checker (full check) and shape inference
  2. input/output names, shapes, dtypes, static vs dynamic dims
  3. operator inventory (op_type/domain counts) for target compatibility review
  4. numerical agreement: ONNX Runtime (CPU, FP32) vs the PyTorch reference
     outputs saved by export_onnx.py

Writes a JSON report and exits non-zero if any check fails.

Example:
  python scripts/validate_onnx.py --model models/onnx/model.onnx
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import load_yaml, sha256_file, tool_versions, utc_now, write_json  # noqa: E402


def tensor_info(vi: onnx.ValueInfoProto) -> dict:
    t = vi.type.tensor_type
    dims = []
    for d in t.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
    return {
        "name": vi.name,
        "dtype": onnx.helper.tensor_dtype_to_np_dtype(t.elem_type).name if t.elem_type else "unknown",
        "shape": dims,
        "static": all(isinstance(d, int) and d > 0 for d in dims),
    }


def error_metrics(ref: np.ndarray, out: np.ndarray, atol: float, rtol: float) -> dict:
    diff = np.abs(ref.astype(np.float64) - out.astype(np.float64))
    denom = np.maximum(np.abs(ref.astype(np.float64)), 1e-12)
    cos = float(np.sum(ref * out) / (np.linalg.norm(ref) * np.linalg.norm(out) + 1e-30))
    within = diff <= atol + rtol * np.abs(ref)
    return {
        "max_abs_error": float(diff.max()),
        "mean_abs_error": float(diff.mean()),
        "max_rel_error": float((diff / denom).max()),
        "cosine_similarity": cos,
        "fraction_within_tolerance": float(within.mean()),
        "top1_agreement": float(np.mean(ref.argmax(axis=-1) == out.argmax(axis=-1))) if ref.ndim >= 2 else None,
        "atol": atol,
        "rtol": rtol,
        "passed": bool(within.all()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/onnx/model.onnx")
    p.add_argument("--reference", help="reference .npz (default: <model>.reference.npz)")
    p.add_argument("--config", default="configs/model.yaml", help="for tolerances")
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float)
    p.add_argument("--report", help="output JSON (default: <model>.validation.json)")
    a = p.parse_args()

    model_path = Path(a.model)
    vcfg = load_yaml(a.config).get("validation", {}) if Path(a.config).exists() else {}
    atol = a.atol if a.atol is not None else float(vcfg.get("atol", 1e-4))
    rtol = a.rtol if a.rtol is not None else float(vcfg.get("rtol", 1e-3))

    report: dict = {"created_utc": utc_now(), "model": str(model_path), "model_sha256": sha256_file(model_path),
                    "tool_versions": tool_versions(), "checks": {}}
    ok = True

    # 1. structural checks
    try:
        onnx.checker.check_model(str(model_path), full_check=True)
        report["checks"]["checker"] = {"passed": True}
    except Exception as e:  # noqa: BLE001
        report["checks"]["checker"] = {"passed": False, "error": str(e)}
        ok = False

    model = onnx.load(str(model_path))
    inferred = shape_inference.infer_shapes(model, strict_mode=False)
    initializer_names = {i.name for i in model.graph.initializer}
    report["opset"] = [{"domain": o.domain or "ai.onnx", "version": o.version} for o in model.opset_import]
    report["inputs"] = [tensor_info(i) for i in model.graph.input if i.name not in initializer_names]
    report["outputs"] = [tensor_info(o) for o in model.graph.output]
    report["checks"]["shape_inference"] = {"passed": True, "value_infos": len(inferred.graph.value_info)}

    # 2. operator inventory (feed this into the per-target compatibility checklist)
    ops = Counter((n.domain or "ai.onnx", n.op_type) for n in model.graph.node)
    report["operators"] = [{"domain": d, "op_type": t, "count": c} for (d, t), c in sorted(ops.items())]
    custom = [o for o in report["operators"] if o["domain"] not in ("ai.onnx", "ai.onnx.ml")]
    report["checks"]["no_custom_domains"] = {"passed": not custom, "custom_ops": custom}
    ok &= not custom

    # 3. numerical agreement with ONNX Runtime
    ref_path = Path(a.reference) if a.reference else model_path.with_suffix(".reference.npz")
    if ref_path.exists():
        import onnxruntime as ort

        ref = np.load(ref_path)
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        outs = np.stack([sess.run(None, {in_name: x[None]})[0][0] for x in ref["inputs"]])
        m = error_metrics(ref["outputs"], outs, atol, rtol)
        m["reference"] = str(ref_path)
        m["runtime"] = f"onnxruntime {ort.__version__} CPUExecutionProvider FP32"
        report["checks"]["numerical_pytorch_vs_onnxruntime"] = m
        ok &= m["passed"]
    else:
        report["checks"]["numerical_pytorch_vs_onnxruntime"] = {"passed": None, "skipped": f"{ref_path} not found"}

    report["passed"] = bool(ok)
    out = Path(a.report) if a.report else model_path.with_suffix(".validation.json")
    write_json(out, report)

    # human-readable summary
    print(f"[validate] {model_path}")
    for i in report["inputs"]:
        print(f"  input  {i['name']}: {i['dtype']} {i['shape']}{'' if i['static'] else ' (dynamic)'}")
    for o in report["outputs"]:
        print(f"  output {o['name']}: {o['dtype']} {o['shape']}{'' if o['static'] else ' (dynamic)'}")
    print("  ops: " + ", ".join(f"{o['op_type']}x{o['count']}" for o in report["operators"]))
    for k, v in report["checks"].items():
        status = {True: "PASS", False: "FAIL", None: "SKIP"}[v.get("passed")]
        extra = f" max_abs={v['max_abs_error']:.3g} cos={v['cosine_similarity']:.6f}" if "max_abs_error" in v else ""
        print(f"  [{status}] {k}{extra}")
    print(f"[validate] report -> {out}  overall: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
