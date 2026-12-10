#!/usr/bin/env python3
"""Export a PyTorch model to ONNX and save reference inputs/outputs.

Outputs (next to --output):
  model.onnx                  the exported graph
  model.export.json           export parameters + tool versions
  model.reference.npz         fixed test inputs and PyTorch outputs, used by
                              validate_onnx.py and the C++/target numerical tests

Example:
  python scripts/export_onnx.py --config configs/model.yaml \
      --output models/onnx/model.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import load_yaml, sha256_file, tool_versions, utc_now, write_json, git_revision  # noqa: E402
from common.models import build_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/model.yaml")
    p.add_argument("--checkpoint", help="override model.checkpoint from the config")
    p.add_argument("--model", help="override model.name from the config")
    p.add_argument("--output", default="models/onnx/model.onnx")
    p.add_argument("--height", type=int, help="override input.height")
    p.add_argument("--width", type=int, help="override input.width")
    p.add_argument("--opset", type=int, help="override model.opset")
    p.add_argument("--dynamic-batch", action="store_true", help="export with a dynamic batch dimension")
    p.add_argument("--exporter", choices=["auto", "dynamo", "torchscript"], default="auto")
    p.add_argument("--seed", type=int, help="override validation.seed")
    return p.parse_args()


def onnx_opset(path: Path) -> int:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    return next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))


def export(model: torch.nn.Module, dummy: torch.Tensor, out: Path, in_name: str, out_name: str,
           opset: int, dynamic_batch: bool, exporter: str) -> str:
    kwargs = dict(input_names=[in_name], output_names=[out_name], opset_version=opset)
    attempts = ["dynamo", "torchscript"] if exporter == "auto" else [exporter]
    last_err: Exception | None = None
    for mode in attempts:
        try:
            if mode == "dynamo":
                dyn = {"x": {0: torch.export.Dim("batch", min=1, max=64)}} if dynamic_batch else None
                torch.onnx.export(model, (dummy,), str(out), dynamo=True, dynamic_shapes=dyn,
                                  external_data=False, **kwargs)
            else:
                axes = {in_name: {0: "batch"}, out_name: {0: "batch"}} if dynamic_batch else None
                torch.onnx.export(model, (dummy,), str(out), dynamo=False, dynamic_axes=axes,
                                  do_constant_folding=True, **kwargs)
            actual = onnx_opset(out)
            if actual != opset:
                # e.g. the dynamo exporter could not down-convert to the requested opset.
                # Older runtimes (TensorRT 8.6 supports up to opset 17) need the exact value.
                raise RuntimeError(f"requested opset {opset} but the exported model uses opset {actual}")
            return mode
        except Exception as e:  # noqa: BLE001 - try the next exporter
            last_err = e
            print(f"[export] {mode} exporter failed: {type(e).__name__}: {e}", file=sys.stderr)
    raise RuntimeError("all ONNX exporters failed") from last_err


def main() -> int:
    a = parse_args()
    cfg = load_yaml(a.config)
    mcfg, icfg, ocfg, vcfg = cfg["model"], cfg["input"], cfg["output"], cfg.get("validation", {})

    name = a.model or mcfg["name"]
    ckpt = a.checkpoint or mcfg.get("checkpoint")
    h = a.height or icfg["height"]
    w = a.width or icfg["width"]
    opset = a.opset or mcfg.get("opset", 17)
    dynamic = a.dynamic_batch or bool(icfg.get("dynamic_batch", False))
    seed = a.seed if a.seed is not None else vcfg.get("seed", 0)
    n_samples = int(vcfg.get("num_samples", 8))

    torch.manual_seed(seed)
    model = build_model(name, int(mcfg.get("num_classes", 1000)), ckpt)
    if ckpt is None:
        print("[export] WARNING: no checkpoint given; exporting randomly initialised weights (demo only)")

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(int(icfg.get("batch", 1)), int(icfg.get("channels", 3)), h, w)
    exporter_used = export(model, dummy, out, icfg["name"], ocfg["name"], opset, dynamic, a.exporter)

    # Reference data: fixed-seed inputs in the *preprocessed* domain (roughly N(0,1)).
    rng = np.random.default_rng(seed)
    inputs = rng.standard_normal((n_samples, int(icfg.get("channels", 3)), h, w)).astype(np.float32)
    with torch.no_grad():
        outputs = np.stack([model(torch.from_numpy(x[None]))[0].numpy() for x in inputs]).astype(np.float32)
    ref_path = out.with_suffix(".reference.npz")
    np.savez_compressed(ref_path, inputs=inputs, outputs=outputs)

    meta = {
        "created_utc": utc_now(),
        "source_revision": git_revision(),
        "model_name": name,
        "checkpoint": ckpt,
        "checkpoint_sha256": sha256_file(ckpt) if ckpt else None,
        "onnx_path": str(out),
        "onnx_sha256": sha256_file(out),
        "exporter": exporter_used,
        "opset": onnx_opset(out),
        "input": {"name": icfg["name"], "shape": list(dummy.shape), "layout": icfg.get("layout", "NCHW"),
                  "dtype": "float32", "dynamic_batch": dynamic},
        "output": {"name": ocfg["name"], "shape": [int(dummy.shape[0]), int(outputs.shape[1])], "dtype": "float32"},
        "preprocessing": cfg.get("preprocessing", {}),
        "reference": {"path": str(ref_path), "num_samples": n_samples, "seed": seed},
        "tool_versions": tool_versions(),
    }
    write_json(out.with_suffix(".export.json"), meta)
    print(f"[export] wrote {out} ({exporter_used} exporter, opset {opset})")
    print(f"[export] wrote {ref_path} and {out.with_suffix('.export.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
