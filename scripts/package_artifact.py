#!/usr/bin/env python3
"""Package a model with everything needed to reproduce and verify a deployment.

Layout produced (only files that exist are copied):

  <output>/
    model.onnx
    compiled/                      backend-specific engine/context (optional)
    model_metadata.json            from <model>.export.json
    preprocessing.json
    runtime_config.json            backend YAML converted to JSON
    validation_report.json         from validate_onnx.py (and/or target validation)
    benchmark_report.json          list of benchmark result JSONs
    version_manifest.json          hashes, source revision, versions, target, precision

Example:
  python scripts/package_artifact.py --model models/onnx/model.onnx \
      --runtime-config configs/tensorrt.yaml \
      --engine models/artifacts/model_fp16.engine \
      --benchmark benchmarks/results/trt_fp16.json \
      --target "Jetson AGX Orin" --precision fp16 \
      --output models/artifacts/tiny_cnn_trt_fp16

`--verify <dir>` re-hashes a package and checks it against its manifest.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import git_revision, load_yaml, sha256_file, tool_versions, utc_now, write_json  # noqa: E402


def build(a: argparse.Namespace) -> int:
    model = Path(a.model)
    out = Path(a.output)
    if out.exists() and any(out.iterdir()) and not a.force:
        print(f"[package] {out} exists and is not empty (use --force)", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy2(model, out / "model.onnx")

    meta_src = model.with_suffix(".export.json")
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    write_json(out / "model_metadata.json", meta)
    write_json(out / "preprocessing.json", meta.get("preprocessing", {}))

    runtime_cfg = load_yaml(a.runtime_config) if a.runtime_config else {}
    write_json(out / "runtime_config.json", runtime_cfg)

    val_src = Path(a.validation) if a.validation else model.with_suffix(".validation.json")
    if val_src.exists():
        shutil.copy2(val_src, out / "validation_report.json")
    else:
        print(f"[package] WARNING: no validation report at {val_src}", file=sys.stderr)

    if a.benchmark:
        write_json(out / "benchmark_report.json", [json.loads(Path(b).read_text()) for b in a.benchmark])

    if a.engine:
        (out / "compiled").mkdir(exist_ok=True)
        for e in a.engine:
            shutil.copy2(e, out / "compiled" / Path(e).name)

    files = {}
    for f in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "version_manifest.json"):
        files[str(f.relative_to(out))] = sha256_file(f)

    manifest = {
        "created_utc": utc_now(),
        "source_revision": git_revision(),
        "model_name": meta.get("model_name"),
        "export": {k: meta.get(k) for k in ("exporter", "opset", "input", "output", "checkpoint_sha256")},
        "backend": runtime_cfg.get("backend"),
        "target": a.target,
        "precision": a.precision,
        "runtime_versions": runtime_cfg.get("target", {}),
        "packaging_tool_versions": tool_versions(),
        "files": files,
    }
    write_json(out / "version_manifest.json", manifest)
    print(f"[package] wrote {len(files) + 1} files to {out}")
    return 0


def verify(pkg: Path) -> int:
    manifest = json.loads((pkg / "version_manifest.json").read_text())
    bad = []
    for rel, digest in manifest["files"].items():
        p = pkg / rel
        if not p.exists():
            bad.append(f"missing {rel}")
        elif sha256_file(p) != digest:
            bad.append(f"hash mismatch {rel}")
    extra = {str(p.relative_to(pkg)) for p in pkg.rglob("*") if p.is_file()} - set(manifest["files"]) - {
        "version_manifest.json"}
    bad += [f"unlisted file {e}" for e in sorted(extra)]
    for b in bad:
        print(f"[verify] {b}", file=sys.stderr)
    print(f"[verify] {pkg}: {'OK' if not bad else 'FAILED'} ({len(manifest['files'])} files)")
    return 0 if not bad else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--verify", metavar="DIR", help="verify an existing package and exit")
    p.add_argument("--model", default="models/onnx/model.onnx")
    p.add_argument("--runtime-config")
    p.add_argument("--validation")
    p.add_argument("--benchmark", nargs="*", default=[])
    p.add_argument("--engine", nargs="*", default=[], help="compiled engine / context files")
    p.add_argument("--target", default=None, help="hardware the package was built and validated for")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--output")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.verify:
        return verify(Path(a.verify))
    if not a.output:
        p.error("--output is required unless --verify is given")
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
