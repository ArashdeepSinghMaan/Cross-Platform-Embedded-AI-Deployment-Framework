#!/usr/bin/env python3
"""Benchmark an ONNX model with ONNX Runtime, and build reports from result files.

Two sub-commands:

  run     Measure load time, first-inference latency, steady-state latency
          percentiles, throughput, peak memory and numerical deviation for one
          (model, execution provider) pair. Writes one JSON result.

  report  Merge result JSON files (from `run` *or* from the C++ inference_app
          `--benchmark` mode, which uses the same schema) into a Markdown table.

Examples:
  python scripts/benchmark.py run --model models/onnx/model.onnx \
      --provider CPUExecutionProvider --output benchmarks/results/ort_cpu.json
  python scripts/benchmark.py report benchmarks/results/*.json \
      --output benchmarks/reports/summary.md

Only publish numbers measured on the named hardware. The platform block in
each result records where it was measured.
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import sha256_file, tool_versions, utc_now, write_json  # noqa: E402

SCHEMA_VERSION = 1


def latency_stats(samples_ms: list[float]) -> dict:
    """Percentiles use the 'linear' method (NumPy default) — same as the C++ LatencyStats."""
    a = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=0)),
        "min": float(a.min()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024  # bytes on macOS, KiB on Linux


def jetson_conditions() -> dict:
    """Best-effort capture of Jetson power/clock state (no sudo)."""
    info: dict = {}
    rel = Path("/etc/nv_tegra_release")
    if rel.exists():
        info["l4t_release"] = rel.read_text().splitlines()[0].strip()
    model = Path("/proc/device-tree/model")
    if model.exists():
        info["device_model"] = model.read_bytes().rstrip(b"\x00").decode(errors="replace")
    for tz in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))[:8]:
        try:
            info.setdefault("thermal_c", {})[(tz / "type").read_text().strip()] = int((tz / "temp").read_text()) / 1000
        except OSError:
            pass
    return info


def cmd_run(a: argparse.Namespace) -> int:
    import onnxruntime as ort

    so = ort.SessionOptions()
    if a.threads:
        so.intra_op_num_threads = a.threads
    t0 = time.perf_counter()
    sess = ort.InferenceSession(a.model, sess_options=so, providers=[a.provider])
    load_ms = (time.perf_counter() - t0) * 1e3
    active = sess.get_providers()[0]
    if active != a.provider:
        print(f"[bench] WARNING: requested {a.provider} but ONNX Runtime is using {active}", file=sys.stderr)

    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else a.batch for d in inp.shape]
    ref_path = Path(a.reference) if a.reference else Path(a.model).with_suffix(".reference.npz")
    ref = np.load(ref_path) if ref_path.exists() else None
    x = (ref["inputs"][:1] if ref is not None and shape[0] == 1
         else np.random.default_rng(0).standard_normal(shape).astype(np.float32))

    t0 = time.perf_counter()
    sess.run(None, {inp.name: x})
    first_ms = (time.perf_counter() - t0) * 1e3

    for _ in range(a.warmup):
        sess.run(None, {inp.name: x})

    samples = []
    wall0 = time.perf_counter()
    for _ in range(a.iterations):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        samples.append((time.perf_counter() - t0) * 1e3)
    wall = time.perf_counter() - wall0

    accuracy = None
    if ref is not None and shape[0] == 1:
        outs = np.stack([sess.run(None, {inp.name: s[None]})[0][0] for s in ref["inputs"]])
        diff = np.abs(outs - ref["outputs"])
        accuracy = {
            "reference": str(ref_path),
            "max_abs_error": float(diff.max()),
            "mean_abs_error": float(diff.mean()),
            "top1_agreement": float(np.mean(outs.argmax(-1) == ref["outputs"].argmax(-1))),
        }

    result = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "tool": "scripts/benchmark.py",
        "platform": {"name": a.platform_name or platform.node(), "machine": platform.machine(),
                     "processor": platform.processor(), **jetson_conditions()},
        "backend": f"onnxruntime/{active}",
        "precision": a.precision,
        "model": {"path": a.model, "sha256": sha256_file(a.model)},
        "input_shape": shape,
        "batch": shape[0],
        "load_ms": load_ms,
        "first_inference_ms": first_ms,
        "warmup_iterations": a.warmup,
        "iterations": a.iterations,
        "latency_ms": latency_stats(samples),
        "throughput_fps": a.iterations * shape[0] / wall,
        "peak_rss_mb": peak_rss_mb(),
        "end_to_end": False,  # model inference only; pre/postprocessing not included
        "accuracy": accuracy,
        "versions": tool_versions(),
        "conditions": {"threads": a.threads, "notes": a.notes},
    }
    write_json(a.output, result)
    lat = result["latency_ms"]
    print(f"[bench] {result['backend']} {a.precision} shape={shape} load={load_ms:.1f}ms first={first_ms:.2f}ms "
          f"p50={lat['p50']:.3f} p90={lat['p90']:.3f} p99={lat['p99']:.3f} ms "
          f"thr={result['throughput_fps']:.1f}/s rss={result['peak_rss_mb']:.0f}MB -> {a.output}")
    return 0


def _fmt(v, nd=2) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def cmd_report(a: argparse.Namespace) -> int:
    rows = []
    for f in a.results:
        r = json.loads(Path(f).read_text())
        lat, acc = r.get("latency_ms", {}), r.get("accuracy") or {}
        rows.append([
            r.get("platform", {}).get("name", "?"), r.get("backend", "?"), r.get("precision", "?"),
            "x".join(map(str, r.get("input_shape", []))),
            _fmt(lat.get("p50"), 3), _fmt(lat.get("p90"), 3), _fmt(lat.get("p99"), 3),
            _fmt(r.get("throughput_fps"), 1), _fmt(r.get("peak_rss_mb"), 0),
            _fmt(acc.get("max_abs_error"), 6) if acc else "—",
            _fmt(acc.get("top1_agreement"), 3) if acc else "—",
            "yes" if r.get("end_to_end") else "no", Path(f).name,
        ])
    hdr = ["Platform", "Backend", "Precision", "Input", "p50 ms", "p90 ms", "p99 ms", "Throughput /s",
           "Peak RSS MB", "Max abs err", "Top-1 agree", "E2E", "Source"]
    lines = [
        "# Benchmark summary", "",
        f"Generated {utc_now()} from {len(rows)} result file(s). Every row was measured on the platform named in it;",
        "see the source JSON for runtime versions, power mode, clocks and thermal state.", "",
        "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    text = "\n".join(lines) + "\n"
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(text)
        print(f"[bench] report -> {a.output}")
    else:
        print(text)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark one model/provider")
    r.add_argument("--model", default="models/onnx/model.onnx")
    r.add_argument("--provider", default="CPUExecutionProvider",
                   help="e.g. CPUExecutionProvider, CUDAExecutionProvider, TensorrtExecutionProvider")
    r.add_argument("--precision", default="fp32", help="label recorded in the result")
    r.add_argument("--batch", type=int, default=1, help="used only if the batch dim is dynamic")
    r.add_argument("--warmup", type=int, default=20)
    r.add_argument("--iterations", type=int, default=200)
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--reference")
    r.add_argument("--platform-name", help="e.g. 'Jetson AGX Orin 64GB MAXN'")
    r.add_argument("--notes", default="")
    r.add_argument("--output", required=True)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("report", help="merge result JSON files into a Markdown table")
    s.add_argument("results", nargs="+")
    s.add_argument("--output")
    s.set_defaults(func=cmd_report)

    a = p.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
