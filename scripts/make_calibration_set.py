#!/usr/bin/env python3
"""Build an INT8 calibration set: images -> preprocessed raw float32 tensors (*.f32).

Uses the same reference preprocessing as validation, so the calibration data
matches what the deployed application feeds the model. The TensorRT backend
reads the output directory via --calib-dir / BackendOptions::calibration_dir.

  python scripts/make_calibration_set.py --images data/calib_images \
      --output data/calib_f32 --max 500 --manifest data/calib_f32/manifest.json

Images: .ppm always; .jpg/.png/... if Pillow is installed. Record the
manifest in your experiment notes — the calibration subset is part of the result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import load_yaml, sha256_file, utc_now, write_json  # noqa: E402
from common.preprocess import preprocess, read_ppm  # noqa: E402

EXTS = {".ppm", ".jpg", ".jpeg", ".png", ".bmp"}


def load_rgb(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".ppm":
        return read_ppm(str(path))
    from PIL import Image  # optional

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/model.yaml")
    p.add_argument("--max", type=int, default=500)
    p.add_argument("--manifest")
    a = p.parse_args()

    cfg = load_yaml(a.config)
    icfg, pcfg = cfg["input"], cfg["preprocessing"]
    files = sorted(f for f in Path(a.images).rglob("*") if f.suffix.lower() in EXTS)[: a.max]
    if not files:
        print(f"no images found in {a.images}", file=sys.stderr)
        return 1
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, f in enumerate(files):
        x = preprocess(load_rgb(f), icfg["height"], icfg["width"], pcfg["mean"], pcfg["std"], pcfg["scale"])
        dst = out / f"{i:05d}.f32"
        x.astype("<f4").tofile(dst)
        entries.append({"source": str(f), "source_sha256": sha256_file(f), "tensor": dst.name})
    if a.manifest:
        write_json(a.manifest, {"created_utc": utc_now(), "config": a.config, "shape": list(x.shape),
                                "count": len(entries), "files": entries})
    print(f"wrote {len(entries)} tensors of shape {list(x.shape)} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
