"""Reference (NumPy) preprocessing.

This must stay numerically identical to src/preprocessing/image_preprocess.cpp.
tests/python/test_preprocess_parity.py checks the two against each other.
"""
from __future__ import annotations

import numpy as np


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize of an HWC uint8 image, half-pixel centres (align_corners=False).

    Returns float32 HWC in the 0..255 range (no rounding), matching the C++ code.
    """
    in_h, in_w, c = img.shape
    src = img.astype(np.float32)
    sy = in_h / out_h
    sx = in_w / out_w

    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * sy - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * sx - 0.5
    ys = np.clip(ys, 0.0, in_h - 1)
    xs = np.clip(xs, 0.0, in_w - 1)

    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]

    top = src[y0][:, x0] * (1 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1 - wx) + src[y1][:, x1] * wx
    out = top * (1 - wy) + bot * wy
    assert out.shape == (out_h, out_w, c)
    return out.astype(np.float32)


def preprocess(
    img_hwc_rgb_u8: np.ndarray,
    height: int,
    width: int,
    mean: list[float],
    std: list[float],
    scale: float = 1.0 / 255.0,
) -> np.ndarray:
    """HWC RGB uint8 image -> NCHW float32 tensor with batch 1."""
    if img_hwc_rgb_u8.dtype != np.uint8 or img_hwc_rgb_u8.ndim != 3 or img_hwc_rgb_u8.shape[2] != 3:
        raise ValueError("expected HxWx3 uint8 RGB image")
    if img_hwc_rgb_u8.shape[:2] != (height, width):
        x = resize_bilinear(img_hwc_rgb_u8, height, width)
    else:
        x = img_hwc_rgb_u8.astype(np.float32)
    x = x * np.float32(scale)
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def read_ppm(path: str) -> np.ndarray:
    """Read a binary PPM (P6, maxval 255) into an HWC uint8 RGB array."""
    with open(path, "rb") as f:
        data = f.read()
    tokens: list[bytes] = []
    i = 0
    while len(tokens) < 4:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while data[i : i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    i += 1  # single whitespace after maxval
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P6" or maxval != 255:
        raise ValueError("only binary P6 PPM with maxval 255 is supported")
    return np.frombuffer(data, dtype=np.uint8, count=w * h * 3, offset=i).reshape(h, w, 3).copy()


def write_ppm(path: str, img: np.ndarray) -> None:
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
