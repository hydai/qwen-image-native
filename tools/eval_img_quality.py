#!/usr/bin/env python3
"""Compare generated 1824x1216 PNGs against BF16 Turbo & W8A8 Turbo references."""
import sys
import math
import numpy as np
from PIL import Image


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def metrics(ref: np.ndarray, got: np.ndarray):
    diff = got - ref
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
    mae = float(np.mean(np.abs(diff)))
    r = ref.reshape(-1)
    g = got.reshape(-1)
    cos = float(np.dot(r, g) / (np.linalg.norm(r) * np.linalg.norm(g) + 1e-12))
    # Fast global luminance SSIM-like correlation on 8x8 blocks
    yr = 0.299 * ref[..., 0] + 0.587 * ref[..., 1] + 0.114 * ref[..., 2]
    yg = 0.299 * got[..., 0] + 0.587 * got[..., 1] + 0.114 * got[..., 2]
    H, W = yr.shape
    H8, W8 = (H // 8) * 8, (W // 8) * 8
    br = yr[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    bg = yg[:H8, :W8].reshape(H8 // 8, 8, W8 // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mr, mg = br.mean(axis=1), bg.mean(axis=1)
    vr, vg = br.var(axis=1), bg.var(axis=1)
    cov = ((br - mr[:, None]) * (bg - mg[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ssim = float(np.mean(((2 * mr * mg + c1) * (2 * cov + c2)) / ((mr**2 + mg**2 + c1) * (vr + vg + c2))))
    return psnr, ssim, mae, cos


if __name__ == "__main__":
    ref_bf16 = load_rgb("/home/chihmin/src/qwen-image-native/prof/bf16_turbo_1824x1216.png")
    ref_w8a8 = load_rgb("/home/chihmin/src/qwen-image-native/prof/native_turbo_1824x1216.png")
    print(f"{'Image':<42} | {'vs BF16 (PSNR/SSIM/MAE)':<25} | {'vs W8A8 (PSNR/SSIM/MAE)'}")
    print("-" * 98)
    for p in sys.argv[1:]:
        img = load_rgb(p)
        p1, s1, m1, _ = metrics(ref_bf16, img)
        p2, s2, m2, _ = metrics(ref_w8a8, img)
        name = p.split("/")[-1]
        print(f"{name:<42} | {p1:5.2f} dB / {s1:.4f} / {m1:4.2f}  | {p2:5.2f} dB / {s2:.4f} / {m2:4.2f}")
