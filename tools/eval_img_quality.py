#!/usr/bin/env python3
"""Compare generated PNGs with a supplied reference or the BF16 and W8A8 Turbo references."""
import argparse
import math
import numpy as np
from PIL import Image


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def psnr_db(mse: float) -> float:
    """Use the evaluator's 99 dB convention for identical 8-bit images."""
    return 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def metrics(ref: np.ndarray, got: np.ndarray):
    diff = got - ref
    mse = float(np.mean(diff * diff))
    psnr = psnr_db(mse)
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


def compare_to_reference(reference, paths):
    with Image.open(reference) as image:
        size = image.size
        if min(size) < 8:
            raise ValueError("Images must be at least 8x8 for block SSIM")
        ref = np.asarray(image.convert("RGBA"), dtype=np.float64)
    print("Image\tRGB PSNR (dB)\tRGB SSIM (luma)\tRGB MAE\tAlpha PSNR (dB)\tAlpha MAE")
    for path in paths:
        with Image.open(path) as image:
            if image.size != size:
                raise ValueError(f"{path} is {image.size}, expected {size}")
            got = np.asarray(image.convert("RGBA"), dtype=np.float64)
        psnr, ssim, mae, _ = metrics(ref[..., :3], got[..., :3])
        alpha_diff = got[..., 3] - ref[..., 3]
        alpha_psnr = psnr_db(float(np.mean(alpha_diff**2)))
        alpha_mae = float(np.mean(np.abs(alpha_diff)))
        print(f"{path}\t{psnr:.2f}\t{ssim:.4f}\t{mae:.3f}\t{alpha_psnr:.2f}\t{alpha_mae:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", help="Same-size reference PNG for RGB and alpha comparison")
    parser.add_argument("images", nargs="+", help="Candidate PNGs")
    args = parser.parse_args()
    if args.reference:
        try:
            compare_to_reference(args.reference, args.images)
        except ValueError as exc:
            parser.error(str(exc))
        return

    ref_bf16 = load_rgb("/home/chihmin/src/qwen-image-native/prof/bf16_turbo_1824x1216.png")
    ref_w8a8 = load_rgb("/home/chihmin/src/qwen-image-native/prof/native_turbo_1824x1216.png")
    print(f"{'Image':<42} | {'vs BF16 (PSNR/SSIM/MAE)':<25} | {'vs W8A8 (PSNR/SSIM/MAE)'}")
    print("-" * 98)
    for p in args.images:
        img = load_rgb(p)
        p1, s1, m1, _ = metrics(ref_bf16, img)
        p2, s2, m2, _ = metrics(ref_w8a8, img)
        name = p.split("/")[-1]
        print(f"{name:<42} | {p1:5.2f} dB / {s1:.4f} / {m1:4.2f}  | {p2:5.2f} dB / {s2:.4f} / {m2:4.2f}")


if __name__ == "__main__":
    main()
