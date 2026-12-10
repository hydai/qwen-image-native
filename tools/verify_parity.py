#!/usr/bin/env python3
"""Compare native RDNA 3.5 C++/HIP binary outputs against ComfyUI ref_bundle.pt."""
import argparse
from pathlib import Path
import numpy as np
import torch


def compare(name: str, ref: np.ndarray, nat: np.ndarray):
    ref = ref.astype(np.float64).ravel()
    nat = nat.astype(np.float64).ravel()
    assert ref.shape == nat.shape, f"{name}: shape mismatch {ref.shape} vs {nat.shape}"
    diff = np.abs(ref - nat)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    cos = float(np.dot(ref, nat) / (np.linalg.norm(ref) * np.linalg.norm(nat) + 1e-12))
    rel_l2 = float(np.linalg.norm(ref - nat) / (np.linalg.norm(ref) + 1e-12))
    psnr = 20.0 * np.log10(1.0 / max(rmse, 1e-12)) if name == "VAE_RGBA" else float("nan")
    extra = f" | PSNR={psnr:.2f} dB" if name == "VAE_RGBA" else ""
    print(f"  {name:<16} | cos={cos:.6f} | rel_L2={rel_l2:.5f} | rmse={rmse:.5f} | mean_abs={mean_abs:.5f} | max_abs={max_abs:.5f}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/home/chihmin/src/qwen-image-native/ref_dump_1824x1216/ref_bundle.pt")
    ap.add_argument("--nat-dir", default="/home/chihmin/src/qwen-image-native/native_out_1824x1216")
    args = ap.parse_args()

    d = torch.load(args.bundle, map_location="cpu", weights_only=False)
    nd = Path(args.nat_dir)
    print("=== NUMERICAL PARITY: NATIVE RDNA 3.5 (gfx1151) vs COMFYUI REFERENCE (1824x1216) ===")
    pairs = [
        ("TE_OUT",       "te_out",        "native_te_out.bin"),
        ("DiT_STEP0",    "dit_step0_out", "native_dit_step0_out.bin"),
        ("DiT_STEP1",    "dit_step1_out", "native_dit_step1_out.bin"),
        ("VAE_RGBA",     "vae_decoded",   "native_vae_out.bin"),
    ]
    for nm, rk, nf in pairs:
        p = nd / nf
        if p.exists() and rk in d:
            ref = d[rk].detach().float().contiguous().numpy()
            nat = np.fromfile(p, dtype=np.float32).reshape(ref.shape)
            compare(nm, ref, nat)


if __name__ == "__main__":
    main()
