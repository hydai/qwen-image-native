#!/usr/bin/env python3
"""Export ref_bundle.pt tensors to flat binary files for zero-dependency C++/HIP parity check."""
import argparse
from pathlib import Path
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="/home/chihmin/src/qwen-image-native/ref_dump_1824x1216/ref_bundle.pt")
    ap.add_argument("--out-dir", default="/home/chihmin/src/qwen-image-native/ref_dump_1824x1216")
    args = ap.parse_args()

    d = torch.load(args.bundle, map_location="cpu", weights_only=False)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    np.asarray(d["tok_ids"], dtype=np.int32).tofile(od / "tok_ids.bin")
    for k in ["sigmas", "noise", "te_out", "dit_step0_x", "dit_step0_t", "dit_step0_out",
              "dit_step1_x", "dit_step1_t", "dit_step1_out", "final_latent", "vae_decoded"]:
        if k in d:
            t = d[k].detach().float().contiguous().numpy()
            t.tofile(od / f"{k}.bin")
            print(f"Exported {k:16s} shape={str(tuple(d[k].shape)):22s} -> {k}.bin ({t.nbytes/1e6:.2f} MB)")

    # Quick mathematical check of Euler step between step0 and step1 in ref_bundle!
    if all(k in d for k in ("dit_step0_x", "dit_step0_out", "dit_step0_t", "dit_step1_x", "dit_step1_t")):
        x0 = d["dit_step0_x"].float()
        v0 = d["dit_step0_out"].float()
        t0 = float(d["dit_step0_t"].item())
        t1 = float(d["dit_step1_t"].item())
        x1_ref = d["dit_step1_x"].float()
        x1_pred = x0 + (t1 - t0) * v0
        max_diff = (x1_pred - x1_ref).abs().max().item()
        print(f"[CHECK] Euler x0 + (t1-t0)*v0 vs step1_x: max_abs_diff = {max_diff:.6f}")


if __name__ == "__main__":
    main()
