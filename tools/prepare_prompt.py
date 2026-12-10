#!/usr/bin/env python3
"""
CPU-only prompt & noise preparer for qwen_image_native.
Tokenizes any text prompt with Qwen-Image-2.1's exact Qwen3-VL chat template
and writes tok_ids.bin, noise.bin ([1, 64, H/16, W/16] fp32), and sigmas.bin
into --out-dir so qwen_image_native can run with zero Python/PyTorch GPU overhead.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen2TokenizerFast

T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Comprehend and analyze the provided prompt.<|im_end|>\n"
    "<|im_start|>user\n"
    "{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

TURBO_8STEP_SIGMAS = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"


def main():
    ap = argparse.ArgumentParser(description="Prepare tok_ids.bin, noise.bin, sigmas.bin for qwen_image_native")
    ap.add_argument("--prompt", required=True, help="Text prompt")
    ap.add_argument("--out-dir", required=True, help="Output directory for tok_ids.bin / noise.bin / sigmas.bin")
    ap.add_argument("--tokenizer", default="/home/chihmin/src/ComfyUI/comfy/text_encoders/qwen25_tokenizer",
                    help="Path to Qwen2/Qwen3-VL tokenizer directory (vocab.json + merges.txt)")
    ap.add_argument("--width", type=int, default=1824)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sigmas", default=TURBO_8STEP_SIGMAS, help="Comma-separated Euler sigma schedule")
    args = ap.parse_args()

    assert args.width % 16 == 0 and args.height % 16 == 0, "Width and height must be multiples of 16"
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)

    tok = Qwen2TokenizerFast.from_pretrained(args.tokenizer)
    ids = np.asarray(tok.encode(T2I_TEMPLATE.format(args.prompt), add_special_tokens=False), dtype=np.int32)
    ids.tofile(od / "tok_ids.bin")

    sigmas = np.asarray([float(x) for x in args.sigmas.split(",") if x.strip()], dtype=np.float32)
    sigmas.tofile(od / "sigmas.bin")

    lh, lw = args.height // 16, args.width // 16
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn((1, 64, lh, lw), generator=g, dtype=torch.float32).numpy()
    noise.tofile(od / "noise.bin")

    print(f"[OK] Wrote {od}: tok_ids={len(ids)} (S_keep={len(ids)-14}), steps={len(sigmas)-1}, noise={noise.shape}, seed={args.seed}")


if __name__ == "__main__":
    main()
