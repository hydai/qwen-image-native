#!/usr/bin/env python3
"""
Baseline benchmark, reference tensor dumper, and rocprofv3 workload runner
for Qwen-Image-2.1 (TE: Qwen3-VL-8B INT8 ConvRot, DiT: 32-block INT8 ConvRot,
VAE: Wan2.2-layout BF16 RGBA) inside ComfyUI.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/chihmin/src/ComfyUI")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/home/chihmin/.cache/miopen-comfyui")

import torch
import comfy.sd
import comfy.sample
import comfy.samplers
import comfy.model_management
import folder_paths

UNET_PATH = "/home/chihmin/src/ComfyUI/models/diffusion_models/qwen_image_2.1_int8_convrot.safetensors"
CLIP_PATH = "/home/chihmin/src/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
VAE_PATH = "/home/chihmin/src/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors"

DEFAULT_PROMPT = (
    "A cinematic cyberpunk Tokyo alley at midnight in heavy rain, glowing neon kanji signs "
    "reflecting on wet cobblestone pavement, a young woman in a sleek black techwear jacket "
    "holding a transparent umbrella, shallow depth of field, 35mm film grain, ultra detailed"
)
DEFAULT_NEG = (
    "malformed hands, extra fingers, missing fingers, fused fingers, bad anatomy, blurry"
)


def sync():
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1824)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--dit-path", type=str, default=UNET_PATH)
    ap.add_argument("--sigmas", type=str, default="", help="Comma-separated manual sigmas (e.g. Turbo 8-step)")
    ap.add_argument("--dump-dir", type=str, default="")
    ap.add_argument("--save-png", type=str, default="")
    ap.add_argument("--trace-mode", action="store_true",
                    help="Run warmup + sleep(1.0) + 1 TE + 2 DiT steps + 1 VAE for rocprofv3")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    device = comfy.model_management.get_torch_device()
    print(f"[INFO] Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    # 1. Load Text Encoder
    t0 = time.perf_counter()
    clip = comfy.sd.load_clip(
        ckpt_paths=[CLIP_PATH],
        clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
    )
    te_load_s = time.perf_counter() - t0
    print(f"[TIME] TE load: {te_load_s:.3f}s", flush=True)

    # Warmup TE with a distinct prompt so timed encode is NOT cache-hit
    warm_tokens = clip.tokenize(args.prompt + " warmup distinct", images=[], keep_vision=True, prevent_empty_text=True)
    _ = clip.encode_from_tokens_scheduled(warm_tokens)
    sync()
    # Clear any token-keyed encode cache on clip so timed encode measures real GPU compute
    for attr in ("_encode_cache", "encode_cache", "_token_cache"):
        if hasattr(clip, attr) and isinstance(getattr(clip, attr), dict):
            getattr(clip, attr).clear()
    tokens = clip.tokenize(args.prompt, images=[], keep_vision=True, prevent_empty_text=True)
    if args.trace_mode:
        time.sleep(1.0)
    t0 = time.perf_counter()
    pos_cond = clip.encode_from_tokens_scheduled(tokens)
    sync()
    te_run_s = time.perf_counter() - t0
    pos_tensor = pos_cond[0][0].detach().clone()
    print(f"[TIME] TE encode: {te_run_s*1000:.2f} ms | hidden shape={tuple(pos_tensor.shape)} dtype={pos_tensor.dtype}", flush=True)

    # Also capture exact token ids for native TE validation
    tok_ids = [t[0] for t in tokens["qwen3vl_8b"][0]]

    neg_tokens = clip.tokenize(DEFAULT_NEG, images=[], keep_vision=True, prevent_empty_text=True)
    neg_cond = clip.encode_from_tokens_scheduled(neg_tokens)
    sync()

    # Unload TE from GPU before DiT
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    # 2. Load DiT
    t0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(args.dit_path)
    dit_load_s = time.perf_counter() - t0
    print(f"[TIME] DiT load: {dit_load_s:.3f}s", flush=True)

    lh, lw = args.height // 16, args.width // 16
    latent = torch.zeros([1, 64, lh, lw], dtype=torch.float32)
    noise = comfy.sample.prepare_noise(latent, args.seed, None)

    # Hook DiT _forward to record per-step timings and capture step-0/step-1 IO
    dm = model.model.diffusion_model
    orig_fwd = dm._forward
    step_times = []
    captured = {}

    def wrapped_fwd(x, timesteps, context, *fargs, **fkwargs):
        sync()
        idx = len(step_times)
        if args.trace_mode and idx == 0:
            time.sleep(1.0)
        ts0 = time.perf_counter()
        out = orig_fwd(x, timesteps, context, *fargs, **fkwargs)
        sync()
        dt = time.perf_counter() - ts0
        step_times.append(dt)
        if args.dump_dir and idx in (0, 1):
            captured[f"dit_step{idx}_x"] = x.detach().cpu()
            captured[f"dit_step{idx}_t"] = timesteps.detach().cpu()
            captured[f"dit_step{idx}_ctx"] = context.detach().cpu()
            captured[f"dit_step{idx}_out"] = out.detach().cpu()
        return out

    dm._forward = wrapped_fwd

    steps = 3 if args.trace_mode else args.steps
    # If trace_mode: do 1 warmup step (separate call) or just use 3 steps and inspect steps 0,1,2
    if args.trace_mode:
        # Warmup 1 step to compile/warm any HIP kernels
        _ = comfy.sample.sample(
            model, noise, 2, args.cfg, "euler", "simple",
            pos_cond, neg_cond, latent, denoise=1.0,
            disable_noise=False, start_step=0, last_step=1, force_full_denoise=False,
            noise_mask=None, callback=None, disable_pbar=True, seed=args.seed,
        )
        sync()
        step_times.clear()
        captured.clear()
        time.sleep(1.0)

    t0 = time.perf_counter()
    if args.sigmas:
        sig_list = [float(x.strip()) for x in args.sigmas.split(",") if x.strip()]
        sigmas_t = torch.tensor(sig_list, dtype=torch.float32)
        steps = len(sig_list) - 1
        sampler_obj = comfy.samplers.sampler_object("euler")
        samples = comfy.sample.sample_custom(
            model, noise, args.cfg, sampler_obj, sigmas_t,
            pos_cond, neg_cond, latent,
            noise_mask=None, callback=None, disable_pbar=True, seed=args.seed,
        )
        sigmas = sigmas_t
    else:
        samples = comfy.sample.sample(
            model, noise, steps, args.cfg, "euler", "simple",
            pos_cond, neg_cond, latent, denoise=1.0,
            disable_noise=False, start_step=None, last_step=None, force_full_denoise=True,
            noise_mask=None, callback=None, disable_pbar=True, seed=args.seed,
        )
        ms = model.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(ms, "simple", args.steps).detach().cpu()
    sync()
    dit_total_s = time.perf_counter() - t0
    print(f"[TIME] DiT {steps} steps total: {dit_total_s:.3f}s", flush=True)
    if step_times:
        print(f"       step 0 (prefix fill): {step_times[0]*1000:.2f} ms", flush=True)
        if len(step_times) > 1:
            rest = step_times[1:]
            mean_ms = sum(rest) / len(rest) * 1000
            med_ms = sorted(rest)[len(rest)//2] * 1000
            min_ms = min(rest) * 1000
            print(f"       steps 1..{len(step_times)-1}: mean={mean_ms:.2f} ms, median={med_ms:.2f} ms, min={min_ms:.2f} ms", flush=True)

    # Unload DiT before VAE
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    # 3. Load & Run VAE Decode
    t0 = time.perf_counter()
    sd = comfy.utils.load_torch_file(VAE_PATH)
    vae = comfy.sd.VAE(sd=sd)
    vae_load_s = time.perf_counter() - t0
    print(f"[TIME] VAE load: {vae_load_s:.3f}s", flush=True)

    # Warmup VAE
    _ = vae.decode(samples)
    sync()
    if args.trace_mode:
        time.sleep(1.0)
    t0 = time.perf_counter()
    decoded = vae.decode(samples)
    sync()
    vae_run_s = time.perf_counter() - t0
    print(f"[TIME] VAE decode: {vae_run_s*1000:.2f} ms | out shape={tuple(decoded.shape)} dtype={decoded.dtype}", flush=True)

    # Save decoded PNG if requested
    if args.save_png:
        from PIL import Image
        import numpy as np
        Path(args.save_png).parent.mkdir(parents=True, exist_ok=True)
        arr = (decoded[0].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
        mode = "RGBA" if arr.shape[-1] == 4 else "RGB"
        Image.fromarray(arr, mode=mode).save(args.save_png)
        print(f"[INFO] Saved baseline PNG to {args.save_png} ({arr.shape[1]}x{arr.shape[0]} {mode})", flush=True)

    # Summary
    summary = {
        "width": args.width,
        "height": args.height,
        "latent_hw": [lh, lw],
        "n_img_tokens": lh * lw,
        "n_txt_tokens": int(pos_tensor.shape[1]),
        "steps": steps,
        "te_load_s": te_load_s,
        "te_run_ms": te_run_s * 1000.0,
        "dit_load_s": dit_load_s,
        "dit_total_s": dit_total_s,
        "dit_step0_ms": step_times[0] * 1000.0 if step_times else 0.0,
        "dit_step_rest_median_ms": (sorted(step_times[1:])[len(step_times[1:])//2] * 1000.0) if len(step_times) > 1 else 0.0,
        "dit_step_ms": [x * 1000.0 for x in step_times],
        "vae_load_s": vae_load_s,
        "vae_run_ms": vae_run_s * 1000.0,
        "e2e_compute_s": te_run_s + dit_total_s + vae_run_s,
    }
    print(json.dumps(summary, indent=2), flush=True)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2))

    if args.dump_dir:
        dd = Path(args.dump_dir)
        dd.mkdir(parents=True, exist_ok=True)
        torch.save({
            "prompt": args.prompt,
            "tok_ids": tok_ids,
            "te_out": pos_tensor.detach().cpu(),
            "noise": noise.detach().cpu(),
            "sigmas": sigmas.detach().cpu(),
            "final_latent": samples.detach().cpu(),
            "vae_decoded": decoded.detach().cpu(),
            "width": args.width,
            "height": args.height,
            "steps": args.steps,
            "seed": args.seed,
            **captured,
        }, dd / "ref_bundle.pt")
        print(f"[INFO] Saved reference bundle to {dd / 'ref_bundle.pt'}", flush=True)


if __name__ == "__main__":
    main()
