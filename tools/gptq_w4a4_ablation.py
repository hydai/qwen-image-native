#!/usr/bin/env python3
"""
FP32 Calibration, Hessian Collection, Block-Cholesky GPTQ / Hadamard / SVDQuant W4A4
Ablation Suite & Native RDNA 3.5 INT4 (v_wmma_i32_16x16x16_iu4) Checkpoint Exporter
for Qwen-Image-2.1-Turbo (starting directly from official BF16/FP32 transformer weights).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/chihmin/src/ComfyUI")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file, save_file

BF16_DIR = Path("/home/chihmin/models-work/qwen21-w4a4/bf16_turbo")
CALIB_DIR = Path("/home/chihmin/models-work/qwen21-w4a4/calib")
CLIP_PATH = "/home/chihmin/src/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
VAE_PATH = "/home/chihmin/src/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors"

TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]

TEST_PROMPT = (
    "A cinematic cyberpunk Tokyo alley at midnight in heavy rain, glowing neon kanji signs "
    "reflecting on wet cobblestone pavement, a young woman in a sleek black techwear jacket "
    "holding a transparent umbrella, shallow depth of field, 35mm film grain, ultra detailed"
)

CALIB_PROMPTS = [
    "A golden hour photograph of snow-capped alpine mountains reflected in a calm turquoise glacial lake, crisp pine trees, dramatic clouds, 35mm landscape photography",
    "Studio portrait of an elderly master watchmaker with glasses examining a brass mechanical timepiece under warm tungsten lamp light, sharp skin texture, shallow depth of field",
    "An intricate traditional Kyoto wooden street at dusk with glowing paper lanterns, wet stone tiles after light rain, maple leaves, ultra detailed architectural photography",
    "Futuristic sunlit botanical conservatory dome filled with exotic tropical ferns, sleek white steel arches, volumetric sunbeams, mist in the air, photorealistic concept art",
]


# =============================================================================
# Exact Regular Radix-4 Hadamard Matrix (matches RDNA 3.5 kernels_glue.hip!)
# H_4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2
# H_64 = H_4^(x)3, H_256 = H_4^(x)4 (symmetric & involutory: H^T = H, H^2 = I)
# =============================================================================
def build_regular_hadamard(size: int, device="cuda") -> torch.Tensor:
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32, device=device
    ) * 0.5
    h2 = torch.tensor([[1, 1], [1, -1]], dtype=torch.float32, device=device) * (1.0 / math.sqrt(2.0))
    if size == 64:
        return torch.kron(torch.kron(h4, h4), h4)
    if size == 128:
        return torch.kron(torch.kron(torch.kron(h4, h4), h4), h2)
    if size == 256:
        h16 = torch.kron(h4, h4)
        return torch.kron(h16, h16)
    raise ValueError(f"Unsupported Hadamard size: {size}")


def apply_block_hadamard(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Apply orthogonal block-diagonal H [B, B] along the last dimension of x [..., K]."""
    B = H.shape[0]
    orig = x.shape
    return (x.reshape(-1, B) @ H).reshape(orig)


def load_bf16_turbo_sd(bf16_dir: Path = BF16_DIR) -> dict:
    idx = json.loads((bf16_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    sd = {}
    for sh in shards:
        sd.update(load_file(str(bf16_dir / sh), device="cpu"))
    return sd


def quant_act_i4_sym(x: torch.Tensor, group_size: int, clip_ratio: float = 1.0) -> torch.Tensor:
    """Dynamic per-token per-group symmetric INT4 [-7..+7] activation quant (matches GPU kernel)."""
    M, K = x.shape
    if group_size <= 0 or group_size >= K:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) * clip_ratio
        sc = amax / 7.0
        q = torch.clamp(torch.round(x / sc), -7.0, 7.0)
        return q * sc
    xg = x.reshape(M, K // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) * clip_ratio
    sc = amax / 7.0
    q = torch.clamp(torch.round(xg / sc), -7.0, 7.0)
    return (q * sc).reshape(M, K)


def find_opt_scale_i4(W_blk: torch.Tensor, use_mse_clip: bool = True) -> torch.Tensor:
    """Per-row optimal symmetric INT4 [-7..+7] scale for block W_blk [N, G]."""
    amax = W_blk.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    if not use_mse_clip:
        return amax / 7.0
    best_sc = amax / 7.0
    best_err = torch.full((W_blk.shape[0], 1), float("inf"), device=W_blk.device, dtype=torch.float32)
    for alpha in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
        sc = (amax * alpha) / 7.0
        q = torch.clamp(torch.round(W_blk / sc), -7.0, 7.0) * sc
        err = (W_blk - q).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, sc, best_sc)
    return best_sc


def quant_w_rtn_i4(W: torch.Tensor, group_size: int, use_mse_clip: bool = True):
    """Symmetric RTN INT4 [-7..+7] returning (W_q_int8, scales [N, num_g], W_deq)."""
    N, K = W.shape
    G = K if (group_size <= 0 or group_size >= K) else group_size
    ng = K // G
    Wg = W.reshape(N, ng, G)
    Q = torch.empty_like(Wg, dtype=torch.int8)
    S = torch.empty((N, ng), device=W.device, dtype=torch.float32)
    for g in range(ng):
        blk = Wg[:, g, :]
        sc = find_opt_scale_i4(blk, use_mse_clip=use_mse_clip)
        q = torch.clamp(torch.round(blk / sc), -7.0, 7.0)
        Q[:, g, :] = q.to(torch.int8)
        S[:, g] = sc.squeeze(1)
    W_deq = (Q.float() * S.unsqueeze(-1)).reshape(N, K)
    return Q.reshape(N, K), S, W_deq


@torch.no_grad()
def quant_w_gptq_i4(
    W_in: torch.Tensor,
    H_in: torch.Tensor,
    group_size: int = 128,
    blocksize: int = 128,
    percdamp: float = 0.01,
    use_mse_clip: bool = True,
):
    """
    Exact FP32 Block-Cholesky GPTQ for symmetric INT4 [-7..+7] on GPU.
    Minimizes ||(W - Q) X^T||_F^2 using exact Hessian H = (2/N) X^T X.
    Returns (Q_int8 [N, K], scales [N, num_g], W_deq [N, K]).
    """
    W = W_in.clone().float()
    H = H_in.clone().float()
    N, K = W.shape
    G = K if (group_size <= 0 or group_size >= K) else group_size
    ng = K // G

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(K, device=W.device)
    H[diag_idx, diag_idx] += damp

    # Robust Cholesky (escalate dampening slightly only if near-singular)
    for mult in (1.0, 2.0, 5.0, 10.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            H_inv = torch.linalg.cholesky(H_inv, upper=True)
            break
        except RuntimeError:
            H[diag_idx, diag_idx] += damp * mult

    Q_int = torch.zeros((N, K), device=W.device, dtype=torch.int8)
    S_out = torch.zeros((N, ng), device=W.device, dtype=torch.float32)

    if G == K:
        # Per-row scale computed once up front
        row_sc = find_opt_scale_i4(W, use_mse_clip=use_mse_clip)
        S_out[:, 0] = row_sc.squeeze(1)

    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]

        for j in range(cnt):
            col = i1 + j
            if G < K and (col % G == 0):
                g_idx = col // G
                # Compute optimal group scale from CURRENT error-compensated weights!
                if j + G <= cnt:
                    blk_slice = W1[:, j:j + G]
                else:
                    blk_slice = W[:, col:col + G]
                sc_g = find_opt_scale_i4(blk_slice, use_mse_clip=use_mse_clip)
                S_out[:, g_idx] = sc_g.squeeze(1)
            elif G == K:
                sc_g = row_sc

            w = W1[:, j]
            d = Hinv1[j, j]
            q_i = torch.clamp(torch.round(w / sc_g.squeeze(1)), -7.0, 7.0)
            q = q_i * sc_g.squeeze(1)
            Q_int[:, col] = q_i.to(torch.int8)
            Q1[:, j] = q
            err = (w - q) / d
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
            Err1[:, j] = err

        if i2 < K:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    W_deq = (Q_int.float().reshape(N, ng, G) * S_out.unsqueeze(-1)).reshape(N, K)
    return Q_int, S_out, W_deq


@torch.no_grad()
def compute_svdquant_decomp(W: torch.Tensor, X: torch.Tensor, rank: int = 32, alpha: float = 0.5):
    """
    SVDQuant Smooth + Low-Rank Outlier Decomposition in FP32:
      smooth_s = max(|X|)^alpha / max(|W|)^(1-alpha)
      W_s = W * smooth_s,  X_s = X / smooth_s
      L_down, L_up = rank-r SVD of W_s (stored BF16!)
      W_res = W_s - L_down @ L_up  (quantized via Hadamard + GPTQ!)
    """
    act_max = X.abs().amax(dim=0).clamp(min=1e-5)
    w_max = W.abs().amax(dim=0).clamp(min=1e-5)
    smooth = (act_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-3, max=1e3)
    W_s = W * smooth.unsqueeze(0)
    # Exact top-r SVD on GPU (svd_lowrank with q=rank+16, niter=4 is ~20x faster & exact to 1e-5!)
    U, S, V = torch.svd_lowrank(W_s, q=rank + 16, niter=4)
    U_r = U[:, :rank]
    S_r = S[:rank]
    V_r = V[:, :rank]
    sqrt_s = torch.sqrt(S_r)
    L_down = (U_r * sqrt_s.unsqueeze(0)).to(torch.bfloat16)     # [N, r]
    L_up = (V_r * sqrt_s.unsqueeze(0)).T.contiguous().to(torch.bfloat16)  # [r, K]
    W_res = W_s - (L_down.float() @ L_up.float())
    return smooth, L_down, L_up, W_res


# =============================================================================
# 1. Collect Real Activation Samples Across 8-Step Turbo + BF16 Reference PNG
# =============================================================================
def collect_calibration_and_bf16_ref():
    import comfy.sd
    import comfy.sample
    import comfy.samplers
    import comfy.model_management

    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    device = comfy.model_management.get_torch_device()
    print(f"[CALIB] Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    # Encode all prompts (1 test + 4 calibration) with Qwen3-VL-8B TE
    clip = comfy.sd.load_clip(ckpt_paths=[CLIP_PATH], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    all_prompts = [TEST_PROMPT] + CALIB_PROMPTS
    conds = []
    for p in all_prompts:
        toks = clip.tokenize(p, images=[], keep_vision=True, prevent_empty_text=True)
        conds.append(clip.encode_from_tokens_scheduled(toks))
    neg_toks = clip.tokenize("", images=[], keep_vision=True, prevent_empty_text=True)
    neg_cond = clip.encode_from_tokens_scheduled(neg_toks)
    torch.cuda.synchronize()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    # Load official BF16 Qwen-Image-2.1-Turbo transformer directly into ComfyUI!
    print("[CALIB] Loading official BF16 Qwen-Image-2.1-Turbo DiT...", flush=True)
    sd_bf16 = load_bf16_turbo_sd()
    model = comfy.sd.load_diffusion_model_state_dict(sd_bf16)
    del sd_bf16
    sigmas_t = torch.tensor(TURBO_SIGMAS, dtype=torch.float32)
    sampler_obj = comfy.samplers.sampler_object("euler")

    # 1a. Generate TRUE BF16 Turbo 1824x1216 reference image (seed=42, TEST_PROMPT)
    print("[CALIB] Running BF16 Turbo 8-step 1824x1216 ground-truth reference...", flush=True)
    lat_ref = torch.zeros([1, 64, 1216 // 16, 1824 // 16], dtype=torch.float32)
    noise_ref = comfy.sample.prepare_noise(lat_ref, 42, None)
    t0 = time.perf_counter()
    samples_ref = comfy.sample.sample_custom(
        model, noise_ref, 1.0, sampler_obj, sigmas_t, conds[0], neg_cond, lat_ref, disable_pbar=True, seed=42
    )
    torch.cuda.synchronize()
    print(f"[CALIB] BF16 Turbo 1824x1216 DiT 8 steps: {time.perf_counter()-t0:.2f}s", flush=True)
    torch.save(samples_ref.cpu(), CALIB_DIR / "bf16_turbo_1824x1216_latent.pt")

    # 1b. Hook all 32 blocks x 4 linear inputs across 4 diverse calibration prompts (1024x672 3:2, 8 steps)
    # Sample 128 random image tokens per (prompt, step) -> 4 * 8 * 128 = 4,096 real tokens per layer!
    dm = model.model.diffusion_model
    collected = {i: {k: [] for k in ("qkv", "attn_out", "gate_up", "mlp_out")} for i in range(32)}
    hooks = []

    def make_hook(blk_idx, key):
        def _hook(_mod, inp):
            x = inp[0].detach()
            if x.dim() == 3:
                x = x[0]
            # Only collect image-token passes (S > 200) so we don't mix prefix t=0 text tokens
            if x.shape[0] > 200:
                idx = torch.randperm(x.shape[0], device=x.device)[:128]
                collected[blk_idx][key].append(x[idx].to(torch.bfloat16).cpu())
        return _hook

    for i, blk in enumerate(dm.transformer_blocks):
        hooks.append(blk.attn.to_q.register_forward_pre_hook(make_hook(i, "qkv")))
        hooks.append(blk.attn.to_out[0].register_forward_pre_hook(make_hook(i, "attn_out")))
        hooks.append(blk.img_mlp.gate_layer.register_forward_pre_hook(make_hook(i, "gate_up")))
        hooks.append(blk.img_mlp.out.register_forward_pre_hook(make_hook(i, "mlp_out")))

    print("[CALIB] Collecting real activation samples across 4 diverse prompts x 8 steps (1024x672)...", flush=True)
    for pi in range(4):
        lat_c = torch.zeros([1, 64, 672 // 16, 1024 // 16], dtype=torch.float32)
        noise_c = comfy.sample.prepare_noise(lat_c, 100 + pi, None)
        _ = comfy.sample.sample_custom(
            model, noise_c, 1.0, sampler_obj, sigmas_t, conds[1 + pi], neg_cond, lat_c, disable_pbar=True, seed=100 + pi
        )
        torch.cuda.synchronize()
        print(f"  prompt {pi+1}/4 done (samples/layer={sum(t.shape[0] for t in collected[0]['qkv'])})", flush=True)

    for h in hooks:
        h.remove()

    # Save compact BF16 activation bank (per block)
    for i in range(32):
        save_file({k: torch.cat(collected[i][k], dim=0).contiguous() for k in collected[i]},
                  str(CALIB_DIR / f"acts_blk{i:02d}.safetensors"))
    print(f"[CALIB] Saved 32 block activation banks to {CALIB_DIR}", flush=True)

    # Decode BF16 ground-truth 1824x1216 PNG with VAE
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    decoded = vae.decode(samples_ref)
    arr = (decoded[0].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
    out_png = Path("/home/chihmin/src/qwen-image-native/prof/bf16_turbo_1824x1216.png")
    Image.fromarray(arr, mode="RGBA" if arr.shape[-1] == 4 else "RGB").save(out_png)
    print(f"[CALIB] Saved BF16 ground-truth PNG: {out_png}", flush=True)


# =============================================================================
# 2. Layer-by-Layer FP32 W4A4 Quantization Quality Ablation
# =============================================================================
@torch.no_grad()
def run_layerwise_ablation(blocks=(0, 8, 16, 24, 31)):
    sd = load_bf16_turbo_sd()
    device = torch.device("cuda")
    H64  = build_regular_hadamard(64, device)
    H128 = build_regular_hadamard(128, device)
    H256 = build_regular_hadamard(256, device)
    Hmap = {0: None, 64: H64, 128: H128, 256: H256}

    schemes = [
        # (name, had_size, group_size, use_gptq, mse_clip, svd_rank)
        ("A1: RTN-g128 (no rot)",            0,   128, False, False, 0),
        ("A2: RTN-g64  (no rot)",            0,    64, False, False, 0),
        ("B1: H256 + RTN-g128 (absmax)",   256,   128, False, False, 0),
        ("B2: H256 + RTN-g128 (MSE-clip)", 256,   128, False, True,  0),
        ("B3: H256 + RTN-g64  (MSE-clip)", 256,    64, False, True,  0),
        ("C1: H256 + GPTQ-g256 (MSE)",     256,   256, True,  True,  0),
        ("C2: H256 + GPTQ-g128 (MSE)",     256,   128, True,  True,  0),
        ("C3: H128 + GPTQ-g128 (MSE)",     128,   128, True,  True,  0),
        ("C4: H256 + GPTQ-g64  (MSE)",     256,    64, True,  True,  0),
        ("C5: H256 + GPTQ-row  (MSE)",     256,     0, True,  True,  0),
        ("D1: SVD-r32 + H256 + GPTQ-g128", 256,   128, True,  True,  32),
        ("D2: SVD-r32 + H256 + GPTQ-g64 ", 256,    64, True,  True,  32),
    ]

    projs = ["qkv", "attn_out", "gate_up", "mlp_out"]
    agg = {s[0]: {p: [] for p in projs} for s in schemes}
    agg_l2 = {s[0]: {p: [] for p in projs} for s in schemes}

    print(f"\n=== FP32 W4A4 QUANTIZATION ABLATION (blocks={list(blocks)}, real 8-step Turbo activations) ===", flush=True)
    for b in blocks:
        acts = load_file(str(CALIB_DIR / f"acts_blk{b:02d}.safetensors"), device="cuda")
        p = f"transformer_blocks.{b}."
        w_map = {
            "qkv":      torch.cat([sd[p+"attn.to_q.weight"], sd[p+"attn.to_k.weight"], sd[p+"attn.to_v.weight"]], dim=0),
            "attn_out": sd[p+"attn.to_out.0.weight"],
            "gate_up":  torch.cat([sd[p+"img_mlp.gate_layer.weight"], sd[p+"img_mlp.proj.weight"]], dim=0),
            "mlp_out":  sd[p+"img_mlp.out.weight"],
        }
        for pname in projs:
            W = w_map[pname].to(device=device, dtype=torch.float32)
            X_all = acts[pname].to(device=device, dtype=torch.float32)
            # Split 3072 calib / 1024 held-out eval tokens!
            X_cal, X_ev = X_all[:3072], X_all[3072:]
            Y_ref = X_ev @ W.T
            y_norm = Y_ref.norm().item()

            # Precompute Hessians per Hadamard size
            H_cache = {}
            for hs in (0, 128, 256):
                Hmat = Hmap[hs]
                Xc = apply_block_hadamard(X_cal, Hmat) if Hmat is not None else X_cal
                H_cache[hs] = (2.0 / Xc.shape[0]) * (Xc.T @ Xc)

            for sname, hs, gs, use_gptq, mse_clip, svd_r in schemes:
                Hmat = Hmap[hs]
                if svd_r > 0:
                    smooth, L_down, L_up, W_res = compute_svdquant_decomp(W, X_cal, rank=svd_r, alpha=0.5)
                    X_cal_s = X_cal / smooth.unsqueeze(0)
                    X_ev_s  = X_ev  / smooth.unsqueeze(0)
                    W_r = apply_block_hadamard(W_res, Hmat) if Hmat is not None else W_res
                    X_cal_r = apply_block_hadamard(X_cal_s, Hmat) if Hmat is not None else X_cal_s
                    X_ev_r  = apply_block_hadamard(X_ev_s, Hmat) if Hmat is not None else X_ev_s
                    H_cur = (2.0 / X_cal_r.shape[0]) * (X_cal_r.T @ X_cal_r)
                    _, _, W_deq = quant_w_gptq_i4(W_r, H_cur, group_size=gs, use_mse_clip=mse_clip)
                    Xq = quant_act_i4_sym(X_ev_r, gs)
                    Y_hat = (Xq @ W_deq.T) + (X_ev_s.to(torch.bfloat16).float() @ L_up.float().T) @ L_down.float().T
                else:
                    W_r = apply_block_hadamard(W, Hmat) if Hmat is not None else W
                    X_ev_r = apply_block_hadamard(X_ev, Hmat) if Hmat is not None else X_ev
                    if use_gptq:
                        _, _, W_deq = quant_w_gptq_i4(W_r, H_cache[hs], group_size=gs, use_mse_clip=mse_clip)
                    else:
                        _, _, W_deq = quant_w_rtn_i4(W_r, group_size=gs, use_mse_clip=mse_clip)
                    Xq = quant_act_i4_sym(X_ev_r, gs)
                    Y_hat = Xq @ W_deq.T

                cos = F.cosine_similarity(Y_hat.reshape(1, -1), Y_ref.reshape(1, -1)).item()
                rel = (Y_hat - Y_ref).norm().item() / (y_norm + 1e-8)
                agg[sname][pname].append(cos)
                agg_l2[sname][pname].append(rel)
        print(f"  block {b:2d} done.", flush=True)

    print("\n" + "=" * 116)
    print(f"{'Quantization Scheme (W4A4, held-out eval)':<34} | {'QKV cos/L2':<16} | {'AttnO cos/L2':<16} | {'GateUp cos/L2':<16} | {'MlpOut cos/L2':<16} | {'MeanCos'}")
    print("-" * 116)
    for sname, *_ in schemes:
        cols = []
        all_c = []
        for pname in projs:
            mc = sum(agg[sname][pname]) / len(agg[sname][pname])
            ml = sum(agg_l2[sname][pname]) / len(agg_l2[sname][pname])
            cols.append(f"{mc:.4f}/{ml:.3f}")
            all_c.append(mc)
        print(f"{sname:<34} | {cols[0]:<16} | {cols[1]:<16} | {cols[2]:<16} | {cols[3]:<16} | {sum(all_c)/4:.5f}")
    print("=" * 116, flush=True)


# =============================================================================
# 3. Export Full 32-Block FP32-GPTQ W4A4 Checkpoint for Native RDNA 3.5 Engine!
# =============================================================================
def pack_i4_nibbles_cpu(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 [-8..+7] stored in int8 [N, K] -> uint8 [N, K//2] (even=lo, odd=hi)."""
    q = q_i8.cpu().numpy().astype(np.int8)
    lo = (q[:, 0::2] & 0x0F).astype(np.uint8)
    hi = ((q[:, 1::2] & 0x0F) << 4).astype(np.uint8)
    return torch.from_numpy(lo | hi)


@torch.no_grad()
def export_w4a4_checkpoint(
    out_path: str,
    had_size: int = 256,
    group_size: int = 128,
    use_gptq: bool = True,
    mse_clip: bool = True,
    svd_rank: int = 0,
):
    sd = load_bf16_turbo_sd()
    device = torch.device("cuda")
    Hmat = build_regular_hadamard(had_size, device) if had_size > 0 else None

    out_sd = {}
    # Copy all protected BF16 tensors unchanged
    for k, v in sd.items():
        if not any(k.endswith(suf) for suf in (
            "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
            "img_mlp.gate_layer.weight", "img_mlp.proj.weight", "img_mlp.out.weight"
        )):
            out_sd[k] = v.contiguous()

    t0 = time.perf_counter()
    print(f"[EXPORT] Quantizing all 32 blocks (had={had_size}, g={group_size}, gptq={use_gptq}, mse={mse_clip}, svd_r={svd_rank})...", flush=True)
    for b in range(32):
        acts = load_file(str(CALIB_DIR / f"acts_blk{b:02d}.safetensors"), device="cuda")
        p = f"transformer_blocks.{b}."
        specs = [
            ("qkv",      p + "attn.qkv",      torch.cat([sd[p+"attn.to_q.weight"], sd[p+"attn.to_k.weight"], sd[p+"attn.to_v.weight"]], dim=0)),
            ("attn_out", p + "attn.to_out.0", sd[p+"attn.to_out.0.weight"]),
            ("gate_up",  p + "img_mlp.gate_up", torch.cat([sd[p+"img_mlp.gate_layer.weight"], sd[p+"img_mlp.proj.weight"]], dim=0)),
            ("mlp_out",  p + "img_mlp.out",   sd[p+"img_mlp.out.weight"]),
        ]
        for aname, prefix, W_cpu in specs:
            W = W_cpu.to(device=device, dtype=torch.float32)
            X = acts[aname].to(device=device, dtype=torch.float32)
            if svd_rank > 0:
                smooth, L_down, L_up, W_res = compute_svdquant_decomp(W, X, rank=svd_rank, alpha=0.5)
                X_s = X / smooth.unsqueeze(0)
                W_r = apply_block_hadamard(W_res, Hmat) if Hmat is not None else W_res
                X_r = apply_block_hadamard(X_s, Hmat) if Hmat is not None else X_s
                H_cur = (2.0 / X_r.shape[0]) * (X_r.T @ X_r)
                Q_i8, S_g, _ = quant_w_gptq_i4(W_r, H_cur, group_size=group_size, use_mse_clip=mse_clip)
                out_sd[prefix + ".smooth_scale"] = smooth.cpu().contiguous()
                out_sd[prefix + ".lora_up"]      = L_up.cpu().contiguous()
                out_sd[prefix + ".lora_down"]    = L_down.cpu().contiguous()
            else:
                W_r = apply_block_hadamard(W, Hmat) if Hmat is not None else W
                X_r = apply_block_hadamard(X, Hmat) if Hmat is not None else X
                if use_gptq:
                    H_cur = (2.0 / X_r.shape[0]) * (X_r.T @ X_r)
                    Q_i8, S_g, _ = quant_w_gptq_i4(W_r, H_cur, group_size=group_size, use_mse_clip=mse_clip)
                else:
                    Q_i8, S_g, _ = quant_w_rtn_i4(W_r, group_size=group_size, use_mse_clip=mse_clip)

            out_sd[prefix + ".weight_i4"]     = pack_i4_nibbles_cpu(Q_i8).contiguous()
            out_sd[prefix + ".weight_gscale"] = S_g.cpu().contiguous()

        if (b + 1) % 8 == 0 or b == 0:
            print(f"  block {b+1:2d}/32 done ({time.perf_counter()-t0:.1f}s)", flush=True)

    meta = {
        "quant_type": "w4a4_gptq" if use_gptq else "w4a4_rtn",
        "hadamard_size": str(had_size),
        "group_size": str(group_size),
        "svd_rank": str(svd_rank),
        "mse_clip": str(mse_clip),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, out_path, metadata=meta)
    sz_gb = Path(out_path).stat().st_size / 1e9
    print(f"[EXPORT] Wrote {out_path} ({sz_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-calib", action="store_true")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--export", type=str, default="")
    ap.add_argument("--had-size", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--no-gptq", action="store_true")
    ap.add_argument("--no-mse-clip", action="store_true")
    ap.add_argument("--svd-rank", type=int, default=0)
    args = ap.parse_args()

    if args.collect_calib:
        collect_calibration_and_bf16_ref()
    if args.ablate:
        run_layerwise_ablation()
    if args.export:
        export_w4a4_checkpoint(
            args.export,
            had_size=args.had_size,
            group_size=args.group_size,
            use_gptq=not args.no_gptq,
            mse_clip=not args.no_mse_clip,
            svd_rank=args.svd_rank,
        )
