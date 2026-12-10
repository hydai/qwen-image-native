#!/usr/bin/env python3
"""
FP32 FlashAttention A8W4 / A8W8 / A4W4 Quantization Ablation (Layerwise + Full 8-step 1824x1216 E2E)
on Official BF16 Qwen-Image-2.1-Turbo.

Evaluates exact tiled FP32 FlashAttention vs:
  - BF16 FA (current native baseline)
  - A8W8 (SageAttention style)
  - A8W4 family (raw, K-smooth + g64 + per-channel/tile-channel V4, H128 rotation, QK-only, PV-only)
  - A4W4 family (native gfx1151 v_wmma_i32_16x16x16_iu4: Q4@K4 + BF16 PV, and full Q4@K4 + P_u4@V4)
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
from safetensors.torch import load_file

BF16_DIR = Path("/home/chihmin/models-work/qwen21-w4a4/bf16_turbo")
CLIP_PATH = "/home/chihmin/src/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors"
VAE_PATH = "/home/chihmin/src/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors"
PROF_DIR = Path("/home/chihmin/src/qwen-image-native/prof")

TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]
TEST_PROMPT = (
    "A cinematic cyberpunk Tokyo alley at midnight in heavy rain, glowing neon kanji signs "
    "reflecting on wet cobblestone pavement, a young woman in a sleek black techwear jacket "
    "holding a transparent umbrella, shallow depth of field, 35mm film grain, ultra detailed"
)


def load_bf16_turbo_sd() -> dict:
    idx = json.loads((BF16_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
    sd = {}
    for sh in sorted(set(idx["weight_map"].values())):
        sd.update(load_file(str(BF16_DIR / sh), device="cpu"))
    return sd


def build_hadamard_128(device) -> torch.Tensor:
    h2 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32, device=device) / math.sqrt(2.0)
    H = h2
    for _ in range(6):  # 2^7 = 128
        H = torch.kron(H, h2)
    return H


def quant_sym(x: torch.Tensor, bits: int, dim: int = -1, group_size: int = 0) -> torch.Tensor:
    """Symmetric signed fake-quantization [-qmax, +qmax] along `dim` (optionally grouped along last dim)."""
    qmax = float((1 << (bits - 1)) - 1)  # 127 for i8, 7 for i4
    if group_size > 0 and dim == -1:
        orig = x.shape
        xg = x.reshape(*orig[:-1], orig[-1] // group_size, group_size)
        amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = amax / qmax
        q = torch.clamp(torch.round(xg / sc), -qmax, qmax)
        return (q * sc).reshape(orig)
    amax = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    sc = amax / qmax
    q = torch.clamp(torch.round(x / sc), -qmax, qmax)
    return q * sc


def quant_v_tile_channel(v: torch.Tensor, bits: int, bk: int = 64) -> torch.Tensor:
    """Online FlashAttention-compatible V quantization: per-channel within each BK=64 key/value tile!"""
    # v: [H, Sk, D]
    H, Sk, D = v.shape
    pad = (bk - (Sk % bk)) % bk
    vp = F.pad(v, (0, 0, 0, pad)) if pad > 0 else v
    vt = vp.view(H, -1, bk, D)
    qmax = float((1 << (bits - 1)) - 1)
    amax = vt.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    sc = amax / qmax
    vq = torch.clamp(torch.round(vt / sc), -qmax, qmax) * sc
    return vq.view(H, -1, D)[:, :Sk, :]


def quant_v_smooth_channel(v: torch.Tensor, bits: int, bk: int = 0) -> torch.Tensor:
    """V mean-centering + per-channel quantization: V' = V - mean_S(V), recover + mean_S(V) since sum_j P_ij = 1!"""
    # Exact mathematical identity: P @ V = P @ (V - v_mean) + v_mean because softmax rows sum to 1!
    v_mean = v.mean(dim=1, keepdim=True)
    vc = v - v_mean
    if bk > 0:
        vq = quant_v_tile_channel(vc, bits, bk=bk)
    else:
        vq = quant_sym(vc, bits, dim=1)
    return vq + v_mean


@torch.no_grad()
def fa_f32_quant_sim(
    q_in: torch.Tensor,  # [H, Sq, D] f32
    k_in: torch.Tensor,  # [H, Sk, D] f32
    v_in: torch.Tensor,  # [H, Sk, D] f32
    H128: torch.Tensor,
    cfg: dict,
    bq: int = 512,
    bk: int = 64,
) -> torch.Tensor:
    """
    Exact tiled FP32 FlashAttention with configurable Q/K/P/V quantization:
      cfg keys:
        mode: 'f32' | 'bf16' | 'quant'
        q_bits: 0(f32)|16(bf16)|8|4
        k_bits: 0|16|8|4
        k_smooth: bool (subtract head mean(K) — exact softmax invariant!)
        qk_had: bool (apply orthogonal H_128 to both Q and K_centered!)
        qk_group: int (0=per-token D=128, 64=per-group64)
        p_bits: 0(f32)|16(bf16)|8(u8 per-BK tile)|4(u4 per-BK tile)
        v_bits: 0(f32)|16(bf16)|8|4
        v_mode: 'tok' | 'ch' | 'blk64_ch' | 'smooth_ch' | 'smooth_blk64_ch'
    """
    H, Sq, D = q_in.shape
    Sk = k_in.shape[1]
    scale = 1.0 / math.sqrt(D)
    mode = cfg.get("mode", "quant")

    if mode == "f32":
        q, k, v = q_in.float(), k_in.float(), v_in.float()
        out = torch.empty((H, Sq, D), device=q.device, dtype=torch.float32)
        for qs in range(0, Sq, bq):
            qe = min(qs + bq, Sq)
            logits = torch.bmm(q[:, qs:qe, :], k.transpose(1, 2)) * scale
            p = torch.softmax(logits, dim=-1)
            out[:, qs:qe, :] = torch.bmm(p, v)
        return out

    if mode == "bf16":
        # Fast exact BF16 SDPA matching native kernels_fa_bf16.hip
        o = F.scaled_dot_product_attention(
            q_in.to(torch.bfloat16).unsqueeze(0),
            k_in.to(torch.bfloat16).unsqueeze(0),
            v_in.to(torch.bfloat16).unsqueeze(0),
        )[0].float()
        return o

    # Prepare Q and K in FP32
    q = q_in.float()
    k = k_in.float()
    if cfg.get("k_smooth", False):
        k = k - k.mean(dim=1, keepdim=True)
    if cfg.get("qk_had", False):
        q = q @ H128
        k = k @ H128

    qb = cfg.get("q_bits", 16)
    kb = cfg.get("k_bits", 16)
    qkg = cfg.get("qk_group", 0)
    if qb == 16:
        q_q = q.to(torch.bfloat16).float()
    elif qb in (8, 4):
        q_q = quant_sym(q, qb, dim=-1, group_size=qkg)
    else:
        q_q = q

    if kb == 16:
        k_q = k.to(torch.bfloat16).float()
    elif kb in (8, 4):
        k_q = quant_sym(k, kb, dim=-1, group_size=qkg)
    else:
        k_q = k

    # Prepare V in FP32 (for V-smoothing, add v_mean in FP32 epilogue so P-quant doesn't distort v_mean!)
    v = v_in.float()
    vb = cfg.get("v_bits", 16)
    vm = cfg.get("v_mode", "blk64_ch")
    v_mean_add = None
    if vb == 16:
        v_q = v.to(torch.bfloat16).float()
    elif vb in (8, 4):
        if vm == "tok":
            v_q = quant_sym(v, vb, dim=-1)
        elif vm == "ch":
            v_q = quant_sym(v, vb, dim=1)
        elif vm == "blk64_ch":
            v_q = quant_v_tile_channel(v, vb, bk=bk)
        elif vm == "smooth_ch":
            v_mean_add = v.mean(dim=1, keepdim=True)
            v_q = quant_sym(v - v_mean_add, vb, dim=1)
        elif vm == "smooth_blk64_ch":
            v_mean_add = v.mean(dim=1, keepdim=True)
            v_q = quant_v_tile_channel(v - v_mean_add, vb, bk=bk)
        else:
            raise ValueError(vm)
    else:
        v_q = v

    pb = cfg.get("p_bits", 16)
    out = torch.empty((H, Sq, D), device=q.device, dtype=torch.float32)
    pad_k = (bk - (Sk % bk)) % bk
    v_q_pad = F.pad(v_q, (0, 0, 0, pad_k)) if (pb in (8, 4) and pad_k > 0) else v_q
    n_bk = (Sk + pad_k) // bk

    for qs in range(0, Sq, bq):
        qe = min(qs + bq, Sq)
        logits = torch.bmm(q_q[:, qs:qe, :], k_q.transpose(1, 2)) * scale
        p = torch.softmax(logits, dim=-1)
        if pb == 16:
            p_q = p.to(torch.bfloat16).float()
            out[:, qs:qe, :] = torch.bmm(p_q, v_q)
        elif pb in (8, 4):
            # Exact online FlashAttention BK=64 tile unsigned quantization [0 .. 2^pb - 1]!
            # Mathematically identical to quantizing P_tilde = exp(S - m_i) per BK tile!
            qmax = float((1 << pb) - 1)  # 255 for u8, 15 for u4
            pp = F.pad(p, (0, pad_k)) if pad_k > 0 else p
            pt = pp.view(H, qe - qs, n_bk, bk)
            pmax = pt.amax(dim=-1, keepdim=True).clamp(min=1e-12)
            sc = pmax / qmax
            pq = (torch.clamp(torch.round(pt / sc), 0.0, qmax) * sc).view(H, qe - qs, Sk + pad_k)
            out[:, qs:qe, :] = torch.bmm(pq, v_q_pad)
        else:
            out[:, qs:qe, :] = torch.bmm(p, v_q)
    if v_mean_add is not None:
        out = out + v_mean_add
    return out


def img_metrics(ref: np.ndarray, got: np.ndarray):
    diff = got - ref
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)
    mae = float(np.mean(np.abs(diff)))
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
    return psnr, ssim, mae


def main():
    import comfy.sd
    import comfy.sample
    import comfy.samplers
    import comfy.model_management
    import comfy.ldm.qwen_image21.model as qi21_mod

    device = comfy.model_management.get_torch_device()
    H128 = build_hadamard_128(device)
    print(f"[FA-QUANT] Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    # 1. Encode prompt once with TE
    clip = comfy.sd.load_clip(ckpt_paths=[CLIP_PATH], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    toks = clip.tokenize(TEST_PROMPT, images=[], keep_vision=True, prevent_empty_text=True)
    pos_cond = clip.encode_from_tokens_scheduled(toks)
    neg_toks = clip.tokenize("", images=[], keep_vision=True, prevent_empty_text=True)
    neg_cond = clip.encode_from_tokens_scheduled(neg_toks)
    torch.cuda.synchronize()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    # 2. Load official BF16 Qwen-Image-2.1-Turbo DiT
    sd_bf16 = load_bf16_turbo_sd()
    model = comfy.sd.load_diffusion_model_state_dict(sd_bf16)
    del sd_bf16
    sigmas_t = torch.tensor(TURBO_SIGMAS, dtype=torch.float32)
    sampler_obj = comfy.samplers.sampler_object("euler")
    lat_zero = torch.zeros([1, 64, 1216 // 16, 1824 // 16], dtype=torch.float32)
    noise_ref = comfy.sample.prepare_noise(lat_zero, 42, None)

    orig_opt_attn = qi21_mod.optimized_attention

    # =========================================================================
    # EXPERIMENT 1: Capture REAL (Q, K, V) on blocks {0, 8, 16, 24, 31} across
    # steps {0, 3, 7} at 1824x1216 and run exact FP32 FA numerical ablation!
    # =========================================================================
    captured_qkv = []
    state = {"call_idx": 0}
    target_blocks = {0, 8, 16, 24, 31}
    target_steps = {0, 3, 7}

    def capture_opt_attn(q, k, v, heads, mask=None, transformer_options=None):
        # Image-pass attention has Sq = 8664 (prefix pass has Sq = 62)
        if q.shape[1] > 200:
            idx = state["call_idx"]
            step_i = idx // 32
            blk_i = idx % 32
            state["call_idx"] = idx + 1
            if step_i in target_steps and blk_i in target_blocks:
                # Reshape [1, S, H*D] -> [H, S, D] and stash on CPU (bfloat16)
                D = q.shape[-1] // heads
                qh = q[0].view(-1, heads, D).transpose(0, 1).detach().cpu()
                kh = k[0].view(-1, heads, D).transpose(0, 1).detach().cpu()
                vh = v[0].view(-1, heads, D).transpose(0, 1).detach().cpu()
                captured_qkv.append((step_i, blk_i, qh, kh, vh))
        return orig_opt_attn(q, k, v, heads, mask=mask, transformer_options=transformer_options)

    print("[EXP 1] Capturing real 1824x1216 (Q, K, V) across steps [0, 3, 7] x blocks [0, 8, 16, 24, 31]...", flush=True)
    qi21_mod.optimized_attention = capture_opt_attn
    _ = comfy.sample.sample_custom(
        model, noise_ref, 1.0, sampler_obj, sigmas_t, pos_cond, neg_cond, lat_zero, disable_pbar=True, seed=42
    )
    qi21_mod.optimized_attention = orig_opt_attn
    torch.cuda.synchronize()
    print(f"[EXP 1] Captured {len(captured_qkv)} real attention tensors (Sq={captured_qkv[0][2].shape[1]}, Sk={captured_qkv[0][3].shape[1]}).", flush=True)

    # Unload DiT temporarily? No, 96 GB unified memory holds DiT (13 GB) + FP32 tiles (~1 GB) effortlessly!
    schemes = [
        ("0. BF16 FA (current native)",             dict(mode="bf16")),
        ("1. A8W8 (SageAttn: Ks+Q8K8+Pu8V8ch)",     dict(mode="quant", q_bits=8, k_bits=8, k_smooth=True, qk_had=False, qk_group=0, p_bits=8, v_bits=8, v_mode="blk64_ch")),
        ("2. A8W4 raw (Q8K4-tok + Pu8V4-tok)",      dict(mode="quant", q_bits=8, k_bits=4, k_smooth=False, qk_had=False, qk_group=0, p_bits=8, v_bits=4, v_mode="tok")),
        ("3. A8W4 (Ks + Q8K4-tok + Pu8V4-ch)",      dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True, qk_had=False, qk_group=0, p_bits=8, v_bits=4, v_mode="ch")),
        ("4. A8W4 (Ks + Q8K4-g64 + Pu8V4-blk64ch)", dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True, qk_had=False, qk_group=64, p_bits=8, v_bits=4, v_mode="blk64_ch")),
        ("5. A8W4 (Ks+H128+g64 + Pu8V4-blk64ch)",   dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=8, v_bits=4, v_mode="blk64_ch")),
        ("6. A8W4 (Ks+H128+g64 + Pu8V4-smBlk64ch)", dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=8, v_bits=4, v_mode="smooth_blk64_ch")),
        ("7. A8W4-QK only (Ks+H128+g64, PV=BF16)",  dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=16, v_bits=16)),
        ("8. A8W4-PV only (QK=BF16, Pu8V4-blk64)",  dict(mode="quant", q_bits=16, k_bits=16, k_smooth=False, qk_had=False, qk_group=0, p_bits=8, v_bits=4, v_mode="blk64_ch")),
        ("9. A4W4-QK raw (Q4K4-tok, PV=BF16)",      dict(mode="quant", q_bits=4, k_bits=4, k_smooth=False, qk_had=False, qk_group=0, p_bits=16, v_bits=16)),
        ("10. A4W4-QK (Ks+H128+g64, PV=BF16)",      dict(mode="quant", q_bits=4, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=16, v_bits=16)),
        ("11. A4W4-Full (Ks+H128+g64+Pu4V4-blk64)", dict(mode="quant", q_bits=4, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=4, v_bits=4, v_mode="blk64_ch")),
        ("12. A4W4-Full (Ks+H128+g64+Pu4V4-smB64)", dict(mode="quant", q_bits=4, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=4, v_bits=4, v_mode="smooth_blk64_ch")),
    ]

    agg = {s[0]: {"cos": [], "rel": [], "snr": [], "mae": [], "max": []} for s in schemes}
    t_ab = time.perf_counter()
    for ti, (st_i, blk_i, qh, kh, vh) in enumerate(captured_qkv):
        qg, kg, vg = qh.to(device=device, dtype=torch.float32), kh.to(device=device, dtype=torch.float32), vh.to(device=device, dtype=torch.float32)
        o_ref = fa_f32_quant_sim(qg, kg, vg, H128, dict(mode="f32"))
        ref_norm = o_ref.norm().item() + 1e-12
        ref_flat = o_ref.reshape(1, -1)
        for sname, scfg in schemes:
            o_hat = fa_f32_quant_sim(qg, kg, vg, H128, scfg)
            diff = o_hat - o_ref
            rel = diff.norm().item() / ref_norm
            snr = -20.0 * math.log10(max(rel, 1e-9))
            cos = F.cosine_similarity(o_hat.reshape(1, -1), ref_flat).item()
            mae = diff.abs().mean().item()
            mx = diff.abs().max().item()
            agg[sname]["cos"].append(cos)
            agg[sname]["rel"].append(rel)
            agg[sname]["snr"].append(snr)
            agg[sname]["mae"].append(mae)
            agg[sname]["max"].append(mx)
        if (ti + 1) % 5 == 0:
            print(f"  evaluated {ti+1}/{len(captured_qkv)} captured attention tensors ({time.perf_counter()-t_ab:.1f}s)...", flush=True)
    captured_qkv.clear()
    torch.cuda.empty_cache()

    print("\n" + "=" * 110)
    print("EXACT FP32 FLASHATTENTION QUANTIZATION ABLATION (15 real 1824x1216 Qwen-Image-2.1-Turbo layers, Sq=8664, Sk=8726)")
    print(f"{'FA Quantization Scheme':<44} | {'Cosine':>8} | {'Rel-L2':>7} | {'SNR(dB)':>7} | {'MAE':>8} | {'MaxAbs':>8}")
    print("-" * 110)
    for sname, _ in schemes:
        d = agg[sname]
        mc = sum(d["cos"]) / len(d["cos"])
        mr = sum(d["rel"]) / len(d["rel"])
        ms = sum(d["snr"]) / len(d["snr"])
        mm = sum(d["mae"]) / len(d["mae"])
        mx = max(d["max"])
        print(f"{sname:<44} | {mc:8.5f} | {mr:7.4f} | {ms:7.2f} | {mm:8.5f} | {mx:8.4f}")
    print("=" * 110, flush=True)

    # =========================================================================
    # EXPERIMENT 2: FULL 8-Step 1824x1216 End-to-End Image Quality Comparison!
    # Inject quantized FA directly into ALL 32 blocks x 8 steps of BF16 Turbo DiT!
    # =========================================================================
    e2e_configs = [
        ("fa_a8w4_raw",       dict(mode="quant", q_bits=8, k_bits=4, k_smooth=False, qk_had=False, qk_group=0, p_bits=8, v_bits=4, v_mode="tok")),
        ("fa_a8w4_opt",       dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=8, v_bits=4, v_mode="smooth_blk64_ch")),
        ("fa_a8w4_qk_only",   dict(mode="quant", q_bits=8, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=16, v_bits=16)),
        ("fa_a4w4_qk_only",   dict(mode="quant", q_bits=4, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=16, v_bits=16)),
        ("fa_a4w4_full_opt",  dict(mode="quant", q_bits=4, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=4, v_bits=4, v_mode="smooth_blk64_ch")),
    ]

    e2e_latents = {}
    for tag, cfg in e2e_configs:
        def make_wrapped(c):
            def _wrapped(q, k, v, heads, mask=None, transformer_options=None):
                if q.shape[1] <= 200 or mask is not None:
                    return orig_opt_attn(q, k, v, heads, mask=mask, transformer_options=transformer_options)
                D = q.shape[-1] // heads
                qh = q[0].view(-1, heads, D).transpose(0, 1)
                kh = k[0].view(-1, heads, D).transpose(0, 1)
                vh = v[0].view(-1, heads, D).transpose(0, 1)
                # Fast exact SDPA path when PV is BF16!
                if c.get("p_bits") == 16 and c.get("v_bits") == 16:
                    qf, kf = qh.float(), kh.float()
                    if c.get("k_smooth", False):
                        kf = kf - kf.mean(dim=1, keepdim=True)
                    if c.get("qk_had", False):
                        qf = qf @ H128
                        kf = kf @ H128
                    qq = quant_sym(qf, c["q_bits"], dim=-1, group_size=c.get("qk_group", 0)).to(torch.bfloat16)
                    kq = quant_sym(kf, c["k_bits"], dim=-1, group_size=c.get("qk_group", 0)).to(torch.bfloat16)
                    out_h = F.scaled_dot_product_attention(qq.unsqueeze(0), kq.unsqueeze(0), vh.unsqueeze(0))[0]
                else:
                    out_h = fa_f32_quant_sim(qh, kh, vh, H128, c, bq=512, bk=64).to(q.dtype)
                return out_h.transpose(0, 1).contiguous().view(1, -1, heads * D)
            return _wrapped

        print(f"[EXP 2] Running full 8-step 1824x1216 Turbo DiT with {tag}...", flush=True)
        t0 = time.perf_counter()
        qi21_mod.optimized_attention = make_wrapped(cfg)
        samples = comfy.sample.sample_custom(
            model, noise_ref, 1.0, sampler_obj, sigmas_t, pos_cond, neg_cond, lat_zero, disable_pbar=True, seed=42
        )
        qi21_mod.optimized_attention = orig_opt_attn
        torch.cuda.synchronize()
        e2e_latents[tag] = samples.detach().cpu()
        print(f"  {tag} done in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Decode all 5 latents with official BF16 VAE & compare against BF16 + W8A8 + INT4!
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))

    ref_bf16 = np.asarray(Image.open(PROF_DIR / "bf16_turbo_1824x1216.png").convert("RGB"), dtype=np.float64)
    ref_w8a8 = np.asarray(Image.open(PROF_DIR / "native_turbo_1824x1216.png").convert("RGB"), dtype=np.float64)

    print("\n" + "=" * 102)
    print(f"{'Full 8-step 1824x1216 E2E Variant':<40} | {'vs BF16 (PSNR/SSIM/MAE)':<26} | {'vs W8A8 (PSNR/SSIM/MAE)'}")
    print("-" * 102)
    for tag, lat in e2e_latents.items():
        dec = vae.decode(lat)
        arr = (dec[0].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
        out_p = PROF_DIR / f"{tag}_1824x1216.png"
        Image.fromarray(arr, mode="RGBA" if arr.shape[-1] == 4 else "RGB").save(out_p)
        rgb = arr[..., :3].astype(np.float64)
        p1, s1, m1 = img_metrics(ref_bf16, rgb)
        p2, s2, m2 = img_metrics(ref_w8a8, rgb)
        print(f"{tag:<40} | {p1:5.2f} dB / {s1:.4f} / {m1:5.2f}  | {p2:5.2f} dB / {s2:.4f} / {m2:5.2f}")

    # Also print previous versions side-by-side for direct comparison!
    for prev_label, fname in [
        ("Prev: ComfyUI Turbo W8A8",             "comfyui_turbo_1824x1216.png"),
        ("Prev: Native RDNA3.5 Turbo W8A8",      "native_turbo_1824x1216.png"),
        ("Prev: Native INT4 Stage3 (AttnO=W8)",  "native_turbo_int4_s3_1824x1216.png"),
        ("Prev: Native INT4 GPTQ-g64 (All 4)",   "native_turbo_int4_g64_1824x1216.png"),
        ("Prev: Native INT4 GPTQ-g128 (All 4)",  "native_turbo_int4_g128_1824x1216.png"),
    ]:
        fp = PROF_DIR / fname
        if fp.exists():
            rgb = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float64)
            p1, s1, m1 = img_metrics(ref_bf16, rgb)
            p2, s2, m2 = img_metrics(ref_w8a8, rgb)
            print(f"{prev_label:<40} | {p1:5.2f} dB / {s1:.4f} / {m1:5.2f}  | {p2:5.2f} dB / {s2:.4f} / {m2:5.2f}")
    print("=" * 102, flush=True)


if __name__ == "__main__":
    main()
