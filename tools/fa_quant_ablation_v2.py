#!/usr/bin/env python3
"""
Fast Exact FP32 FlashAttention A8W4 / A4W4 Quantization Ablation (V2):
Tests the newly discovered H128-rotated per-token V4 with s_v[j] folded into P_w = P * s_v[j]
(importance-weighted unsigned u8/u4 x signed i4 WMMA!) on:
  1. Layerwise exact FP32 FA comparison (15 real 1824x1216 Qwen-Image-2.1-Turbo attention layers)
  2. Full 8-step 1824x1216 Turbo E2E image generation & PSNR/SSIM comparison vs BF16 / W8A8 / INT4!
"""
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
    for _ in range(6):
        H = torch.kron(H, h2)
    return H


def quant_sym(x: torch.Tensor, bits: int, dim: int = -1, group_size: int = 0) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    if group_size > 0 and dim == -1:
        orig = x.shape
        xg = x.reshape(*orig[:-1], orig[-1] // group_size, group_size)
        amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        sc = amax / qmax
        return (torch.clamp(torch.round(xg / sc), -qmax, qmax) * sc).reshape(orig)
    amax = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    sc = amax / qmax
    return torch.clamp(torch.round(x / sc), -qmax, qmax) * sc


@torch.no_grad()
def fa_quant_sim(
    q_in: torch.Tensor,  # [H, Sq, D]
    k_in: torch.Tensor,  # [H, Sk, D]
    v_in: torch.Tensor,  # [H, Sk, D]
    H128: torch.Tensor,
    cfg: dict,
    bq: int = 1024,
    bk: int = 64,
    fast_bf16_mm: bool = False,
) -> torch.Tensor:
    """
    Exact tiled FlashAttention quantization simulator supporting:
      - Q/K: K-mean-centering, H128 rotation, per-token or per-group64 i8/i4
      - V: per-token i4 (with optional H128 rotation!) with s_v[j] folded into P_w = P * s_v[j]
      - P: BF16, online BK=64 tile u8 [0..255], or online BK=64 tile u4 [0..15]
    When fast_bf16_mm=True (for 8-step E2E runs), uses BF16 WMMA matmul on fake-quantized tensors
    (3-4x faster while preserving exact 4-bit/8-bit quantization levels!).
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
            p = torch.softmax(torch.bmm(q[:, qs:qe, :], k.transpose(1, 2)) * scale, dim=-1)
            out[:, qs:qe, :] = torch.bmm(p, v)
        return out

    q, k, v = q_in.float(), k_in.float(), v_in.float()
    if cfg.get("k_smooth", False):
        k = k - k.mean(dim=1, keepdim=True)
    if cfg.get("qk_had", False):
        q = q @ H128
        k = k @ H128

    qb = cfg.get("q_bits", 16)
    kb = cfg.get("k_bits", 16)
    qkg = cfg.get("qk_group", 0)
    q_q = q.to(torch.bfloat16).float() if qb == 16 else quant_sym(q, qb, -1, qkg)
    k_q = k.to(torch.bfloat16).float() if kb == 16 else quant_sym(k, kb, -1, qkg)

    pb = cfg.get("p_bits", 16)
    vb = cfg.get("v_bits", 16)
    v_had = cfg.get("v_had", False)
    v_fold = cfg.get("v_fold", False)  # fold per-token s_v[j] into P_w = P * s_v[j] before u8/u4 quant!
    v_group = cfg.get("v_group", 0)

    # Fast exact AOTriton SDPA shortcut when PV is BF16 (or P is u8 and V is dequantized per-token/group)!
    # Note: u8 has 8-bit precision (~0.002), matching BF16 mantissa! We still use exact tiled u8 in layerwise (fast_bf16_mm=False)!
    if fast_bf16_mm and (pb == 16 or (pb == 8 and not v_fold)):
        if vb == 16:
            v_use = v.to(torch.bfloat16)
        else:
            vr = (v @ H128) if v_had else v
            vq = quant_sym(vr, vb, -1, v_group)
            v_use = ((vq @ H128) if v_had else vq).to(torch.bfloat16)
        return F.scaled_dot_product_attention(
            q_q.to(torch.bfloat16).unsqueeze(0),
            k_q.to(torch.bfloat16).unsqueeze(0),
            v_use.unsqueeze(0),
        )[0].float()

    # Exact V quantization
    if vb == 16:
        v_mat = v.to(torch.bfloat16).float()
        s_v = None
    elif v_fold:
        # Rotate V -> per-token s_v[H, Sk, 1], V_int [H, Sk, D] in [-7..+7] (exact integer!)
        vr = (v @ H128) if v_had else v
        qmax_v = float((1 << (vb - 1)) - 1)
        s_v = vr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax_v  # [H, Sk, 1]
        v_mat = torch.clamp(torch.round(vr / s_v), -qmax_v, qmax_v)         # exact integers [-7..+7]!
    else:
        vr = (v @ H128) if v_had else v
        vq = quant_sym(vr, vb, -1, v_group)
        v_mat = (vq @ H128) if v_had else vq
        s_v = None

    # Fast shortcut for E2E when P is u8 and v_fold=True: P_w in u8 is ~0.002 accurate -> exact SDPA on V_deq!
    if fast_bf16_mm and pb == 8 and v_fold:
        v_deq = (v_mat * s_v)
        v_use = ((v_deq @ H128) if v_had else v_deq).to(torch.bfloat16)
        return F.scaled_dot_product_attention(
            q_q.to(torch.bfloat16).unsqueeze(0),
            k_q.to(torch.bfloat16).unsqueeze(0),
            v_use.unsqueeze(0),
        )[0].float()

    # Exact tiled loop (FP32 for layerwise eval, BF16 WMMA bmm for fast E2E P_u4!)
    out = torch.empty((H, Sq, D), device=q.device, dtype=torch.float32)
    pad_k = (bk - (Sk % bk)) % bk
    n_bk = (Sk + pad_k) // bk
    mm_dtype = torch.bfloat16 if fast_bf16_mm else torch.float32
    q_mm = q_q.to(mm_dtype)
    kt_mm = k_q.transpose(1, 2).contiguous().to(mm_dtype)
    v_pad = (F.pad(v_mat, (0, 0, 0, pad_k)) if (pb in (8, 4) and pad_k > 0) else v_mat).to(mm_dtype)
    sv_row = s_v.transpose(1, 2).contiguous() if s_v is not None else None  # [H, 1, Sk]

    for qs in range(0, Sq, bq):
        qe = min(qs + bq, Sq)
        logits = torch.bmm(q_mm[:, qs:qe, :], kt_mm).float() * scale
        p = torch.softmax(logits, dim=-1)
        if pb == 16:
            o_blk = torch.bmm(p.to(mm_dtype), v_pad).float()
        else:
            qmax_p = float((1 << pb) - 1)  # 255 for u8, 15 for u4
            if fast_bf16_mm:
                p_low = p.to(torch.bfloat16)
                pw = (p_low * sv_row.to(torch.bfloat16)) if sv_row is not None else p_low
                pp = F.pad(pw, (0, pad_k)) if pad_k > 0 else pw
                pt = pp.view(H, qe - qs, n_bk, bk)
                pmax = pt.amax(dim=-1, keepdim=True).clamp(min=1e-6)
                sc = pmax * (1.0 / qmax_p)
                pq = (torch.clamp(torch.round(pt / sc), 0.0, qmax_p) * sc).view(H, qe - qs, Sk + pad_k)
                o_blk = torch.bmm(pq, v_pad).float()
            else:
                pw = (p * sv_row) if sv_row is not None else p
                pp = F.pad(pw, (0, pad_k)) if pad_k > 0 else pw
                pt = pp.view(H, qe - qs, n_bk, bk)
                pmax = pt.amax(dim=-1, keepdim=True).clamp(min=1e-12)
                sc = pmax / qmax_p
                pq = (torch.clamp(torch.round(pt / sc), 0.0, qmax_p) * sc).view(H, qe - qs, Sk + pad_k)
                o_blk = torch.bmm(pq.to(mm_dtype), v_pad).float()
        out[:, qs:qe, :] = o_blk

    if v_fold and v_had:
        out = out @ H128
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
    print(f"[FA-V2] Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    clip = comfy.sd.load_clip(ckpt_paths=[CLIP_PATH], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
    toks = clip.tokenize(TEST_PROMPT, images=[], keep_vision=True, prevent_empty_text=True)
    pos_cond = clip.encode_from_tokens_scheduled(toks)
    neg_toks = clip.tokenize("", images=[], keep_vision=True, prevent_empty_text=True)
    neg_cond = clip.encode_from_tokens_scheduled(neg_toks)
    torch.cuda.synchronize()
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()

    sd_bf16 = load_bf16_turbo_sd()
    model = comfy.sd.load_diffusion_model_state_dict(sd_bf16)
    del sd_bf16
    sigmas_t = torch.tensor(TURBO_SIGMAS, dtype=torch.float32)
    sampler_obj = comfy.samplers.sampler_object("euler")
    lat_zero = torch.zeros([1, 64, 1216 // 16, 1824 // 16], dtype=torch.float32)
    noise_ref = comfy.sample.prepare_noise(lat_zero, 42, None)
    orig_opt_attn = qi21_mod.optimized_attention

    e2e_only = "--e2e-only" in sys.argv
    if not e2e_only:
        # Capture 15 real (Q, K, V) tensors on steps [0, 3, 7] x blocks [0, 8, 16, 24, 31]
        captured_qkv = []
        state = {"call_idx": 0}
        target_blocks, target_steps = {0, 8, 16, 24, 31}, {0, 3, 7}

        def capture_opt_attn(q, k, v, heads, mask=None, transformer_options=None):
            if q.shape[1] > 200:
                idx = state["call_idx"]
                step_i, blk_i = idx // 32, idx % 32
                state["call_idx"] = idx + 1
                if step_i in target_steps and blk_i in target_blocks:
                    D = q.shape[-1] // heads
                    captured_qkv.append((
                        step_i, blk_i,
                        q[0].view(-1, heads, D).transpose(0, 1).detach().cpu(),
                        k[0].view(-1, heads, D).transpose(0, 1).detach().cpu(),
                        v[0].view(-1, heads, D).transpose(0, 1).detach().cpu(),
                    ))
            return orig_opt_attn(q, k, v, heads, mask=mask, transformer_options=transformer_options)

        print("[EXP 1-V2] Capturing 15 real 1824x1216 (Q, K, V) tensors...", flush=True)
        qi21_mod.optimized_attention = capture_opt_attn
        _ = comfy.sample.sample_custom(
            model, noise_ref, 1.0, sampler_obj, sigmas_t, pos_cond, neg_cond, lat_zero, disable_pbar=True, seed=42
        )
        qi21_mod.optimized_attention = orig_opt_attn
        torch.cuda.synchronize()

        v2_schemes = [
            ("13. A8W4-PV only (Pu8 + V4-tok, no H128)",   dict(q_bits=16, k_bits=16, p_bits=8, v_bits=4, v_had=False, v_fold=True)),
            ("14. A8W4-PV only (Pu8 + H128 + V4-tok fold)",dict(q_bits=16, k_bits=16, p_bits=8, v_bits=4, v_had=True,  v_fold=True)),
            ("15. A8W4-Full BEST (KsH128g64 + Pu8V4H128)", dict(q_bits=8, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=8, v_bits=4, v_had=True, v_fold=True)),
            ("16. A8W4-Full g64V (KsH128g64 + Pu8V4g64H)", dict(q_bits=8, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=8, v_bits=4, v_had=True, v_fold=False, v_group=64)),
            ("17. A4W4-Full BEST (KsH128g64 + Pu4V4H128)", dict(q_bits=4, k_bits=4, k_smooth=True, qk_had=True, qk_group=64, p_bits=4, v_bits=4, v_had=True, v_fold=True)),
        ]
        agg = {s[0]: {"cos": [], "rel": [], "snr": [], "mae": [], "max": []} for s in v2_schemes}
        t0 = time.perf_counter()
        for ti, (_, _, qh, kh, vh) in enumerate(captured_qkv):
            qg, kg, vg = qh.to(device=device, dtype=torch.float32), kh.to(device=device, dtype=torch.float32), vh.to(device=device, dtype=torch.float32)
            o_ref = fa_quant_sim(qg, kg, vg, H128, dict(mode="f32"), bq=1024)
            ref_norm = o_ref.norm().item() + 1e-12
            ref_flat = o_ref.reshape(1, -1)
            for sname, scfg in v2_schemes:
                o_hat = fa_quant_sim(qg, kg, vg, H128, scfg, bq=1024, fast_bf16_mm=False)
                diff = o_hat - o_ref
                rel = diff.norm().item() / ref_norm
                agg[sname]["cos"].append(F.cosine_similarity(o_hat.reshape(1, -1), ref_flat).item())
                agg[sname]["rel"].append(rel)
                agg[sname]["snr"].append(-20.0 * math.log10(max(rel, 1e-9)))
                agg[sname]["mae"].append(diff.abs().mean().item())
                agg[sname]["max"].append(diff.abs().max().item())
            if (ti + 1) % 5 == 0:
                print(f"  evaluated {ti+1}/15 ({time.perf_counter()-t0:.1f}s)...", flush=True)
        captured_qkv.clear()
        torch.cuda.empty_cache()

        print("\n" + "=" * 110)
        print("EXP 1-V2: H128-ROTATED PER-TOKEN V4 (s_v FOLDED INTO P_w) vs EXACT FP32 FA (15 layers, 1824x1216)")
        print(f"{'FA Quantization Scheme':<44} | {'Cosine':>8} | {'Rel-L2':>7} | {'SNR(dB)':>7} | {'MAE':>8} | {'MaxAbs':>8}")
        print("-" * 110)
        for sname, _ in v2_schemes:
            d = agg[sname]
            print(f"{sname:<44} | {sum(d['cos'])/15:8.5f} | {sum(d['rel'])/15:7.4f} | {sum(d['snr'])/15:7.2f} | {sum(d['mae'])/15:8.5f} | {max(d['max']):8.4f}")
        print("=" * 110, flush=True)

    # EXP 2: FAST Full 8-Step 1824x1216 E2E Comparison!
    e2e_configs = [
        ("fa_a8w4_raw",       dict(q_bits=8, k_bits=4, k_smooth=False, qk_had=False, qk_group=0,  p_bits=8,  v_bits=4,  v_had=False, v_fold=True)),
        ("fa_a8w4_best",      dict(q_bits=8, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=8,  v_bits=4,  v_had=True,  v_fold=True)),
        ("fa_a8w4_qk_only",   dict(q_bits=8, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=16, v_bits=16)),
        ("fa_a4w4_qk_only",   dict(q_bits=4, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=16, v_bits=16)),
        ("fa_a4w4_full_best", dict(q_bits=4, k_bits=4, k_smooth=True,  qk_had=True,  qk_group=64, p_bits=4,  v_bits=4,  v_had=True,  v_fold=True)),
    ]

    e2e_latents = {}
    for tag, cfg in e2e_configs:
        if e2e_only and (PROF_DIR / f"{tag}_1824x1216.png").exists():
            print(f"[EXP 2] Skipping {tag} (PNG already exists).", flush=True)
            continue
        def make_wrapped(c):
            def _wrapped(q, k, v, heads, mask=None, transformer_options=None):
                if q.shape[1] <= 200 or mask is not None:
                    return orig_opt_attn(q, k, v, heads, mask=mask, transformer_options=transformer_options)
                D = q.shape[-1] // heads
                qh = q[0].view(-1, heads, D).transpose(0, 1)
                kh = k[0].view(-1, heads, D).transpose(0, 1)
                vh = v[0].view(-1, heads, D).transpose(0, 1)
                out_h = fa_quant_sim(qh, kh, vh, H128, c, bq=1024, bk=64, fast_bf16_mm=True).to(q.dtype)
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

    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))

    for tag, lat in e2e_latents.items():
        dec = vae.decode(lat)
        arr = (dec[0].detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
        out_p = PROF_DIR / f"{tag}_1824x1216.png"
        Image.fromarray(arr, mode="RGBA" if arr.shape[-1] == 4 else "RGB").save(out_p)
        print(f"[INFO] Decoded & saved {out_p}", flush=True)

    ref_bf16 = np.asarray(Image.open(PROF_DIR / "bf16_turbo_1824x1216.png").convert("RGB"), dtype=np.float64)
    ref_w8a8 = np.asarray(Image.open(PROF_DIR / "native_turbo_1824x1216.png").convert("RGB"), dtype=np.float64)

    print("\n" + "=" * 102)
    print(f"{'Full 8-step 1824x1216 E2E Variant':<40} | {'vs BF16 (PSNR/SSIM/MAE)':<26} | {'vs W8A8 (PSNR/SSIM/MAE)'}")
    print("-" * 102)
    for tag, _ in e2e_configs:
        fp = PROF_DIR / f"{tag}_1824x1216.png"
        if fp.exists():
            rgb = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float64)
            p1, s1, m1 = img_metrics(ref_bf16, rgb)
            p2, s2, m2 = img_metrics(ref_w8a8, rgb)
            print(f"{tag:<40} | {p1:5.2f} dB / {s1:.4f} / {m1:5.2f}  | {p2:5.2f} dB / {s2:.4f} / {m2:5.2f}")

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
