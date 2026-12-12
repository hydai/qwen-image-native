"""Verify cache or token coverage and compare completed PNGs to a known eight-step control."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image

from eval_img_quality import metrics, psnr_db

REFERENCES = {
    "fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f": 62,
    "6111f2bb63f1d37e7bcde9b2a879fc8471eceea4f603ee93d9c1471a2a59ea7a": 157,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgba(path):
    with Image.open(path) as img:
        if img.size != (1824, 1216) or img.mode != "RGBA":
            raise ValueError(f"Unexpected RGBA geometry for {path}")
        return np.asarray(img, dtype=np.float64)


def entries(text, tag):
    return [dict(kv.split("=") for kv in line.split()[1:])
            for line in text.splitlines() if line.startswith(f"[{tag}] ")]


def check_tokens(text, mode):
    match = re.fullmatch(r"tokens-(?:(detail|half|blend|hold)-)?"
                         r"(id|grid|near|pair|quad|mlp|mlpnear)-(0|1|4|8|12)-([1-8]+)", mode)
    if not match or list(match[4]) != sorted(set(match[4])):
        raise ValueError(f"Invalid token schedule {mode}")
    correction, kind, edge, steps = match[1], match[2], int(match[3]), set(map(int, match[4]))
    history = entries(text, "compensation")
    if correction:
        if (kind.startswith("mlp") or steps & {1, 8} or (correction == "hold" and kind != "quad")
                or [int(r["step"]) for r in history] != list(range(1, 9))):
            raise ValueError("Invalid correction schedule or coverage")
        detail = 0.5 if correction == "half" else 1.
        update = dict(detail=1., half=1., blend=0.5, hold=0.)[correction]
        last = 0
        for s, row in enumerate(history, 1):
            capture = s not in steps and s+1 in steps
            if capture:
                last = s
            if (int(row["captured"]) != int(capture) or int(row["source"]) != (last if s in steps else 0)
                    or float(row["detail"]) != detail or float(row["update"]) != update):
                raise ValueError(f"Incorrect full-step residual at step {s}")
    elif history:
        raise ValueError("Unexpected token correction")
    mlp_only = kind.startswith("mlp")
    groups = dict(id=4, grid=2, near=3, pair=2, quad=1, mlp=2, mlpnear=3)[kind]
    cells, full = 57*38, 114*76
    rows = entries(text, "tokens")
    if [int(r["step"]) for r in rows] != list(range(1, 9)):
        raise ValueError("Expected exactly eight ordered token steps")
    qkv = mlp = 0
    for s, row in enumerate(rows, 1):
        span = 32-2*edge if s in steps else 0
        compact = groups*cells if span else full
        packs = span if mlp_only else int(bool(span))
        v_limit = (4-groups)*cells if span and kind in ("near", "pair", "mlp", "mlpnear") else 0
        gate = 32*full-span*(full-compact)
        attn = 32*full if mlp_only else gate
        expected = dict(span=span, rows=compact, packs=packs, qkv=attn, mlp=gate)
        if (any(int(row[k]) != v for k, v in expected.items()) or
                not 0 <= int(row["vertical"]) <= v_limit or
                (groups == 2 and int(row["vertical"]) % 2) or not 0 < float(row["ms"]) < math.inf):
            raise ValueError(f"Invalid token counts or timing at step {s}")
        qkv += attn
        mlp += gate
    summary = f"[check] euler=8 image_blocks=256 qkv_rows={qkv} mlp_rows={mlp}"
    if text.splitlines().count(summary) != 1:
        raise ValueError("Inconsistent projection row totals")
    return dict(qkv_rows=qkv, mlp_rows=mlp)


def check_steps(text, mode):
    rows = entries(text, "cache")
    if mode == "qkv-fused" or mode.startswith("tokens-"):
        if (rows or (mode == "qkv-fused" and entries(text, "tokens")) or "[check] qkv_blocks=256\n" not in text or
                "[check] paired_image=256 paired_prefix=32 paired_weights=32 " not in text):
            raise ValueError("Incomplete fused control")
        return 256
    if mode == "cache-probe":
        kind, hits = "probe", []
        probes = entries(text, "cache-probe")
        if [int(r["step"]) for r in probes] != list(range(2, 9)):
            raise ValueError("Incomplete velocity probe")
        for r in probes:
            keys = ["hold_rel", "hold_rms"]
            if r["step"] != "2":
                keys += ["linear_rel", "linear_rms"]
            if any(not 0 <= float(r[k]) < math.inf for k in keys):
                raise ValueError("Invalid velocity error")
    else:
        match = re.fullmatch(r"cache-(v|x|c|r1|r4|r8|r12)-([2-8]+)", mode)
        if not match:
            raise ValueError(f"Unknown cache mode {mode}")
        kind, hits = match[1], list(map(int, match[2]))
        if hits != sorted(set(hits)) or (kind == "x" and 2 in hits) or (kind == "c" and 8 in hits):
            raise ValueError(f"Invalid cache schedule {hits}")
    if [int(r["step"]) for r in rows] != list(range(1, 9)):
        raise ValueError("Expected exactly eight ordered cache steps")
    edge = int(kind[1:]) if kind.startswith("r") else 0
    sigmas = [float(r["sigma"]) for r in rows]+[0.]
    blocks, last = 0, 0
    corrections = []
    for s, row in enumerate(rows, 1):
        dt = sigmas[s]-sigmas[s-1]
        if (not dt < 0 or not math.isclose(dt, float(row["dt"]), abs_tol=2e-8)
                or not 0 < float(row["ms"]) < math.inf):
            raise ValueError(f"Invalid sigma schedule or timing at step {s}")
        if s not in hits:
            if kind == "c" and s-1 in hits:
                # Reconstruct the correction from the emitted schedule.
                a, b = sigmas[last-1], sigmas[s-1]
                scale = sum((sigmas[i+1]-sigmas[i])*(sigmas[i]-a)/(b-a) for i in range(last, s-1))
                corrections.append((last, s, scale))
            last = s
        expected = 32 if s not in hits else 2*edge
        if int(row["source"]) != last or int(row["blocks"]) != expected:
            raise ValueError(f"Unexpected cache source or block count at step {s}")
        blocks += expected
    actual = entries(text, "cache-correction")
    if len(actual) != len(corrections):
        raise ValueError("Missing or extra correction")
    for row, (a, b, scale) in zip(actual, corrections):
        if ((int(row["from"]), int(row["to"])) != (a, b) or
                not math.isclose(float(row["scale"]), scale, abs_tol=1e-7)):
            raise ValueError("Incorrect interpolation correction")
    summary = f"[check] euler=8 image_blocks={blocks} reused_blocks={256-blocks}"
    if text.splitlines().count(summary) != 1:
        raise ValueError("Inconsistent DiT coverage")
    return blocks


def verify(path, reference, ref):
    text = path.read_text()
    data = json.loads(path.with_suffix(".json").read_text())
    mode = data["dit_experiment"]
    if not mode.startswith("tokens-") and entries(text, "compensation"):
        raise ValueError("Unexpected correction outside the token benchmark")
    config = dict(width=1824, height=1216, backend="metal", warmup=False, metal_latency_trial=True,
                  dit_mlp_row_quant=False, dit_wide_down=True, i4_mask=0, fa_i4_mode=0, fa_variant=0,
                  dit_profile="off", vae_mps_up_mask=31, vae_mid_attention="native")
    markers = ("Apple M5 Max", "W8A8=INT8 tensor matmul", "Native DiT 8 steps total:",
               "Saved native PNG", f"S_keep={REFERENCES[reference]})", f"[throughput] experiment={mode} ")
    if any(data[k] != v for k, v in config.items()) or any(m not in text for m in markers):
        raise ValueError(f"Unexpected fixture, flags or coverage in {path}")
    blocks = check_steps(text, mode)
    coverage = check_tokens(text, mode) if mode.startswith("tokens-") else {}
    matches = re.findall(r"^real\s+([0-9.]+)$", text, re.M)
    if len(matches) > 1:
        raise ValueError("Expected at most one process time")
    wall = float(matches[0]) if matches else None
    if wall is not None and (not data["e2e_compute_s"] <= wall < math.inf or "Validation Enabled" in text):
        raise ValueError(f"Invalid or instrumented process time in {path}")
    if mode == "cache-probe":
        wall = None
    png = path.with_suffix(".png")
    sha = digest(png)
    identity = mode.startswith("tokens-") and "-id-" in mode
    if (mode in ("cache-probe", "qkv-fused") or identity) and sha != reference:
        raise ValueError(f"Drift in control {path}")
    got = rgba(png)
    psnr, ssim, mae, _ = metrics(ref[:, :, :3], got[:, :, :3])
    alpha = psnr_db(np.mean((ref[:, :, 3]-got[:, :, 3])**2))
    if not all(map(math.isfinite, (psnr, ssim, mae, alpha))):
        raise ValueError("Nonfinite image comparison")
    return dict(name=path.stem, mode=mode, blocks=blocks, wall=wall, dit=data["dit_total_s"],
                setup=data["setup_s"], vae=data["vae_run_ms"]/1000, psnr=psnr, ssim=ssim,
                mae=mae, alpha_psnr=alpha, exact=sha == reference, sha256=sha, **coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    reference = digest(args.reference)
    if reference not in REFERENCES:
        parser.error("Provide the eight-step Tokyo or Kyoto W8A8 control")
    ref = rgba(args.reference)
    seen, results = {}, []
    print("Run\tExperiment\tBlocks\tWall(s)\tDiT(s)\tRGB PSNR\tLuma SSIM\tRGB MAE\tAlpha PSNR\tExact PNG")
    for path in args.logs:
        r = verify(path, reference, ref)
        name, mode = r["name"], r["mode"]
        if seen.setdefault(mode, r["sha256"]) != r["sha256"]:
            raise ValueError(f"Output changed between repetitions of {mode}")
        wall = "-" if r["wall"] is None else f"{r['wall']:.2f}"
        print(f"{name}\t{mode}\t{r['blocks']}\t{wall}\t{r['dit']:.4f}\t{r['psnr']:.2f}\t"
              f"{r['ssim']:.4f}\t{r['mae']:.3f}\t{r['alpha_psnr']:.2f}\t{r['exact']}")
        results.append(r)
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
