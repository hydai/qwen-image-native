"""Check split QKV/SDPA coverage, paired timings and completed RGBA images."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

import numpy as np

from analyze_dit_cache import REFERENCES, digest, rgba
from analyze_dit_hadamard import samples, stats
from eval_img_quality import metrics, psnr_db

VARIANTS = [kind+suffix for suffix in ("2", "4", "19") for kind in ("single", "barrier", "early")]
CASES = ["base", *VARIANTS, "head", "repeat"]
MATCHED = ["qkv-fused", "overlap-barrier19", "overlap-early19"]
LIVE = ["qkv-fused", *("overlap-"+v for v in VARIANTS)]


def sweep(lines, prefix):
    if len(lines) != 96:
        raise ValueError("Expected 32 blocks, each with two comparisons and one timing row")
    diffs = {n: dict(bf16=0, codes=0, scales=0) for n in ("2", "4")}
    rows = []
    for block in range(32):
        for i, (groups, counts) in enumerate(diffs.items()):
            tag = f"[overlap-diff] step=2 block={block} groups={groups} "
            m = re.fullmatch(re.escape(tag)+r"bf16=(\d+) codes=(\d+) scales=(\d+)", lines[3*block+i])
            if not m:
                raise ValueError("Missing or out-of-order head comparison")
            for k, value in zip(counts, map(int, m.groups())):
                if value > 8664*(1 if k == "scales" else 4096):
                    raise ValueError("Impossible mismatch count")
                counts[k] += value
        line = lines[3*block+2]
        if not line.startswith("[overlap-ms] "):
            raise ValueError("Missing head schedule timings")
        coverage = dict(step=2, block=block, rows=8664, keys=8664+prefix, schedule_exact=1, padded_exact=1)
        rows.append(samples(line, coverage, CASES, 4))
    paired = stats(rows)
    for suffix in ("2", "4", "19"):
        key = "early"+suffix
        saved = [100*(1-r[key]/r["barrier"+suffix]) for r in rows]
        paired[key].update(vs_barrier_pct=median(saved), vs_barrier_wins=sum(x > 0 for x in saved))
    return dict(blocks=paired, changed=diffs)


def analyze(path, reference, ref):
    log = path.read_text()
    data = json.loads(path.with_suffix(".json").read_text())
    mode = data["dit_experiment"]
    config = dict(width=1824, height=1216, backend="metal", warmup=False, metal_latency_trial=True,
                  dit_fused=False, dit_mlp_row_quant=False, dit_wide_down=True, i4_mask=0, fa_i4_mode=0,
                  fa_variant=0, dit_profile="off", vae_mps_up_mask=31, vae_mid_attention="native")
    prefix = REFERENCES[reference]
    markers = ("Apple M5 Max", "W8A8=INT8 tensor matmul", "Native DiT 8 steps total:",
               "Saved native PNG", f"S_keep={prefix})", f"[throughput] experiment={mode} ")
    if (mode not in [*LIVE, "overlap-steps", "overlap-sweep"] or any(data[k] != v for k, v in config.items())
            or any(log.count(m) != 1 for m in markers)):
        raise ValueError(f"Unexpected mode, input or incomplete generation in {path}")
    steps = data["dit_step_ms"]
    if (len(steps) != 8 or not all(0 < t < math.inf for t in steps) or
            not sum(steps)/1000 <= data["dit_total_s"]+.001 < math.inf):
        raise ValueError("Invalid step timings")
    validation = "Validation Enabled" in log
    wall = re.findall(r"^real\s+(\S+)$", log, re.M)
    if validation:
        if wall or mode not in LIVE:
            raise ValueError("Exclude validation runs from timing")
    elif (len(wall) != 1 or not 0 < data["dit_total_s"] <= data["e2e_compute_s"] <= float(wall[0]) < math.inf
          or not 0 < data["vae_run_ms"]/1000 <= data["e2e_compute_s"]-data["dit_total_s"]+.001):
        raise ValueError("Invalid process time")
    checks = [line for line in log.splitlines() if line.startswith("[check]")]
    split = [line for line in log.splitlines() if line.startswith("[overlap-")]
    matched = [line for line in log.splitlines() if line.startswith("[steps-ms]")]
    if (bool(split) != (mode == "overlap-sweep") or len(matched) != (8 if mode == "overlap-steps" else 0)):
        raise ValueError("Unexpected replay coverage")
    result = dict(name=path.stem, mode=mode, prefix=prefix, validation=validation)
    if matched:
        if checks:
            raise ValueError("Unexpected outer coverage in matched replay")
        rows = [samples(line, dict(step=i, elements=554496, exact=1), MATCHED, 2)
                for i, line in enumerate(matched, 1)]
        result["steps_s"] = {k: sum(r[k] for r in rows)/1000 for k in MATCHED}
        result["wins"] = {k: sum(r[k] < r[MATCHED[0]] for r in rows) for k in MATCHED[1:]}
    else:
        expected = ["[check] qkv_blocks=256"]
        if mode != "qkv-fused":
            expected.append("[check] sdpa_blocks=256")
        if checks[:-1] != expected or not checks[-1].startswith(
                "[check] paired_image=256 paired_prefix=32 paired_weights=32 "):
            raise ValueError("Incomplete QKV, attention or gate/up coverage")
        if split:
            result.update(sweep(split, prefix))
        elif not validation:
            result.update(wall=float(wall[0]), dit=data["dit_total_s"], vae=data["vae_run_ms"]/1000)

    png = path.with_suffix(".png")
    sha = digest(png)
    exact = sha == reference
    if not exact and (mode not in LIVE or mode == "qkv-fused" or mode.endswith("19")):
        raise ValueError("Control or padded run differs from the reference")
    if exact:
        psnr, ssim, mae, alpha = 99., 1., 0., 99.
    else:
        got = rgba(png)
        psnr, ssim, mae, _ = metrics(ref[:, :, :3], got[:, :, :3])
        alpha = psnr_db(np.mean((ref[:, :, 3]-got[:, :, 3])**2))
    return dict(**result, exact=exact, sha256=sha, psnr=psnr, ssim=ssim, mae=mae, alpha_psnr=alpha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    reference = digest(args.reference)
    if reference not in REFERENCES:
        raise ValueError("Expected the Tokyo or Kyoto control")
    ref = rgba(args.reference)
    rows = [analyze(path, reference, ref) for path in args.logs]
    report = json.dumps(rows, indent=2, allow_nan=False)
    if args.json_out:
        args.json_out.write_text(report+"\n")
    else:
        print(report)
