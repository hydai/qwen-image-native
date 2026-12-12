"""Summarize Tokyo step-two gate and full-block replays from bench_dit_throughput."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median, quantiles

TOKYO = "fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f"


def read_log(path):
    log = path.read_text()
    data = json.loads(path.with_suffix(".json").read_text())
    mode = data["dit_experiment"]
    if data["width"] != 1824 or data["height"] != 1216:
        raise ValueError("Expected a 1824x1216 generation")
    if (not data["metal_latency_trial"] or not data["dit_wide_down"] or data["warmup"]
            or data["i4_mask"] or data["fa_i4_mode"] or data["dit_profile"] != "off"
            or data["vae_mps_up_mask"] != 31 or data["vae_mid_attention"] != "native"):
        raise ValueError("Expected the W8A8 M5 Max latency trial")
    for marker in ("Apple M5 Max", "Native DiT 8 steps total", "S_keep=62", f"experiment={mode} "):
        if marker not in log:
            raise ValueError(f"Missing {marker}")
    if hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest() != TOKYO:
        raise ValueError(f"{path} failed the reference PNG check")
    return log, data


def samples(path):
    log, data = read_log(path)
    mode = data["dit_experiment"]
    if mode not in ("gates", "blocks") or "[check] all sampled outputs exact" not in log:
        raise ValueError("Missing replay verification")
    if f"[study] mode={mode} step=2 rows=8664 prefix=62 blocks=32 repeats=4" not in log:
        raise ValueError("Expected a full replay on step 2")
    records, reorder = [], 0.0
    for line in log.splitlines():
        if not line.startswith("[sample] "):
            continue
        row = dict(field.split("=") for field in line.split()[1:])
        if int(row.pop("block")) != len(records):
            raise ValueError("Block out of order")
        reorder += float(row.pop("reorder"))
        values = {k: list(map(float, v.split(","))) for k, v in row.items()}
        if any(len(v) != 4 or any(not math.isfinite(t) or t <= 0 for t in v) for v in values.values()):
            raise ValueError("Invalid samples")
        if records and values.keys() != records[0].keys():
            raise ValueError("Incomplete candidate list")
        records.append(values)
    if len(records) != 32 or f"cases={len(records[0])}" not in log:
        raise ValueError("Expected 32 complete blocks")
    return records, reorder


def summarize(path):
    records, reorder = samples(path)
    rows = [{k: median(v) for k, v in block.items()} for block in records]
    ref = [(r["base"]+r["repeat"])*0.5 for r in rows]
    drift = [100*abs(r["base"]-r["repeat"])/b for r, b in zip(rows, ref)]
    print(f"{path.name} 32 blocks, output verified, panel copy {reorder:.2f} ms")
    print(f"Reference median {median(ref):.4f} ms, duplicate control median absolute gap {median(drift):.2f}%")
    print("candidate       abs-ms   delta-ms   gain-%    q25-%    q75-%   wins   beats-both")
    for key in rows[0]:
        vals = [r[key] for r in rows]
        gains = [b-t for t, b in zip(vals, ref)]
        relative = [100*d/b for d, b in zip(gains, ref)]
        lo, mid, hi = quantiles(relative, n=4, method="inclusive")
        beats = sum(t < min(r["base"], r["repeat"]) for t, r in zip(vals, rows))
        print(f"{key:14s} {median(vals):8.4f}  {median(gains):9.4f}  {mid:7.2f}  {lo:7.2f}  {hi:7.2f}"
              f"   {sum(d>0 for d in gains):4d}   {beats:10d}")


def summarize_pairs(folder):
    runs = "control-a packed-a packed-b control-b packed-c control-c control-d packed-d".split()
    records, uploads = {}, []
    print("Fresh-process seconds, PNGs verified against the Tokyo reference")
    print("run            wall       DiT     setup      text       VAE     other")
    for run in runs:
        variant, pair = run.split("-")
        log, data = read_log(folder / f"{run}.log")
        if variant != data["dit_experiment"] or "[study]" in log or "API Validation Enabled" in log:
            raise ValueError(f"Unexpected experiment in {run}")
        times = re.findall(r"^real\s+([0-9.]+)$", log, re.M)
        if len(times) != 1:
            raise ValueError(f"Expected one host time in {run}")
        panel = re.findall(r"^\[check\] paired_image=256 paired_prefix=32 paired_weights=32 upload_ms=([0-9.]+)$",
                           log, re.M)
        if len(panel) != int(variant == "packed"):
            raise ValueError(f"Unexpected packed gate counts in {run}")
        uploads.extend(map(float, panel))
        wall = float(times[0])
        row = [wall, data["dit_total_s"], data["setup_s"], data["te_run_ms"]/1000, data["vae_run_ms"]/1000]
        row.append(wall - sum(row[1:]))
        if any(not math.isfinite(t) or t < 0 for t in row):
            raise ValueError(f"Inconsistent timers in {run}")
        records[pair, variant] = row
        print(f"{run:12s}", *(f"{v:9.4f}" for v in row))
    for variant in ("control", "packed"):
        values = [records[i, variant] for i in "abcd"]
        print(f"{variant:7s} mean", *(f"{mean(v):9.4f}" for v in zip(*values)))
        print(f"{variant:7s}  med", *(f"{median(v):9.4f}" for v in zip(*values)))
    for j, category in enumerate(["wall", "DiT"]):
        baseline = [records[i, "control"][j] for i in "abcd"]
        differences = [records[i, "control"][j] - records[i, "packed"][j] for i in "abcd"]
        print(f"{category} savings (s)", *(f"{t:.4f}" for t in differences),
              f"mean {mean(differences):.4f} ({100*mean(differences)/mean(baseline):.2f}%)")
    print("Packed weight upload (ms, included in setup)", *(f"{t:.3f}" for t in uploads))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--pairs", type=Path, help="Directory with the four full-process pairs")
    args = parser.parse_args()
    for path in args.logs:
        summarize(path)
    if args.pairs:
        summarize_pairs(args.pairs)
