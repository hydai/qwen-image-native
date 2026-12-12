"""Check attention and INT8 replays and fresh-process pairs for the Tokyo input."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median, quantiles

TOKYO = "fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f"


def load(path, mode):
    log = path.read_text()
    data = json.loads(path.with_suffix(".json").read_text())
    if data["dit_experiment"] != mode or (data["width"], data["height"]) != (1824, 1216):
        raise ValueError(f"Unexpected mode or size for {path}")
    if (data["backend"] != "metal" or data["warmup"] or not data["metal_latency_trial"]
            or data["dit_mlp_row_quant"] or not data["dit_wide_down"] or data["fa_variant"]
            or data["i4_mask"] or data["fa_i4_mode"] or data["dit_profile"] != "off"
            or data["vae_mps_up_mask"] != 31 or data["vae_mid_attention"] != "native"):
        raise ValueError("Expected an unwarmed packed W8A8 run")
    markers = ["Apple M5 Max", "Native DiT 8 steps total", "S_keep=62)",
               f"[throughput] experiment={mode} "]
    if mode not in ("attn-steps", "i8-steps", "i8-reg-steps"):
        markers.append("[check] paired_image=256 paired_prefix=32 paired_weights=32")
    for marker in markers:
        if marker not in log:
            raise ValueError(f"Missing {marker}")
    # Distinguish image projection counts from the paired prefix work.
    counts = {}
    if mode in ("i8-sweep", "i8-refine", "i8-gates", "i8-registers", "i8-tuned"):
        counts.update(residual_calls=512, qkv_blocks=256)
    if mode == "i8-tuned":
        counts["vector_gates"] = 256
    for key, expected in counts.items():
        values = re.findall(rf"^\[check\] {key}=(\d+)$", log, re.M)
        if values != [str(expected)]:
            raise ValueError(f"Incorrect {key} coverage")
    if "Validation Enabled" in log:
        raise ValueError("Exclude Metal validation from performance comparisons")
    if hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest() != TOKYO:
        raise ValueError("Output PNG differs from the Tokyo reference")
    return data, log


def timings(row, n):
    values = {k: list(map(float, v.split(","))) for k, v in row.items()}
    for ms in values.values():
        if len(ms) != n or any(not math.isfinite(x) or x <= 0 for x in ms):
            raise ValueError("Missing or invalid sample")
    return {k: median(v) for k, v in values.items()}


INT8_CASES = {
    "i8-sweep": {
        stage: "tg64 tgwide tgtall regwide regtall reg128 reg128_4 reg128_2p reg256 reg256t"
        for stage in ("out", "down")
    },
    "i8-registers": {"gate": "greg64 greg64v4 greg64x8 greg128 greg128v4 greg128x4 gdual64 gdual128"},
    "i8-gates": {"gate": "gu2 gu4 gu16 gu32 gu2sg gu8sg guvec gufix"},
    "i8-refine": {
        "out": "tg64 out_p2 out_p4 out_p16 out_v2 out_v4 out_v8",
        "gate": "guvec guvec4 guvec8 guv2p4 guv2p16 guv2fix",
        "down": "tgwide down_p2 down_p4 down_p16 down_v2 down_v4 down_v8",
    },
}


def sweep(path, mode):
    _, log = load(path, mode)
    if mode in INT8_CASES:
        stages = INT8_CASES[mode]
        observed = re.findall(r"^\[i8-ms\] stage=(\S+)", log, re.M)
        rejected = re.findall(r"^\[i8-reject\] stage=(\S+)", log, re.M)
        if observed != list(stages) * 32 or not set(rejected).issubset(stages):
            raise ValueError("Expected all INT8 projections in execution order")
        samples = {}
        for stage, names in stages.items():
            cases = ("base " + names + " repeat").split()
            depth = 12288 if stage == "down" else 4096
            header = f"[i8] stage={stage} step=2 rows=8664 depth={depth} rounds=4 cases={len(cases)}"
            if log.splitlines().count(header) != 1:
                raise ValueError(f"Missing {stage} header")
            samples[stage] = summarize(f"{path.name} {stage}", log, "i8", cases, stage)
        if mode == "i8-refine":
            combined(samples)
        return
    if mode not in ("sdpa-sweep", "qkv-sweep", "i8-qkv"):
        raise ValueError("Expected an SDPA, QKV or INT8 sweep")
    kind = "sdpa" if mode == "sdpa-sweep" else "qkv"
    blocks = 256 if mode == "i8-qkv" else 32
    if (f"[check] {kind}_blocks={blocks}" not in log.splitlines()
            or f"[{kind}] step=2 rows=8664 keys=8726 heads=32" not in log):
        raise ValueError("Missing step 2 attention checks")
    cases = {
        "sdpa-sweep": "base head b4 b32 align square b4align repeat",
        "qkv-sweep": "base wide local local8 shuffle shuffle8 square repeat",
        "i8-qkv": "base v2 v4 v8 v4p4 v4p16 v4fix repeat",
    }
    summarize(path.name, log, kind, cases[mode].split())


def summarize(label, log, kind, cases, stage=None):
    rows = []
    rejects = set()
    for line in log.splitlines():
        if stage and not line.startswith((f"[i8-ms] stage={stage} ", f"[i8-reject] stage={stage} ")):
            continue
        if line.startswith(f"[{kind}-reject] "):
            fields = dict(p.split("=") for p in line.split()[1:])
            pair = int(fields["block"]), fields["case"]
            if pair[0] != len(rows) or pair[1] not in cases[1:-1] or pair in rejects:
                raise ValueError(f"Unexpected rejection {pair}")
            rejects.add(pair)
        if not line.startswith(f"[{kind}-ms] "):
            continue
        row = dict(p.split("=") for p in line.split()[1:])
        if stage:
            row.pop("stage")
        block = int(row.pop("block"))
        if block != len(rows) or set(row) != {c for c in cases if (block, c) not in rejects}:
            raise ValueError(f"Unexpected or incomplete block {block}")
        rows.append(timings(row, 4))
    if len(rows) != 32 or any("base" not in r or "repeat" not in r for r in rows):
        raise ValueError("Expected 32 blocks with both controls")
    ref = [(r["base"]+r["repeat"])/2 for r in rows]
    signal = [100*abs(r["base"]-r["repeat"])/b for r, b in zip(rows, ref)]
    print(f"{label} 32 blocks verified, reference median {median(ref):.4f} ms, "
          f"median absolute gap between controls {median(signal):.2f}%")
    print("case          ms  saved-ms  saved-%    25%    75%  wins  faster-than-both")
    for k in cases:
        if any(k not in r for r in rows):
            print(k, "rejected on", sum(k not in r for r in rows), "blocks")
            continue
        saved = [b-r[k] for b, r in zip(ref, rows)]
        rel = [100*d/b for d, b in zip(saved, ref)]
        lo, mid, hi = quantiles(rel, n=4, method="inclusive")
        both = sum(r[k] < min(r["base"], r["repeat"]) for r in rows)
        print(f"{k:8s} {median(r[k] for r in rows):7.4f} {median(saved):9.4f} {mid:8.2f} {lo:6.2f} {hi:6.2f}"
              f" {sum(d>0 for d in saved):5d} {both:17d}")
    return rows


def combined(samples):
    """Sum isolated projection medians within each block before comparing."""
    selected = {"out": "out_v4", "gate": "guvec4", "down": "down_v4"}
    saved, relative = [], []
    for block in range(32):
        base = trial = 0
        for stage, key in selected.items():
            row = samples[stage][block]
            if key not in row:
                raise ValueError(f"Selected kernel {key} failed block {block}")
            base += (row["base"] + row["repeat"]) / 2
            trial += row[key]
        saved.append(base - trial)
        relative.append(100 * (1 - trial/base))
    print(f"Three isolated projections, median saving {median(saved):.4f} ms "
          f"({median(relative):.2f}%), {sum(v > 0 for v in saved)}/32 faster blocks")


def steps(path, mode):
    _, log = load(path, mode)
    cases = (["qkv-fused", "greg64v4", "greg128v4"] if mode == "i8-reg-steps" else
             ["qkv-fused", "i8-tuned"] if mode == "i8-steps" else
             ["packed", "sdpa-b4", "qkv-fused", "attn-combo"])
    rows = []
    for line in log.splitlines():
        if not line.startswith("[steps-ms] "):
            continue
        row = dict(p.split("=") for p in line.split()[1:])
        if (int(row.pop("step")) != len(rows) + 1 or row.pop("exact") != "1"
                or row.pop("elements") != "554496" or set(row) != set(cases)):
            raise ValueError("Missing matched velocity comparison")
        rows.append(timings(row, 2))
    if len(rows) != 8:
        raise ValueError("Expected eight matched steps")
    print(f"{path.name} 8 steps, 2 passes each, exact velocity and PNG")
    print("case         total-s   saved-s   saved-%  faster steps")
    base = sum(r[cases[0]] for r in rows)
    for key in cases:
        total = sum(r[key] for r in rows)
        wins = sum(r[key] < r[cases[0]] for r in rows)
        print(f"{key:11s} {total/1000:8.4f} {(base-total)/1000:9.4f} {100*(1-total/base):9.2f} {wins:13}")


def pairs(folder, trial):
    control = "qkv-fused" if trial == "i8-tuned" else "packed"
    runs = [f"{control}-a", f"{trial}-a", f"{trial}-b", f"{control}-b",
            f"{trial}-c", f"{control}-c", f"{control}-d", f"{trial}-d"]
    records = {}
    print("Fresh processes, PNGs verified against Tokyo")
    print("run                wall       DiT     setup      text       VAE     other")
    for run in runs:
        variant, pair = run.rsplit("-", 1)
        data, log = load(folder / f"{run}.log", variant)
        for kind in ("qkv", "sdpa"):
            enabled = variant == "attn-combo" or (variant in ("qkv-fused", "i8-tuned") and kind == "qkv")
            blocks = re.findall(rf"^\[check\] {kind}_blocks=(\d+)$", log, re.M)
            if blocks != (["256"] if enabled else []):
                raise ValueError(f"Incorrect {kind} coverage in {run}")
        times = re.findall(r"^real\s+([0-9.]+)$", log, re.M)
        if len(times) != 1:
            raise ValueError(f"Missing process time in {run}")
        row = [float(times[0]), data["dit_total_s"], data["setup_s"],
               data["te_run_ms"]/1000, data["vae_run_ms"]/1000]
        row.append(row[0] - sum(row[1:]))
        if any(not math.isfinite(t) or t < 0 for t in row):
            raise ValueError(f"Inconsistent timers in {run}")
        records[pair, variant] = row
        print(f"{run:14s}", *(f"{v:9.4f}" for v in row))
    for variant in (control, trial):
        values = [records[i, variant] for i in "abcd"]
        print(f"{variant:10s} avg", *(f"{mean(v):9.4f}" for v in zip(*values)))
        print(f"{variant:10s} med", *(f"{median(v):9.4f}" for v in zip(*values)))
    for j, label in enumerate(("wall", "DiT")):
        base = [records[i, control][j] for i in "abcd"]
        saved = [records[i, control][j] - records[i, trial][j] for i in "abcd"]
        print(f"{label} savings (s)", *(f"{t:.4f}" for t in saved),
              f"mean {mean(saved):.4f} ({100*mean(saved)/mean(base):.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--pairs", type=Path, help="Directory with four fresh-process pairs")
    parser.add_argument("--trial", choices=["attn-combo", "qkv-fused", "i8-tuned"], default="qkv-fused")
    args = parser.parse_args()
    for path in args.logs:
        mode = json.loads(path.with_suffix(".json").read_text())["dit_experiment"]
        if mode in ("attn-steps", "i8-steps", "i8-reg-steps"):
            steps(path, mode)
        else:
            sweep(path, mode)
    if args.pairs:
        pairs(args.pairs, args.trial)
