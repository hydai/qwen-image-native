"""Validate H256 measurements, including the complete eight-step output PNG."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from analyze_sdpa import TOKYO, timings

REFERENCES = {
    TOKYO: ("Tokyo", 62),
    "6111f2bb63f1d37e7bcde9b2a879fc8471eceea4f603ee93d9c1471a2a59ea7a": ("Kyoto", 157),
}
LIVE = ("qkv-fused", "h256-v4", "h256-v16")
STAGES = ("pre_qkv", "attention_out", "pre_gate", "mlp_down")


def samples(line, expected, cases, count):
    fields = [pair.split("=", 1) for pair in line.split()[1:]]
    if [k for k, _ in fields] != list(expected) + list(cases):
        raise ValueError(f"Missing, duplicate or unexpected fields in {line}")
    values = dict(fields)
    if any(values.pop(k) != str(v) for k, v in expected.items()):
        raise ValueError(f"Incorrect coverage in {line}")
    return timings(values, count)


def stats(rows):
    """Pair each candidate with the mean of the two control medians in its block."""
    ref = [(r["base"] + r["repeat"])/2 for r in rows]
    result = dict(reference_ms=median(ref),
                  gap_pct=median(100*abs(r["base"]-r["repeat"])/b for r, b in zip(rows, ref)))
    for k in rows[0]:
        if k not in ("base", "repeat"):
            saved = [100*(1-r[k]/b) for r, b in zip(rows, ref)]
            result[k] = dict(ms=median(r[k] for r in rows), saved_pct=median(saved),
                             wins=sum(x > 0 for x in saved))
    return result


def sweep(lines, gate):
    stages = ("gate_rotate",) if gate else STAGES
    cases = ("base", "hgate32", "hgate64", "repeat") if gate else ("base", "v4", "v16", "repeat")
    if len(lines) != 32*len(stages):
        raise ValueError("Missing or extra H256 replay")
    groups = {k: [] for k in stages}
    for i, line in enumerate(lines):
        block, slot = divmod(i, len(stages))
        stage = stages[slot]
        width = 12288 if gate or stage == "mlp_down" else 4096
        expected = dict(step=2, block=block, stage=stage, codes=8664*width, scales=8664)
        groups[stage].append(samples(line, expected, cases, 4))
    if not gate:
        groups["sum"] = [{k: sum(row[k] for row in block) for k in cases}
                         for block in zip(*groups.values())]
    return {k: stats(rows) for k, rows in groups.items()}


def analyze(path):
    data = json.loads(path.with_suffix(".json").read_text())
    mode = data["dit_experiment"]
    config = dict(width=1824, height=1216, backend="metal", warmup=False, metal_latency_trial=True,
                  dit_fused=False, dit_mlp_row_quant=False, dit_wide_down=True, i4_mask=0, fa_i4_mode=0,
                  fa_variant=0, dit_profile="off", vae_mps_up_mask=31, vae_mid_attention="native")
    if (mode not in (*LIVE, "h256-sweep", "h256-gate", "h256-steps") or
            any(data[k] != v for k, v in config.items())):
        raise ValueError(f"Unexpected mode or configuration in {path}")
    sha = hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest()
    if sha not in REFERENCES:
        raise ValueError("Output PNG differs from the reference")
    scene, prefix = REFERENCES[sha]
    log = path.read_text()
    markers = ("Apple M5 Max", "W8A8=INT8 tensor matmul", f"S_keep={prefix})", "Native DiT 8 steps total:",
               "Saved native PNG", f"[throughput] experiment={mode} ")
    if any(log.count(m) != 1 for m in markers):
        raise ValueError("Unexpected device, input or missing completion")
    steps = data["dit_step_ms"]
    if (len(steps) != 8 or not all(0 < t < math.inf for t in steps) or
            not sum(steps)/1000 <= data["dit_total_s"]+.001 < math.inf):
        raise ValueError("Invalid DiT timing")

    def records(tag):
        return [line for line in log.splitlines() if line.startswith(f"[{tag}] ")]

    checks = records("check")
    matched = mode == "h256-steps"
    if matched:
        if checks:
            raise ValueError("Unexpected outer coverage during matched replay")
    elif (len(checks) != 2 or checks[0] != "[check] qkv_blocks=256" or
          not checks[1].startswith("[check] paired_image=256 paired_prefix=32 paired_weights=32 ")):
        raise ValueError("Incomplete fused control")
    rotated = mode in ("h256-v4", "h256-v16", "h256-sweep")
    if records("h256") != ([f"[h256] step={s} blocks=32 calls=128" for s in range(1, 9)] if rotated else []):
        raise ValueError("Incorrect H256 call count")
    result = dict(name=path.stem, scene=scene, mode=mode, sha256=sha)
    block_lines, step_lines = records("h256-ms"), records("steps-ms")
    if (bool(block_lines) != (mode in ("h256-sweep", "h256-gate")) or
            len(step_lines) != (8 if matched else 0) or records("cost")):
        raise ValueError("Unexpected replay coverage")
    wall = re.findall(r"^real\s+(\S+)$", log, re.M)
    if "Validation Enabled" in log:
        if wall or mode not in LIVE:
            raise ValueError("Exclude validation runs from timing")
        return result
    if block_lines:
        result["blocks"] = sweep(block_lines, mode == "h256-gate")
    elif matched:
        rows = [samples(line, dict(step=i, elements=554496, exact=1), LIVE, 2)
                for i, line in enumerate(step_lines, 1)]
        result["steps_s"] = {k: sum(r[k] for r in rows)/1000 for k in LIVE}
        result["wins"] = {k: sum(r[k] < r[LIVE[0]] for r in rows) for k in LIVE[1:]}
    else:
        if len(wall) != 1 or not 0 < data["dit_total_s"] <= data["e2e_compute_s"] <= float(wall[0]) < math.inf:
            raise ValueError("Invalid process time")
        vae = data["vae_run_ms"]/1000
        if not 0 < vae <= data["e2e_compute_s"]-data["dit_total_s"]+.001:
            raise ValueError("Invalid VAE time")
        result.update(wall=float(wall[0]), dit=data["dit_total_s"], vae=vae)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    summary = json.dumps([analyze(path) for path in args.logs], indent=2, allow_nan=False)
    if args.json_out:
        args.json_out.write_text(summary+"\n")
    else:
        print(summary)
