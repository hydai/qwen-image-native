"""Check Metal pipeline descriptors and summarize matched DiT replays on Tokyo."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from bench_dit_sustained import PIPELINES, TOKYO, digest, write

MODES = tuple(PIPELINES.values())
ARMS = (*MODES, "repeat")
KERNELS = ("qkv_local_grouped", "project_int8", "gate_paired_grouped", "project_int8_wide_down")
PROJECTIONS = ("qkv", "out", "gate", "down")
METRICS = (*PROJECTIONS, "projections", "sdpa", "wall")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_pipelines(log, mode):
    sweep = mode in ("sweep", "sweep-shift")
    steps = mode.startswith("steps-")
    target = mode.removeprefix("steps-")
    require(sweep or target in MODES[int(steps) :], "Unknown pipeline mode")
    expected = MODES if sweep else ("base", target) if target != "base" else ("base",)
    lines = re.findall(r"^\[pipeline-state\] (.+)$", log, re.M)
    require(len(lines) == len(expected) * 4, "Incomplete pipeline states")
    for i, line in enumerate(lines):
        name, kernel = expected[i // 4], KERNELS[i % 4]
        maximum = 128 if name in ("cap", "all") else 1024
        shape = "128x1x1" if name in ("fixed", "all") else "0x0x0"
        memory = 16384 if i % 4 == 1 else 32768
        require(
            line == f"mode={name} kernel={kernel} simd=32 max={maximum} required={shape} bytes={memory}",
            f"Unexpected M5 Max pipeline state for {name} {kernel}",
        )
    fwd, samples = 34 if steps else 8, 32 if sweep else 0
    n = 128 * fwd + 4 * samples * 4 * len(ARMS)
    marker = f"[pipeline] mode={mode} forwards={fwd} samples={samples} projections={n}"
    require(log.splitlines().count(marker) == 1 and log.count("[pipeline]") == 1, "Invalid projection coverage")
    require(
        log.count("[pipeline-block]") == samples * 4 * len(ARMS)
        and log.count("[pipeline-step]") == (34 if steps else 0),
        "Unexpected diagnostic records",
    )


def blocks(log, shift):
    lines = re.findall(r"^\[pipeline-block\] (.+)$", log, re.M)
    require(len(lines) == 32 * 4 * len(ARMS), "Missing block records")
    output = []
    for sample in range(32):
        step = sample // 4
        block = (step + shift) % 8 + 8 * (sample % 4)
        measurements = {k: [] for k in ARMS}
        for r in range(4):
            for slot in range(len(ARMS)):
                idx = (sample + (r // 2) * 3 + (5 - slot if r % 2 else slot)) % 6
                arm = ARMS[idx]
                line = lines[(sample * 4 + r) * len(ARMS) + slot]
                header = f"step={step+1} block={block} round={r} slot={slot} mode={arm} "
                require(line.startswith(header), "Wrong step, block or rotation")
                fields = line[len(header) :].split()
                row = {k: float(v) for k, v in (field.split("=") for field in fields)}
                require(
                    len(fields) == 6
                    and tuple(row) == (*PROJECTIONS, "sdpa", "wall")
                    and all(math.isfinite(v) and v > 0 for v in row.values()),
                    "Invalid timing",
                )
                row["projections"] = sum(row[k] for k in PROJECTIONS)
                require(row["projections"] + row["sdpa"] <= row["wall"] + 0.01, "Stage times exceed block time")
                measurements[arm].append(row)
        times = {
            k: {metric: median(row[metric] for row in group) for metric in METRICS}
            for k, group in measurements.items()
        }
        output.append(dict(step=step + 1, block=block, ms=times))
    return output


def summarize(rows):
    summary = {}
    for metric in METRICS:
        data = {arm: [r["ms"][arm][metric] for r in rows] for arm in ARMS}
        controls = list(zip(data["base"], data["repeat"]))
        ref = [mean(pair) for pair in controls]
        summary[metric] = dict(
            reference_ms=median(ref),
            control_gap_pct=median(100 * abs(a - b) / r for (a, b), r in zip(controls, ref)),
            trials={
                arm: dict(
                    saving_pct=median(100 * (r - v) / r for v, r in zip(data[arm], ref)),
                    wins=sum(v < min(pair) for v, pair in zip(data[arm], controls)),
                )
                for arm in MODES[1:]
            },
        )
    return summary


def matched_steps(log, target, elapsed):
    lines = re.findall(
        r"^\[pipeline-step\] step=(\d+) slot=(-?\d+) mode=(\w+) start=(\d+) end=(\d+)$", log, re.M
    )
    require(len(lines) == 34 and len(elapsed) == 8, "Incomplete paired replay")
    previous = 0
    records = []
    for s in range(8):
        order = ("base", target, target, "base") if s % 2 == 0 else (target, "base", "base", target)
        intervals = []
        for slot in range(0 if s else -2, 4):
            step, pos, mode, start, end = lines[2 + s * 4 + slot]
            a, b = int(start), int(end)
            expect = order[slot] if slot >= 0 else ("base", target)[slot + 2]
            require(int(step) == s + 1 and int(pos) == slot and mode == expect, "Wrong replay order")
            require(previous <= a < b, "Overlapping or backwards step intervals")
            previous = b
            intervals.append(dict(mode=mode, slot=slot, start=a / 1e9, end=b / 1e9, seconds=(b - a) / 1e9))
        span = intervals[-1]["end"] - intervals[0]["start"]
        require(-0.001 <= elapsed[s] / 1000 - span <= 0.2, "Replay does not match the outer step timer")
        base, trial = (
            mean(t["seconds"] for t in intervals if t["mode"] == arm and t["slot"] >= 0)
            for arm in ("base", target)
        )
        records.append(dict(step=s + 1, base=base, trial=trial, intervals=intervals))
    return dict(
        steps=records,
        base=sum(r["base"] for r in records),
        trial=sum(r["trial"] for r in records),
        wins=sum(r["trial"] < r["base"] for r in records),
    )


def paired_processes(runs, control="D", modes=PIPELINES):
    """Compare one candidate with the default, using only adjacent pairs in the same block."""
    arms = {r["case"] for r in runs}
    if len(arms) != 2 or control not in arms or not arms <= modes.keys() or len(runs) % 2:
        return None
    candidate = (arms - {control}).pop()
    pairs = []
    for a, b in zip(runs[::2], runs[1::2]):
        if a["case"] == b["case"] or a["block"] != b["block"]:
            return None
        base, trial = (a, b) if a["case"] == control else (b, a)
        pairs.append(
            dict(
                order=a["case"] + b["case"],
                wall=trial["wall"] - base["wall"],
                png=trial["png"] - base["png"],
                setup=trial["setup"] - base["setup"],
                dit=trial["dit"]["seconds"] - base["dit"]["seconds"],
                mcycles=trial["dit"]["mcycles"] - base["dit"]["mcycles"],
            )
        )
    keys = ("wall", "png", "setup", "dit", "mcycles")
    return dict(
        candidate=candidate,
        pairs=pairs,
        mean_delta={k: mean(p[k] for p in pairs) for k in keys},
        median_delta={k: median(p[k] for p in pairs) for k in keys},
        wins={k: sum(p[k] < 0 for p in pairs) for k in keys},
    )


def analyze(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    mode = meta["pipeline_experiment"]
    log = path.read_text()
    require(path.suffix == ".log" and digest(path.with_suffix(".png")) == TOKYO, "Expected exact Tokyo PNG")
    require(
        meta["width"] == 1824
        and meta["height"] == 1216
        and meta["metal_latency_trial"]
        and meta["dit_fused"]
        and meta["dit_wide_down"]
        and not meta["warmup"]
        and meta["dit_profile"] == "off"
        and meta["vae_mps_up_mask"] == 31
        and meta["vae_mid_attention"] == "native"
        and len(meta["dit_step_ms"]) == 8,
        "Unexpected benchmark options",
    )
    require(
        "Validation Enabled" not in log
        and "[ERROR]" not in log
        and all(
            log.count(v) == 1
            for v in (
                "Apple M5 Max",
                "S_keep=62)",
                "Fused DiT enabled",
                "W8A8=INT8 tensor matmul",
                "Native DiT 8 steps total:",
            )
        ),
        "Unexpected fixture or instrumentation",
    )
    check_pipelines(log, mode)
    if mode.startswith("steps-"):
        return dict(mode=mode, **matched_steps(log, mode[6:], meta["dit_step_ms"]))
    require(mode.startswith("sweep"), "Use analyze_dit_sustained.py for fresh processes")
    results = blocks(log, 4 if mode == "sweep-shift" else 0)
    return dict(mode=mode, blocks=results, summary=summarize(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = analyze(args.log)
    if "steps" in result:
        print(
            f"Matched eight steps, base {result['base']:.4f} s, {result['mode']} {result['trial']:.4f} s, "
            f"{result['wins']}/8 wins"
        )
    else:
        print("metric        ref_ms  gap_%     median saving (%) and wins against both controls")
        for key, r in result["summary"].items():
            trials = " ".join(f"{arm} {v['saving_pct']:+.2f}/{v['wins']}" for arm, v in r["trials"].items())
            print(f"{key:12} {r['reference_ms']:7.3f} {r['control_gap_pct']:6.2f}     {trials}")
    if args.json_out:
        write(args.json_out, result)
