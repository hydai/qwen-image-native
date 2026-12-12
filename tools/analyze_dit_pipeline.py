"""Check Metal pipeline descriptors and summarize matched DiT replays on Tokyo."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from bench_dit_sustained import PIPELINES, STORES, STRIDES, TOKYO, digest, write

MODES = tuple(PIPELINES.values())
ARMS = (*MODES, "repeat")
STORE_ARMS = (*STORES.values(), "repeat")
STRIDE_ARMS = (*STRIDES.values(), "repeat")
KERNELS = ("qkv_local_grouped", "project_int8", "gate_paired_grouped", "project_int8_wide_down")
PROJECTIONS = ("qkv", "out", "gate", "down")
METRICS = (*PROJECTIONS, "projections", "sdpa", "wall")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_stores(log, target, sweep, steps):
    # A sweep visits each candidate four times on 32 blocks. A paired
    # trajectory runs 16 candidate passes plus one candidate warm-up.
    def count(*modes):
        if sweep:
            return len(modes) * 4 * 32
        return int(target in modes) * (17 if steps else 8) * 32

    gate = count("gate4", "both4")
    down = count("down4", "both4")
    scalar = count("down1")
    marker = f"[stores] prefix_qkv=32 prefix_gate=31 guvec4={gate} down_v4={down} tgwide={scalar}"
    require(log.splitlines().count(marker) == log.count("[stores]") == 1, "Invalid MLP stores or fused prefix")


def check_stride(log, target, sweep, steps):
    # The cached prefix is dense for sweeps and paired trajectories. Single
    # launches use just one layout, including the last prefix-only QKV.
    def count(arm, prefix):
        if sweep:
            return 2 * 32 * 4
        if target not in (arm, "bothpad"):
            return 0
        return 17 * 32 if steps else 8 * 32 + prefix

    qkv, gate = count("qkvpad", 32), count("gatepad", 31)
    marker = f"[stride] prefix_qkv=32 prefix_gate=31 qkv_pad={qkv} gate_pad={gate}"
    require(log.splitlines().count(marker) == log.count("[stride]") == 1, "Invalid weight stride coverage")


def check_pipelines(log, mode, stores=False, stride=False):
    sweep = mode in ("sweep", "sweep-shift")
    steps = mode.startswith("steps-")
    target = mode.removeprefix("steps-")
    require(not (stride and stores), "Conflicting projection experiments")
    modes = STRIDE_ARMS[:-1] if stride else STORE_ARMS[:-1] if stores else MODES
    require(sweep or target in modes[int(steps) :], "Unknown pipeline mode")
    if stores:
        check_stores(log, target, sweep, steps)
    else:
        require("[stores]" not in log, "Unexpected MLP store instrumentation")
    if stride:
        check_stride(log, target, sweep, steps)
    else:
        require("[stride]" not in log, "Unexpected weight stride instrumentation")
    expected = modes if sweep or stores or stride else ("base", target) if target != "base" else ("base",)
    lines = re.findall(r"^\[pipeline-state\] (.+)$", log, re.M)
    require(len(lines) == log.count("[pipeline-state]") == len(expected) * 4, "Incomplete pipeline states")
    for i, line in enumerate(lines):
        name, kernel = expected[i // 4], KERNELS[i % 4]
        if name in ("gate4", "both4") and i % 4 == 2:
            kernel = "guvec4"
        if name in ("down4", "both4", "down1") and i % 4 == 3:
            kernel = "tgwide" if name == "down1" else "down_v4"
        if name == "view" and i % 4 in (0, 2):
            kernel = "qkv_view" if i % 4 == 0 else "gate_view"
        if name in ("qkvpad", "bothpad") and i % 4 == 0:
            kernel = "qkv_pad"
        if name in ("gatepad", "bothpad") and i % 4 == 2:
            kernel = "gate_pad"
        maximum = 128 if name in ("cap", "all") else 1024
        shape = "128x1x1" if name in ("fixed", "all") else "0x0x0"
        memory = 16384 if i % 4 == 1 else 32768
        require(
            line == f"mode={name} kernel={kernel} simd=32 max={maximum} required={shape} bytes={memory}",
            f"Unexpected M5 Max pipeline state for {name} {kernel}",
        )
    fwd, samples = 34 if steps else 8, 32 if sweep else 0
    n = 128 * fwd + 4 * samples * 4 * (len(modes) + 1)
    marker = f"[pipeline] mode={mode} forwards={fwd} samples={samples} projections={n}"
    require(log.splitlines().count(marker) == 1 and log.count("[pipeline]") == 1, "Invalid projection coverage")
    require(
        log.count("[pipeline-block]") == samples * 4 * (len(modes) + 1)
        and log.count("[pipeline-step]") == (34 if steps else 0),
        "Unexpected diagnostic records",
    )


def blocks(log, shift, arms=ARMS):
    lines = re.findall(r"^\[pipeline-block\] (.+)$", log, re.M)
    n = len(arms)
    require(len(lines) == 32 * 4 * n, "Missing block records")
    output = []
    for sample in range(32):
        step = sample // 4
        block = (step + shift) % 8 + 8 * (sample % 4)
        measurements = {k: [] for k in arms}
        for r in range(4):
            for slot in range(n):
                idx = (sample + (r // 2) * (n // 2) + (n - 1 - slot if r % 2 else slot)) % n
                arm = arms[idx]
                line = lines[(sample * 4 + r) * n + slot]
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


def summarize(rows, arms=ARMS):
    summary = {}
    for metric in METRICS:
        data = {arm: [r["ms"][arm][metric] for r in rows] for arm in arms}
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
                for arm in arms[1:-1]
            },
        )
    return summary


def down_width(rows):
    """Compare the two specialized down kernels without changing gate/up or tile shape."""
    pairs = [(r["ms"]["down1"]["down"], r["ms"]["down4"]["down"]) for r in rows]
    return dict(
        saving_pct=median(100 * (one - four) / one for one, four in pairs),
        wins=sum(four < one for one, four in pairs),
    )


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


def analyze(path, stores=False, stride=False):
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
    if stores or stride:
        require(
            meta["backend"] == "metal" and not meta["dit_mlp_row_quant"]
            and meta["fa_variant"] == meta["fa_i4_mode"] == meta["i4_mask"] == 0
            and abs(sum(meta["dit_step_ms"]) / 1000 - meta["dit_total_s"]) < 0.01
            and "sigmas=9 (steps=8) noise=554496" in log,
            "Expected eight W8A8 image steps with the default quantizer",
        )
    check_pipelines(log, mode, stores, stride)
    if mode.startswith("steps-"):
        return dict(mode=mode, **matched_steps(log, mode[6:], meta["dit_step_ms"]))
    require(mode.startswith("sweep"), "Use analyze_dit_sustained.py for fresh processes")
    arms = STRIDE_ARMS if stride else STORE_ARMS if stores else ARMS
    results = blocks(log, 4 if mode == "sweep-shift" else 0, arms)
    report = dict(mode=mode, blocks=results, summary=summarize(results, arms))
    if stores:
        report["down4_vs_down1"] = down_width(results)
    if stride:
        # Both use an explicit K slice, so this comparison isolates the pitch.
        report["padding_vs_view"] = {}
        for metric in ("qkv", "gate", "projections", "wall"):
            pairs = [(r["ms"]["view"][metric], r["ms"]["bothpad"][metric]) for r in results]
            report["padding_vs_view"][metric] = dict(
                saving_pct=median(100 * (v - p) / v for v, p in pairs), wins=sum(p < v for v, p in pairs)
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--stride", action="store_true", help="Check bench_dit_stride kernels and prefix coverage")
    family.add_argument("--stores", action="store_true", help="Check bench_dit_stores kernels and prefix coverage")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = analyze(args.log, args.stores, args.stride)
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
        for metric, row in result.get("padding_vs_view", {}).items():
            print(f"bothpad vs view {metric} {row['saving_pct']:+.2f}%, {row['wins']}/32 wins")
        if width := result.get("down4_vs_down1"):
            print(f"down4 vs down1: median saving {width['saving_pct']:+.2f}%, {width['wins']}/32 wins")
    if args.json_out:
        write(args.json_out, result)
