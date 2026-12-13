"""Check Metal pipeline descriptors and summarize matched DiT replays on Tokyo."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from bench_dit_sustained import COMBOS, GRAPHS, KEYS, PIPELINES, STORES, STRIDES, TILES, TOKENS, TOKYO, digest, write

MODES = tuple(PIPELINES.values())
ARMS = (*MODES, "repeat")
STORE_ARMS = (*STORES.values(), "repeat")
STRIDE_ARMS = (*STRIDES.values(), "repeat")
KEY_ARMS = (*KEYS.values(), "repeat")
COMBO_ARMS = (*COMBOS.values(), "repeat")
TOKEN_ARMS = (*TOKENS.values(), "repeat")
GRAPH_ARMS = (*GRAPHS.values(), "repeat")
TILE_ARMS = (*TILES.values(), "repeat")
COMBO_FAMILIES = (COMBO_ARMS, TOKEN_ARMS, GRAPH_ARMS, TILE_ARMS)
TRIPLET = ("base", "combined", "full4")
TOKEN_TRIPLET = ("base", "resid4", "stores4")
GRAPH_TRIPLET = ("base", "head1", "head4")
TILE_TRIPLET = ("base", "panel8", "mortonM")
CONTROL_TRIPLET = ("base", "head1", "repeat")
TRIPLETS = {
    "triplets": TRIPLET, "token-triplets": TOKEN_TRIPLET, "layout-triplets": GRAPH_TRIPLET,
    "layout-controls": CONTROL_TRIPLET,
    "tile-triplets": TILE_TRIPLET,
}
KERNELS = ("qkv_local_grouped", "project_int8", "gate_paired_grouped", "project_int8_wide_down")
PROJECTIONS = ("qkv", "out", "gate", "down")
METRICS = (*PROJECTIONS, "projections", "sdpa", "wall")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def library_ms(log, expected):
    """Check the path that actually loaded, including source fallback."""
    lines = re.findall(
        r"^\[Metal\] Kernel library=(\w+), library and initial pipeline ([\d.]+) ms$", log, re.M
    )
    require(len(lines) == log.count("Kernel library=") == 1 and lines[0][0] == expected,
            f"Expected one {expected} library")
    value = float(lines[0][1])
    require(math.isfinite(value) and value > 0, "Invalid Metal setup time")
    return value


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


def check_keys(log, target, sweep, steps):
    # Tokyo has 8664 image and 62 text tokens. Each sampled block also
    # executes an ordinary reference pass as part of the eight forwards.
    marker = "[keys] prefix_qkv=32 prefix_gate=31 logical=8726"
    for name, pitch in zip(KEYS.values(), (8726, 8726, 8736, 8768, 8832)):
        if sweep:
            count = 32 * 8 + 2 * 32 * 4 if name == "base" else 32 * 4
        elif steps:
            count = 17 * 32 if name in ("base", target) else 0
        else:
            count = 8 * 32 if name == target else 0
        marker += f" {name}={pitch}/{count}"
    require(log.splitlines().count(marker) == log.count("[keys]") == 1, "Invalid SDPA pitches or dispatches")


def check_combo(log, mode, target, arms, sweep):
    # Each reference forward has 32 image attention calls. Block replays
    # add four passes per arm on 32 samples, including a duplicate base.
    def count(*modes):
        if sweep:
            return len(modes) * 4 * 32 + (8 * 32 + 4 * 32 if "base" in modes else 0)
        if mode in TRIPLETS:
            # Three warm-ups and 72 timed passes. Each arm gets 25 forwards.
            return sum(m in TRIPLETS[mode] for m in modes) * 25 * 32
        return int(target in modes) * 8 * 32

    if arms == TILE_ARMS:
        pairs = {arm: count(arm) for arm in arms[:-1]}
        marker = "[tiles] " + " ".join(f"{name}={n}" for name, n in pairs.items())
        require(log.splitlines().count(marker) == log.count("[tiles]") == 1, "Invalid MLP tile coverage")
        token, heads = sum(pairs.values()), 0
        out = token
        gate = down = pairs["base"]
    elif arms == GRAPH_ARMS:
        token = count("base", "tokenall")
        if mode == "layout-controls":
            token += count("repeat")
        one, four = count("head1"), count("head4", "headall")
        heads = one + four
        out = down = token + heads
        gate = count("tokenall", "headall")
        marker = f"[layout] token1={token} head1={one} head4={four}"
        require(log.splitlines().count(marker) == log.count("[layout]") == 1, "Invalid SDPA graph counts")
    elif arms == TOKEN_ARMS:
        token, heads = count(*TOKENS.values()), 0
        out, gate, down = count("out4", "resid4", "stores4"), count("stores4"), count("down4", "resid4", "stores4")
    else:
        token, heads = count("base", "down4"), count("heads", "combined", "full4")
        out = gate = count("full4")
        down = count("down4", "combined", "full4")
    marker = (
        f"[combo] prefix_qkv=32 prefix_gate=31 token={token} heads={heads} rotate_out={token} "
        f"rotate_heads={heads} out_v4={out} guvec4={gate} down_v4={down}"
    )
    require(log.splitlines().count(marker) == log.count("[combo]") == 1, "Invalid fused SDPA or store coverage")


def check_pipelines(log, mode, stores=False, stride=False, keys=False, combo=False):
    require(sum((stores, stride, keys, combo)) <= 1, "Conflicting pipeline experiments")
    raw = mode
    if combo:
        if mode.startswith("layout-"):
            arms, raw = GRAPH_ARMS, mode.removeprefix("layout-")
        elif mode.startswith("tile-"):
            arms, raw = TILE_ARMS, mode.removeprefix("tile-")
        elif mode.startswith("token-"):
            arms, raw = TOKEN_ARMS, mode.removeprefix("token-")
        else:
            arms = COMBO_ARMS
    elif keys:
        arms = KEY_ARMS
    elif stride:
        arms = STRIDE_ARMS
    else:
        arms = STORE_ARMS if stores else ARMS
    if arms != TILE_ARMS:
        require("[tiles]" not in log, "Unexpected MLP tile instrumentation")
    if arms != GRAPH_ARMS:
        require("[layout]" not in log, "Unexpected SDPA graph counts")
    sweep = raw in ("sweep", "sweep-shift")
    steps = raw.startswith("steps-")
    target = raw.removeprefix("steps-")
    triplets = combo and mode in TRIPLETS
    modes = arms[:-1]
    require(sweep or triplets or (not (combo and steps) and target in modes[int(steps) :]), "Unknown pipeline mode")
    if combo:
        check_combo(log, mode, target, arms, sweep)
    else:
        require("[combo]" not in log, "Unexpected fused layout instrumentation")
    if stores:
        check_stores(log, target, sweep, steps)
    else:
        require("[stores]" not in log, "Unexpected MLP store instrumentation")
    if stride:
        check_stride(log, target, sweep, steps)
    else:
        require("[stride]" not in log, "Unexpected weight stride instrumentation")
    if keys:
        check_keys(log, target, sweep, steps)
    else:
        require("[keys]" not in log, "Unexpected SDPA key instrumentation")
    expected = modes
    if not (sweep or stores or stride or keys or combo):
        expected = ("base", target) if target != "base" else ("base",)
    lines = re.findall(r"^\[pipeline-state\] (.+)$", log, re.M)
    require(len(lines) == log.count("[pipeline-state]") == len(expected) * 4, "Incomplete pipeline states")
    for i, line in enumerate(lines):
        name, kernel = expected[i // 4], KERNELS[i % 4]
        if arms == TILE_ARMS:
            gate, down = ("guvec4", "down_v4") if name == "base" else (f"gate_{name}", f"down_{name}")
            kernel = ("qkv_local_grouped", "out_v4", gate, down)[i % 4]
        elif arms == GRAPH_ARMS:
            gate = "guvec4" if name in ("tokenall", "headall") else "gate_paired_grouped"
            kernel = ("qkv_local_grouped", "out_v4", gate, "down_v4")[i % 4]
        elif name in ("full4", "out4", "resid4", "stores4") and i % 4 == 1:
            kernel = "out_v4"
        if name in ("gate4", "both4", "full4", "stores4") and i % 4 == 2:
            kernel = "guvec4"
        if name in ("down4", "both4", "down1", "combined", "full4", "resid4", "stores4") and i % 4 == 3:
            kernel = "tgwide" if name == "down1" else "down_v4"
        if name == "view" and i % 4 in (0, 2):
            kernel = "qkv_view" if i % 4 == 0 else "gate_view"
        if name in ("qkvpad", "bothpad") and i % 4 == 0:
            kernel = "qkv_pad"
        if name in ("gatepad", "bothpad") and i % 4 == 2:
            kernel = "gate_pad"
        if name in ("keys32", "keys64", "keys128") and i % 4 == 0:
            kernel = f"qkv_{name}"
        maximum = 128 if name in ("cap", "all") else 1024
        shape = "128x1x1" if name in ("fixed", "all") else "0x0x0"
        memory = 16384 if i % 4 == 1 else 32768
        require(
            line == f"mode={name} kernel={kernel} simd=32 max={maximum} required={shape} bytes={memory}",
            f"Unexpected M5 Max pipeline state for {name} {kernel}",
        )
    fwd = 75 if triplets else 34 if steps else 8
    samples = 32 if sweep else 0
    n = 128 * fwd + 4 * samples * 4 * (len(modes) + 1)
    marker = f"[pipeline] mode={mode} forwards={fwd} samples={samples} projections={n}"
    require(log.splitlines().count(marker) == 1 and log.count("[pipeline]") == 1, "Invalid projection coverage")
    require(
        log.count("[pipeline-block]") == samples * 4 * (len(modes) + 1)
        and log.count("[pipeline-step]") == (fwd if steps or triplets else 0),
        "Unexpected diagnostic records",
    )
    return arms


def blocks(log, shift, arms=ARMS):
    lines = re.findall(r"^\[pipeline-block\] (.+)$", log, re.M)
    n = len(arms)
    fields_expected = (*PROJECTIONS, "sdpa", "wall")
    if arms in COMBO_FAMILIES:
        fields_expected += ("rotate",)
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
                    len(fields) == len(fields_expected)
                    and tuple(row) == fields_expected
                    and all(math.isfinite(v) and v > 0 for v in row.values()),
                    "Invalid timing",
                )
                row["projections"] = sum(row[k] for k in PROJECTIONS)
                if arms in COMBO_FAMILIES:
                    row["attention"] = row["sdpa"] + row["rotate"] + row["out"]
                    row["mlp"] = row["gate"] + row["down"]
                if arms == GRAPH_ARMS:
                    # Include the layout-specific input path to H256 in
                    # each sample before taking the four-run median.
                    row["sdpa_rotate"] = row["sdpa"] + row["rotate"]
                subtotal = row["projections"] + row["sdpa"] + row.get("rotate", 0)
                require(subtotal <= row["wall"] + 0.01, "Stage times exceed block time")
                measurements[arm].append(row)
        times = {
            k: {metric: median(row[metric] for row in group) for metric in group[0]}
            for k, group in measurements.items()
        }
        output.append(dict(step=step + 1, block=block, ms=times))
    return output


def summarize(rows, arms=ARMS):
    summary = {}
    metrics = METRICS
    if arms in COMBO_FAMILIES:
        metrics += ("rotate", "attention", "mlp")
    if arms == GRAPH_ARMS:
        metrics += ("sdpa_rotate",)
    for metric in metrics:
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
    # In the three-way diagnostic, read the expected order as rotations
    # of a fixed list, independently of the native slot arithmetic.
    triple = target in TRIPLETS
    arms = TRIPLETS.get(target, ("base", target))
    width = 9 if triple else 4
    warm = len(arms)
    lines = re.findall(
        r"^\[pipeline-step\] step=(\d+) slot=(-?\d+) mode=(\w+) start=(\d+) end=(\d+)$", log, re.M
    )
    require(len(lines) == warm + 8 * width and len(elapsed) == 8, "Incomplete matched replay")
    previous = 0
    records = []
    for s in range(8):
        if triple:
            order = []
            for first in range(s, s + 3):
                start_at = first % 3
                rotated = arms[start_at:] + arms[:start_at]
                order.extend(rotated[0:1] + rotated[:0:-1] if s % 2 else rotated)
        else:
            order = ("base", target, target, "base") if s % 2 == 0 else (target, "base", "base", target)
        intervals = []
        for slot in range(0 if s else -warm, width):
            step, pos, mode, start, end = lines[warm + s * width + slot]
            a, b = int(start), int(end)
            expect = order[slot] if slot >= 0 else arms[slot]
            require(int(step) == s + 1 and int(pos) == slot and mode == expect, "Wrong replay order")
            require(previous <= a < b, "Overlapping or backwards step intervals")
            previous = b
            intervals.append(dict(mode=mode, slot=slot, start=a / 1e9, end=b / 1e9, seconds=(b - a) / 1e9))
        span = intervals[-1]["end"] - intervals[0]["start"]
        require(-0.001 <= elapsed[s] / 1000 - span <= 0.2, "Replay does not match the outer step timer")
        times = {
            arm: mean(t["seconds"] for t in intervals if t["mode"] == arm and t["slot"] >= 0)
            for arm in arms
        }
        if triple:
            records.append(dict(step=s + 1, **times, intervals=intervals))
        else:
            records.append(dict(step=s + 1, base=times["base"], trial=times[target], intervals=intervals))
    if triple:
        return dict(
            steps=records,
            totals={arm: sum(r[arm] for r in records) for arm in arms},
            wins={arm: sum(r[arm] < r["base"] for r in records) for arm in arms[1:]},
        )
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


def compare_block_modes(results, control, modes, metrics):
    """Compare block medians against a single arm with the same specialization."""
    out = {}
    for mode in modes:
        out[mode] = {}
        for metric in metrics:
            pairs = [(r["ms"][control][metric], r["ms"][mode][metric]) for r in results]
            out[mode][metric] = dict(
                saving_pct=median(100 * (a - b) / a for a, b in pairs), wins=sum(b < a for a, b in pairs)
            )
    return out


def keys_vs_mask(results):
    """Hold the additive mask path fixed while changing the K/V alignment."""
    return compare_block_modes(results, "mask", ("keys32", "keys64", "keys128"), ("sdpa", "qkv", "wall"))


def tiles_vs_panel(results):
    """Hold the fixed panel height constant to isolate the effect of traversal."""
    return compare_block_modes(results, "panel8", ("row8", "mortonN", "mortonM"), ("gate", "down", "mlp", "wall"))


def analyze(path, stores=False, stride=False, keys=False, combo=False, metallib=False):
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
    if stores or stride or keys or combo:
        require(
            meta["backend"] == "metal" and not meta["dit_mlp_row_quant"]
            and meta["fa_variant"] == meta["fa_i4_mode"] == meta["i4_mask"] == 0
            and abs(sum(meta["dit_step_ms"]) / 1000 - meta["dit_total_s"]) < 0.01
            and "sigmas=9 (steps=8) noise=554496" in log,
            "Expected eight W8A8 image steps with the default quantizer",
        )
    if metallib:
        require(combo, "The precompiled replay requires --combo")
    if combo:
        library_ms(log, "metallib" if metallib else "source")
    arms = check_pipelines(log, mode, stores, stride, keys, combo)
    if mode in TRIPLETS:
        return dict(mode=mode, **matched_steps(log, mode, meta["dit_step_ms"]))
    if mode.startswith("steps-"):
        return dict(mode=mode, **matched_steps(log, mode[6:], meta["dit_step_ms"]))
    require(mode.endswith(("sweep", "sweep-shift")), "Use analyze_dit_sustained.py for fresh processes")
    results = blocks(log, 4 if mode.endswith("sweep-shift") else 0, arms)
    report = dict(mode=mode, blocks=results, summary=summarize(results, arms))
    if arms == TILE_ARMS:
        report["tiles_vs_panel"] = tiles_vs_panel(results)
    if keys:
        report["keys_vs_mask"] = keys_vs_mask(results)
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
    family.add_argument("--combo", action="store_true", help="Check fused SDPA layouts and INT8 stores")
    family.add_argument("--keys", action="store_true", help="Check bench_dit_keys layouts and graph counts")
    family.add_argument("--stride", action="store_true", help="Check bench_dit_stride kernels and prefix coverage")
    family.add_argument("--stores", action="store_true", help="Check bench_dit_stores kernels and prefix coverage")
    parser.add_argument("--metallib", action="store_true", help="Require the precompiled combo library")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = analyze(args.log, args.stores, args.stride, args.keys, args.combo, args.metallib)
    if result["mode"] in TRIPLETS:
        for arm, seconds in result["totals"].items():
            wins = "" if arm == "base" else f", {result['wins'][arm]}/8 wins over base"
            print(f"{arm} {seconds:.4f} s{wins}")
    elif "steps" in result:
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
        for name, metrics in result.get("keys_vs_mask", {}).items():
            row = metrics["sdpa"]
            print(f"{name} vs mask SDPA {row['saving_pct']:+.2f}%, {row['wins']}/32 wins")
        for name, metrics in result.get("tiles_vs_panel", {}).items():
            row = metrics["mlp"]
            print(f"{name} vs panel8 MLP {row['saving_pct']:+.2f}%, {row['wins']}/32 wins")
        if width := result.get("down4_vs_down1"):
            print(f"down4 vs down1: median saving {width['saving_pct']:+.2f}%, {width['wins']}/32 wins")
    if args.json_out:
        write(args.json_out, result)
