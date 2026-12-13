"""Verify exact zero coverage and controlled MLP down replays for experiment 41."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

from analyze_dit_delta import BLOCKS, INPUTS, SHAPES
from analyze_dit_pipeline import library_ms, require
from analyze_dit_sustained import analyze as sustained
from bench_dit_sustained import digest, write

ROWS = 8664
WIDTH = 4096
GROUPS = (1, 16, 128, 512)
COLUMNS = ("macs", "x_codes", "w_codes", "x", "w", "scalar", *(f"k{g}" for g in GROUPS))
PATTERNS = (0, 1, 7, 63, 4095, 0x3ffff, 0x1fffff, 0x555555, 0x777777, 0x7f7f7f, 0xffffff)
ORDERS = ("_gg_", "g__g")


def scan(lines):
    records = iter(line for line in lines if line.startswith("[zero-"))
    weights = {}
    totals = {name: dict.fromkeys(COLUMNS, 0) for name in SHAPES}
    for step in range(1, 9):
        for block in range(32):
            for name, (depth, width) in SHAPES.items():
                match = re.fullmatch(
                    rf"\[zero-scan\] step={step} block={block} name={name} x=(\d+) w=(\d+) "
                    r"scalar=(\d+) k1=(\d+) k16=(\d+) k128=(\d+) k512=(\d+)", next(records, "")
                )
                require(match, "Incomplete or misordered zero scan")
                x, w, scalar, *tiled = map(int, match.groups())
                n, k = WIDTH * width, WIDTH * depth
                macs = ROWS * n * k
                require(w == weights.setdefault((block, name), w), "Weight count changed between steps")
                require(max(x * n, w * ROWS) <= scalar <= min(macs, x * n + w * ROWS),
                        "Impossible number of zero products")
                # gcd(64, 24) = 8 for full tiles and the last partial tile.
                bn = 64 if name == "attention_out" else 128
                previous = scalar
                for g, skipped in zip(GROUPS, tiled):
                    require(skipped <= previous and skipped % (8 * bn * g) == 0, "Impossible tile count")
                    previous = skipped
                for key, count in zip(COLUMNS, (macs, ROWS * k, n * k, x, w, scalar, *tiled)):
                    totals[name][key] += count
    require(next(records, None) is None, "Extra scan data")
    totals["all"] = {key: sum(t[key] for t in totals.values()) for key in COLUMNS}
    return totals


def replay(lines):
    records = iter(line for line in lines if line.startswith("[zero-"))
    result = []
    for block in BLOCKS:
        natural = 0
        orders = ("BA", "AB", "AB", "BA") if block == 16 else ("AB", "BA", "BA", "AB")
        for clear in PATTERNS:
            samples = []
            skipped = set()
            for order in orders:
                match = re.fullmatch(
                    rf"\[zero-pair\] block={block} clear={clear:06x} order={order} "
                    rf"dense=([\d.]+) skip=([\d.]+) macs=(\d+) bf16={ROWS * WIDTH}", next(records, "")
                )
                require(match, "Incomplete or misordered zero replay")
                dense, skip, macs = match.groups()
                times = dict(dense=float(dense), skip=float(skip))
                require(all(math.isfinite(t) and t > 0 for t in times.values()), "Invalid replay time")
                skipped.add(int(macs))
                samples.append(times)
            count = skipped.pop()
            unit = ROWS * WIDTH * 512
            if clear == 0:
                natural = count
            forced = clear.bit_count() * unit
            require(not skipped and max(natural, forced) <= count <= min(natural + forced, 24 * unit)
                    and count % (8 * 128 * 512) == 0, "Unexpected replay mask coverage")
            times = {key: median(t[key] for t in samples) for key in ("dense", "skip")}
            result.append(dict(block=block, clear=f"{clear:06x}", macs=count, median_ms=times,
                               change_pct=100 * (times["skip"] / times["dense"] - 1), samples_ms=samples))
    require(next(records, None) is None, "Extra replay data")
    return result


def analyze(path, fixture):
    tokens, sha = INPUTS[fixture]
    meta = json.loads(path.with_suffix(".json").read_text())
    mode = meta["zero_experiment"]
    require(mode in ("scan", "replay"), "Expected a scan or replay")
    settings = dict(backend="metal", width=1824, height=1216, warmup=False, metal_latency_trial=True,
                    dit_fused=True, dit_wide_down=True, dit_mlp_row_quant=False, i4_mask=0, fa_variant=0,
                    fa_i4_mode=0, dit_profile="off", vae_mps_up_mask=31, vae_mid_attention="native")
    require(all(meta[k] == v for k, v in settings.items()) and len(meta["dit_step_ms"]) == 8,
            "Unexpected zero configuration")
    log = path.read_text()
    library_ms(log, "metallib")
    require(all(log.count(s) == 1 for s in ("Apple M5 Max", "W8A8=INT8 tensor matmul", f"S_keep={tokens})",
                                            "Native DiT 8 steps total", "[zero]"))
            and f"[zero] mode={mode} visits=1024 down=0 macs=0" in log.splitlines()
            and "Validation Enabled" not in log and "[ERROR]" not in log, "Unexpected zero log")
    require(digest(path.with_suffix(".png")) == sha, "Reference PNG mismatch")
    return dict(fixture=fixture, png=sha, **{mode: (scan if mode == "scan" else replay)(log.splitlines())})


def launches(root, expected):
    binaries, pairs = set(), []
    for order in ORDERS:
        folder = root / order
        info = json.loads((folder / "runs.json").read_text())
        require(info["order"] == order and info["blocks"] == 1 and info["interval"] == 500,
                "Unexpected launch order or sampling interval")
        binaries.add(info["binaries"]["bench_dit_zero"])
        runs = sustained(folder)["runs"]
        for a, b in zip(runs[::2], runs[1::2]):
            pair = {}
            for r in (a, b):
                if r["case"] == "g":
                    log = (folder / (r["name"] + ".log")).read_text()
                    require(f"[zero] mode=skip visits=1024 down=256 macs={expected}" in log.splitlines(),
                            "Live masks disagree with scan")
                pair[r["case"]] = dict(png=r["png"], exit=r["process"]["seconds"],
                                       dit=r["dit"]["seconds"], mcycles=r["dit"]["mcycles"])
            pairs.append(pair)
    require(len(binaries) == 1, "Changed zero binary between groups")
    means, changes = {}, {}
    for case in "_g":
        means[case] = {k: mean(p[case][k] for p in pairs) for k in pairs[0][case]}
    for key in means["_"]:
        diffs = [p["g"][key] - p["_"][key] for p in pairs]
        changes[key] = dict(mean=mean(diffs), median=median(diffs), wins=sum(d < 0 for d in diffs))
    return dict(binary=binaries.pop(), means=means, changes=changes, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=INPUTS)
    parser.add_argument("path", type=Path, help="Log with sibling JSON and PNG files")
    parser.add_argument("--fresh", type=Path, help="Compare both launch groups against the Tokyo scan")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = analyze(args.path, args.fixture)
    if args.fresh:
        if args.fixture != "tokyo" or "scan" not in result:
            parser.error("--fresh requires the Tokyo scan")
        result["launches"] = launches(args.fresh, result["scan"]["mlp_down"]["k512"])
        print("Mean seconds through PNG", {k: v["png"] for k, v in result["launches"]["means"].items()})
    if "scan" in result:
        print("projection MACs zero_products_pct k1 k16 k128 k512")
        for name, row in result["scan"].items():
            print(name, row["macs"], round(100 * row["scalar"] / row["macs"], 5),
                  *(row[f"k{g}"] for g in GROUPS))
    else:
        print("block cleared_mask dense_ms skip_ms change_pct")
        for row in result["replay"]:
            print(row["block"], row["clear"], *(f"{t:.4f}" for t in row["median_ms"].values()),
                  round(row["change_pct"], 2))
    if args.json_out:
        write(args.json_out, result)
