"""Check matched Strassen gate replays. Use analyze_dit_sustained for fresh launches."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze_dit_delta import INPUTS
from analyze_dit_pipeline import library_ms, require
from analyze_dit_sustained import analyze as sustained
from bench_dit_sustained import digest, write

PAIR = ("fused", "strassen")
STAGES = ("dense", "prepare", "seven", "fix_x", "fix_w", "gate", "partial")
LOCAL = ("fused", "planes", "local32", "local64")
ROUNDS = ("0132", "1203", "2310", "3021")
CASES = "EZxy"
ORDERS = tuple("".join(CASES[int(i)] for i in row) for row in ROUNDS)


def summarize(lines, local=False):
    tags = ("[carry]", "[pair]", "[stage]", "[local-")
    rows = iter(line.split() for line in lines if line.startswith(tags))

    def fields(tag, block, names):
        parts = next(rows, [])
        require(parts[:2] == [f"[{tag}]", f"block={block}"], "Missing or reordered replay")
        values = dict(x.split("=") for x in parts[2:])
        require(len(parts) == len(names) + 2 and set(values) == set(names), "Unexpected replay fields")
        return values

    def timings(values, names, suffix="_ms"):
        result = {name: float(values[name + suffix]) for name in names}
        require(all(math.isfinite(t) and t > 0 for t in result.values()), "Bad replay timing")
        return result

    blocks = []
    for block in (0, 16, 31):
        if local:
            check = fields("local-check", block, ("tiles", "int32", "bf16"))
            require(check == dict(tiles="32,64", int32=str(8664 * 24576), bf16=str(8664 * 12288)),
                    "Incomplete local gate checks")
            low, exact = [], []
            for i in range(3):
                row = fields("local-low", block, ("round", *LOCAL[1:]))
                require(row["round"] == str(i), "Bad low-byte rotation")
                low.append(timings(row, LOCAL[1:], ""))
            for order in ROUNDS:
                row = fields("local-gate", block, ("order", *LOCAL))
                require(row["order"] == order, "Bad local gate order")
                exact.append(timings(row, LOCAL, ""))
            times = {k: median(s[k] for s in exact) for k in LOCAL}
            times.update({"low_" + k: median(s[k] for s in low) for k in LOCAL[1:]})
            blocks.append(dict(block=block, median_ms=times, samples_ms=exact, low_ms=low))
            continue
        carry = {}
        for side, height in (("x", 4332), ("w", 12288)):
            row = fields("carry", block, ("side", "count", "codes", "max"))
            total, codes, maximum = int(row["count"]), int(row["codes"]), int(row["max"])
            require(
                row["side"] == side and codes == 5 * height * 2048
                and 0 <= maximum <= 2048 and maximum <= total <= 5 * height * maximum,
                "Invalid carry statistics",
            )
            carry[side] = dict(count=total, codes=codes, percent=100 * total / codes, max=maximum)
        samples = []
        for order in ("AB", "BA", "BA", "AB"):
            row = fields("pair", block, ("order", "fused_ms", "strassen_ms", "int32", "bf16"))
            require(
                row["order"] == order and int(row["int32"]) == 8664 * 24576
                and int(row["bf16"]) == 8664 * 12288, "Bad order or incomplete parity check",
            )
            stage = fields("stage", block, [k + "_ms" for k in STAGES])
            samples.append({**timings(row, PAIR), **timings(stage, STAGES)})
        times = {k: median(s[k] for s in samples) for k in PAIR + STAGES}
        blocks.append(dict(block=block, carry=carry, median_ms=times, samples_ms=samples))
    require(next(rows, None) is None, "Extra replay data")
    return blocks


def analyze(path, fixture, local=False):
    mode = "local-replay" if local else "replay"
    tokens, sha = INPUTS[fixture]
    meta = json.loads(path.with_suffix(".json").read_text())
    settings = dict(strassen_experiment=mode, backend="metal", width=1824, height=1216, warmup=False,
                    metal_latency_trial=True, dit_fused=True, dit_wide_down=True, dit_mlp_row_quant=False,
                    i4_mask=0, fa_variant=0, fa_i4_mode=0, dit_profile="off",
                    vae_mps_up_mask=31, vae_mid_attention="native")
    require(all(meta[k] == v for k, v in settings.items()) and len(meta["dit_step_ms"]) == 8,
            "Unexpected replay configuration")
    log = path.read_text()
    library_ms(log, "metallib")
    require(all(log.count(s) == 1 for s in ("Apple M5 Max", "W8A8=INT8 tensor matmul", f"S_keep={tokens})",
                                             "Native DiT 8 steps total", "[strassen]"))
            and f"[strassen] mode={mode} image_gates=256 replaced=3" in log.splitlines()
            and "Validation Enabled" not in log and "[ERROR]" not in log, "Unexpected replay log")
    require(digest(path.with_suffix(".png")) == sha, "Reference PNG mismatch")
    return dict(fixture=fixture, png=sha, blocks=summarize(log.splitlines(), local))


def compare_launches(groups):
    """Compare all four cases in each complete group, across all positions."""
    require(len(groups) == len(ORDERS), "Incomplete launch study")
    values = {k: [] for k in CASES}
    for order, runs in zip(ORDERS, groups):
        require([r["case"] for r in runs] == list(order), "Unexpected launch order")
        for r in runs:
            values[r["case"]].append(dict(png=r["png"], exit=r["process"]["seconds"],
                                          dit=r["dit"]["seconds"], mcycles=r["dit"]["mcycles"]))
    means = {k: {key: mean(r[key] for r in rows) for key in rows[0]} for k, rows in values.items()}
    changes = {}
    for trial, base in ("ZE", "xE", "yE", "xZ", "yZ", "yx"):
        pair = changes[trial + base] = {}
        for key in means[base]:
            diff = [t[key] - b[key] for t, b in zip(values[trial], values[base])]
            pair[key] = dict(mean=mean(diff), median=median(diff), wins=sum(d < 0 for d in diff),
                             change_pct=100 * mean(diff) / means[base][key])
    return dict(orders=ORDERS, means=means, changes=changes)


def analyze_launches(root):
    groups, binaries = [], set()
    for order in ORDERS:
        folder = root / order
        info = json.loads((folder / "runs.json").read_text())
        require(info["order"] == order and info["blocks"] == 1 and info["interval"] == 500,
                "Unexpected order, block count or sample interval")
        binaries.add(info["binaries"]["bench_dit_strassen"])
        groups.append(sustained(folder)["runs"])
    require(len(binaries) == 1, "Changed Strassen binary across launch groups")
    return dict(binary=binaries.pop(), **compare_launches(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=[*INPUTS, "launches"])
    parser.add_argument("path", type=Path, help="Replay log or parent of the four fresh launch directories")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--local", action="store_true", help="Check the local-replay tile comparison")
    args = parser.parse_args()
    if args.fixture == "launches":
        if args.local:
            parser.error("--local applies to replay logs only")
        result = analyze_launches(args.path)
        print("case mean_png_s mean_exit_s mean_dit_s mean_dit_mcycles")
        for case, times in result["means"].items():
            print(case, *(f"{v:.3f}" for v in times.values()))
    else:
        result = analyze(args.path, args.fixture, args.local)
        print("Median ms per block. Timings without carry repair discard their outputs.")
        print("block", *result["blocks"][0]["median_ms"])
        for block in result["blocks"]:
            print(block["block"], *(f"{v:.4f}" for v in block["median_ms"].values()))
    if args.json_out:
        write(args.json_out, result)
