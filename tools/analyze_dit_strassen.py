"""Check matched Strassen gate replays. Use analyze_dit_sustained for fresh launches."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from analyze_dit_delta import INPUTS
from analyze_dit_pipeline import library_ms, require
from bench_dit_sustained import digest, write

PAIR = ("fused", "strassen")
STAGES = ("dense", "prepare", "seven", "fix_x", "fix_w", "gate", "partial")


def summarize(lines):
    rows = iter(line.split() for line in lines if line.startswith(("[carry]", "[pair]", "[stage]")))

    def fields(tag, block, names):
        parts = next(rows, [])
        require(parts[:2] == [f"[{tag}]", f"block={block}"], "Missing or reordered replay")
        values = dict(x.split("=") for x in parts[2:])
        require(len(parts) == len(names) + 2 and set(values) == set(names), "Unexpected replay fields")
        return values

    def timings(values, names):
        result = {name: float(values[name + "_ms"]) for name in names}
        require(all(math.isfinite(t) and t > 0 for t in result.values()), "Bad replay timing")
        return result

    blocks = []
    for block in (0, 16, 31):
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


def analyze(path, fixture):
    tokens, sha = INPUTS[fixture]
    meta = json.loads(path.with_suffix(".json").read_text())
    settings = dict(strassen_experiment="replay", backend="metal", width=1824, height=1216, warmup=False,
                    metal_latency_trial=True, dit_fused=True, dit_wide_down=True, dit_mlp_row_quant=False,
                    i4_mask=0, fa_variant=0, fa_i4_mode=0, dit_profile="off",
                    vae_mps_up_mask=31, vae_mid_attention="native")
    require(all(meta[k] == v for k, v in settings.items()) and len(meta["dit_step_ms"]) == 8,
            "Unexpected replay configuration")
    log = path.read_text()
    library_ms(log, "metallib")
    require(all(log.count(s) == 1 for s in ("Apple M5 Max", "W8A8=INT8 tensor matmul", f"S_keep={tokens})",
                                             "Native DiT 8 steps total", "[strassen]"))
            and "[strassen] mode=replay image_gates=256 replaced=3" in log.splitlines()
            and "Validation Enabled" not in log and "[ERROR]" not in log, "Unexpected replay log")
    require(digest(path.with_suffix(".png")) == sha, "Reference PNG mismatch")
    return dict(fixture=fixture, png=sha, blocks=summarize(log.splitlines()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=INPUTS)
    parser.add_argument("log", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = analyze(args.log, args.fixture)
    print("Median ms per block. Partial discards uncorrected output.")
    print("block", *PAIR, *STAGES)
    for block in result["blocks"]:
        print(block["block"], *(f"{v:.4f}" for v in block["median_ms"].values()))
    if args.json_out:
        write(args.json_out, result)
