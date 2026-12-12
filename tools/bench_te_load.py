"""Run a balanced text-encoder load experiment on the Tokyo fixture, without DiT or VAE."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from time import monotonic

from analyze_dit_sustained import check_te_load, require
from bench_dit_sustained import CASES, FILES, TE_CASES, digest, te_checkpoint, write

# Each arm occupies each position once. Every ordered pair occurs once within rows.
ORDERS = ("LRTS", "RSLT", "STRL", "TLSR")
ADAPTIVE = ("LAAL", "ALLA")


# 62 x 4096 retained FP32 values from the unmodified Tokyo encoder.
TOKYO_TE = "34b985fcb40ec12aca95970290012b7f6b73a1f1587c84c6af08cbf49c306114"


def analyze(folder):
    info = json.loads((folder / "runs.json").read_text())
    orders = tuple(info["orders"])
    require(
        orders in (ORDERS, ADAPTIVE)
        and info["inputs"] == FILES
        and info["tensor"] == TOKYO_TE
        and len(info["runs"]) == sum(map(len, orders)),
        "Incomplete experiment or wrong fixture",
    )
    rows = []
    for i, order in enumerate(orders, 1):
        for pos, case in enumerate(order, 1):
            item = info["runs"][len(rows)]
            stem = folder / f"{i:02}-{pos:02}-{case}"
            require(item["name"] == stem.name and item["case"] == case, "Wrong experiment order")
            require(digest(stem.with_suffix(".bin")) == TOKYO_TE, "Changed encoder tensor")
            log = stem.with_suffix(".log").read_text()
            markers = ("Apple M5 Max", "Fused DiT enabled", "S_in=76 -> S_keep=62", "steps=8")
            require(
                all(log.count(tag) == 1 for tag in markers)
                and "Native DiT" not in log
                and "Validation Enabled" not in log
                and "[ERROR]" not in log,
                "Wrong measurement mode",
            )
            metrics = check_te_load(log, case, info.get("fresh_te", False))
            require(
                math.isfinite(item["process_s"]) and metrics["seconds"] < item["process_s"],
                "Inconsistent process time",
            )
            rows.append({**item, **metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory")
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument("--fresh-te", action="store_true", help="Use a fresh APFS TE clone per launch")
    parser.add_argument("--adaptive", action="store_true", help="Compare normal and sampled read-ahead")
    parser.add_argument(
        "--analyze", action="store_true", help="Validate an existing directory without running Metal"
    )
    args = parser.parse_args()
    if args.analyze:
        rows = analyze(args.output)
        for k, mode in TE_CASES.items():
            group = [r for r in rows if r["case"] == k]
            if group:
                print(
                    f"{mode:14} {len(group)} loads, median {median(r['seconds'] for r in group):.4f} s, "
                    f"median {median(r['resident'] for r in group)}/1805 samples resident"
                )
        write(args.output / "loads.json", rows)
        return
    orders = ADAPTIVE if args.adaptive else ORDERS
    fixture = Path("build/tokyo-1824")
    if any(digest(fixture / k) != sha for k, sha in FILES.items()):
        parser.error("Expected the Tokyo seed-42 fixture")
    out = args.output
    exe = args.bin_dir / "bench_te_load"
    info = dict(
        binary=digest(exe), inputs=FILES, orders=orders, fresh_te=args.fresh_te, tensor=TOKYO_TE, runs=[]
    )
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("MTL_DEBUG_LAYER", None)
    for i, order in enumerate(orders, 1):
        for pos, case in enumerate(order, 1):
            stem = out / f"{i:02}-{pos:02}-{case}"
            if digest(exe) != info["binary"]:
                raise RuntimeError("Benchmark binary changed")
            cmd = [
                exe,
                "--mode",
                "generate",
                "--ref-dir",
                fixture,
                "--width",
                "1824",
                "--height",
                "1216",
                "--steps",
                "8",
                "--metal-latency-trial",
                *CASES[case][1:],
                "--te-only-out",
                stem.with_suffix(".bin"),
            ]
            with te_checkpoint(out, args.fresh_te) as extra, stem.with_suffix(".log").open("xb") as log:
                start = monotonic()
                subprocess.run([*cmd, *extra], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = monotonic() - start
            tensor = stem.with_suffix(".bin")
            fingerprint = digest(tensor)
            if fingerprint != TOKYO_TE:
                raise RuntimeError(f"Changed encoder output in {stem}")
            info["runs"].append(dict(name=stem.name, case=case, process_s=elapsed))
            write(out / "runs.json", info)
            print(
                f"{stem.name} {TE_CASES[case]} process {elapsed:.3f} s, tensor {fingerprint[:12]}", flush=True
            )

    write(out / "loads.json", analyze(out))


if __name__ == "__main__":
    main()
