"""Check exact INT8 delta scans and matched attention output replays on M5 Max."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

# Depth and output width in units of 4096. Multiplying by output width
# converts an exact input code count to the corresponding number of MACs.
SHAPES = {"qkv": (1, 3), "attention_out": (1, 1), "gate_up": (1, 6), "mlp_down": (3, 1)}
ROWS = {0: 8664, 1: 8588, 114: 8550}
BLOCKS = (0, 16, 31)
INPUTS = {
    "tokyo": (62, "fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f"),
    "kyoto": (157, "6111f2bb63f1d37e7bcde9b2a879fc8471eceea4f603ee93d9c1471a2a59ea7a"),
}


def load(path, mode, fixture):
    tokens, digest = INPUTS[fixture]
    data = json.loads(path.with_suffix(".json").read_text())
    expected = dict(dit_experiment=mode, width=1824, height=1216, backend="metal", warmup=False,
                    metal_latency_trial=True, dit_mlp_row_quant=False, dit_wide_down=True, i4_mask=0,
                    fa_variant=0, fa_i4_mode=0, dit_profile="off", vae_mps_up_mask=31,
                    vae_mid_attention="native")
    if any(data[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected run configuration in {path}")
    log = path.read_text()
    for marker in ("Apple M5 Max", "W8A8=INT8 tensor matmul", "Native DiT 8 steps total",
                   f"S_keep={tokens})", f"[throughput] experiment={mode} "):
        if marker not in log:
            raise ValueError(f"Missing {marker} in {path}")
    if hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong PNG for {fixture} in {path}")
    return log.splitlines()


def records(lines, tag):
    return [dict(field.split("=") for field in line.split()[1:])
            for line in lines if line.startswith(f"[{tag}] ")]


def scan(lines):
    expected = [(s, b, p, d) for s in range(1, 9) for b in range(32)
                for p in SHAPES for d in ROWS if s > 1 or d]
    rows = records(lines, "delta")
    if [(int(r["step"]), int(r["block"]), r["name"], int(r["shift"])) for r in rows] != expected:
        raise ValueError("Incomplete or misordered delta scan")
    checks = [s for s in lines if s.startswith("[check] delta_step=")]
    if checks != [f"[check] delta_step={i} projections=128" for i in range(1, 9)]:
        raise ValueError("Incomplete scan steps")
    for r in rows:
        r["equal"] = list(map(int, r["equal"].split(",")))
        for k in r.keys() - {"name", "equal"}:
            r[k] = int(r[k])
        n, depth = ROWS[r["shift"]], 4096 * SHAPES[r["name"]][0]
        eq = r["equal"]
        if (r["rows"] != n or r["k"] != depth or len(eq) != 9 or
                any(b < 0 or 2*b > a for a, b in zip(eq, eq[1:])) or
                not 0 <= eq[0] <= r["fit4"] <= r["fit8"] <= n*depth or
                not eq[7] <= r["group4"] <= r["group8"] <= n*depth//128 or
                not 0 <= r["equal_rows"] <= r["rows8"] <= n or
                r["group4"]*128 > r["fit4"] or r["group8"]*128 > r["fit8"] or
                r["rows8"]*depth > r["fit8"]):
            raise ValueError(f"Inconsistent scan counts in {r}")
        if r["shift"] == 0 and not 0 <= r["equal_tiles"] <= r["tiles4"] <= r["tiles8"] <= 136*depth//128:
            raise ValueError("Invalid temporal tile counts")

    def weight(r):
        return SHAPES[r["name"]][1]

    for d, name in zip(ROWS, ("temporal", "horizontal", "vertical")):
        subset = [r for r in rows if r["shift"] == d]
        total = sum(r["rows"]*r["k"]*weight(r) for r in subset)
        print(name, "eligible MACs (%)", " ".join(
            f"K{2**i}={100*2**i*sum(r['equal'][i]*weight(r) for r in subset)/total:.7f}"
            for i in range(9)))
    temporal = [r for r in rows if r["shift"] == 0]
    count = sum(r["rows"]*r["k"] for r in temporal)
    tiles = sum(136*r["k"]//128 for r in temporal)
    print("temporal matches", [sum(r["equal"][i] for r in temporal) for i in range(9)])
    print(f"codes={count} overflow={count-sum(r['fit8'] for r in temporal)} groups={count//128}",
          f"rows={sum(r['rows'] for r in temporal)} tiles={tiles}")
    for key in ("equal_rows", "rows8", "fit4", "group4", "equal_tiles", "tiles4", "tiles8"):
        print(f"{key}={sum(r[key] for r in temporal)}", end=" ")
    print()
    for p in SHAPES:
        matches = [r for r in temporal if r["name"] == p]
        best = max(matches, key=lambda r: r["equal"][7])
        print(p, "K128", sum(r["equal"][7] for r in matches),
              f"block0={sum(r['equal'][7] for r in matches if r['block'] == 0)}",
              f"best={best['equal'][7]}/{best['rows']*best['k']//128}",
              f"step={best['step']} block={best['block']}")
    return {(r["step"], r["block"]): r for r in temporal if r["name"] == "attention_out"}


def ms(values):
    samples = list(map(float, values.split(",")))
    if len(samples) != 4 or not all(math.isfinite(t) and t > 0 for t in samples):
        raise ValueError("Expected four positive times")
    return median(samples)


def report(label, rows):
    ref = [r["ref"] for r in rows]
    drift = median(100*abs(r["base"]-r["repeat"])/r["ref"] for r in rows)
    print(f"{label} n={len(rows)} reference={median(ref):.4f} ms duplicate_gap={drift:.2f}%")
    for mode in ("dense", "prefix", "ranked"):
        elapsed = median(r[mode] for r in rows)
        penalty = median(100*(r[mode]/r["ref"]-1) for r in rows)
        wins = sum(r[mode] < min(r["base"], r["repeat"]) for r in rows)
        print(f"  {mode}={elapsed:.4f} ms change={penalty:+.2f}% beat_both={wins}")
    print(f"  skipped={sum(r['skipped'] for r in rows)} ranked={sum(r['ranked_skipped'] for r in rows)}"
          f" / {8664*32*len(rows)}")


def replay(lines, attention):
    if lines.count("[check] delta_self_test=exact") != 1 or lines.count("[check] delta_samples=21") != 1:
        raise ValueError("Missing replay checks")
    order = records(lines, "delta-order")
    if [int(r["block"]) for r in order] != list(BLOCKS):
        raise ValueError("Missing calibration")
    for r in order:
        if sorted(map(int, r["groups"].split(","))) != list(range(32)) or not 0 < float(r["ms"]) < math.inf:
            raise ValueError("Invalid K permutation or setup time")
    print("calibration by block (ms)", *(r["ms"] for r in order))
    rows = records(lines, "delta-ms")
    keys = [(s, b) for s in range(2, 9) for b in BLOCKS]
    if [(int(r["step"]), int(r["block"])) for r in rows] != keys:
        raise ValueError("Incomplete or misordered replay samples")
    for key, r in zip(keys, rows):
        a = attention[key]
        if r["exact"] != "1" or int(r["fallback"]) != 8664-a["rows8"]:
            raise ValueError(f"Replay verification failed at {key}")
        for prefix in ("", "ranked_"):
            count = int(r[prefix+"skipped"])
            if not 0 <= count <= int(r[prefix+"leading"]) <= a["equal"][7] or count % 8:
                raise ValueError(f"Invalid skipped groups at {key}")
            r[prefix+"skipped"] = count
        for mode in ("base", "dense", "prefix", "ranked", "repeat"):
            r[mode] = ms(r[mode])
        r["ref"] = (r["base"]+r["repeat"])/2
    report("steps 2-8", rows)
    held = [r for r in rows if int(r["step"]) > 2]
    report("steps 3-8", held)
    report("steps 3-8 block 0", [r for r in held if r["block"] == "0"])
    best = max(held, key=lambda r: r["ranked_skipped"])
    print(f"Peak step={best['step']} block={best['block']} skipped={best['ranked_skipped']}/277248"
          f" reference={best['ref']:.4f} ranked={best['ranked']:.4f} ms")

    forced = sorted(records(lines, "delta-forced"), key=lambda r: int(r["groups"]))
    if [int(r["groups"]) for r in forced] != list(range(0, 33, 4)) or any(r["exact"] != "1" for r in forced):
        raise ValueError("Missing synthetic prefix checks")
    print("Synthetic step 8 block 31 (skipped, reference ms, prefix ms, change, beat both)")
    for r in forced:
        base, repeat, prefix = (ms(r[k]) for k in ("base", "repeat", "prefix"))
        ref = (base+repeat)/2
        print(f"  {int(r['groups'])*100/32:5.1f}% {ref:.4f} {prefix:.4f} {100*(prefix/ref-1):+.2f}%"
              f" {prefix < min(base, repeat)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=INPUTS, default="tokyo")
    parser.add_argument("scan", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    args = parser.parse_args()
    print(args.fixture, args.scan.name)
    attention = scan(load(args.scan, "delta", args.fixture))
    for path in args.replays:
        print(path.name)
        replay(load(path, "delta-replay", args.fixture), attention)
