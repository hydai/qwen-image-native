"""Check the Tokyo and Kyoto sdpa-mass diagnostics. Times include probes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

REFERENCES = {
    62: ("Tokyo", "fea20ec05f4590dd56a8855ffadee709785e6ecfd814aa8042d4ded8f3b22b4f"),
    157: ("Kyoto", "6111f2bb63f1d37e7bcde9b2a879fc8471eceea4f603ee93d9c1471a2a59ea7a"),
}
TARGETS = {"k99": 0.99, "k999": 0.999, "k9999": 0.9999, "k999999": 0.999999}


def fields(line, keys):
    pairs = [s.split("=", 1) for s in line.split()[1:]]
    if [p[0] for p in pairs] != keys.split():
        raise ValueError(f"Unexpected fields in {line}")
    return dict(pairs)


def parse(log):
    samples, checks = [], []
    prefix = None
    for line in log.splitlines():
        if line.startswith("[mass-check]"):
            data = fields(line, "step block head prefix error")
            step, block = divmod(len(checks), 32)
            if (int(data["step"]), int(data["block"]), int(data["head"])) != (
                    step + 1, block, (step + block) % 32):
                raise ValueError("Unexpected CPU reference query")
            error = float(data["error"])
            if prefix is None:
                prefix = int(data["prefix"])
            if int(data["prefix"]) != prefix or not 0 <= error < 0.001:
                raise ValueError("Invalid prefix or CPU reference result")
            checks.append(error)
        elif line.startswith("[mass]"):
            data = fields(line, "step block head tile rows text local half k99 k999 k9999 k999999")
            index, head = divmod(len(samples), 32)
            step, block = divmod(index, 32)
            tile = (index * 37 + head * 53) % 150
            rows = min(8, 114 - tile % 15 * 8) * min(8, 76 - tile // 15 * 8)
            actual = tuple(int(data[k]) for k in ("step", "block", "head", "tile", "rows"))
            if actual != (step + 1, block, head, tile, rows):
                raise ValueError("Missing or out-of-order attention sample")
            text, local, half = (float(data[k]) for k in ("text", "local", "half"))
            if not 0 <= text <= local <= half <= 1:
                raise ValueError("Inconsistent retained mass")
            prev = 0
            for key, target in TARGETS.items():
                count = int(data[key])
                if not prev <= count <= 150:
                    raise ValueError("Invalid tile count")
                # Logged masses are rounded to nine significant digits.
                for mass, budget in ((text, 0), (half, 75)):
                    if abs(mass-target) > 1e-8 and (mass >= target) != (count <= budget):
                        raise ValueError("Tile requirement disagrees with retained mass")
                prev = count
            samples.append({k: float(v) if k in ("text", "local", "half") else int(v)
                            for k, v in data.items()})
    if len(samples) != 8192 or len(checks) != 256 or prefix not in REFERENCES:
        raise ValueError("Expected 8 steps, 32 blocks, 32 heads and 256 CPU checks")
    return prefix, samples, max(checks)


def summarize(samples):
    # A shared attention mask makes one decision per query tile and head.
    # Give each such decision equal weight, including partial edge tiles.
    result = {"tiles": len(samples), "queries": sum(r["rows"] for r in samples)}
    for k in ("text", "local", "half"):
        result[k] = mean(r[k] for r in samples)
    for k in TARGETS:
        counts = [r[k] for r in samples]
        result[k] = {"mean": mean(counts), "median": median(counts),
                     "local_hits": sum(r["local"] >= TARGETS[k] for r in samples),
                     "at_most_half": sum(n <= 75 for n in counts), "all": counts.count(150)}
    return result


def analyze(path):
    data = json.loads(path.with_suffix(".json").read_text())
    config = dict(width=1824, height=1216, backend="metal", dit_experiment="sdpa-mass",
                  metal_latency_trial=True, dit_wide_down=True, vae_mps_up_mask=31,
                  vae_mid_attention="native", dit_profile="off", warmup=False,
                  fa_variant=0, fa_i4_mode=0, i4_mask=0, dit_mlp_row_quant=False)
    if any(data[k] != v for k, v in config.items()):
        raise ValueError("Expected the W8A8 attention diagnostic")
    log = path.read_text()
    prefix, samples, error = parse(log)
    scene, sha = REFERENCES[prefix]
    markers = ("Apple M5 Max", "Native DiT 8 steps total:", "experiment=sdpa-mass ",
               f"S_keep={prefix})", "[check] qkv_blocks=256\n", "[check] sdpa_blocks=256\n",
               "[check] paired_image=256 paired_prefix=32 paired_weights=32 ")
    if any(log.count(marker) != 1 for marker in markers):
        raise ValueError("Invalid workload or dispatch coverage")
    if hashlib.sha256(path.with_suffix(".png").read_bytes()).hexdigest() != sha:
        raise ValueError(f"{scene} reference PNG mismatch")
    overall = summarize(samples)
    print(f"{scene} {overall['tiles']} samples, {overall['queries']} queries, "
          f"max CPU log-mass error {error:.6g}, exact PNG")
    # One local (3x3) rule per block/head, fixed over the eight steps.
    # A hit here describes only the sampled query tiles of that head.
    local = {key: [i for i in range(1024) if all(r["local"] >= t for r in samples[i::1024])]
             for key, t in TARGETS.items()}
    print("target    mean tiles  median  <=75 tiles  all 150  local heads/1024")
    for k, t in TARGETS.items():
        m = overall[k]
        print(f"{t:8.6f}  {m['mean']:9.2f}  {m['median']:6.1f}  "
              f"{m['at_most_half']:10d}  {m['all']:7d}  {len(local[k]):16d}")
    return dict(scene=scene, prefix=prefix, png_sha256=sha, max_log_error=error, overall=overall,
                local_block_heads=local,
                by_step=[summarize(samples[i:i+1024]) for i in range(0, len(samples), 1024)],
                by_block=[summarize([r for r in samples if r["block"] == i]) for i in range(32)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    results = [analyze(path) for path in args.logs]
    if args.json_out:
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
