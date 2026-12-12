"""Measure and compare the four head-layout and INT8 store combinations on Tokyo."""
import argparse
import json
import re
import time
from pathlib import Path
from statistics import mean

from analyze_dit_sustained import check_samples, require, window
from bench_dit_sustained import FILES, LAYOUTS, PREFIXES, TOKYO, Monitor, digest, timed, write

STUDIES = ("joint-steps", "joint-shift")
INTERVAL = 500


def capture(out, study, bins):
    fixture = Path("build/tokyo-1824")
    exe = bins / "bench_dit_throughput"
    binary = digest(exe)
    require(all(digest(fixture / k) == v for k, v in FILES.items()), "Changed Tokyo inputs")
    args = [
        exe, "--mode", "generate", "--ref-dir", fixture, "--width", "1824", "--height", "1216",
        "--steps", "8", "--metal-latency-trial", "--dit-experiment", study,
        "--out-png", out / "steps.png", "--json-out", out / "steps.json",
    ]
    out.mkdir(parents=True, exist_ok=False)
    with Monitor(out, INTERVAL) as monitor:
        time.sleep(5)
        monitor.check()
        events = timed(args, out / "steps.log")
        time.sleep(5)
    require(binary == digest(exe), "Binary changed during replay")
    write(out / "events.json", dict(binary=binary, inputs=FILES, events=events))


def order(step, study):
    # Rows of the balanced four-way order, indexed by the zero-based step.
    require(study in STUDIES, "Unknown replay schedule")
    arms = ("QHJV", "HVQJ", "VJHQ", "JQVH")[step % 4]
    if study == "joint-shift":
        arms = arms[2:] + arms[:2]
    return arms + arms[::-1]


def passes(log, study, elapsed):
    """Verify the native schedule, including both warm-ups and the enclosing step timers."""
    lines = re.findall(
        r"^\[joint\] step=(\d+) rep=(-?\d+) mode=([\w-]+) start=([\d.]+) end=([\d.]+) ms=([\d.]+)$",
        log, re.M,
    )
    summary = re.findall(r"^\[steps-ms\] step=(\d+) elements=554496 exact=1 (.+)$", log, re.M)
    require(study in STUDIES and len(lines) == log.count("[joint]") == 66, "Incomplete layout replay")
    require(len(summary) == log.count("[steps-ms]") == len(elapsed) == 8, "Missing exact steps")
    records = []
    previous = 0.0
    for step in range(8):
        arms = order(step, study)
        slots = range(0 if step else -2, 8)
        number, fields = summary[step]
        require(int(number) == step + 1 and len(fields.split()) == 4, "Unexpected step summary")
        sums = {k: [] for k in LAYOUTS}
        for slot in slots:
            i, rep, mode, begin, end, ms = lines[2 + step * 8 + slot]
            code = arms[slot] if slot >= 0 else "QJ"[slot + 2]
            require(
                int(i) == step + 1 and int(rep) == slot // 4 and mode == LAYOUTS[code],
                "Wrong step, repetition or layout",
            )
            a, b, t = float(begin), float(end), float(ms) / 1000
            require(previous <= a < b and t > 0 and -0.00001 < b - a - t < 0.01, "Invalid replay times")
            previous = b
            records.append(dict(step=step + 1, slot=slot, arm=code, start=a, end=b, seconds=t))
            if slot >= 0:
                sums[code].append(ms)
        expected = " ".join(f"{mode}={','.join(sums[k])}" for k, mode in LAYOUTS.items())
        require(fields == expected, "Per-pass times disagree with step summary")
        span = previous - records[-len(slots)]["start"]
        require(-0.001 < elapsed[step] / 1000 - span < 0.2, "Replay outside step timer")
    return records


def analyze(folder):
    meta = json.loads((folder / "steps.json").read_text())
    log = (folder / "steps.log").read_text()
    record = json.loads((folder / "events.json").read_text())
    samples = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines()]
    sampling = check_samples(samples, INTERVAL)
    events, study = record["events"], meta["dit_experiment"]
    require(record["inputs"] == FILES and digest(folder / "steps.png") == TOKYO, "Fixture or PNG mismatch")
    require(re.fullmatch("[0-9a-f]{64}", record["binary"]), "Bad binary digest")
    require(list(events) == ["start", *PREFIXES, "end"], "Wrong stage markers")
    stamps = list(events.values())
    require(all(a < b for a, b in zip(stamps, stamps[1:])), "Reordered stage markers")
    expected = dict(
        backend="metal", width=1824, height=1216, metal_latency_trial=True, dit_wide_down=True,
        warmup=False, dit_profile="off", dit_mlp_row_quant=False, fa_variant=0, i4_mask=0,
        fa_i4_mode=0, vae_mps_up_mask=31, vae_mid_attention="native", dit_fused=False,
    )
    require(all(meta[k] == v for k, v in expected.items()), "Unexpected generation options")
    markers = (
        "Apple M5 Max", "W8A8=INT8 tensor matmul", "S_keep=62)", "sigmas=9 (steps=8) noise=554496",
        f"[throughput] experiment={study} ", "Native DiT 8 steps total:",
    )
    require(
        all(log.count(m) == 1 for m in markers) and "[ERROR]" not in log and "Validation Enabled" not in log,
        "Unexpected device, fixture or instrumentation",
    )
    rows = passes(log, study, meta["dit_step_ms"])
    duration = meta["dit_total_s"]
    seconds = re.findall(r"^\[TIME\] Native DiT 8 steps total: ([\d.]+)s ", log, re.M)
    require(
        len(seconds) == 1 and abs(float(seconds[0]) - duration) < 0.001
        and abs(sum(meta["dit_step_ms"]) / 1000 - duration) < 0.01
        and abs(events["dit"] - events["load"] - duration) < 0.1,
        "Inconsistent DiT timers",
    )
    require(events["load"] <= rows[0]["start"] and 0 <= events["dit"] - rows[-1]["end"] < 0.2, "Clock mismatch")
    for r in rows:
        r["gpu"] = window(samples, r["start"], r["end"])
    return dict(
        study=study, binary=record["binary"], records=rows, samples=len(samples),
        ac=all(r["ac"] for r in samples), **sampling,
    )


def effects(values):
    """Negative deltas save time. The interaction is what the two single changes do not predict."""
    q, h, v, j = (values[k] for k in "QHVJ")
    return dict(head=h - q, vector=v - q, joint=j - q, interaction=(j - v) - (h - q))


def compare(series):
    require(1 <= len(series) <= 2 and len({s["study"] for s in series}) == len(series), "Repeated trajectory")
    require(len({s["binary"] for s in series}) == 1, "Different replay builds")
    result = {}
    for metric in ("seconds", "mcycles"):
        rows = []
        for step in range(1, 9):
            values = {}
            for arm in LAYOUTS:
                subset = [
                    r for s in series for r in s["records"]
                    if r["step"] == step and r["arm"] == arm and r["slot"] >= 0
                ]
                require(len(subset) == 2 * len(series), "Unbalanced sample")
                if len(series) == 2:
                    require(sorted(r["slot"] % 4 for r in subset) == [0, 1, 2, 3], "Unbalanced positions")
                values[arm] = mean(r["seconds"] if metric == "seconds" else r["gpu"][metric] for r in subset)
            rows.append(dict(values=values, delta=effects(values)))
        totals = {k: sum(row["values"][k] for row in rows) for k in LAYOUTS}
        result[metric] = dict(
            steps=rows, totals=totals, delta=effects(totals),
            wins={k: sum(row["values"][k] < row["values"]["Q"] for row in rows) for k in "HVJ"},
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="One new capture or one or two recorded directories")
    parser.add_argument("--capture", choices=STUDIES, help="Measure before analyzing")
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.capture:
        if len(args.folders) != 1:
            parser.error("Use one new output directory per capture")
        capture(args.folders[0], args.capture, args.bin_dir)
    runs = [analyze(f) for f in args.folders]
    report = compare(runs)
    for metric, row in report.items():
        print(metric, " ".join(f"{k}={v:.4f}" for k, v in row["totals"].items()))
        print("deltas", " ".join(f"{k}={v:+.4f}" for k, v in row["delta"].items()))
    if args.json_out:
        write(args.json_out, dict(runs=runs, comparison=report))
