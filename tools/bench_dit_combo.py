"""Measure a fused DiT trajectory and compare all six fresh launch orders on the Tokyo fixture."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median
import time

from analyze_dit_pipeline import GRAPH_TRIPLET, TOKEN_TRIPLET, TRIPLET, analyze as pipeline
from analyze_dit_sustained import analyze as sustained, check_samples, require, window
from bench_dit_sustained import COMBOS, FILES, GRAPHS, PREFIXES, TOKENS, TOKYO, Monitor, digest, timed, write

ORDERS = ("acf", "fca", "cfa", "afc", "fac", "caf")
TOKEN_ORDERS = ("rvb", "bvr", "vbr", "rbv", "brv", "vrb")
GRAPH_ORDERS = ("jti", "itj", "tij", "jit", "ijt", "tji")
INTERVAL = 500


def study(tokens, layouts):
    require(not (tokens and layouts), "Select a single combo study")
    if layouts:
        return "layout-triplets", GRAPH_TRIPLET, GRAPH_ORDERS, GRAPHS
    if tokens:
        return "token-triplets", TOKEN_TRIPLET, TOKEN_ORDERS, TOKENS
    return "triplets", TRIPLET, ORDERS, COMBOS


def capture(folder, bins, tokens=False, *, layouts=False):
    mode, _, _, _ = study(tokens, layouts)
    exe = bins / "bench_dit_combo"
    binary = digest(exe)
    fixture = Path("build/tokyo-1824")
    require(all(digest(fixture / k) == v for k, v in FILES.items()), "Changed Tokyo fixture")
    cmd = [
        exe, "--mode", "generate", "--ref-dir", fixture, "--width", "1824", "--height", "1216",
        "--steps", "8", "--metal-latency-trial", "--dit-fused", "--pipeline-experiment",
        mode,
        "--out-png", folder / "steps.png", "--json-out", folder / "steps.json",
    ]
    folder.mkdir(parents=True, exist_ok=False)
    with Monitor(folder, INTERVAL) as monitor:
        time.sleep(5)
        monitor.check()
        events = timed(cmd, folder / "steps.log")
        time.sleep(5)
        monitor.check()
    require(digest(exe) == binary and digest(folder / "steps.png") == TOKYO, "Changed executable or PNG")
    write(folder / "events.json", dict(binary=binary, inputs=FILES, events=events))


def matched(folder, tokens=False, *, layouts=False):
    mode, triplet, _, _ = study(tokens, layouts)
    series = pipeline(folder / "steps.log", combo=True)
    require(series["mode"] == mode, "Expected the matched triplet experiment")
    info = json.loads((folder / "events.json").read_text())
    metadata = json.loads((folder / "steps.json").read_text())
    samples = [json.loads(s) for s in (folder / "samples.jsonl").read_text().splitlines()]
    sampling = check_samples(samples, INTERVAL)
    require(info["inputs"] == FILES and re.fullmatch(r"[a-f0-9]{64}", info["binary"]), "Invalid trace manifest")
    events = info["events"]
    marks = list(events.values())
    require(list(events) == ["start", *PREFIXES, "end"] and all(x < y for x, y in zip(marks, marks[1:])),
            "Invalid event order")
    log = (folder / "steps.log").read_text()
    wall = re.findall(r"^real\s+(\S+)$", log, re.M)
    seconds = re.findall(r"^\[TIME\] Native DiT 8 steps total: ([\d.]+)s ", log, re.M)
    duration = metadata["dit_total_s"]
    require(
        len(wall) == len(seconds) == 1 and abs(float(wall[0]) - (marks[-1] - marks[0])) < 0.1
        and abs(float(seconds[0]) - duration) < 0.001 and abs(events["dit"] - events["load"] - duration) < 0.1
        and events["load"] <= series["steps"][0]["intervals"][0]["start"]
        and 0 <= events["dit"] - series["steps"][-1]["intervals"][-1]["end"] < 0.2,
        "Mismatched trace clocks",
    )
    # A macmon sample covers the preceding interval. Also shift each endpoint
    # by half a period in both directions to check sensitivity to that boundary.
    for step in series["steps"]:
        for arm in triplet:
            passes = [t for t in step["intervals"] if t["slot"] >= 0 and t["mode"] == arm]
            spans = [window(samples, t["start"], t["end"]) for t in passes]
            active = mean(t["seconds"] * t["active"] for t in spans)
            cycles = mean(t["mcycles"] for t in spans)
            require(active > 0 and cycles > 0, "Inactive GPU during replay")
            step[arm] = dict(
                seconds=step[arm], active_s=active, mhz=cycles / active, mcycles=cycles,
                early=mean(window(samples, t["start"] - 0.25, t["end"] - 0.25)["mcycles"] for t in passes),
                late=mean(window(samples, t["start"] + 0.25, t["end"] + 0.25)["mcycles"] for t in passes),
            )
    series.update(samples=len(samples), ac=all(s["ac"] for s in samples), binary=info["binary"], **sampling)
    return series


def compare(rows, control, trial, metrics):
    """Pair by step or by three consecutive launches. Positive savings favor the trial."""
    result = {}
    for key in metrics:
        a, b = ([row[name][key] for row in rows] for name in (control, trial))
        delta = [x - y for x, y in zip(a, b)]
        result[key] = dict(
            base=mean(a), trial=mean(b), saved=mean(delta), pct=100 * mean(delta) / mean(a),
            median_saved=median(delta), wins=sum(d > 0 for d in delta), deltas=delta,
        )
    return result


def fresh(folder, binary, tokens=False, *, layouts=False):
    _, _, orders, cases = study(tokens, layouts)
    rows = []
    end = None
    for order in orders:
        path = folder / order
        data = json.loads((path / "runs.json").read_text())
        require(data["order"] == order and data["blocks"] == 1 and data["interval"] == INTERVAL
                and data["binaries"] == {"bench_dit_combo": binary}, "Unexpected order, block count or binary")
        result = sustained(path)
        require(end is None or end <= result["runs"][0]["process"]["start"], "Overlapping or reordered groups")
        end = result["runs"][-1]["process"]["end"]
        row = dict(order=order, samples=result["samples"], ac=result["ac_all"], max_interval=result["max_interval"])
        for run in result["runs"]:
            d = run["dit"]
            row[cases[run["case"]]] = dict(
                name=run["name"], png=run["png"], wall=run["wall"], setup=run["setup"], te=run["te"],
                seconds=d["seconds"], mhz=d["mhz"], mcycles=d["mcycles"], vae=run["vae"]["seconds"],
            )
        rows.append(row)
    return rows


def analyze(folder, tokens=False, *, layouts=False):
    _, triplet, _, _ = study(tokens, layouts)
    replay = matched(folder / "matched", tokens, layouts=layouts)
    runs = fresh(folder / "fresh", replay["binary"], tokens, layouts=layouts)
    effects = {}
    for control, trial in combinations(triplet, 2):
        effects[f"{trial}_vs_{control}"] = dict(
            steps=compare(replay["steps"], control, trial, ("seconds", "mcycles", "early", "late")),
            launches=compare(runs, control, trial, ("setup", "seconds", "mcycles", "vae", "png", "wall")),
        )
    return dict(matched=replay, groups=runs, effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing matched and fresh subdirectories")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--layouts", action="store_true", help="Hold the residual stores fixed and vary SDPA layout")
    family.add_argument("--tokens", action="store_true", help="Use token-major SDPA in all three arms")
    parser.add_argument("--capture", action="store_true", help="Record just the matched trajectory")
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.capture:
        capture(args.folder / "matched", args.bin_dir, args.tokens, layouts=args.layouts)
        report = matched(args.folder / "matched", args.tokens, layouts=args.layouts)
        print("Matched seconds", report["totals"])
    else:
        report = analyze(args.folder, args.tokens, layouts=args.layouts)
        for name, pair in report["effects"].items():
            print(name)
            for group, key in (("steps", "seconds"), ("launches", "seconds"), ("launches", "png")):
                stat = pair[group][key]
                print(f"  {group} {key} mean saving {stat['saved']:+.4f} s, {stat['pct']:+.2f}%, "
                      f"{stat['wins']}/{len(stat['deltas'])} wins")
    if args.json_out:
        write(args.json_out, report)
