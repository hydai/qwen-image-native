"""Measure a fused DiT trajectory and six balanced launch groups on the Tokyo fixture."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean, median
import time

from analyze_dit_pipeline import (
    CONTROL_TRIPLET, GRAPH_TRIPLET, TILE_TRIPLET, TOKEN_TRIPLET, TRIPLET, analyze as pipeline, library_ms,
)
from analyze_dit_sustained import analyze as sustained, check_samples, require, window
from bench_dit_sustained import COMBOS, FILES, GRAPHS, PREFIXES, TILES, TOKENS, TOKYO, Monitor, digest, timed, write

ORDERS = ("acf", "fca", "cfa", "afc", "fac", "caf")
TOKEN_ORDERS = ("rvb", "bvr", "vbr", "rbv", "brv", "vrb")
GRAPH_ORDERS = ("jti", "itj", "tij", "jit", "ijt", "tji")
TILE_ORDERS = ("lpz", "zpl", "pzl", "lzp", "zlp", "plz")
# The compiled controls u and e use identical arguments. Removing i gives
# all six permutations of u, k, e. The source/compiled head pair is adjacent.
COMPILED_ORDERS = ("uike", "ekiu", "kieu", "ueik", "euki", "ikue")
COMPILED_LABELS = {"u": "base", "k": "head1", "e": "repeat", "i": "source"}
INTERVAL = 500


def study(tokens, layouts, compiled=False, tiles=False):
    require(sum((tokens, layouts, compiled, tiles)) <= 1, "Select a single combo study")
    if tiles:
        return "tile-triplets", TILE_TRIPLET, TILE_ORDERS, TILES
    if compiled:
        return "layout-controls", CONTROL_TRIPLET, COMPILED_ORDERS, COMPILED_LABELS
    if layouts:
        return "layout-triplets", GRAPH_TRIPLET, GRAPH_ORDERS, GRAPHS
    if tokens:
        return "token-triplets", TOKEN_TRIPLET, TOKEN_ORDERS, TOKENS
    return "triplets", TRIPLET, ORDERS, COMBOS


def capture(folder, bins, tokens=False, *, layouts=False, compiled=False, tiles=False):
    mode, _, _, _ = study(tokens, layouts, compiled, tiles)
    exe = bins / ("bench_dit_combo_metallib" if compiled or tiles else "bench_dit_combo")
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


def matched(folder, tokens=False, *, layouts=False, compiled=False, tiles=False):
    mode, triplet, _, _ = study(tokens, layouts, compiled, tiles)
    series = pipeline(folder / "steps.log", combo=True, metallib=compiled or tiles)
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
    """Pair by step or launch group. Positive savings favor the trial."""
    result = {}
    for key in metrics:
        a, b = ([row[name][key] for row in rows] for name in (control, trial))
        delta = [x - y for x, y in zip(a, b)]
        result[key] = dict(
            base=mean(a), trial=mean(b), saved=mean(delta), pct=100 * mean(delta) / mean(a),
            median_saved=median(delta), wins=sum(d > 0 for d in delta), deltas=delta,
        )
    return result


def duplicate_effect(rows, metrics):
    """Compare head1 against both identical controls within each step or launch group."""
    pairs = []
    for row in rows:
        control = {k: mean((row["base"][k], row["repeat"][k])) for k in metrics}
        pairs.append(dict(control=control, trial=row["head1"]))
    effects = compare(pairs, "control", "trial", metrics)
    for key, effect in effects.items():
        values = [(r["base"][key], r["repeat"][key], r["head1"][key]) for r in rows]
        gaps = [abs(a - b) for a, b, _ in values]
        effect.update(
            control_gaps=gaps, median_gap=median(gaps),
            beats_both=sum(c < min(a, b) for a, b, c in values),
            loses_both=sum(c > max(a, b) for a, b, c in values),
            beats_gap=sum(d > gap for d, gap in zip(effect["deltas"], gaps)),
        )
    return effects


def fresh(folder, binary, tokens=False, *, layouts=False, compiled=False, tiles=False):
    _, _, orders, cases = study(tokens, layouts, compiled, tiles)
    rows = []
    end = None
    binaries = {"bench_dit_combo_metallib" if compiled or tiles else "bench_dit_combo": binary}
    for order in orders:
        path = folder / order
        data = json.loads((path / "runs.json").read_text())
        if compiled and order == orders[0]:
            source = data["binaries"].get("bench_dit_combo")
            require(source and source != binary, "Expected distinct source and metallib builds")
            binaries["bench_dit_combo"] = source
        require(data["order"] == order and data["blocks"] == 1 and data["interval"] == INTERVAL
                and data["binaries"] == binaries, "Unexpected order, block count or binary")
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
            if compiled or tiles:
                log = (path / (run["name"] + ".log")).read_text()
                lib = "source" if run["case"] == "i" else "metallib"
                row[cases[run["case"]]]["library_ms"] = library_ms(log, lib)
        rows.append(row)
    return rows


def analyze(folder, tokens=False, *, layouts=False, compiled=False, tiles=False):
    _, triplet, _, _ = study(tokens, layouts, compiled, tiles)
    replay = matched(folder / "matched", tokens, layouts=layouts, compiled=compiled, tiles=tiles)
    runs = fresh(folder / "fresh", replay["binary"], tokens, layouts=layouts, compiled=compiled, tiles=tiles)
    if compiled:
        metrics = ("library_ms", "setup", "seconds", "mcycles", "vae", "png", "wall")
        effects = dict(
            layout=dict(
                steps=duplicate_effect(replay["steps"], ("seconds", "mcycles", "early", "late")),
                launches=duplicate_effect(runs, metrics),
            ),
            precompile=dict(launches=compare(runs, "source", "head1", metrics)),
        )
        return dict(matched=replay, groups=runs, effects=effects)
    effects = {}
    metrics = ("setup", "seconds", "mcycles", "vae", "png", "wall")
    if tiles:
        metrics = ("library_ms", *metrics)
    for control, trial in combinations(triplet, 2):
        effects[f"{trial}_vs_{control}"] = dict(
            steps=compare(replay["steps"], control, trial, ("seconds", "mcycles", "early", "late")),
            launches=compare(runs, control, trial, metrics),
        )
    return dict(matched=replay, groups=runs, effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing matched and fresh subdirectories")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--compiled", action="store_true", help="Compare precompiled layouts with duplicate controls")
    family.add_argument("--layouts", action="store_true", help="Hold the residual stores fixed and vary SDPA layout")
    family.add_argument("--tokens", action="store_true", help="Use token-major SDPA in all three arms")
    family.add_argument("--tiles", action="store_true", help="Compare INT8 MLP tile order with a compiled library")
    parser.add_argument("--capture", action="store_true", help="Record just the matched trajectory")
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    selection = dict(tokens=args.tokens, layouts=args.layouts, compiled=args.compiled, tiles=args.tiles)
    if args.capture:
        capture(args.folder / "matched", args.bin_dir, **selection)
        report = matched(args.folder / "matched", **selection)
        print("Matched seconds", report["totals"])
    else:
        report = analyze(args.folder, **selection)
        for name, pair in report["effects"].items():
            print(name)
            for group, key in (("steps", "seconds"), ("launches", "seconds"), ("launches", "png")):
                if group not in pair:
                    continue
                stat = pair[group][key]
                print(f"  {group} {key} mean saving {stat['saved']:+.4f} s, {stat['pct']:+.2f}%, "
                      f"{stat['wins']}/{len(stat['deltas'])} wins")
                if "beats_both" in stat:
                    print(f"    median control gap {stat['median_gap']:.4f} s, beat both {stat['beats_both']} times")
        if args.compiled:
            init = report["effects"]["precompile"]["launches"]["library_ms"]
            print(f"  Mean saving in library and initial pipeline {init['saved']:+.3f} ms")
    if args.json_out:
        write(args.json_out, report)
