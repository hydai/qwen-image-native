"""Align fresh-process DiT times with macmon samples collected by bench_dit_sustained."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

from bench_dit_sustained import CASES, FIELDS, FILES, PREFIXES, TOKYO, digest, write


def require(condition, what):
    if not condition:
        raise ValueError(what)


def check_samples(rows, interval):
    require(len(rows) > 1 and 100 <= interval <= 500, "Missing samples or invalid interval")
    for r in rows:
        require(all(math.isfinite(r[k]) for k in (*FIELDS, "gpu_c", "delay", "t")), "Nonfinite telemetry")
        require(
            0 <= r["gpu_active_ratio"] <= 1
            and r["gpu_freq_mhz"] >= 0
            and all(r[k] >= 0 for k in ("gpu_power", "cpu_power", "ram_power"))
            and 0 < r["gpu_c"] < 150
            and abs(r["delay"]) < interval / 1000,
            "Invalid telemetry or late sample",
        )
    # A late reading can span more than one nominal interval. Report jitter
    # and refuse extrapolation across two full sampling periods.
    period = interval / 1000
    gaps = [b["t"] - a["t"] for a, b in zip(rows, rows[1:])]
    require(all(0 < dt < 2 * period for dt in gaps), "Nonmonotonic or missing samples")
    return dict(max_interval=max(gaps), long_intervals=sum(dt > 1.5 * period for dt in gaps))


def window(rows, lo, hi):
    """Treat readings as means over the preceding interval. Clip both boundary bins."""
    require(rows[0]["t"] <= lo < hi <= rows[-1]["t"], "Time window outside monitor coverage")
    bins = [
        (r, min(hi, r["t"]) - max(lo, prev["t"]))
        for prev, r in zip(rows, rows[1:])
        if prev["t"] < hi and r["t"] > lo
    ]
    span = hi - lo
    require(abs(sum(dt for _, dt in bins) - span) < 1e-6, "Incomplete trace")
    active = sum(dt * r["gpu_active_ratio"] for r, dt in bins)
    cycles = sum(dt * r["gpu_active_ratio"] * r["gpu_freq_mhz"] for r, dt in bins)

    def avg(key):
        return sum(dt * r[key] for r, dt in bins) / span

    return dict(
        start=lo,
        end=hi,
        seconds=span,
        samples=len(bins),
        active=active / span,
        mhz=cycles / active if active else 0.0,
        mcycles=cycles,
        gpu_w=avg("gpu_power"),
        gpu_j=span * avg("gpu_power"),
        cpu_w=avg("cpu_power"),
        ram_w=avg("ram_power"),
        gpu_c=avg("gpu_c"),
        peak_c=max(r["gpu_c"] for r, _ in bins),
    )


def check_generation(meta, log, case, events):
    expected = dict(
        width=1824,
        height=1216,
        backend="metal",
        warmup=False,
        metal_latency_trial=True,
        dit_fused=case in ("F", "M"),
        dit_mlp_row_quant=False,
        dit_wide_down=True,
        i4_mask=0,
        fa_i4_mode=0,
        fa_variant=0,
        dit_profile="off",
        vae_mps_up_mask=31,
        vae_mid_attention="native",
    )
    require(all(meta[k] == v for k, v in expected.items()), "Unexpected generation settings")
    mode = CASES[case][-1] if case in ("Q", "N", "U") else None
    require(meta.get("dit_experiment") == mode, "Unexpected experiment")
    lib = "metallib" if case == "M" else "source"
    markers = (
        "Apple M5 Max",
        "W8A8=INT8 tensor matmul",
        "S_keep=62)",
        f"Kernel library={lib},",
        "sigmas=9 (steps=8) noise=554496",
        *PREFIXES.values(),
    )
    require(
        all(log.count(k) == 1 for k in markers) and "Validation Enabled" not in log and "[ERROR]" not in log,
        "Unexpected launch, fixture or instrumentation",
    )
    if mode:
        require(
            log.count("[check] qkv_blocks=256\n") == 1
            and log.count("[check] paired_image=256 paired_prefix=32 paired_weights=32 ") == 1
            and log.count(f"[throughput] experiment={mode} ") == 1,
            "Missing QKV or gate coverage",
        )
    elif case in ("F", "M"):
        require(log.count("Fused DiT enabled") == 1, "Fused generation unavailable")
    order = ["start", *PREFIXES, "end"]
    require(
        set(events) == set(order) and all(events[a] < events[b] for a, b in zip(order, order[1:])),
        "Missing or out-of-order stage endpoints",
    )
    wall = re.findall(r"^real\s+(\S+)$", log, re.M)
    require(len(wall) == 1, "Missing or duplicate process time")
    wall = float(wall[0])
    require(abs(wall - (events["end"] - events["start"])) < 0.1, "Inconsistent process time")
    steps = [ms / 1000 for ms in meta["dit_step_ms"]]
    dit = meta["dit_total_s"]
    vae = meta["vae_run_ms"] / 1000
    te = meta["te_run_ms"] / 1000
    require(
        len(steps) == 8
        and all(t > 0 for t in steps)
        and abs(sum(steps) - dit) < 0.01
        and 0 < vae
        and 0 < te
        and 0 < meta["setup_s"]
        and abs(dit + vae + te - meta["e2e_compute_s"]) < 0.001
        and dit + vae + te + meta["setup_s"] <= wall + 0.02,
        "Invalid stage times",
    )
    require(
        -0.005 <= events["dit"] - events["load"] - dit <= 0.1
        and -0.005 <= events["vae"] - events["vae_load"] - vae <= 0.1,
        "Buffered or inconsistent stage markers",
    )
    times = re.findall(r"^\[TIME\] Native DiT 8 steps total: ([\d.]+)s ", log, re.M)
    require(len(times) == 1 and abs(float(times[0]) - dit) < 0.001, "Log and JSON disagree")
    return wall, steps


def gate_upload(log, setup):
    # These 32 uploads run during model loading, even though the counters
    # are printed after the final step. Do not add them to setup again.
    matches = re.findall(
        r"^\[check\] paired_image=256 paired_prefix=32 paired_weights=32 upload_ms=([\d.]+)$", log, re.M
    )
    require(len(matches) == 1, "Missing or duplicate gate upload time")
    seconds = float(matches[0]) / 1000
    require(0 < seconds <= setup + 0.0001, "Gate upload time outside setup")
    return seconds


def check_policy(log, case, events, steps):
    """Validate the effective QoS and check the native clock against CLI timing."""
    if case not in ("N", "U"):
        require("[policy" not in log, "Unexpected policy probe")
        return None
    initial = re.findall(r"^\[policy\] before=(\d+) qos=(\d+) thermal=([0-3]) low=([01])$", log, re.M)
    records = re.findall(
        r"^\[policy-step\] step=(\d+) start=([\d.]+) end=([\d.]+) " r"qos=(\d+) thermal=([0-3]) low=([01])$",
        log,
        re.M,
    )
    require(
        len(initial) == 1 and len(records) == 8 and log.count("[policy") == 9,
        "Expected policy at launch and each of eight steps",
    )
    before, qos, thermal, low = map(int, initial[0])
    require(before == 33 and qos == (33 if case == "N" else 25), "Unexpected launch QoS")
    policy = dict(before=before, qos=qos, thermal=thermal, low=low, steps=[])
    previous = events["load"] - 0.1
    for k, (number, start, end, actual, state, mode) in enumerate(records):
        start, end = float(start), float(end)
        require(int(number) == k + 1 and int(actual) == qos, "Wrong step number or effective QoS")
        require(
            previous <= start < end <= events["dit"] and abs(end - start - steps[k]) < 0.005,
            "Inconsistent native step interval",
        )
        policy["steps"].append(dict(start=start, end=end, thermal=int(state), low=int(mode)))
        previous = end
    require(events["dit"] - previous < 0.1, "Native and process clocks disagree")
    return policy


def paired_qos(runs):
    """Summarize U minus N only for adjacent, opposite-arm launches in the same block."""
    if not runs or len(runs) % 2:
        return None
    pairs = []
    for a, b in zip(runs[::2], runs[1::2]):
        if {a["case"], b["case"]} != {"N", "U"} or a["block"] != b["block"]:
            return None
        n, u = (a, b) if a["case"] == "N" else (b, a)
        pairs.append(
            dict(
                order=a["case"] + b["case"],
                wall=u["wall"] - n["wall"],
                dit=u["dit"]["seconds"] - n["dit"]["seconds"],
            )
        )
    return dict(
        pairs=pairs,
        mean_delta=mean(p["wall"] for p in pairs),
        mean_dit_delta=mean(p["dit"] for p in pairs),
        wins=sum(p["wall"] < 0 for p in pairs),
    )


def analyze(folder):
    info = json.loads((folder / "runs.json").read_text())
    rows = [json.loads(s) for s in (folder / "samples.jsonl").read_text().splitlines()]
    sampling = check_samples(rows, info["interval"])
    order, blocks, pause = info["order"], info["blocks"], info["pause"]
    require(
        order
        and not set(order) - CASES.keys()
        and blocks >= 1
        and math.isfinite(pause)
        and pause >= 0
        and len(order) * blocks == len(info["runs"])
        and info["inputs"] == FILES,
        "Invalid plan, inputs or incomplete run count",
    )
    results, gaps = [], []
    start = info["runs"][0]["events"]["start"]
    for idx, item in enumerate(info["runs"]):
        i, j = divmod(idx, len(order))
        case = order[j]
        name = f"{i+1:02d}-{j+1:02d}-{case}"
        require(item["name"] == name and item["case"] == case, "Reordered launches")
        require(
            item["binary"] == info["binaries"][CASES[case][0]] and re.fullmatch("[a-f0-9]{64}", item["binary"]),
            "Binary changed during run",
        )
        events = item["events"]
        if idx:
            gap = events["start"] - end
            require(gap >= 0 and (j or gap >= pause - 0.005), "Overlap or missing pause")
            if not j and gap:
                gaps.append(window(rows, end, events["start"]))
        end = events["end"]
        path = folder / name
        require(digest(path.with_suffix(".png")) == TOKYO, f"Changed PNG in {name}")
        meta = json.loads(path.with_suffix(".json").read_text())
        log = path.with_suffix(".log").read_text()
        require(
            re.search(rf"^\[INFO\] Saved native PNG to (?:.*/)?{name}\.png \(1824x1216 RGBA\)$", log, re.M),
            "Log belongs to a different output",
        )
        wall, steps = check_generation(meta, log, case, events)
        policy = check_policy(log, case, events, steps)

        def ending(at, duration):
            return window(rows, events[at] - duration, events[at])

        if policy:
            per_step = [window(rows, step["start"], step["end"]) for step in policy["steps"]]
            dit = window(rows, per_step[0]["start"], per_step[-1]["end"])
        else:
            # The CLI emits the aggregate just after copying the final latent.
            # Reconstruct earlier boundaries from measured step lengths.
            per_step = [
                window(rows, events["dit"] - sum(steps[k:]), events["dit"] - sum(steps[k + 1 :]))
                for k in range(8)
            ]
            dit = ending("dit", meta["dit_total_s"])
        results.append(
            dict(
                name=name,
                case=case,
                block=i + 1,
                position=j + 1,
                wall=wall,
                te=meta["te_run_ms"] / 1000,
                setup=meta["setup_s"],
                gate_upload_s=gate_upload(log, meta["setup_s"]) if case in ("Q", "N", "U") else None,
                png=events["png"] - events["start"],
                process=window(rows, events["start"], end),
                dit=dit,
                policy=policy,
                vae=ending("vae", meta["vae_run_ms"] / 1000),
                steps=per_step,
            )
        )
    span = end - start
    return dict(
        runs=results,
        paired_qos=paired_qos(results),
        pauses=gaps,
        before=window(rows, start - 4, start),
        after=window(rows, end, end + 4),
        elapsed=span,
        seconds_per_image=span / len(results),
        median_wall=median(r["wall"] for r in results),
        images_per_minute=60 * len(results) / span,
        monitor=info["monitor"],
        samples=len(rows),
        **sampling,
        max_delay=max(abs(x["delay"]) for x in rows),
        ac_all=all(x["ac"] for x in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = analyze(args.folder)
    print(
        f"{report['samples']} samples, {report['long_intervals']} intervals over 1.5 periods, "
        f"longest {1000 * report['max_interval']:.1f} ms"
    )
    print("run      wall_s  setup_s  dit_s  vae_s  dit_MHz  busy_%  gpu_W  gpu_C  busy_Mcycles")
    for r in report["runs"]:
        d = r["dit"]
        print(
            f"{r['name']} {r['wall']:7.2f} {r['setup']:8.3f} {d['seconds']:6.2f} {r['vae']['seconds']:6.2f}"
            f" {d['mhz']:8.1f} {100*d['active']:7.2f} {d['gpu_w']:6.2f} {d['gpu_c']:6.2f} {d['mcycles']:12.1f}"
        )
    print(
        f"Median wall {report['median_wall']:.2f} s, {report['seconds_per_image']:.2f} s/image including gaps"
    )
    if paired := report["paired_qos"]:
        print(
            f"User-initiated minus normal, {paired['wins']}/{len(paired['pairs'])} wall wins, "
            f"mean wall {paired['mean_delta']:+.3f} s, mean DiT {paired['mean_dit_delta']:+.3f} s"
        )
    if args.json_out:
        write(args.json_out, report)
