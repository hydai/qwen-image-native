"""Offline checks for the fused SDPA and INT8 store experiment."""
from itertools import permutations
import unittest

from analyze_dit_pipeline import (
    COMBO_ARMS, GRAPH_ARMS, GRAPH_TRIPLET, TILE_ARMS, TILE_TRIPLET, TOKEN_ARMS, TOKEN_TRIPLET, TRIPLET,
    blocks, check_pipelines, library_ms, matched_steps, summarize, tiles_vs_panel,
)
from bench_dit_combo import (
    COMPILED_ORDERS, GRAPH_ORDERS, ORDERS, TILE_ORDERS, TOKEN_ORDERS, compare, duplicate_effect, study,
)
from bench_dit_sustained import CASES, COMBOS
from test_dit_pipeline import sweep_records


def combo_states(tokens=False):
    lines = []
    modes = ("base", "out4", "down4", "resid4", "stores4") if tokens else ("base", "heads", "down4", "combined", "full4")
    for name in modes:
        kernels = (
            "qkv_local_grouped",
            "out_v4" if name in ("out4", "resid4", "stores4", "full4") else "project_int8",
            "guvec4" if name in ("stores4", "full4") else "gate_paired_grouped",
            "project_int8_wide_down" if name in ("base", "heads", "out4") else "down_v4",
        )
        for i, kernel in enumerate(kernels):
            lines.append(f"[pipeline-state] mode={name} kernel={kernel} simd=32 max=1024 "
                         f"required=0x0x0 bytes={16384 if i == 1 else 32768}")
    return "\n".join(lines) + "\n[combo] prefix_qkv=32 prefix_gate=31 "


def graph_states(token, one, four, gate):
    lines = []
    for name in ("base", "tokenall", "headall", "head1", "head4"):
        up = "guvec4" if name in ("tokenall", "headall") else "gate_paired_grouped"
        for i, kernel in enumerate(("qkv_local_grouped", "out_v4", up, "down_v4")):
            lines.append(f"[pipeline-state] mode={name} kernel={kernel} simd=32 max=1024 "
                         f"required=0x0x0 bytes={16384 if i == 1 else 32768}")
    total = token + one + four
    return ("\n".join(lines) + f"\n[layout] token1={token} head1={one} head4={four}\n"
            f"[combo] prefix_qkv=32 prefix_gate=31 token={token} heads={one+four} rotate_out={token} "
            f"rotate_heads={one+four} out_v4={total} guvec4={gate} down_v4={total}\n")


def tile_states(counts):
    lines = []
    names = ("base", "row8", "mortonN", "panel8", "mortonM")
    for name in names:
        gate, down = ("guvec4", "down_v4") if name == "base" else ("gate_" + name, "down_" + name)
        for i, kernel in enumerate(("qkv_local_grouped", "out_v4", gate, down)):
            lines.append(f"[pipeline-state] mode={name} kernel={kernel} simd=32 max=1024 "
                         f"required=0x0x0 bytes={16384 if i == 1 else 32768}")
    lines.append("[tiles] " + " ".join(f"{k}={n}" for k, n in zip(names, counts)))
    total = sum(counts)
    lines.append(f"[combo] prefix_qkv=32 prefix_gate=31 token={total} heads=0 rotate_out={total} "
                 f"rotate_heads=0 out_v4={total} guvec4={counts[0]} down_v4={counts[0]}")
    return "\n".join(lines) + "\n"


def steps():
    # Explicit Latin squares, including both directions and all initial positions.
    orders = ("acfcfafac", "caffcaafc", "facacfcfa", "afccaffca", "cfafacacf", "fcaafccaf")
    lines = []
    now = 1
    elapsed = []
    for step in range(8):
        start = now
        order = orders[step % len(orders)]
        for slot, case in enumerate(("acf" if step == 0 else "") + order, -3 if step == 0 else 0):
            end = now + {"a": 100, "c": 90, "f": 80}[case] * 1_000_000
            lines.append(f"[pipeline-step] step={step+1} slot={slot} mode={COMBOS[case]} start={now} end={end}")
            now = end
        elapsed.append((now-start)/1e6)
    return "\n".join(lines) + "\n", elapsed


class ComboTests(unittest.TestCase):
    def test_independent_orders(self):
        self.assertCountEqual(ORDERS, ["".join(p) for p in permutations("acf")])
        for first, second in zip(ORDERS[::2], ORDERS[1::2]):
            self.assertEqual(first, second[::-1])
        # A faster median can coexist with a slower mean. Pair losses
        # need to remain in the total, even for extreme differences.
        rows = [{"base": {"png": a}, "combined": {"png": b}}
                for a, b in [(30, 25), (20, 18), (24, 37)]]
        pair = compare(rows, "base", "combined", ("png",))["png"]
        self.assertEqual(pair["wins"], 2)
        self.assertEqual(pair["deltas"], [5, 2, -13])
        self.assertAlmostEqual(pair["pct"], -600 / 74)
        self.assertEqual(pair["median_saved"], 2)
        self.assertEqual(pair["saved"], -2)

    def test_tile_orders(self):
        study_mode, triplet, orders, labels = study(False, False, tiles=True)
        self.assertEqual(study_mode, "tile-triplets")
        self.assertEqual(triplet, ("base", "panel8", "mortonM"))
        self.assertEqual(orders, TILE_ORDERS)
        self.assertEqual(tuple(labels[k] for k in "lpz"), triplet)
        self.assertCountEqual(orders, ["".join(p) for p in permutations("lpz")])
        for first, second in zip(orders[::2], orders[1::2]):
            self.assertEqual(first, second[::-1])
        for key in ("compiled", "layouts", "tokens"):
            with self.assertRaises(ValueError):
                study(**{"tokens": False, "layouts": False, "tiles": True, key: True})

    def test_tile_launches(self):
        for i, code in enumerate("lqspz"):
            mode = "tile-" + ("base", "row8", "mortonN", "panel8", "mortonM")[i]
            self.assertEqual(CASES[code], ("bench_dit_combo_metallib", "--dit-fused", "--pipeline-experiment", mode))
            data = (tile_states([256 if j == i else 0 for j in range(5)]) +
                    f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024\n")
            check_pipelines(data, mode, combo=True)
            for marker in ("[tiles]", "base=", "mortonM=", "guvec4=", "down_v4=", "kernel=gate_panel8",
                           "kernel=down_mortonN", "kernel=gate_row8", "rotate_out=", "prefix_gate="):
                with self.assertRaises(ValueError):
                    check_pipelines(data.replace(marker, marker + "1", 1), mode, combo=True)
        with self.assertRaises(ValueError):
            check_pipelines(data.replace("mortonM=256", "mortonM=0").replace("panel8=0", "panel8=256"),
                            mode, combo=True)

    def test_tile_replay(self):
        log, elapsed = steps()
        log = log.replace("combined", "panel8").replace("full4", "mortonM")
        marker = (tile_states([800, 0, 0, 800, 800]) +
                  "[pipeline] mode=tile-triplets forwards=75 samples=0 projections=9600\n")
        check_pipelines(marker + log, "tile-triplets", combo=True)
        r = matched_steps(log, "tile-triplets", elapsed)
        for key, expected in zip(TILE_TRIPLET, (0.8, 0.72, 0.64)):
            self.assertAlmostEqual(r["totals"][key], expected)
        with self.assertRaises(ValueError):
            matched_steps(log.replace("mortonM", "mortonN", 1), "tile-triplets", elapsed)

    def test_tiles_vs_panel(self):
        # A different dynamic base time must not affect this contrast.
        rows = [{"ms": {name: dict.fromkeys(("gate", "down", "mlp", "wall"), value)
                        for name, value in zip(TILE_ARMS, (4, 12, 10, 8, 6, 4))}}]
        result = tiles_vs_panel(rows)
        self.assertEqual(result["mortonM"]["mlp"], {"saving_pct": 25, "wins": 1})
        self.assertEqual(result["row8"]["gate"], {"saving_pct": -50, "wins": 0})
        self.assertEqual(result["mortonN"]["down"], {"saving_pct": -25, "wins": 0})

    def test_tile_sweeps(self):
        for shift, mode in ((0, "tile-sweep"), (4, "tile-sweep-shift")):
            log = (tile_states([512, 128, 128, 128, 128]) +
                   f"[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n" +
                   sweep_records(shift, TILE_ARMS).replace("wall=21", "wall=21 rotate=0.5"))
            check_pipelines(log, mode, combo=True)
            stats = summarize(blocks(log, shift, TILE_ARMS), TILE_ARMS)
            self.assertEqual(stats["mlp"]["reference_ms"], 12)
            with self.assertRaises(ValueError):
                check_pipelines(log.replace("mortonN=128", "mortonN=0"), mode, combo=True)

    def test_compiled_orders(self):
        mode, triplet, orders, labels = study(False, False, compiled=True)
        self.assertEqual(mode, "layout-controls")
        self.assertEqual(triplet, ("base", "head1", "repeat"))
        self.assertEqual(labels, {"u": "base", "e": "repeat", "k": "head1", "i": "source"})
        self.assertEqual(orders, COMPILED_ORDERS)
        self.assertCountEqual([s.replace("i", "") for s in orders], ["".join(p) for p in permutations("uke")])
        for first, second in zip(orders[::2], orders[1::2]):
            self.assertEqual(first, second[::-1])
        for order in orders:
            self.assertCountEqual(order, "ueki")
            self.assertEqual(abs(order.index("i") - order.index("k")), 1)
        for a, b in ("ki", "ue"):
            self.assertCountEqual([s.index(a) for s in orders], [s.index(b) for s in orders])
        self.assertEqual(CASES["u"], CASES["e"])
        self.assertEqual(CASES["u"], ("bench_dit_combo_metallib", *CASES["t"][1:]))
        self.assertEqual(CASES["k"], ("bench_dit_combo_metallib", *CASES["i"][1:]))
        with self.assertRaises(ValueError):
            study(False, True, compiled=True)

    def test_control_replay(self):
        log, elapsed = steps()
        log = log.replace("combined", "head1").replace("full4", "repeat")
        marker = (graph_states(1600, 800, 0, 0) +
                  "[pipeline] mode=layout-controls forwards=75 samples=0 projections=9600\n")
        check_pipelines(marker + log, "layout-controls", combo=True)
        result = matched_steps(log, "layout-controls", elapsed)
        self.assertAlmostEqual(result["totals"]["repeat"], 0.64)
        self.assertAlmostEqual(result["totals"]["head1"], 0.72)
        with self.assertRaises(ValueError):
            check_pipelines(marker.replace("head4=0", "head4=800") + log, "layout-controls", combo=True)
        with self.assertRaises(ValueError):
            matched_steps(log.replace("repeat", "base", 1), "layout-controls", elapsed)

    def test_duplicate_control_gap(self):
        rows = [dict(base=dict(png=a), repeat=dict(png=b), head1=dict(png=c))
                for a, b, c in ((31, 33, 29), (30, 36, 32), (28, 26, 28), (27, 27, 31))]
        result = duplicate_effect(rows, ("png",))["png"]
        self.assertEqual(result["control_gaps"], [2, 6, 2, 0])
        self.assertEqual(result["deltas"], [3, 1, -1, -4])
        self.assertEqual(result["median_gap"], 2)
        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["beats_both"], 1)
        self.assertEqual(result["loses_both"], 1)
        self.assertEqual(result["beats_gap"], 1)
        self.assertAlmostEqual(result["pct"], -100 / 119)

    def test_actual_library(self):
        line = "[Metal] Kernel library=metallib, library and initial pipeline 3.105 ms\n"
        self.assertEqual(library_ms(line, "metallib"), 3.105)
        source = line.replace("metallib", "source")
        for bad in ("", source, line + source, line + line, line.replace("3.105", "nan"), line.replace("3.105", "0")):
            with self.assertRaises(ValueError):
                library_ms(bad, "metallib")
        with self.assertRaises(ValueError):
            library_ms(line, "source")

    def test_layout_orders(self):
        self.assertCountEqual(GRAPH_ORDERS, ["".join(p) for p in permutations("tij")])
        for first, second in zip(GRAPH_ORDERS[::2], GRAPH_ORDERS[1::2]):
            self.assertEqual(first, second[::-1])
        with self.assertRaises(ValueError):
            study(True, True)

    def test_layout_launches(self):
        for code, name in zip("tmnij", ("base", "tokenall", "headall", "head1", "head4")):
            mode = "layout-" + name
            self.assertEqual(CASES[code], ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", mode))
            data = (graph_states(*(256 if code in group else 0 for group in ("tm", "i", "jn", "mn"))) +
                    f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024\n")
            check_pipelines(data, mode, combo=True)
            for bad in ("[layout]", "token1=", "head1=", "head4=", "rotate_heads=", "out_v4=", "down_v4=",
                        "guvec4=", "kernel=guvec4", "kernel=out_v4"):
                with self.assertRaises(ValueError):
                    check_pipelines(data.replace(bad, bad + "1", 1), mode, combo=True)
            if code == "i":
                with self.assertRaises(ValueError):
                    check_pipelines(data.replace("head1=256 head4=0", "head1=0 head4=256"), mode, combo=True)
            with self.assertRaises(ValueError):
                check_pipelines(data.replace("layout-", "token-"), "token-" + name, combo=True)

    def test_layout_triplets(self):
        log, elapsed = steps()
        log = log.replace("combined", "head1").replace("full4", "head4")
        marker = (graph_states(800, 800, 800, 0) +
                  "[pipeline] mode=layout-triplets forwards=75 samples=0 projections=9600\n")
        check_pipelines(marker + log, "layout-triplets", combo=True)
        result = matched_steps(log, "layout-triplets", elapsed)
        for key, expected in zip(GRAPH_TRIPLET, (0.8, 0.72, 0.64)):
            self.assertAlmostEqual(result["totals"][key], expected)
        with self.assertRaises(ValueError):
            matched_steps(log.replace("head1", "head4", 1), "layout-triplets", elapsed)

    def test_layout_sweeps(self):
        for shift, mode in ((0, "layout-sweep"), (4, "layout-sweep-shift")):
            data = (graph_states(640, 128, 256, 256) +
                    f"[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n" +
                    sweep_records(shift, GRAPH_ARMS).replace("wall=21", "wall=21 rotate=0.5"))
            check_pipelines(data, mode, combo=True)
            rows = blocks(data, shift, GRAPH_ARMS)
            stats = summarize(rows, GRAPH_ARMS)
            self.assertEqual(stats["attention"]["reference_ms"], 4.5)
            self.assertEqual(stats["sdpa_rotate"]["reference_ms"], 3.5)
            # The median of sums can differ from the sum of the medians.
            timings = iter(((1, 1), (2, 2), (3, 1), (3, 0.5)))
            lines = data.splitlines()
            for i, line in enumerate(lines):
                if "block=0 " in line and "mode=base " in line:
                    sdpa, rotate = next(timings)
                    lines[i] = line.replace("sdpa=3", f"sdpa={sdpa}").replace("rotate=0.5", f"rotate={rotate}")
            sample = next(r for r in blocks("\n".join(lines), shift, GRAPH_ARMS) if r["block"] == 0)
            self.assertEqual(sample["ms"]["base"]["sdpa_rotate"], 3.75)
            with self.assertRaises(ValueError):
                check_pipelines(data.replace("guvec4=256", "guvec4=128"), mode, combo=True)

    def test_token_launches(self):
        self.assertCountEqual(TOKEN_ORDERS, ["".join(p) for p in permutations("brv")])
        for first, second in zip(TOKEN_ORDERS[::2], TOKEN_ORDERS[1::2]):
            self.assertEqual(first, second[::-1])
        for arm, name in zip("bowrv", ("base", "out4", "down4", "resid4", "stores4")):
            mode = "token-" + name
            self.assertEqual(CASES[arm], ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", mode))
            data = (combo_states(True) + "token=256 heads=0 rotate_out=256 rotate_heads=0 "
                    f"out_v4={256 if arm in 'orv' else 0} guvec4={256 if arm == 'v' else 0} "
                    f"down_v4={256 if arm in 'wrv' else 0}\n"
                    f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024\n")
            check_pipelines(data, mode, combo=True)
            for bad in ("heads=", "rotate_out=", "out_v4=", "guvec4=", "down_v4=", "kernel=out_v4"):
                with self.assertRaises(ValueError):
                    check_pipelines(data.replace(bad, bad + "1", 1), mode, combo=True)
            with self.assertRaises(ValueError):
                check_pipelines(data.replace("token-", ""), name, combo=True)

    def test_token_triplets(self):
        log, elapsed = steps()
        log = log.replace("combined", "resid4").replace("full4", "stores4")
        marker = (combo_states(True) + "token=2400 heads=0 rotate_out=2400 rotate_heads=0 "
                  "out_v4=1600 guvec4=800 down_v4=1600\n"
                  "[pipeline] mode=token-triplets forwards=75 samples=0 projections=9600\n")
        check_pipelines(marker + log, "token-triplets", combo=True)
        result = matched_steps(log, "token-triplets", elapsed)
        for key, expected in zip(TOKEN_TRIPLET, (0.8, 0.72, 0.64)):
            self.assertAlmostEqual(result["totals"][key], expected)
        with self.assertRaises(ValueError):
            matched_steps(log.replace("resid4", "combined", 1), "token-triplets", elapsed)

    def test_token_sweeps(self):
        for shift, mode in ((0, "token-sweep"), (4, "token-sweep-shift")):
            data = (combo_states(True) + "token=1024 heads=0 rotate_out=1024 rotate_heads=0 "
                    "out_v4=384 guvec4=128 down_v4=384\n" +
                    f"[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n" +
                    sweep_records(shift, TOKEN_ARMS).replace("wall=21", "wall=21 rotate=0.5"))
            check_pipelines(data, mode, combo=True)
            rows = blocks(data, shift, TOKEN_ARMS)
            self.assertEqual(summarize(rows, TOKEN_ARMS)["attention"]["reference_ms"], 4.5)
            with self.assertRaises(ValueError):
                check_pipelines(data.replace("guvec4=128", "guvec4=384"), mode, combo=True)

    def test_launches(self):
        for arm, expected in zip("ahdcf", ("base", "heads", "down4", "combined", "full4")):
            self.assertEqual(CASES[arm], ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", expected))
            head = 256 if arm in "hcf" else 0
            extra = 256 if arm == "f" else 0
            data = (combo_states() +
                    f"token={256-head} heads={head} rotate_out={256-head} rotate_heads={head} "
                    f"out_v4={extra} guvec4={extra} down_v4={256 if arm in 'dcf' else 0}\n"
                    f"[pipeline] mode={expected} forwards=8 samples=0 projections=1024\n")
            check_pipelines(data, expected, combo=True)
            for bad in ("prefix_gate=", "rotate_heads=", "token=", "out_v4=", "guvec4=", "down_v4=",
                        "kernel=out_v4", "simd=32", "projections="):
                with self.assertRaises(ValueError):
                    check_pipelines(data.replace(bad, bad+"9", 1), expected, combo=True)
            with self.assertRaises(ValueError):
                check_pipelines(data, expected)
            with self.assertRaises(ValueError):
                check_pipelines(data, expected, combo=True, stores=True)

    def test_triplets(self):
        log, elapsed = steps()
        marker = (combo_states() + "token=800 heads=1600 rotate_out=800 rotate_heads=1600 "
                  "out_v4=800 guvec4=800 down_v4=1600\n"
                  "[pipeline] mode=triplets forwards=75 samples=0 projections=9600\n")
        check_pipelines(marker + log, "triplets", combo=True)
        result = matched_steps(log, "triplets", elapsed)
        self.assertEqual(result["wins"], {"combined": 8, "full4": 8})
        for key, expected in zip(TRIPLET, (0.8, 0.72, 0.64)):
            self.assertAlmostEqual(result["totals"][key], expected)
        for row in result["steps"]:
            timed = [v["mode"] for v in row["intervals"] if v["slot"] >= 0]
            for position in range(3):
                self.assertCountEqual(timed[position::3], TRIPLET)
        for a, b in (("slot=-3", "slot=-2"), ("slot=0", "slot=1"), ("step=8", "step=0"),
                     ("mode=full4", "mode=base"), ("start=1 ", "start=999999999 ")):
            with self.assertRaises(ValueError):
                matched_steps(log.replace(a, b, 1), "triplets", elapsed)
        with self.assertRaises(ValueError):
            matched_steps(log, "triplets", [1] * 8)

    def test_rotation_cost_and_coverage(self):
        for shift, mode in ((0, "sweep"), (4, "sweep-shift")):
            log = (combo_states() + "token=640 heads=384 rotate_out=640 rotate_heads=384 "
                   "out_v4=128 guvec4=128 down_v4=384\n" +
                   f"[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n" +
                   sweep_records(shift, COMBO_ARMS).replace("wall=21", "wall=21 rotate=0.5"))
            check_pipelines(log, mode, combo=True)
            result = summarize(blocks(log, shift, COMBO_ARMS), COMBO_ARMS)
            self.assertEqual(result["attention"]["reference_ms"], 4.5)
            self.assertEqual(result["mlp"]["reference_ms"], 12)
            for bad in ("", " rotate=nan", " rotate=5", " rotate=0.5 rotate=1"):
                with self.assertRaises(ValueError):
                    blocks(log.replace(" rotate=0.5", bad, 1), shift, COMBO_ARMS)


if __name__ == "__main__":
    unittest.main()
