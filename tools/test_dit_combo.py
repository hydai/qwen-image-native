"""Offline checks for the fused SDPA and INT8 store experiment."""
from itertools import permutations
import unittest

from analyze_dit_pipeline import (
    COMBO_ARMS, TOKEN_ARMS, TOKEN_TRIPLET, TRIPLET, blocks, check_pipelines, matched_steps, summarize,
)
from bench_dit_combo import ORDERS, TOKEN_ORDERS, compare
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
