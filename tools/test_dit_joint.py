"""Offline coverage, scheduling and interaction checks for the joint DiT trial."""
from collections import Counter
from itertools import permutations
import unittest

from analyze_dit_pipeline import paired_processes
from analyze_dit_sustained import check_layout
from bench_dit_joint import LAYOUTS, STUDIES, compare, effects, order, passes


def synthetic(study):
    # A missing warm-up exclusion or an unbalanced position changes the totals.
    ms = {"Q": 100, "H": 90, "V": 85, "J": 78}
    lines, steps = [], []
    t = 1_000
    for s in range(8):
        start = t
        stamps = {code: [] for code in ms}
        arms = order(s, study)
        for pos in range(-2 if s == 0 else 0, 8):
            key = arms[pos] if pos >= 0 else "QJ"[pos + 2]
            duration = ms[key] + pos % 4 if pos >= 0 else 900
            lines.append(
                f"[joint] step={s+1} rep={pos//4} mode={LAYOUTS[key]} "
                f"start={t/1000:.9f} end={(t+duration)/1000:.9f} ms={duration:.4f}"
            )
            if pos >= 0:
                stamps[key].append(f"{duration:.4f}")
            t += duration
        sums = " ".join(f"{mode}={','.join(stamps[k])}" for k, mode in LAYOUTS.items())
        lines.append(f"[steps-ms] step={s+1} elements=554496 exact=1 {sums}")
        steps.append(t - start)
    return "\n".join(lines), steps


def series(study):
    log, elapsed = synthetic(study)
    rows = passes(log, study, elapsed)
    for r in rows:
        r["gpu"] = dict(mcycles=1000 * r["seconds"])
    return dict(study=study, records=rows, binary="test")


class JointTests(unittest.TestCase):
    def test_positions_and_predecessors(self):
        for study in STUDIES:
            first = [order(s, study)[:4] for s in range(4)]
            pairs = Counter(pair for arm in first for pair in zip(arm, arm[1:]))
            self.assertEqual(pairs, Counter(permutations("QHVJ", 2)))
            for seq in first:
                self.assertEqual(set(seq), set("QHVJ"))
        for step in range(8):
            for arm in LAYOUTS:
                positions = [
                    i % 4 for phase in STUDIES for i, code in enumerate(order(step, phase)) if code == arm
                ]
                self.assertCountEqual(positions, range(4))

    def test_interaction_and_means(self):
        self.assertEqual(effects(dict(Q=12, H=9, V=10, J=7))["interaction"], 0)
        a, b = map(series, STUDIES)
        report = compare([a, b])
        self.assertAlmostEqual(report["seconds"]["totals"]["Q"], 8 * 0.1015)
        self.assertAlmostEqual(report["seconds"]["delta"]["joint"], -8 * 0.022)
        self.assertAlmostEqual(report["mcycles"]["delta"]["interaction"], 8 * 3)
        self.assertEqual(report["seconds"]["wins"]["J"], 8)
        with self.assertRaises(ValueError):
            compare([a, a])
        with self.assertRaises(ValueError):
            compare([a, {**b, "binary": "other"}])
        b["records"][2]["slot"] = 1
        with self.assertRaises(ValueError):
            compare([a, b])

    def test_reject_corrupt_passes(self):
        log, steps = synthetic(STUDIES[0])
        for old, new in [
            ("rep=-1", "rep=0"), ("mode=qkv-fused", "mode=i8-tuned"),
            ("step=2", "step=1"), ("elements=554496", "elements=1"),
            ("exact=1", "exact=0"), ("ms=900", "ms=0"), ("end=1.900", "end=0.900"),
            ("qkv-fused=100", "qkv-fused=101"),
        ]:
            self.assertIn(old, log)
            with self.assertRaises(ValueError):
                passes(log.replace(old, new, 1), STUDIES[0], steps)
        with self.assertRaises(ValueError):
            passes(log, STUDIES[1], steps)
        with self.assertRaises(ValueError):
            order(0, "joint-missing")
        with self.assertRaises(ValueError):
            passes(log, STUDIES[0], [0] * 8)

    def test_layout_coverage(self):
        h = "[check] sdpa_blocks=256\n"
        v = "[check] residual_calls=512\n[check] vector_gates=256\n"
        for code, log in (("Q", ""), ("H", h), ("V", v), ("J", h + v)):
            check_layout(log, code)
            for bad in (log + h, log + v, log + "[joint]"):
                with self.assertRaises(ValueError):
                    check_layout(bad, code)
        for bad in (v, h, h + v.replace("512", "511")):
            with self.assertRaises(ValueError):
                check_layout(bad, "J")

    def test_reversed_fresh_pairs(self):
        q = dict(case="Q", block=1, wall=20, png=19.9, setup=1, dit=dict(seconds=16, mcycles=900))
        j = dict(case="J", block=1, wall=18, png=17.9, setup=1, dit=dict(seconds=15, mcycles=920))
        result = paired_processes([q, j, j, q], "Q", LAYOUTS)
        self.assertEqual(result["mean_delta"]["wall"], -2)
        self.assertEqual(result["wins"]["mcycles"], 0)
        self.assertIsNone(paired_processes([q, {**j, "case": "C"}], "Q", LAYOUTS))


if __name__ == "__main__":
    unittest.main()
