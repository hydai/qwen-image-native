"""Offline checks for the TE load experiment."""
from itertools import permutations
from pathlib import Path
import unittest

from analyze_dit_sustained import check_te_load, paired_te
from bench_dit_sustained import TE_CASES, te_checkpoint
from bench_te_load import ADAPTIVE, ORDERS


def marker(case, resident=0, calls=None):
    order = list(range(36))
    if case in "ST":
        order.sort(key=str)
    if calls is None:
        calls = 828 if case in "RT" else 0
    return (
        f"[te-load] mode={TE_CASES[case]} seconds=1.1 resident={resident} samples=1805 sample_ms=1.2 "
        f"calls={calls} bytes={calls * 8 * 2**20} advise_ms={0.3 * calls} minflt=6 majflt=2 "
        f"order={','.join(map(str, order))}\n"
    )


class LoadTests(unittest.TestCase):
    def test_screen_balances_positions_and_predecessors(self):
        for column in zip(*ORDERS):
            self.assertCountEqual(column, "LRST")
        pairs = [pair for row in ORDERS for pair in zip(row, row[1:])]
        self.assertCountEqual(pairs, permutations("LRST", 2))
        for column in zip(*ADAPTIVE):
            self.assertCountEqual(column, "LA")

    def test_all_four_arms(self):
        for case in "LRST":
            counts = check_te_load(marker(case), case, True)
            self.assertEqual(counts["bytes"], 6945767424 if case in "RT" else 0)

    def test_adaptive_coverage(self):
        for resident, calls in [(0, 828), (1805, 0), (1005, 400)]:
            line = marker("A", resident, calls)
            self.assertEqual(check_te_load(line, "A", False)["calls"], calls)
        for resident, calls in [(0, 827), (1805, 1), (1005, 200), (1005, 801)]:
            with self.assertRaises(ValueError):
                check_te_load(marker("A", resident, calls), "A", False)

    def test_unexpected_input_or_counters(self):
        good = marker("R")
        for bad in (
            "",
            good + good,
            marker("S"),
            marker("R", resident=1),
            marker("R", calls=827),
            good.replace("0,1,2", "0,2,1"),
            good.replace("6945767424", "6945767425"),
            good.replace("1.1 ", "nan "),
            good.replace("1.2 ", "2000 "),
            good.replace("calls=", "calls=0 calls="),
            good.replace("majflt=2 ", ""),
        ):
            with self.assertRaises(ValueError):
                check_te_load(bad, "R", True)

    def test_paired_differences_ignore_launch_order(self):
        control = dict(
            case="L", block=1, wall=20, png=19, setup=5, te_load=dict(seconds=3), dit=dict(seconds=12)
        )
        trial = dict(case="A", block=1, wall=21, png=20, setup=3, te_load=dict(seconds=1), dit=dict(seconds=15))
        other = {**trial, "case": "R"}
        result = paired_te([control, trial, {**trial, "wall": 19}, control])
        self.assertEqual([p["order"] for p in result["pairs"]], ["LA", "AL"])
        self.assertEqual(result["wins"], dict(te_load=2, setup=2, dit=0, png=0, wall=1))
        self.assertEqual(result["median_delta"], dict(te_load=-2, setup=-2, dit=3, png=1, wall=0))
        self.assertEqual(paired_te([other, control])["candidate"], "R")
        for sequence in (
            [control, trial, control],
            [control, control, trial, trial],
            [control, trial, other, control],
            [control, {**trial, "block": 2}],
            [other, trial],
        ):
            self.assertIsNone(paired_te(sequence))

    def test_regular_run_uses_original_checkpoint(self):
        with te_checkpoint(Path("unused"), False) as extra:
            self.assertEqual(extra, [])


if __name__ == "__main__":
    unittest.main()
