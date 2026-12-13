"""Offline coverage and integrity checks for the paired gate replay."""
from itertools import permutations
import unittest

from analyze_dit_strassen import CASES, ORDERS, compare_launches, summarize
from bench_dit_sustained import STRASSEN


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.groups = []
        for order in ORDERS:
            runs = []
            for case in order:
                t = {"E": 10, "Z": 12, "x": 14, "y": 13}[case]
                runs.append(dict(case=case, png=t, process=dict(seconds=t + .1),
                                 dit=dict(seconds=t - 2, mcycles=t * 100)))
            self.groups.append(runs)

    def test_position_and_predecessor_balance(self):
        self.assertEqual([STRASSEN[c] for c in CASES], ["base", "full", "local32", "local64"])
        for column in zip(*ORDERS):
            self.assertCountEqual(column, CASES)
        self.assertCountEqual([p for row in ORDERS for p in zip(row, row[1:])], permutations(CASES, 2))
        changes = compare_launches(self.groups)["changes"]
        self.assertEqual(changes["yZ"]["png"]["mean"], 1)
        self.assertEqual(changes["yx"]["mcycles"]["wins"], 4)
        self.assertEqual(changes["xE"]["png"]["change_pct"], 40)

    def test_reject_missing_and_swapped_launches(self):
        with self.assertRaises(ValueError):
            compare_launches(self.groups[:-1])
        self.groups[1][2], self.groups[1][3] = self.groups[1][3], self.groups[1][2]
        with self.assertRaises(ValueError):
            compare_launches(self.groups)


class LocalReplayTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for block in (0, 16, 31):
            self.rows.append(f"[local-check] block={block} tiles=32,64 int32=212926464 bf16=106463232")
            self.rows.extend(f"[local-low] block={block} round={i} planes=3 local32=4 local64={1+i}"
                             for i in range(3))
            self.rows.extend(f"[local-gate] block={block} order={order} fused=5 planes=7 local32={i+1} local64=8"
                             for i, order in enumerate(("0132", "1203", "2310", "3021")))

    def test_complete_local_replay(self):
        blocks = summarize(self.rows, local=True)
        self.assertEqual([b["block"] for b in blocks], [0, 16, 31])
        self.assertEqual(blocks[0]["median_ms"]["low_local64"], 2)
        self.assertEqual(blocks[2]["median_ms"]["local32"], 2.5)

    def test_reject_incomplete_or_mixed_local_run(self):
        text = "\n".join(self.rows)
        for before, after in (("tiles=32,64", "tiles=64"), ("round=1", "round=2"), ("1203", "0132"),
                              ("local32=4", "planes=4"), ("local64=8", "local64=inf"),
                              ("int32=212926464", "int32=1")):
            with self.subTest(before=before), self.assertRaises(ValueError):
                summarize(text.replace(before, after, 1).splitlines(), local=True)
        for rows in (self.rows[:-1], self.rows + ["[pair] block=31"]):
            with self.assertRaises(ValueError):
                summarize(rows, local=True)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in (0, 16, 31):
            rows.extend((
                f"[carry] block={i} side=x count=20 codes=44359680 max=5",
                f"[carry] block={i} side=w count=20 codes=125829120 max=7",
            ))
            for order, ms in zip(("AB", "BA", "BA", "AB"), (1, 2, 3, 100)):
                rows.extend((
                    f"[pair] block={i} order={order} fused_ms={ms} strassen_ms=4 int32=212926464 bf16=106463232",
                    f"[stage] block={i} dense_ms=1 prepare_ms=2 seven_ms=3 fix_x_ms=4 fix_w_ms=5 gate_ms=6 partial_ms=7",
                ))
        self.rows = rows

    def test_four_samples_and_two_carry_distributions(self):
        blocks = summarize(self.rows)
        self.assertEqual([b["block"] for b in blocks], [0, 16, 31])
        self.assertEqual(blocks[1]["median_ms"]["fused"], 2.5)
        self.assertEqual(blocks[2]["median_ms"]["partial"], 7)
        self.assertEqual(blocks[0]["carry"]["w"]["max"], 7)

    def test_reject_partial_malformed_and_reordered_data(self):
        text = "\n".join(self.rows)
        for old, new in (("max=5", "max=25"), ("side=w", "side=x"), ("block=16", "block=0"), ("AB", "BA"),
                         ("int32=212926464", "int32=1"), ("bf16=106463232", "bf16=0"),
                         ("fused_ms=1", "fused_ms=nan"), ("fix_w_ms=5", "fix_w_ms=0"),
                         ("gate_ms=6", "partial_ms=6")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                summarize(text.replace(old, new, 1).splitlines())
        for rows in (self.rows[:-1], self.rows * 2):
            with self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
