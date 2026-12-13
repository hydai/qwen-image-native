"""Offline coverage and integrity checks for the paired gate replay."""
import unittest

from analyze_dit_strassen import summarize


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
