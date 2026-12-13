import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_dit_zero import BLOCKS, ORDERS, PATTERNS, ROWS, SHAPES, WIDTH, launches, replay, scan


def scan_data():
    return [f"[zero-scan] step={step} block={block} name={name} x=24 w=0 scalar={24 * n * WIDTH} "
            f"k1={24 * n * WIDTH} k16=0 k128=0 k512=0"
            for step in range(1, 9) for block in range(32) for name, (_, n) in SHAPES.items()]


def replay_data():
    lines = []
    for block in BLOCKS:
        for mask in PATTERNS:
            for order in (("BA", "AB", "AB", "BA") if block == 16 else ("AB", "BA", "BA", "AB")):
                lines.append(f"[zero-pair] block={block} clear={mask:06x} order={order} dense=4.0000 "
                             f"skip=3.0000 macs={ROWS * WIDTH * 512 * mask.bit_count()} bf16={ROWS * WIDTH}")
    return lines


class ZeroScanTests(unittest.TestCase):
    def test_weighted_products_and_partial_tile(self):
        result = scan(scan_data())
        self.assertEqual(result["all"]["macs"], 256 * ROWS * 13 * WIDTH**2)
        self.assertEqual(result["all"]["k1"], 256 * 24 * 11 * WIDTH)
        self.assertEqual(result["mlp_down"]["k1"], 256 * 24 * WIDTH)
        self.assertEqual(result["all"]["k16"], 0)

    def test_missing_reordered_or_impossible_scan(self):
        lines = scan_data()
        for bad in (lines[:-1], lines + lines[:1], lines[::-1]):
            with self.assertRaises(ValueError):
                scan(bad)
        for change in ("step=2", "block=31", "name=gate_up", "x=0", "x=25", "w=1",
                       "scalar=1", "k1=512", "k16=327680", "k128=131072", "k512=1"):
            old = next(field for field in lines[0].split() if field.startswith(change.split("=")[0] + "="))
            with self.subTest(change=change), self.assertRaises(ValueError):
                scan([lines[0].replace(old, change), *lines[1:]])


class ZeroReplayTests(unittest.TestCase):
    def test_medians_and_masks(self):
        rows = replay(replay_data())
        self.assertEqual(len(rows), 33)
        self.assertEqual(rows[0]["change_pct"], -25)
        self.assertEqual(rows[-1]["macs"], ROWS * WIDTH * 12288)
        self.assertEqual(rows[4]["macs"], rows[7]["macs"])

    def test_inconsistent_or_invalid_replay(self):
        lines = replay_data()
        for bad in (lines[:-1], lines + lines[:1], lines[::-1]):
            with self.assertRaises(ValueError):
                replay(bad)
        for before, after in (("AB", "BA"), ("4.0000", "nan"), ("3.0000", "0.0"),
                              ("000000", "000001"), ("macs=0", "macs=524288"),
                              (f"bf16={ROWS * WIDTH}", "bf16=0")):
            with self.subTest(after=after), self.assertRaises(ValueError):
                replay([lines[0].replace(before, after), *lines[1:]])
        with self.assertRaises(ValueError):
            replay([s.replace(f"macs={ROWS * WIDTH * 512}", "macs=0") for s in lines])


class ZeroLaunchTests(unittest.TestCase):
    @patch("analyze_dit_zero.sustained")
    def test_live_masks_match_the_scan_and_one_binary(self, sustained):
        def group(folder):
            return {"runs": [dict(name=str(i), case=c, png=10 + int(c == "g"), process=dict(seconds=12),
                                  dit=dict(seconds=7, mcycles=1000)) for i, c in enumerate(folder.name)]}

        sustained.side_effect = group
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for order in ORDERS:
                path = root / order
                path.mkdir()
                info = dict(order=order, blocks=1, interval=500, binaries={"bench_dit_zero": "a" * 64})
                (path / "runs.json").write_text(json.dumps(info))
                for i, c in enumerate(order):
                    if c == "g":
                        (path / f"{i}.log").write_text("[zero] mode=skip visits=1024 down=256 macs=0\n")
            result = launches(root, 0)
            self.assertEqual(len(result["pairs"]), 4)
            self.assertEqual(result["changes"]["png"]["mean"], 1)
            with self.assertRaises(ValueError):
                launches(root, 524288)
            info["binaries"]["bench_dit_zero"] = "b" * 64
            (path / "runs.json").write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                launches(root, 0)


if __name__ == "__main__":
    unittest.main()
