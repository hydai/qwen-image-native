"""Offline checks for Metal pipeline replay and fresh-process comparisons."""
import unittest

from analyze_dit_pipeline import (
    ARMS,
    KERNELS,
    blocks,
    check_pipelines,
    matched_steps,
    paired_processes,
    summarize,
)


def state(mode):
    rows = []
    for name in ("base", mode):
        for i, k in enumerate(KERNELS):
            cap = 128 if name == "cap" else 1024
            req = "128x1x1" if name == "fixed" else "0x0x0"
            rows.append(
                f"[pipeline-state] mode={name} kernel={k} simd=32 max={cap} required={req} "
                f"bytes={16384 if i==1 else 32768}"
            )
    rows.append(f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024")
    return "\n".join(rows) + "\n"


def step_records():
    order = ["base", "cap", "base", "cap", "cap", "base"]
    rows = []
    t = 1_000_000_000
    for s in range(8):
        for slot in range(-2 if s == 0 else 0, 4):
            mode = order[slot + 2]
            if s % 2:
                mode = "base" if mode == "cap" else "cap"
            end = t + (100_000_000 if mode == "base" else 80_000_000)
            rows.append(f"[pipeline-step] step={s+1} slot={slot} mode={mode} start={t} end={end}")
            t = end
    return "\n".join(rows)


def sweep_records(shift):
    rows = []
    for i in range(32):
        s, chunk = divmod(i, 4)
        block = chunk * 8 + (s + shift) % 8
        for rnd in range(4):
            offset = (i + 3 * (rnd // 2)) % 6
            order = ARMS[offset:] + ARMS[:offset]
            for slot, mode in enumerate(order[::-1] if rnd % 2 else order):
                gate = dict(base=10, repeat=12, cap=9).get(mode, 11)
                rows.append(
                    f"[pipeline-block] step={s+1} block={block} round={rnd} slot={slot} "
                    f"mode={mode} qkv=2 out=1 gate={gate} down=1 sdpa=3 wall=21"
                )
    return "\n".join(rows)


class PipelineTests(unittest.TestCase):
    def test_effective_descriptor_and_dispatch_coverage(self):
        for mode in ("cap", "fixed"):
            log = state(mode)
            check_pipelines(log, mode)
            for bad in (
                log + log,
                log.replace("1024\n", "512\n"),
                log + "[pipeline-step] x\n",
                log.replace("simd=32", "simd=16"),
                log.replace("max=128", "max=256").replace("128x1x1", "0x0x0"),
            ):
                with self.assertRaises(ValueError):
                    check_pipelines(bad, mode)

    def test_balanced_schedules(self):
        first = blocks(sweep_records(0), 0)
        second = blocks(sweep_records(4), 4)
        for rows in [first, second]:
            self.assertCountEqual([r["block"] for r in rows], range(32))
            result = summarize(rows)["projections"]
            self.assertEqual(result["reference_ms"], 15)
            self.assertAlmostEqual(result["trials"]["cap"]["saving_pct"], 100 * 2 / 15)
            self.assertEqual(result["trials"]["cap"]["wins"], 32)
        self.assertEqual(len({(r["step"], r["block"]) for r in first + second}), 64)

    def test_reject_bad_sweep(self):
        good = sweep_records(0)
        for old, new in [
            ("step=1", "step=2"),
            ("slot=3", "slot=2"),
            ("mode=base", "mode=cap"),
            ("gate=10", "gate=nan"),
            ("wall=21", "wall=1"),
            ("qkv=2", "qkv=0"),
        ]:
            with self.assertRaises(ValueError):
                blocks(good.replace(old, new, 1), 0)
        with self.assertRaises(ValueError):
            blocks(good, 4)

    def test_warmups_are_verified_but_excluded(self):
        elapsed = [540] + [360] * 7
        log = step_records()
        result = matched_steps(log, "cap", elapsed)
        self.assertAlmostEqual(result["base"], 0.80)
        self.assertAlmostEqual(result["trial"], 0.64)
        self.assertEqual(result["wins"], 8)
        for bad in (
            log + log,
            log.replace("slot=-2", "slot=0"),
            log.replace("start=1100000000", "start=0"),
            log.replace("mode=cap", "mode=base", 1),
        ):
            with self.assertRaises(ValueError):
                matched_steps(bad, "cap", elapsed)
        with self.assertRaises(ValueError):
            matched_steps(log, "cap", [360] * 8)

    def test_adjacent_pairs(self):
        d = dict(case="D", block=1, wall=10, png=9.9, setup=2, dit=dict(seconds=7, mcycles=7000))
        c = dict(case="C", block=1, wall=9, png=8.9, setup=2, dit=dict(seconds=6, mcycles=7100))
        result = paired_processes([d, c, {**c, "wall": 12}, d])
        self.assertEqual(result["wins"], dict(wall=1, png=2, setup=0, dit=2, mcycles=0))
        self.assertEqual(result["median_delta"]["wall"], 0.5)
        self.assertEqual(result["mean_delta"]["mcycles"], 100)
        for invalid in ([d, c, d], [d, d, c, c], [d, {**c, "block": 2}], [d, c, d, {**c, "case": "X"}], [c, c]):
            self.assertIsNone(paired_processes(invalid))


if __name__ == "__main__":
    unittest.main()
