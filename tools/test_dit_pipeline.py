"""Offline checks for Metal pipeline replay and fresh-process comparisons."""
import unittest

from bench_dit_sustained import CASES, KEYS, STORES, STRIDES
from analyze_dit_pipeline import (
    ARMS,
    KEY_ARMS,
    STORE_ARMS,
    STRIDE_ARMS,
    KERNELS,
    blocks,
    check_pipelines,
    down_width,
    keys_vs_mask,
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


def sweep_records(shift, arms=ARMS):
    rows = []
    for i in range(32):
        s, chunk = divmod(i, 4)
        block = chunk * 8 + (s + shift) % 8
        for rnd in range(4):
            offset = (i + 3 * (rnd // 2)) % 6
            order = arms[offset:] + arms[:offset]
            for slot, mode in enumerate(order[::-1] if rnd % 2 else order):
                gate = dict(base=10, repeat=12, cap=9).get(mode, 11)
                down = dict(down1=2, down4=1.5).get(mode, 1)
                rows.append(
                    f"[pipeline-block] step={s+1} block={block} round={rnd} slot={slot} "
                    f"mode={mode} qkv=2 out=1 gate={gate} down={down} sdpa=3 wall=21"
                )
    return "\n".join(rows)


def store_states():
    rows = []
    for name in ("base", "gate4", "down4", "both4", "down1"):
        gate = "guvec4" if name in ("gate4", "both4") else KERNELS[2]
        down = dict(down4="down_v4", both4="down_v4", down1="tgwide").get(name, KERNELS[3])
        for i, kernel in enumerate((*KERNELS[:2], gate, down)):
            rows.append(
                f"[pipeline-state] mode={name} kernel={kernel} simd=32 max=1024 required=0x0x0 "
                f"bytes={16384 if i == 1 else 32768}"
            )
    return "\n".join(rows) + "\n[stores] prefix_qkv=32 prefix_gate=31 "


def key_states(counts):
    rows = []
    for mode in ("base", "mask", "keys32", "keys64", "keys128"):
        qkv = KERNELS[0] if mode in ("base", "mask") else "qkv_" + mode
        for i, kernel in enumerate((qkv, *KERNELS[1:])):
            rows.append(
                f"[pipeline-state] mode={mode} kernel={kernel} simd=32 max=1024 required=0x0x0 "
                f"bytes={16384 if i == 1 else 32768}"
            )
    rows.append(
        "[keys] prefix_qkv=32 prefix_gate=31 logical=8726 "
        "base=8726/%d mask=8726/%d keys32=8736/%d keys64=8768/%d keys128=8832/%d" % tuple(counts)
    )
    return "\n".join(rows) + "\n"


class KeyTests(unittest.TestCase):
    def test_key_sweeps(self):
        for shift, mode in ((0, "sweep"), (4, "sweep-shift")):
            log = (
                key_states([512, 128, 128, 128, 128]) + sweep_records(shift, KEY_ARMS)
                + f"\n[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n"
            )
            check_pipelines(log, mode, keys=True)
            results = blocks(log, shift, KEY_ARMS)
            for r in results:
                r["ms"]["keys32"]["sdpa"] = 2.25
            self.assertEqual(keys_vs_mask(results)["keys32"]["sdpa"], dict(saving_pct=25.0, wins=32))
            for old, new in (
                ("keys32=8736", "keys32=8768"), ("8768/128", "8768/0"), ("base=8726/512", "base=8726/256"),
                ("qkv_keys64", "qkv_keys32"), ("logical=8726", "logical=8821"), ("[keys]", "[keys] [keys]"),
            ):
                with self.assertRaises(ValueError):
                    check_pipelines(log.replace(old, new, 1), mode, keys=True)

    def test_key_launches_and_steps(self):
        for i, (tag, mode) in enumerate(KEYS.items()):
            self.assertEqual(CASES[tag], ("bench_dit_keys", "--dit-fused", "--pipeline-experiment", mode))
            counts = [0] * 5
            counts[i] = 256
            log = key_states(counts) + f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024\n"
            check_pipelines(log, mode, keys=True)
            with self.assertRaises(ValueError):
                check_pipelines(log, mode, stride=True)
            with self.assertRaises(ValueError):
                check_pipelines(log, mode, keys=True, stores=True)
            if i:
                counts[0] = counts[i] = 544
                log = (
                    key_states(counts) + step_records().replace("mode=cap", "mode=" + mode)
                    + f"\n[pipeline] mode=steps-{mode} forwards=34 samples=0 projections=4352\n"
                )
                check_pipelines(log, "steps-" + mode, keys=True)
                with self.assertRaises(ValueError):
                    check_pipelines(log.replace("/544", "/512"), "steps-" + mode, keys=True)


def stride_states(qkv, gate):
    rows = []
    for mode, q, g in (
        ("base", KERNELS[0], KERNELS[2]),
        ("view", "qkv_view", "gate_view"),
        ("qkvpad", "qkv_pad", KERNELS[2]),
        ("gatepad", KERNELS[0], "gate_pad"),
        ("bothpad", "qkv_pad", "gate_pad"),
    ):
        for i, kernel in enumerate((q, KERNELS[1], g, KERNELS[3])):
            rows.append(
                f"[pipeline-state] mode={mode} kernel={kernel} simd=32 max=1024 required=0x0x0 "
                f"bytes={16384 if i == 1 else 32768}"
            )
    rows.append(f"[stride] prefix_qkv=32 prefix_gate=31 qkv_pad={qkv} gate_pad={gate}")
    return "\n".join(rows) + "\n"


class StrideTests(unittest.TestCase):
    def test_stride_sweeps(self):
        for shift, mode in ((0, "sweep"), (4, "sweep-shift")):
            log = (
                stride_states(256, 256) + sweep_records(shift, STRIDE_ARMS)
                + f"\n[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n"
            )
            check_pipelines(log, mode, stride=True)
            rows = blocks(log, shift, STRIDE_ARMS)
            self.assertEqual(len(rows), 32)
            for old, new in (
                ("qkv_view", "qkv_pad"), ("gate_pad", "gate_view"),
                ("gate_pad=256", "gate_pad=287"), ("[stride]", "[stride] [stride]"),
            ):
                with self.assertRaises(ValueError):
                    check_pipelines(log.replace(old, new, 1), mode, stride=True)

    def test_stride_launches_count_prefix(self):
        for tag, counts in zip("01234", [(0, 0), (0, 0), (288, 0), (0, 287), (288, 287)]):
            mode = STRIDES[tag]
            self.assertEqual(CASES[tag], ("bench_dit_stride", "--dit-fused", "--pipeline-experiment", mode))
            log = stride_states(*counts) + f"[pipeline] mode={mode} forwards=8 samples=0 projections=1024\n"
            check_pipelines(log, mode, stride=True)
            for bad in (log.replace("prefix_gate=31", "prefix_gate=32"), log + "[stores] wrong"):
                with self.assertRaises(ValueError):
                    check_pipelines(bad, mode, stride=True)
            with self.assertRaises(ValueError):
                check_pipelines(log, mode)

    def test_stride_matched_trajectory_uses_dense_prefix(self):
        for mode, counts in (
            ("view", (0, 0)), ("qkvpad", (544, 0)), ("gatepad", (0, 544)), ("bothpad", (544, 544))
        ):
            log = (
                stride_states(*counts) + step_records().replace("mode=cap", "mode=" + mode)
                + f"\n[pipeline] mode=steps-{mode} forwards=34 samples=0 projections=4352\n"
            )
            check_pipelines(log, "steps-" + mode, stride=True)
            with self.assertRaises(ValueError):
                check_pipelines(log.replace(f"gate_pad={counts[1]}", "gate_pad=575"), "steps-" + mode, stride=True)


class StoreTests(unittest.TestCase):
    def test_store_sweeps(self):
        for shift, mode in ((0, "sweep"), (4, "sweep-shift")):
            log = (
                store_states() + "guvec4=256 down_v4=256 tgwide=128\n"
                + sweep_records(shift, STORE_ARMS)
                + f"\n[pipeline] mode={mode} forwards=8 samples=32 projections=4096\n"
            )
            check_pipelines(log, mode, stores=True)
            data = blocks(log, shift, STORE_ARMS)
            self.assertEqual(down_width(data), {"wins": 32, "saving_pct": 25.0})
            self.assertEqual(summarize(data, STORE_ARMS)["down"]["trials"]["down1"]["saving_pct"], -100)
            with self.assertRaises(ValueError):
                blocks(log, shift)
            with self.assertRaises(ValueError):
                check_pipelines(log, mode)

    def test_prefix_coverage_and_kernel_identity(self):
        log = (
            store_states() + "guvec4=256 down_v4=256 tgwide=0\n"
            "[pipeline] mode=both4 forwards=8 samples=0 projections=1024\n"
        )
        check_pipelines(log, "both4", stores=True)
        for old, new in (
            ("prefix_gate=31", "prefix_gate=32"),
            ("prefix_qkv=32", "prefix_qkv=31"),
            ("guvec4=256", "guvec4=255"),
            ("down_v4=256", "down_v4=0"),
            ("tgwide=0", "tgwide=256"),
            ("kernel=guvec4", "kernel=gate_paired_grouped"),
            ("kernel=down_v4", "kernel=tgwide"),
            ("kernel=project_int8 ", "kernel=out_v4 "),
            ("[stores]", "[stores] [stores]"),
        ):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check_pipelines(log.replace(old, new, 1), "both4", stores=True)

    def test_store_launches_compare_only_to_their_own_control(self):
        for tag, mode in STORES.items():
            self.assertEqual(CASES[tag], ("bench_dit_stores", "--dit-fused", "--pipeline-experiment", mode))
        original = dict(case="O", block=1, wall=20, setup=1, png=19.9, dit=dict(seconds=16, mcycles=900))
        down = dict(case="W", block=1, wall=19, setup=1, png=18.8, dit=dict(seconds=15, mcycles=850))
        result = paired_processes([original, down, down, original], "O", STORES)
        self.assertEqual(result["wins"]["png"], 2)
        self.assertAlmostEqual(result["mean_delta"]["png"], -1.1)
        for tag in ("D", "F", "Q"):
            self.assertIsNone(paired_processes([{**original, "case": tag}, down], "O", STORES))

    def test_matched_coverage_includes_candidate_warmup(self):
        for mode, counts in (
            ("gate4", (544, 0, 0)),
            ("down4", (0, 544, 0)),
            ("both4", (544, 544, 0)),
            ("down1", (0, 0, 544)),
        ):
            log = (
                store_states() + "guvec4=%d down_v4=%d tgwide=%d\n" % counts
                + step_records().replace("mode=cap", "mode=" + mode)
                + f"\n[pipeline] mode=steps-{mode} forwards=34 samples=0 projections=4352\n"
            )
            check_pipelines(log, "steps-" + mode, stores=True)
            result = matched_steps(log, mode, [540] + [360] * 7)
            self.assertAlmostEqual(result["trial"], 0.64)
            with self.assertRaises(ValueError):
                check_pipelines(log.replace("544", "512", 1), "steps-" + mode, stores=True)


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
