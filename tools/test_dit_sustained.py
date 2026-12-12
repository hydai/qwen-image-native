"""Offline checks for the sustained Metal benchmark. No GPU or weights required."""
import unittest

from analyze_dit_sustained import gate_upload, check_policy, check_samples, paired_qos, window


def reading(t, active, mhz, power):
    return dict(
        t=t,
        gpu_active_ratio=active,
        gpu_freq_mhz=mhz,
        gpu_power=power,
        cpu_power=1.0,
        ram_power=1.0,
        gpu_c=60.0,
        delay=0.0,
    )


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [reading(0.0, 0, 0, 0), reading(0.2, 1, 600, 10), reading(0.5, 0.5, 1200, 20)]

    def test_partial_bins_weight_frequency_by_active_time(self):
        check_samples(self.rows, 250)
        result = window(self.rows, 0.1, 0.4)
        self.assertAlmostEqual(result["active"], 2 / 3)
        self.assertAlmostEqual(result["gpu_j"], 5)
        self.assertAlmostEqual(result["mcycles"], 180)
        self.assertAlmostEqual(result["mhz"], 900)
        self.assertEqual(result["samples"], 2)

    def test_inactive_gpu(self):
        result = window([reading(t, 0, 0, 0) for t in (0, 1)], 0, 1)
        self.assertEqual(result["mhz"], 0)

    def test_jitter_uses_measured_spans(self):
        rows = [self.rows[0], reading(0.45, 1, 500, 10), self.rows[2]]
        self.assertEqual(check_samples(rows, 250)["long_intervals"], 1)
        self.assertAlmostEqual(window(rows, 0, 0.5)["gpu_j"], 5.5)

    def test_missing_or_late_samples(self):
        for change in (
            dict(t=0.5),
            dict(t=0.0),
            dict(delay=0.4),
            dict(gpu_c=float("nan")),
            dict(gpu_active_ratio=1.1),
            dict(gpu_power=-1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_samples([self.rows[0], {**self.rows[1], **change}, self.rows[2]], 250)
        with self.assertRaises(ValueError):
            check_samples(self.rows[::2], 250)
        for lo, hi in [(-1, 0.1), (0.2, 0.2), (0.4, 0.6)]:
            with self.assertRaises(ValueError):
                window(self.rows, lo, hi)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.log = "[policy] before=33 qos=25 thermal=1 low=0\n" + "".join(
            f"[policy-step] step={i+1} start={i} end={i+1} qos=25 thermal=1 low=0\n" for i in range(8)
        )
        self.events = dict(load=0, dit=8.001)

    def test_effective_class_and_timing(self):
        probe = check_policy(self.log, "U", self.events, [1.0] * 8)
        self.assertEqual(probe["qos"], 25)
        self.assertEqual(probe["steps"][-1]["end"], 8.0)
        self.assertIsNone(check_policy("", "Q", self.events, [1.0] * 8))

    def test_reject_broken_probe_or_wrong_arm(self):
        for original, changed in [
            ("qos=25", "qos=33"),
            ("step=1", "step=2"),
            ("step=1", ""),
            ("start=2", "start=2.5"),
            ("start=0 end=1", "start=.1 end=1.1"),
            ("thermal=1", "thermal=4"),
        ]:
            with self.subTest(change=changed), self.assertRaises(ValueError):
                check_policy(self.log.replace(original, changed, 1), "U", self.events, [1.0] * 8)
        for case in ("Q", "N"):
            with self.assertRaises(ValueError):
                check_policy(self.log, case, self.events, [1.0] * 8)

    def test_gate_upload_is_part_of_setup(self):
        log = "[check] paired_image=256 paired_prefix=32 paired_weights=32 upload_ms=125.000\n"
        self.assertAlmostEqual(gate_upload(log, 1), 0.125)
        for invalid in ("", log * 2, log.replace("125.", "1010.")):
            with self.assertRaises(ValueError):
                gate_upload(invalid, 1)

    def test_both_pair_orders_keep_same_sign(self):
        n = dict(case="N", block=1, wall=10, dit=dict(seconds=7))
        u = dict(case="U", block=1, wall=8, dit=dict(seconds=6))
        result = paired_qos([n, u, u, n])
        self.assertEqual((result["wins"], result["mean_delta"], result["mean_dit_delta"]), (2, -2, -1))
        for sequence in ([n, u, n], [n, n], [n, {**u, "block": 2}]):
            self.assertIsNone(paired_qos(sequence))


if __name__ == "__main__":
    unittest.main()
