# SPDX-License-Identifier: MIT
"""Host-side contracts for the draft schedule and matched ABBA gate."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vulkan_ane_crossover as bench
from draft_crossover import decode, prefer_ane, verify

COMMITS = ["a" * 40, "b" * 40]


def legs():
    result = []
    for arm in "ABBA":
        gpu = {"device": "vulkan"}
        ane = {
            "device": "ane",
            "worker_ns": 40,
            "verify_ns": 80,
            "input_bytes": 65536,
            "output_bytes": 65536,
            "join_wait_ns": 0,
        }
        result.append(
            {
                "arm": arm,
                "stamp": arm.lower() * 8,
                "identity": {"prompt": "test"},
                "ids": list(range(7)),
                "greedy_ids": list(range(7)),
                "vk_dispatches": 16,
                "agx_jobs": 8,
                "greedy_ns": 120,
                "decode_ns": 120 if arm == "A" else 100,
                "draft_trace": [gpu] * 5 if arm == "A" else [ane] * 3 + [gpu] * 2,
                "ane_jobs": 0 if arm == "A" else 3,
                "ane_submits": 0 if arm == "A" else 3,
            }
        )
    return result


class CrossoverTest(unittest.TestCase):
    def test_verified_prefix_and_rollback(self):
        self.assertEqual(verify([], [5]), ([5], 0))
        self.assertEqual(verify([1, 2], [1, 2, 3]), ([1, 2, 3], 0))
        self.assertEqual(verify([1, 4], [1, 2, 3]), ([1, 2], 1))
        self.assertEqual(verify([0, 2], [1, 2, 3]), ([1], 2))
        with self.assertRaises(ValueError):
            verify([1, 2], [3])  # cached last-logit optimization left on

    def test_decode_rejects_suffix_and_never_feeds_it_back(self):
        # Exercise the scheduler with a scripted token stream, no tensor math.
        class Predictions(list):
            def tolist(self):
                return list(self)

        class Runtime:
            array = staticmethod(lambda rows: rows)
            argmax = staticmethod(lambda ids, axis: ids)
            eval = async_eval = staticmethod(lambda _: None)
            synchronize = staticmethod(lambda: None)

        class Draft:
            query = staticmethod(lambda context: context)
            gpu = staticmethod(lambda query: query)
            propose = staticmethod(
                lambda scores, rejected, pending, room: [3, 99][:room]
            )

        calls = []
        trims = []

        def model(inputs, cache):
            calls.append(inputs[0])
            return [
                Predictions(range(inputs[0][0] + 1, inputs[0][0] + 1 + len(inputs[0])))
            ]

        def trim(cache, count):
            trims.append(count)
            return count

        result = decode(Runtime, model, [], trim, [0], 1, 4, Draft())
        self.assertEqual(result["ids"], [1, 2, 3, 4, 5])
        self.assertEqual(calls, [[1], [2, 3, 99], [4]])
        self.assertEqual(trims, [1])
        self.assertEqual(len(result["draft_trace"]), 2)

    def test_only_overlap_when_faster_with_no_late_worker(self):
        samples = [{"exposed_ns": n, "join_wait_ns": 0} for n in [8, 10, 6]]
        self.assertTrue(prefer_ane([9] * 3, samples))
        self.assertFalse(prefer_ane([8] * 3, samples))
        self.assertFalse(prefer_ane([], []))
        samples[2]["join_wait_ns"] = 1
        self.assertFalse(prefer_ane([20] * 3, samples))

    def test_gate_at_inclusive_boundary(self):
        report = bench.summarize(legs(), COMMITS, 6)
        self.assertEqual(report["ane_draft_fractions"], [0.6, 0.6])
        self.assertEqual(report["paired_speedup"], 1.2)
        self.assertTrue(report["passed"])

    def test_fail_on_either_pair_stall_quality_or_share(self):
        for i in (1, 2):
            rows = legs()
            rows[i]["ids"][-1] += 1
            self.assertFalse(bench.summarize(rows, COMMITS, 6)["passed"])
            rows = legs()
            rows[i]["draft_trace"][0]["join_wait_ns"] = 1
            self.assertFalse(bench.summarize(rows, COMMITS, 6)["passed"])
            rows = legs()
            rows[i]["draft_trace"][0] = {"device": "vulkan"}
            rows[i]["ane_jobs"] = rows[i]["ane_submits"] = 2
            self.assertFalse(bench.summarize(rows, COMMITS, 6)["passed"])

    def test_no_ane_is_not_zero_wait_evidence(self):
        rows = legs()
        for row in rows:
            row.update(ane_submits=0, ane_jobs=0, draft_trace=[{"device": "vulkan"}])
        summary = bench.summarize(rows, COMMITS, 6)
        self.assertIsNone(summary["gpu_waits_for_ane"])
        self.assertFalse(summary["passed"])

    def test_no_gain_or_slow_against_plain_greedy_fails(self):
        for field in ("greedy_ns", "decode_ns"):
            rows = legs()
            rows[0][field] = rows[3][field] = 100
            self.assertFalse(bench.summarize(rows, COMMITS, 6)["passed"])

    def test_bad_measurements_refused(self):
        for key, value in (
            ("stamp", "aaaaaaaa"),
            ("draft_trace", []),
            ("ids", [1]),
            ("ane_jobs", 0),
            ("ane_submits", 0),
            ("identity", {}),
            ("agx_jobs", 0),
            ("vk_dispatches", 0),
            ("arm", "A"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = legs()
                rows[1][key] = value
                bench.summarize(rows, COMMITS, 6)
        with self.assertRaises(ValueError):
            bench.summarize(legs()[:-1], COMMITS, 6)
        with self.assertRaises(ValueError):
            bench.check_stamps(["aaaaaaaa"] * 2, [COMMITS[0]] * 2)
        with self.assertRaises(ValueError):
            bench.check_stamps(["aaaaaaaa", "diag.bbbbbbbb"], COMMITS)

    def test_pair_ratios_not_unpaired_arm_averages(self):
        rows = legs()
        for row, elapsed in zip(rows, [120, 100, 200, 400], strict=True):
            row["decode_ns"] = elapsed
        self.assertAlmostEqual(bench.summarize(rows, COMMITS, 6)["paired_speedup"], 1.6)
