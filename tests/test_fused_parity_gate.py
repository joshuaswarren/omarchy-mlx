import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import fused_parity_gate as gate  # noqa: E402

KERNELS = ["ElementwiseF32", "SwigluBF16", "SdpaDecodeOnlineSg32BF16Hd128", "FusedChainF32"]
CASES = {"swiglu is bit-exact", "online sdpa within the f64 bound"}
PASSED = "[doctest] test cases: 1 | 1 passed | 0 failed | 9 skipped\n[doctest] assertions: 12 | 12 passed | 0 failed |"


def write_timeline(test, meta, events):
    f = tempfile.NamedTemporaryFile("w", suffix=".ndjson", delete=False)
    test.addCleanup(lambda: Path(f.name).unlink(missing_ok=True))
    with f:
        f.write(json.dumps({"written": len(events), "busy_dropped": 0, **meta}) + "\n")
        for seq, e in enumerate(events):
            f.write(json.dumps({"k": "e", "seq": seq, **e}) + "\n")
        f.write(json.dumps({"k": "summary", "totals": []}) + "\n")
    return f.name
def table():
    return {
        "fused_kernel_pattern": "Swiglu|Online|Chain",
        "gates": {
            "swiglu": {"binary": "b", "case": "swiglu is bit-exact", "kernels": ["SwigluBF16"]},
            "online": {"binary": "b", "case": "online sdpa within the f64 bound",
                       "kernels": ["SdpaDecodeOnlineSg32BF16Hd128"]},
        },
        "tolerances": {"SdpaDecodeOnlineSg32BF16Hd128": {
            "bound": "3 x rounding", "reason": "online softmax sums per key block",
            "token_parity_receipt": "receipts/online.md"}},
        "unverified_cap": 1,
        "unverified": ["FusedChainF32"],
    }


class FusedParityCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "receipts").mkdir()
        (self.root / "receipts/online.md").write_text("ids identical")

    def errors(self, t, kernels=KERNELS):
        return gate.check(t, kernels, CASES, self.root)

    def test_a_consistent_table_passes(self):
        self.assertEqual(self.errors(table()), [])

    def test_a_new_fused_kernel_needs_a_gate(self):
        errs = self.errors(table(), KERNELS + ["SwigluF16"])
        self.assertTrue(any("SwigluF16: new fused kernel" in e for e in errs), errs)

    def test_parking_a_new_kernel_as_unverified_trips_the_cap(self):
        t = table()
        t["unverified"] = ["FusedChainF32", "SwigluF16"]
        errs = self.errors(t, KERNELS + ["SwigluF16"])
        self.assertTrue(any("over the cap of 1" in e for e in errs), errs)

    def test_gating_an_unverified_kernel_makes_the_cap_come_down(self):
        t = table()
        t["gates"]["swiglu"]["kernels"].append("FusedChainF32")
        errs = self.errors(t)
        self.assertTrue(any("FusedChainF32: gated by swiglu, so delete it from unverified" in e for e in errs), errs)
        t["unverified"] = []
        errs = self.errors(t)
        self.assertEqual(errs, ["unverified shrank to 0: lower unverified_cap from 1 to 0"])

    def test_a_tolerance_needs_a_reason_and_an_existing_receipt(self):
        t = table()
        t["tolerances"]["SdpaDecodeOnlineSg32BF16Hd128"]["reason"] = " "
        t["tolerances"]["SdpaDecodeOnlineSg32BF16Hd128"]["token_parity_receipt"] = "receipts/missing.md"
        errs = self.errors(t)
        self.assertTrue(any("missing reason" in e for e in errs), errs)
        self.assertTrue(any("receipts/missing.md does not exist" in e for e in errs), errs)

    def test_non_text_is_not_a_tolerance_spec(self):
        for key in ("bound", "reason", "token_parity_receipt"):
            with self.subTest(key=key):
                t = table()
                t["tolerances"]["SdpaDecodeOnlineSg32BF16Hd128"][key] = None
                self.assertTrue(any(f"missing {key}" in e for e in self.errors(t)))

    def test_a_gate_must_name_a_real_case_and_kernel(self):
        t = table()
        t["gates"]["swiglu"]["case"] = "renamed case"
        t["gates"]["swiglu"]["kernels"] = ["SwigluBF16", "GoneKernel"]
        errs = self.errors(t)
        self.assertTrue(any("no TEST_CASE named 'renamed case'" in e for e in errs), errs)
        self.assertTrue(any("GoneKernel: gated but not a ComputeKernel" in e for e in errs), errs)

    def test_hardware_gate_requires_a_matching_physical_receipt(self):
        t = table()
        g = t["gates"]["swiglu"]
        source = "kernel.comp"
        (self.root / source).write_text("matrix kernel")
        g.update(runner="g14c-fp32-coopmat", receipt="receipts/hardware.json", sources=[source])
        self.assertTrue(any("hardware.json" in error for error in self.errors(t)))
        receipt = self.root / g["receipt"]
        proof = {
            "device": "Apple M2 Max (G14C B1)",
            "case": g["case"],
            "exit_status": 0,
            "test_cases_passed": 1,
            "assertions_passed": 2,
            "dispatched_kernels": g["kernels"],
            "source_sha256": {source: gate.hashlib.sha256(b"matrix kernel").hexdigest()},
        }
        receipt.write_text(json.dumps(proof))
        self.assertEqual(self.errors(t), [])
        receipt.write_text(json.dumps({**proof, "dispatched_kernels": []}))
        self.assertTrue(any("dispatched kernels" in error for error in self.errors(t)))
        receipt.write_text(json.dumps(proof))
        (self.root / source).write_text("changed kernel")
        self.assertTrue(any("source digest" in error for error in self.errors(t)))

    def test_unknown_runner_cannot_exclude_a_case_from_ci(self):
        t = table()
        t["gates"]["swiglu"]["runner"] = "typo"
        self.assertTrue(any("unknown runner" in error for error in self.errors(t)))

    def test_runner_selects_only_its_cases(self):
        t = table()
        t["gates"]["online"]["runner"] = "g14c-fp32-coopmat"
        self.assertEqual(list(gate.runner_gates(t, "lavapipe")), ["swiglu"])
        self.assertEqual(list(gate.runner_gates(t, "g14c-fp32-coopmat")), ["online"])

    def test_hardware_case_requires_the_physical_device(self):
        g = {**table()["gates"]["swiglu"], "runner": "g14c-fp32-coopmat"}
        seen = {"SwigluBF16"}
        self.assertTrue(any("physical" in error for error in gate.judge("swiglu", g, PASSED, 0, seen)))
        physical = f"Hardware device: {gate.G14C_DEVICE}\n{PASSED}"
        self.assertEqual(gate.judge("swiglu", g, physical, 0, seen), [])

    def test_the_repository_table_passes(self):
        self.assertEqual(gate.main(["check"]), 0)


class FusedParityRunTests(unittest.TestCase):
    def test_enum_parsing_skips_comments_and_keeps_order(self):
        src = "enum class ComputeKernel : uint16_t {\n  A, // one\n  // gone\n  B,\n};\n"
        self.assertEqual(gate.kernel_names(src), ["A", "B"])

    def test_case_filters_escape_commas(self):
        self.assertEqual(gate.doctest_filter("a (f16, bit-exact)"), "a (f16\\, bit-exact)")

    def write_timeline(self, meta, events):
        return write_timeline(self, meta, events)

    def test_the_timeline_names_dispatched_kernels(self):
        path = self.write_timeline({"k": "meta", "dropped": 0, "busy_dropped": 0}, [
            {"kind": "cmd_record", "sub": "dispatch", "d": 1},
            {"kind": "cmd_record", "sub": "dispatch", "d": 5000},
            {"kind": "cmd_record", "sub": "wave_emit", "d": 2},
            {"kind": "queue_submit", "sub": "x", "d": 3},
        ])
        self.assertEqual(gate.timeline_kernels(path, KERNELS), {"SwigluBF16"})

    def test_a_pipeline_lookup_without_a_dispatch_proves_nothing(self):
        """A creation probe looks the fused pipeline up and then falls back: the gate must not credit it."""
        path = self.write_timeline({"k": "meta", "dropped": 0, "busy_dropped": 0}, [
            {"kind": "pipeline_lookup", "sub": "pipeline_miss", "d": 1},
            {"kind": "pipeline_lookup", "sub": "pipeline_hit", "d": 1},
            {"kind": "cmd_record", "sub": "dispatch", "d": 0},
        ])
        seen = gate.timeline_kernels(path, KERNELS)
        self.assertEqual(seen, {"ElementwiseF32"})
        errs = gate.judge("swiglu", table()["gates"]["swiglu"], PASSED, 0, seen)
        self.assertEqual(errs, ["swiglu: the case never dispatched SwigluBF16"])

    def test_a_timeline_that_dropped_events_proves_nothing(self):
        path = self.write_timeline({"k": "meta", "dropped": 3}, [])
        self.assertIsNone(gate.timeline_kernels(path, KERNELS))

    def test_a_passing_case_that_dispatched_its_kernel_passes(self):
        g = table()["gates"]["swiglu"]
        self.assertEqual(gate.judge("swiglu", g, PASSED, 0, {"SwigluBF16", "ElementwiseF32"}), [])

    def test_a_case_that_fell_back_to_the_unfused_path_fails(self):
        g = table()["gates"]["swiglu"]
        errs = gate.judge("swiglu", g, PASSED, 0, {"ElementwiseF32"})
        self.assertEqual(errs, ["swiglu: the case never dispatched SwigluBF16"])

    def test_vacuous_and_skipped_runs_fail(self):
        g = table()["gates"]["swiglu"]
        vacuous = PASSED.replace("12 | 12 passed", "0 | 0 passed")
        self.assertTrue(any("no assertions ran" in e for e in gate.judge("swiglu", g, vacuous, 0, {"SwigluBF16"})))
        skipped = "Skipping: no device\n" + PASSED
        self.assertTrue(any("skipped" in e for e in gate.judge("swiglu", g, skipped, 0, {"SwigluBF16"})))
        none = PASSED.replace("test cases: 1 | 1 passed", "test cases: 0 | 0 passed")
        self.assertTrue(any("exactly one passing" in e for e in gate.judge("swiglu", g, none, 0, {"SwigluBF16"})))

    def test_a_build_of_another_compute_h_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, build = Path(tmp) / "src", Path(tmp) / "build"
            enum = src / "mlx/backend/omarchy/compute.h"
            enum.parent.mkdir(parents=True)
            (build / "tests/omarchy").mkdir(parents=True)
            (build / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=%s\n" % src)
            enum.write_bytes(gate.ENUM_SOURCE.read_bytes())
            (build / "tests/omarchy/b").write_bytes(b"binary")
            lines, errors = gate.provenance(build, ["b"])
            self.assertEqual(errors, [])
            self.assertTrue(any(line.startswith("b sha256 ") for line in lines), lines)
            self.assertTrue(lines[0].startswith("harness "), lines)
            enum.write_text("enum class ComputeKernel : uint16_t {\n  Other,\n};\n")
            os.utime(build / "tests/omarchy/b", (1, 1))
            _, errors = gate.provenance(build, ["b", "missing"])
            self.assertTrue(any("rerun scripts/prepare-mlx.sh and rebuild" in e for e in errors), errors)
            self.assertTrue(any("missing: not built" in e for e in errors), errors)
            self.assertTrue(any("b is older than the compute.h" in e for e in errors), errors)

    def test_summary_counts_a_timeout_once_and_excludes_unstarted_cases(self):
        gates = {g: {"binary": "b", "case": g, "kernels": []} for g in ("one", "two", "three")}
        results = [(PASSED, 0, set()), ("[killed after 1 s]", -9, None)]
        out = io.StringIO()
        with mock.patch.object(gate, "provenance", return_value=([], [])), \
                mock.patch.object(gate, "run_case_and_read", side_effect=results) as run, \
                mock.patch.object(gate.time, "monotonic", side_effect=[0, 0, 1, 1, 2, 2, 2]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            errors = gate.run({"gates": gates}, KERNELS, "build", 2.0)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(any("exit status -9" in e for e in errors), errors)
        self.assertTrue(any("budget ran out before three" in e for e in errors), errors)
        self.assertEqual(out.getvalue().splitlines()[-1],
                         "fused-parity: lavapipe cases: 1 passed, 1 failed, 1 not run, 2.0 s wall")

    def test_summary_at_the_budget_boundary(self):
        table = {"gates": {"one": {"binary": "b", "case": "one", "kernels": []}}}
        for budget, times, error, expected in (
                (1.0, [0, 1, 1], "budget ran out", "lavapipe cases: 0 passed, 0 failed, 1 not run, 1.0 s wall"),
                (0.0, [0, 1, 2, 2], None, "1 lavapipe cases, 2.0 s wall"),
                (2.0, [0, 1, 2, 2], None, "1 lavapipe cases, 2.0 s wall"),
                # Only the final wall-clock check sees the overrun. The case itself passed.
                (2.0, [0, 1, 2, 2.5], "over the 2 s budget", "lavapipe cases: 1 passed, 0 failed, 0 not run, 2.5 s wall")):
            out = io.StringIO()
            with self.subTest(budget=budget, times=times), contextlib.redirect_stdout(out), \
                    mock.patch.object(gate, "provenance", return_value=([], [])), \
                    mock.patch.object(gate, "run_case_and_read", return_value=(PASSED, 0, set())), \
                    mock.patch.object(gate.time, "monotonic", side_effect=times):
                errors = gate.run(table, KERNELS, "build", budget)
                if error:
                    self.assertEqual(len(errors), 1)
                    self.assertIn(error, errors[0])
                else:
                    self.assertEqual(errors, [])
                self.assertEqual(out.getvalue().splitlines()[-1], "fused-parity: " + expected)

    def test_the_run_stops_when_the_budget_runs_out(self):
        clock = {"now": 0.0}
        timeouts = []

        def fake_case(binary, case, env, timeout):
            timeouts.append(timeout)
            clock["now"] += 40.0
            return PASSED, 0, "/nonexistent-timeline"

        t = {"gates": {g: {"binary": "b", "case": g, "kernels": []} for g in ("one", "two", "three", "four")}}
        saved = (gate.time.monotonic, gate.run_case, gate.provenance)
        gate.time.monotonic, gate.run_case = (lambda: clock["now"]), fake_case
        gate.provenance = lambda build, binaries: ([], [])
        try:
            errors = gate.run(t, KERNELS, "build", 60.0)
        finally:
            gate.time.monotonic, gate.run_case, gate.provenance = saved
        self.assertEqual(timeouts, [60.0, 20.0])
        self.assertIn("the 60 s budget ran out before three and 1 more cases", errors)


FAILED = ("[doctest] test cases: 1 | 0 passed | 1 failed\n"
          "[doctest] assertions: 12 | 11 passed | 1 failed\n")


class FusedParityNegativeControlTests(unittest.TestCase):
    """The deliberate-breakage path: a gate that has never been broken is unverified."""

    def repository(self):
        table = json.loads(gate.TABLE.read_text())
        return table, gate.kernel_names(gate.ENUM_SOURCE.read_text()), gate.test_cases(gate.TEST_SOURCES)

    def test_the_control_breaks_bit_exact_fp16_gates_only(self):
        t = table()
        exact = {"binary": "b", "case": "fused chain is bit-exact", "kernels": ["FastTrioSwigluF16"]}
        t["gates"].update({
            "fp16": exact,
            "bf16": {"binary": "b", "case": "fused chain is bit-exact", "kernels": ["SwigluBF16"]},
            "tolerance": {"binary": "b", "case": "fused chain is bit-exact", "kernels": ["ReduceColCombineF16"]},
            "band": {"binary": "b", "case": "column reduction within 1e-6", "kernels": ["FastTrioSwigluF16"]},
            "hardware": dict(exact, runner="g14c-fp32-coopmat"),
        })
        t["tolerances"]["ReduceColCombineF16"] = {
            "bound": "1e-6", "reason": "subgroup sum", "token_parity_receipt": "receipts/online.md"}
        self.assertEqual(list(gate.fp16_bit_parity_gates(t, gate.LAVAPIPE_RUNNER)), ["fp16"])
        self.assertEqual(list(gate.fp16_bit_parity_gates(t, "g14c-fp32-coopmat")), ["hardware"])

    def test_lavapipe_checks_both_rounding_formats_without_tolerance(self):
        t, _, _ = self.repository()
        gates = gate.runner_gates(t, gate.LAVAPIPE_RUNNER)
        for name, kernel in (("round-f16", "CastF32F16"), ("round-bf16", "CastF32BF16")):
            with self.subTest(name=name):
                self.assertIn(name, gates)
                self.assertCountEqual(gates[name]["kernels"], [kernel, "CastIntW4W2"])
                self.assertTrue(t["tolerances"].keys().isdisjoint(gates[name]["kernels"]))

    def test_the_repository_has_gates_for_the_control_to_break(self):
        table, _, _ = self.repository()
        self.assertTrue(gate.fp16_bit_parity_gates(table, gate.LAVAPIPE_RUNNER))

    def test_a_break_the_case_rejected_at_an_assertion_is_caught(self):
        g = table()["gates"]["swiglu"]
        self.assertEqual(gate.judge_break("swiglu", g, FAILED, 1, {"SwigluBF16"}), [])

    def test_a_one_bit_break_the_case_missed_is_not_a_catch(self):
        g = table()["gates"]["swiglu"]
        errs = gate.judge_break("swiglu", g, PASSED, 0, {"SwigluBF16"})
        for expected in ("must fail the case", "must fail an assertion", "exit status 0"):
            self.assertTrue(any(expected in e for e in errs), (expected, errs))

    def test_a_crash_a_timeout_and_a_skip_are_not_catches(self):
        g = table()["gates"]["swiglu"]
        seen = {"SwigluBF16"}
        for output, rc in (("Segmentation fault", -11), ("[killed after 120 s]", -9)):
            errs = gate.judge_break("swiglu", g, output, rc, seen)
            self.assertTrue(any("no doctest summary" in e for e in errs), errs)
            self.assertTrue(any("died with status %d" % rc in e for e in errs), errs)
        errs = gate.judge_break("swiglu", g, FAILED + "Skipping: no device\n", 1, seen)
        self.assertTrue(any("skipped" in e for e in errs), errs)

    def test_a_break_before_the_kernel_dispatched_is_not_a_catch(self):
        g = table()["gates"]["swiglu"]
        self.assertEqual(gate.judge_break("swiglu", g, FAILED, 1, set()),
                         ["swiglu: the case never dispatched SwigluBF16"])
        errs = gate.judge_break("swiglu", g, FAILED, 1, None)
        self.assertTrue(any("kernel coverage is unproven" in e for e in errs), errs)

    def test_an_admitted_kernel_counts_like_a_required_one(self):
        # A gate may require its kernel only once the base tile dispatched; the control breaks it all the same.
        g = {"binary": "b", "case": "word r2s32w2 is bit-exact", "kernels": [],
             "kernels_admission": {"QmmVecQ4WordSubgroupF16R2S32W2": "QmmVecQ4WordSubgroupF16R2S4W2"}}
        t = table()
        t["gates"]["word"] = g
        self.assertEqual(list(gate.fp16_bit_parity_gates(t, gate.LAVAPIPE_RUNNER)), ["word"])
        base = "QmmVecQ4WordSubgroupF16R2S4W2"
        word = "QmmVecQ4WordSubgroupF16R2S32W2"
        fell_back = {base}  # the base tile dispatched, the admitted kernel did not
        errs = gate.judge_break("word", g, FAILED, 1, fell_back)
        self.assertTrue(any("%s was required but never dispatched" % word in e for e in errs), errs)
        errs = gate.judge("word", g, PASSED, 0, fell_back)  # the honest judge refuses the same run
        self.assertTrue(any("%s was required but never dispatched" % word in e for e in errs), errs)
        self.assertEqual(gate.judge_break("word", g, FAILED, 1, {base, word}), [])
        self.assertEqual(gate.gate_kernels(g), [word])
        self.assertEqual(gate.gate_kernels(table()["gates"]["swiglu"]), ["SwigluBF16"])

    def test_every_broken_table_is_rejected(self):
        self.assertEqual(gate.check_breaks(*self.repository(), gate.ROOT), [])

    def test_a_break_the_gate_does_not_reject_is_reported(self):
        # The control must be able to fail: a rule the gate does not raise stays a let-through.
        table, kernels, cases = self.repository()
        with mock.patch.object(gate, "table_breaks", return_value=[
                ("a rule the gate lacks", "an error it never raises", table, kernels)]):
            found = gate.check_breaks(table, kernels, cases, gate.ROOT)
        self.assertEqual(len(found), 1)
        self.assertIn("negative control: a rule the gate lacks was not rejected", found[0])

    def test_the_run_control_passes_only_when_each_break_is_rejected(self):
        def fake_case(binary, case, env, timeout):
            self.assertEqual(env[gate.NEGATIVE_CONTROL_ENV], "1")
            meta = {"k": "meta", "dropped": 0, "busy_dropped": 0}
            timeline = write_timeline(self, meta, [{"kind": "cmd_record", "sub": "dispatch", "d": 1}])
            return (FAILED, 1, timeline) if case == "swiglu is bit-exact" else (PASSED, 0, timeline)

        saved = (gate.run_case, gate.provenance)
        gate.run_case, gate.provenance = fake_case, lambda build, binaries: ([], [])
        try:
            caught = gate.run_breaks(table(), KERNELS, "build", 0.0, gate.LAVAPIPE_RUNNER, ["swiglu"])
            missed = gate.run_breaks(table(), KERNELS, "build", 0.0, gate.LAVAPIPE_RUNNER, ["online"])
        finally:
            gate.run_case, gate.provenance = saved
        self.assertEqual(caught, [])
        self.assertTrue(any("must fail the case" in e for e in missed), missed)

    def test_the_static_negative_control_command_passes(self):
        self.assertEqual(gate.main(["check", "--negative-control"]), 0)

    def test_binaries_lists_each_binary_the_runners_gates_use_once(self):
        t = table()
        t["gates"].update({
            "again": dict(t["gates"]["swiglu"], binary="c"),
            "hardware": dict(t["gates"]["swiglu"], binary="z", runner="g14c-fp32-coopmat"),
        })
        self.assertEqual(gate.binaries(t, gate.LAVAPIPE_RUNNER), ["b", "c"])
        self.assertEqual(gate.binaries(t, "g14c-fp32-coopmat"), ["z"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(gate.main(["binaries"]), 0)
        self.assertEqual(out.getvalue().split(),
                         gate.binaries(json.loads(gate.TABLE.read_text()), gate.LAVAPIPE_RUNNER))

    def test_the_control_refuses_a_runner_with_no_gate_to_break(self):
        # A control with nothing to break must not print "caught 0 of 0" and pass.
        table_, kernels, _ = self.repository()
        with mock.patch.object(gate, "fp16_bit_parity_gates", return_value={}), self.assertRaises(SystemExit) as stopped:
            gate.main(["run", "--build", "unused", "--negative-control"])
        self.assertEqual(stopped.exception.code, 2)
    def test_the_control_refuses_a_gate_that_does_not_exist(self):
        with self.assertRaises(SystemExit) as stopped:
            gate.main(["run", "--build", "unused", "--negative-control", "no-such-gate"])
        self.assertEqual(stopped.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
