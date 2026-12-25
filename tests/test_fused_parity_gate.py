import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import fused_parity_gate as gate  # noqa: E402

KERNELS = ["ElementwiseF32", "SwigluBF16", "SdpaDecodeOnlineSg32BF16Hd128", "FusedChainF32"]
CASES = {"swiglu is bit-exact", "online sdpa within the f64 bound"}
PASSED = "[doctest] test cases: 1 | 1 passed | 0 failed | 9 skipped\n[doctest] assertions: 12 | 12 passed | 0 failed |"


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
        f = tempfile.NamedTemporaryFile("w", suffix=".ndjson", delete=False)
        self.addCleanup(Path(f.name).unlink)
        with f:
            f.write(json.dumps({"written": len(events), "busy_dropped": 0, **meta}) + "\n")
            for seq, e in enumerate(events):
                f.write(json.dumps({"k": "e", "seq": seq, **e}) + "\n")
            f.write(json.dumps({"k": "summary", "totals": []}) + "\n")
        return f.name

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


if __name__ == "__main__":
    unittest.main()
