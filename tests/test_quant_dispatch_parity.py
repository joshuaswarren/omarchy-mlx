# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Metal/Vulkan quantization dispatch parity gate: rules and negative controls.

scripts/ci/quant_dispatch_parity.py enforces
overlay/tests/omarchy/quant_dispatch_parity.json. These tests pin the rules
the way the fused-parity gate tests do: the real tree passes, and each rule
fails on the one drift it exists for. The Metal side is exercised against a
synthetic prepared tree so the controls run without scripts/prepare-mlx.sh;
when the real prepared tree is present it must verify too.

Stdlib unittest only; no GPU, no build.
"""

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))
import quant_dispatch_parity as gate  # noqa: E402
from fused_parity_gate import CASE_RE  # noqa: E402

TABLE_PATH = REPO_ROOT / "overlay/tests/omarchy/quant_dispatch_parity.json"
TEST_SOURCE = REPO_ROOT / "overlay/tests/omarchy/test_quant_dispatch_parity.cpp"
CMAKE = REPO_ROOT / "overlay/tests/omarchy/CMakeLists.txt"
WORKFLOW = REPO_ROOT / ".github/workflows/omarchy-syntax.yml"
PREPARED = REPO_ROOT / ".work/mlx"

# The pinned Metal dispatch, reduced to the statements the gate reads.
METAL_QUANTIZED = r"""
void qmv(const array& x) {
  concatenate(kname,
      mode + (fast ? "_qmv_fast_" : "_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");
}
void dispatch_qmm_t(const array& x, int M, int N, int K) {
  if (non_batched && use_qmv_mma(x)) {
    qmv_mma(x);
    return;
  }
  if (use_qmm_int_nax(x)) {
    qmm_int_nax(x);
    return;
  }
  if (use_qmm_nax_splitk(x)) {
    qmm_splitk_nax(x);
    return;
  }
  if (M >= vector_limit) {
    qmm_splitk(x);
    return;
  }
  qmm(x);
  return;
  dispatch_qmv(x);
}
void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (transpose_) {
    dispatch_qmm_t(x);
    return;
  }
  if (M >= 4) {
    qmm(x);
    return;
  }
  if (K < 1024) {
    qvm(x);
    return;
  }
  qvm_splitk(x);
  return;
}
"""
METAL_DENSE = r"""
void Matmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  if (M == 1 && N == 1) {
    return dot_product(s);
  }
  if (!a_transposed && gemv_wide(d)) {
    return;
  }
  if (std::min(M, N) == 1) {
    return gemv(s);
  }
  return steel_matmul(s);
}
"""
METAL_OPS = r"""
array quantized_matmul(array x, int group_size, int bits) {
  if (group_size != 32 && group_size != 64 && group_size != 128) {
    throw std::invalid_argument("group size");
  }
  if ((bits != 2 && bits != 3 && bits != 4 && bits != 5 && bits != 6 &&
       bits != 8) &&
      !(mode == QuantizationMode::Mxfp4)) {
    throw std::invalid_argument("bits");
  }
  if (group_size != 16 && group_size != 32) {
    throw std::invalid_argument("fp group size");
  }
}
"""


def synthetic_prepared(root, quantized=METAL_QUANTIZED, dense=METAL_DENSE, ops=METAL_OPS):
    """A prepared-tree stand-in holding only the three Metal sources the gate reads."""
    table = json.loads(TABLE_PATH.read_text())
    for name, text in (("quantized", quantized), ("dense", dense), ("ops", ops)):
        path = root / table["metal"]["sources"][name]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


class GateFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = json.loads(TABLE_PATH.read_text())
        cls.kernels = gate.kernel_names(
            gate.read(REPO_ROOT / cls.table["omarchy"]["enum_source"]))
        cls.backend = gate.backend_text(REPO_ROOT / cls.table["omarchy"]["backend_dir"])
        cls.uses = gate.backend_text(
            REPO_ROOT / cls.table["omarchy"]["backend_dir"], skip=(gate.ENUM_FILE,))
        cls.identifiers = gate.identifiers_in(cls.uses)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.prepared = synthetic_prepared(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def errors(self, table=None, backend=None, uses=None, prepared=None):
        errors, _ = gate.check(
            table or self.table, self.kernels, backend or self.backend, uses or self.uses,
            prepared if prepared is not None else self.prepared,
            identifiers=None if uses else self.identifiers)
        return errors

    def row(self, rid):
        return next(r for r in self.table["rows"] if r["id"] == rid)

    def with_row(self, rid, mutate):
        table = copy.deepcopy(self.table)
        mutate(next(r for r in table["rows"] if r["id"] == rid))
        return table


class TestRealTree(GateFixture):
    def test_check_passes_against_the_synthetic_metal_tree(self):
        self.assertEqual(self.errors(), [])

    def test_check_passes_against_the_real_prepared_tree(self):
        if not PREPARED.is_dir():
            self.skipTest("no prepared tree; run scripts/prepare-mlx.sh")
        errors, verified = gate.check(self.table, self.kernels, self.backend, self.uses,
                                      PREPARED)
        self.assertEqual(errors, [])
        self.assertTrue(verified)

    def test_without_a_prepared_tree_the_metal_side_is_reported_unverified(self):
        with tempfile.TemporaryDirectory() as empty:
            _, verified = gate.check(self.table, self.kernels, self.backend, self.uses,
                                     Path(empty))
        self.assertFalse(verified)

    def test_every_row_has_a_doctest_case_and_the_binary_is_built_and_run(self):
        cases = {m.group(1).replace('\\"', '"')
                 for m in CASE_RE.finditer(TEST_SOURCE.read_text())}
        for row in self.table["rows"]:
            self.assertIn(row["case"], cases)
        self.assertEqual(len(cases), len(self.table["rows"]),
                         "one TEST_CASE per row: a case running two rows makes the "
                         "recorded dispatch unattributable")
        cmake = CMAKE.read_text()
        self.assertRegex(cmake, r"add_executable\(%s\b" % re.escape(self.table["binary"]))
        self.assertIn("%s PRIVATE mlx doctest)" % self.table["binary"], cmake)
        workflow = WORKFLOW.read_text()
        self.assertIn("scripts/ci/quant_dispatch_parity.py check", workflow)
        self.assertIn("scripts/ci/quant_dispatch_parity.py run", workflow)
        self.assertIn(self.table["binary"], workflow)
        self.assertIn("tests/test_quant_dispatch_parity.py", workflow)


class TestRowRules(GateFixture):
    def test_a_dropped_row_is_a_gate_failure(self):
        table = copy.deepcopy(self.table)
        table["rows"] = [r for r in table["rows"] if r["id"] != "q8-g64-t-decode"]
        errors = self.errors(table)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("no row for ('affine', 8, 64, True, 'decode', 'bf16')", errors[0])

    def test_a_duplicated_row_is_a_gate_failure(self):
        table = copy.deepcopy(self.table)
        table["rows"].append(copy.deepcopy(self.row("q4-g32-t-prefill")))
        errors = self.errors(table)
        self.assertTrue(any("duplicate row for" in e for e in errors), errors)
        self.assertTrue(any("duplicate row id q4-g32-t-prefill" in e for e in errors), errors)

    def test_a_regex_naming_no_declared_kernel_is_a_gate_failure(self):
        table = self.with_row("q4-g64-t-decode",
                              lambda r: r["vulkan"]["require"].append("^QmmVecNoSuch"))
        # The row still has a satisfiable regex; the dead one must still be named.
        errors = self.errors(table)
        self.assertEqual([e for e in errors if "NoSuch" in e],
                         ["q4-g64-t-decode: /^QmmVecNoSuch/ names no declared ComputeKernel"])

    def test_a_require_that_only_matches_the_other_dispatch_class_fails(self):
        table = self.with_row("q4-g64-t-decode",
                              lambda r: r["vulkan"].__setitem__("require", ["^QmmPrefill"]))
        errors = self.errors(table)
        self.assertTrue(any("no declared vector-class kernel matches" in e for e in errors),
                        errors)

    def test_metal_and_vulkan_classes_must_agree(self):
        table = self.with_row("q4-g64-t-prefill",
                              lambda r: r["vulkan"].__setitem__("class", "vector"))
        errors = self.errors(table)
        self.assertIn("q4-g64-t-prefill: Metal dispatches matrix but the Vulkan expectation "
                      "is vector", errors)

    def test_an_affine_row_must_forbid_dense_matmul_and_a_dense_row_must_forbid_qmm(self):
        table = self.with_row("q4-g64-t-decode",
                              lambda r: r["vulkan"].__setitem__("forbid", ["^Qmm(F16|BF16|F32)$"]))
        self.assertIn("q4-g64-t-decode: a affine row must forbid /^Matmul/",
                      self.errors(table))
        table = self.with_row("bf16-t-prefill", lambda r: r["vulkan"].__setitem__("forbid", []))
        self.assertIn("bf16-t-prefill: a dense row must forbid /^Qmm/", self.errors(table))

    def test_a_family_the_backend_never_names_cannot_satisfy_a_row(self):
        uses, retired = re.subn(r"(?<![A-Za-z0-9_])QmmVec[A-Za-z0-9_]+", "RetiredVec", self.uses)
        self.assertGreater(retired, 0)
        errors = self.errors(uses=uses)
        self.assertTrue(any("every vector-class kernel matching ['^QmmVec'] is declared but "
                            "never named by the backend" in e for e in errors), errors)

    def test_a_pin_must_be_declared_named_and_inside_the_require_family(self):
        named = "QmmVecQ4WordBF16"
        self.assertIn(named, self.uses)
        never_named = self.uses.replace(named, "")
        self.assertNotEqual(never_named, self.uses)

        def pin(r):
            r["vulkan"]["pin"] = ["QmmVecNoSuchKernel", "QmmPrefillFmaBF16", named]
        table = self.with_row("q4-g64-t-decode", pin)
        errors = self.errors(table, uses=never_named)
        self.assertIn("q4-g64-t-decode: pin QmmVecNoSuchKernel is not a declared ComputeKernel",
                      errors)
        self.assertIn("q4-g64-t-decode: pin QmmPrefillFmaBF16 matches none of the row's "
                      "require regexes", errors)
        self.assertIn("q4-g64-t-decode: pin %s is never named by the backend" % named, errors)


class TestOmarchyAdmission(GateFixture):
    def test_the_affine_gate_must_equal_the_table(self):
        dropped = self.backend.replace("bits_ != 2 && bits_ != 3 && bits_ != 4 && "
                                       "bits_ != 5 && bits_ != 6 &&\n      bits_ != 8",
                                       "bits_ != 2 && bits_ != 3 && bits_ != 4 && "
                                       "bits_ != 5 && bits_ != 6")
        self.assertNotEqual(dropped, self.backend, "the admission chain moved: update the control")
        errors = self.errors(backend=dropped)
        self.assertTrue(any("Omarchy admits bits_ [2, 3, 4, 5, 6] but the table's affine_bits "
                            "is [2, 3, 4, 5, 6, 8]" in e for e in errors), errors)

    def test_a_missing_gate_is_a_gate_failure(self):
        errors = self.errors(backend="int main() { return 0; }")
        self.assertTrue(any("not found in the Omarchy backend" in e for e in errors), errors)


class TestMetalSide(GateFixture):
    def metal_errors(self, quantized=METAL_QUANTIZED, dense=METAL_DENSE, ops=METAL_OPS):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = synthetic_prepared(Path(tmp), quantized, dense, ops)
            errors, verified = gate.check(self.table, self.kernels, self.backend, self.uses,
                                          prepared)
        self.assertTrue(verified)
        return errors

    def test_a_route_removed_from_dispatch_qmm_t_fails(self):
        errors = self.metal_errors(quantized=METAL_QUANTIZED.replace(
            "    qmm_int_nax(x);\n    return;\n", ""))
        self.assertEqual(errors, ["Metal dispatch_qmm_t: affine int8 MMA: qmm_int_nax "
                                  "(pattern /(?<![A-Za-z0-9_])qmm_int_nax\\(/ has no match "
                                  "after the previous route)"])

    def test_a_changed_matrix_row_threshold_fails(self):
        errors = self.metal_errors(quantized=METAL_QUANTIZED.replace("M >= 4", "M >= 2"))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("M >= 4 is a matrix-matrix product (qmm)", errors[0])

    def test_a_changed_small_k_threshold_fails(self):
        errors = self.metal_errors(quantized=METAL_QUANTIZED.replace("K < 1024", "K < 512"))
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("small K runs qvm", errors[0])

    def test_routes_out_of_order_fail(self):
        # The batched qmm call moves ahead of qmm_int_nax: the ordered rule for
        # `qmm(` then has no match after qmm_splitk.
        swapped = METAL_QUANTIZED.replace("  qmm(x);\n  return;\n", "").replace(
            "    qmm_int_nax(x);\n", "    qmm(x);\n    qmm_int_nax(x);\n")
        self.assertIn("    qmm(x);\n    qmm_int_nax(x);\n", swapped)
        errors = self.metal_errors(quantized=swapped)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("matrix rows, batched: qmm", errors[0])

    def test_a_changed_dense_vector_split_fails(self):
        errors = self.metal_errors(dense=METAL_DENSE.replace("std::min(M, N) == 1", "M == 1"))
        self.assertTrue(any("min(M, N) == 1 routes to gemv" in e for e in errors), errors)

    def test_a_changed_vector_kernel_name_scheme_fails(self):
        errors = self.metal_errors(quantized=METAL_QUANTIZED.replace('"_qmv_fast_" : "_qmv_"',
                                                                     '"_qmv_fast_" : "_qmv2_"'))
        self.assertTrue(any("qmv family is named by mode" in e for e in errors), errors)

    def test_a_changed_ops_admission_fails(self):
        errors = self.metal_errors(ops=METAL_OPS.replace("bits != 8", "bits != 7"))
        self.assertTrue(any("ops.cpp admits bits [2, 3, 4, 5, 6, 7] but the table's affine_bits "
                            "is [2, 3, 4, 5, 6, 8]" in e for e in errors), errors)

    def test_a_prepared_tree_missing_a_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            prepared = synthetic_prepared(Path(tmp))
            (prepared / "mlx/backend/metal/matmul.cpp").unlink()
            errors, verified = gate.check(self.table, self.kernels, self.backend, self.uses,
                                          prepared)
        self.assertFalse(verified)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("run scripts/prepare-mlx.sh", errors[0])


PASSING_OUTPUT = """[doctest] quant dispatch parity: q4 g64 transposed decode bf16
[doctest] quant dispatch parity: q4 g64 transposed decode bf16
===============================================================================
[doctest] test cases: 1 | 1 passed | 0 failed | 0 skipped
[doctest] assertions: 9 | 9 passed | 0 failed |
"""


# A numerics-gap row: every value finite, the bf16 bound check fails.
BOUND_FAILING_OUTPUT = """[doctest] quant dispatch parity: affine q4 g64 non-transposed decode bf16
===============================================================================
overlay/tests/omarchy/test_quant_dispatch_parity.cpp:230: ERROR: CHECK( max_diff <= bound ) is NOT correct!
  values: CHECK( 27.5952 <= 0.237129 )
  logged: max_diff 27.5952 bound 0.237129
===============================================================================
[doctest] test cases: 1 | 0 passed | 1 failed | 0 skipped
[doctest] assertions: 131 | 130 passed | 1 failed |
"""
OTHER_FAILURE_OUTPUT = """===============================================================================
overlay/tests/omarchy/test_quant_dispatch_parity.cpp:329: ERROR: REQUIRE_MESSAGE( error.empty(), error ) is NOT correct!
  values: REQUIRE_MESSAGE( false, "[quantized_matmul] unsupported shape" )
===============================================================================
[doctest] test cases: 1 | 0 passed | 1 failed | 0 skipped
[doctest] assertions: 1 | 0 passed | 1 failed |
"""


class TestJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = json.loads(TABLE_PATH.read_text())
        cls.row = next(r for r in cls.table["rows"] if r["id"] == "q4-g64-t-decode")

    def test_a_dispatched_vector_kernel_passes(self):
        self.assertEqual(gate.judge(self.row, PASSING_OUTPUT, 0, {"QmmVecQ4WordBF16", "Copy"}), [])

    def test_no_satisfying_dispatch_fails_and_lists_what_ran(self):
        errors = gate.judge(self.row, PASSING_OUTPUT, 0, {"CopyGeneral"})
        self.assertEqual(errors, ["q4-g64-t-decode: no dispatched kernel matches ['^QmmVec'] "
                                  "(dispatched: CopyGeneral)"])

    def test_a_forbidden_kernel_fails(self):
        errors = gate.judge(self.row, PASSING_OUTPUT, 0, {"QmmVecQ4WordBF16", "MatmulBF16"})
        self.assertIn("q4-g64-t-decode: dispatched a kernel matching the forbidden ['^Matmul'] "
                      "(dispatched: MatmulBF16, QmmVecQ4WordBF16)", errors)

    def test_a_skipped_or_failing_case_fails(self):
        seen = {"QmmVecQ4WordBF16"}
        self.assertTrue(any("the case skipped" in e for e in
                            gate.judge(self.row, PASSING_OUTPUT + "Skipping: no device\n", 0, seen)))
        self.assertTrue(any("exit status 3" in e for e in gate.judge(self.row, PASSING_OUTPUT, 3, seen)))
        self.assertTrue(any("no doctest summary" in e for e in gate.judge(self.row, "", 0, seen)))

    def test_a_dropped_timeline_leaves_the_dispatch_unproven(self):
        errors = gate.judge(self.row, PASSING_OUTPUT, 0, None)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("dispatch is unproven", errors[0])

    def test_a_pin_the_run_never_dispatched_fails(self):
        row = copy.deepcopy(self.row)
        row["vulkan"]["pin"] = ["QmmVecQ4WordBF16", "QmmVecQ8WordSubgroupBF16"]
        errors = gate.judge(row, PASSING_OUTPUT, 0, {"QmmVecQ4WordBF16"})
        self.assertEqual(errors, ["q4-g64-t-decode: pinned kernels never dispatched: "
                                  "QmmVecQ8WordSubgroupBF16"])

    def test_timeline_kernels_come_from_dispatch_events_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.ndjson"
            kernels = ["Copy", "QmmVecQ4WordBF16", "MatmulBF16"]
            events = [
                json.dumps({"k": "meta", "written": 3, "dropped": 0, "busy_dropped": 0}),
                json.dumps({"k": "e", "seq": 0, "kind": "cmd_record", "sub": "pipeline", "d": 2}),
                json.dumps({"k": "e", "seq": 1, "kind": "cmd_record", "sub": "dispatch", "d": 1}),
                json.dumps({"k": "e", "seq": 2, "kind": "cmd_record", "sub": "dispatch", "d": 0}),
                json.dumps({"k": "summary", "totals": []}),
            ]
            path.write_text("\n".join(events) + "\n")
            self.assertEqual(gate.timeline_kernels(path, kernels),
                             {"QmmVecQ4WordBF16", "Copy"})


class TestKnownGaps(GateFixture):
    """A known gap is a measured divergence: the run accepts exactly the recorded one."""

    def gap(self, gid):
        return next(g for g in self.table["known_gaps"] if g["id"] == gid)

    def test_every_gap_names_a_row_and_the_list_stays_under_its_cap(self):
        self.assertEqual(self.errors(), [])
        self.assertEqual(len(self.table["known_gaps"]), self.table["known_gaps_cap"])
        ids = {r["id"] for r in self.table["rows"]}
        self.assertTrue({g["id"] for g in self.table["known_gaps"]} <= ids)

    def test_a_gap_over_the_cap_fails(self):
        table = copy.deepcopy(self.table)
        table["known_gaps"].append(copy.deepcopy(table["known_gaps"][0]))
        errors = self.errors(table)
        self.assertTrue(any("6 known gaps over the cap 5" in e for e in errors), errors)
        self.assertTrue(any("duplicate known gap" in e for e in errors), errors)

    def test_a_gap_must_name_a_row_a_kind_a_recorded_dispatch_a_date_and_a_note(self):
        for mutate, text in (
                (lambda g: g.__setitem__("id", "no-such-row"), "names no row"),
                (lambda g: g.__setitem__("kind", "cosmetic"), "kind must be one of"),
                (lambda g: g.__setitem__("dispatched", ["^NoSuchKernel"]), "names no declared ComputeKernel"),
                (lambda g: g.__setitem__("dispatched", []), "records no dispatch"),
                (lambda g: g.__setitem__("since", ""), "missing since"),
                (lambda g: g.__setitem__("note", ""), "missing note")):
            table = copy.deepcopy(self.table)
            mutate(table["known_gaps"][0])
            errors = self.errors(table)
            self.assertTrue(any(text in e for e in errors), (text, errors))

    def test_a_dispatch_gap_passes_only_as_the_recorded_composition(self):
        gap, row = self.gap("q4-g64-n-prefill"), self.row("q4-g64-n-prefill")
        recorded = {"DequantQ4BF16V", "MatmulBF16", "CastBF16F32", "CastF32BF16"}
        self.assertEqual(gate.judge_gap(gap, row, PASSING_OUTPUT, 0, recorded), [])
        changed = gate.judge_gap(gap, row, PASSING_OUTPUT, 0, recorded - {"DequantQ4BF16V"})
        self.assertEqual(changed, ["q4-g64-n-prefill: the gap changed: the recorded dispatch "
                                  "['^DequantQ4'] no longer ran (dispatched: CastBF16F32, "
                                  "CastF32BF16, MatmulBF16)"])
        closed = gate.judge_gap(gap, row, PASSING_OUTPUT, 0,
                                {"QmmPrefillFmaBF16", "CastBF16F32", "CastF32BF16"})
        self.assertEqual(closed, ["q4-g64-n-prefill: the gap closed: the dispatch now satisfies "
                                  "the row; remove the known gap"])
        # A dispatch gap still has to pass its case: the numerics bound may not fail.
        failing = gate.judge_gap(gap, row, BOUND_FAILING_OUTPUT, 1, recorded)
        self.assertEqual(len(failing), 3, failing)
        self.assertTrue(all(e.startswith("q4-g64-n-prefill: ") and "gap" not in e for e in failing), failing)
        self.assertEqual(len(gate.judge_gap(gap, row, PASSING_OUTPUT, 0, None)), 1)

    def test_a_numerics_gap_passes_only_as_the_recorded_bound_failure(self):
        gap, row = self.gap("q4-g64-n-decode"), self.row("q4-g64-n-decode")
        recorded = {"QmmVecSubgroupBF16", "CastBF16F32", "CastF32BF16"}
        self.assertEqual(gate.judge_gap(gap, row, BOUND_FAILING_OUTPUT, 1, recorded), [])
        closed = gate.judge_gap(gap, row, PASSING_OUTPUT, 0, recorded)
        self.assertEqual(closed, ["q4-g64-n-decode: the gap closed: the case passes; remove the "
                                  "known gap"])
        other = gate.judge_gap(gap, row, OTHER_FAILURE_OUTPUT, 1, recorded)
        self.assertEqual(other, ["q4-g64-n-decode: the gap changed: the case fails on something "
                                 "other than the recorded numerics bound"])
        wrong_kernel = gate.judge_gap(gap, row, BOUND_FAILING_OUTPUT, 1, {"MatmulVecBF16"})
        self.assertTrue(any("the gap changed: the recorded dispatch" in e for e in wrong_kernel))
        self.assertEqual(len(gate.judge_gap(gap, row, BOUND_FAILING_OUTPUT, 1, None)), 1)


class TestCommandLines(unittest.TestCase):
    def test_check_runs_from_the_shell_and_is_quiet_on_success(self):
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/ci/quant_dispatch_parity.py"),
                               "check"], capture_output=True, text=True, check=False, cwd=str(REPO_ROOT))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertRegex(proc.stdout, r"quant-dispatch-parity: \d+ rows, \d+ known gaps, "
                                      r"consistent; Metal side ")
        self.assertEqual(proc.stderr, "")

    def test_run_without_a_build_is_a_named_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/ci/quant_dispatch_parity.py"),
                                   "run", "--build", tmp], capture_output=True, text=True,
                                  check=False, cwd=str(REPO_ROOT))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not built in", proc.stderr)

    def test_run_refuses_under_capability_simulation(self):
        env = dict(os.environ, MLX_OMARCHY_CAPS_SIM="x")
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/ci/quant_dispatch_parity.py"),
                                   "run", "--build", tmp],
                                  capture_output=True, text=True, check=False, cwd=str(REPO_ROOT),
                                  env=env)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("unset MLX_OMARCHY_CAPS_SIM", proc.stderr)


if __name__ == "__main__":
    unittest.main()
