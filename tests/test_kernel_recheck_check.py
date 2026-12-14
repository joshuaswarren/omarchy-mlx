"""Unit tests for tools.kernel_recheck.run.check — the comparator that turns a
GPU kernel's outputs into PASS/WRONG evidence. check zipped refs, outputs and
tolerances, and zip truncates at the shortest list: a kernel (or drifted spec)
returning fewer outputs than the reference produces would be scored "RESULT
pass" with some references silently never compared. check now refuses any
length disagreement; these tests pin that fail-closed behavior plus the
comparison semantics it must keep."""
import numpy as np

from tools.kernel_recheck.defs import EXACT, REL
from tools.kernel_recheck.run import check


def test_matching_outputs_pass_exact():
    refs = [np.ones((2, 2), dtype=np.float32)]
    outs = [np.ones((2, 2), dtype=np.float32)]
    ok, worst, detail = check("k", {"tol": [EXACT]}, {}, refs, outs)
    assert ok and worst == 0.0 and detail == ""


def test_shape_mismatch_fails():
    ok, _, detail = check("k", {"tol": [EXACT]}, {},
                          [np.ones((2, 2))], [np.ones((3, 2))])
    assert not ok and "shape" in detail


def test_within_tolerance_passes_and_exceeding_fails():
    refs = [np.full((2,), 1.0, dtype=np.float32)]
    ok, _, _ = check("k", {"tol": [REL]}, {}, refs, [np.full((2,), 1.0 + 1e-8)])
    assert ok
    ok, _, detail = check("k", {"tol": [REL]}, {}, refs, [np.full((2,), 2.0)])
    assert not ok and "bad" in detail


def test_fewer_outputs_than_references_fail_closed():
    # before the fix: zip truncated and this scored as a pass
    refs = [np.ones((2,)), np.ones((2,))]
    outs = [np.ones((2,))]
    ok, _, detail = check("k", {"tol": [EXACT, EXACT]}, {}, refs, outs)
    assert not ok and "output count" in detail


def test_fewer_tolerance_entries_fail_closed():
    refs = [np.ones((2,)), np.ones((2,))]
    outs = [np.ones((2,)), np.ones((2,))]
    ok, _, detail = check("k", {"tol": [EXACT]}, {}, refs, outs)
    assert not ok and "output count" in detail


def test_atomic_outputs_judged_at_rel_l2_bar():
    # a per-element miss that stays inside the aggregate bar: 6e-5 on one of
    # 64 elements is rel-L2 7.5e-6 <= 1e-5, while EXACT per-element fails
    ref = np.full((64,), 1.0, dtype=np.float32)
    out = ref.copy()
    out[0] = 1.0 + 6e-5
    ok, _, detail = check("k", {"tol": [EXACT], "atomic_outputs": True}, {},
                          [ref], [out])
    assert ok and "rel-L2" in detail
