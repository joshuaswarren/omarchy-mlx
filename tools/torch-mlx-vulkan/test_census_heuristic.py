#!/usr/bin/env python3
"""Unit tests for census_heuristic.census — the per-op LOWERED/FALLBACK
decision read out of the eager-walk log. The old heuristic's tail check
(text.split(op)[-1]) put the FALLBACK word itself before the split point, so
an op that ONLY ever appeared on a FALLBACK line was reported as lowered —
the census asserting coverage it never got. A pure-mention line (neither
marker) still counts as lowered; a line that starts with FALLBACK must not."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from census_heuristic import census


def test_lowered_on_the_op_line_counts():
    r = {}
    census("LOWERED\taten.elu\talpha=1.2\n", "aten.elu", r)
    assert r["aten.elu"] is True


def test_lowered_before_the_op_on_the_same_line_counts():
    r = {}
    census("LOWERED\tselect_backward\tnode 3\n", "select_backward", r)
    assert r["select_backward"] is True


def test_fallback_only_mention_is_not_lowered():
    r = {}
    census("LOWERED\taten.add\nFALLBACK\taten.elu\tunsupported alpha\n",
           "aten.elu", r)
    assert r["aten.elu"] is False


def test_plain_mention_without_markers_still_counts():
    r = {}
    census("targeting aten.celu at node 2\n", "aten.celu", r)
    assert r["aten.celu"] is True


def test_lowered_elsewhere_beats_a_fallback_line():
    # the op lowered on one line and (same run) another node fell back: the
    # same-line LOWERED match wins
    r = {}
    census("LOWERED\taten.elu\tnode 1\nFALLBACK\taten.elu\tnode 9\n",
           "aten.elu", r)
    assert r["aten.elu"] is True


def test_absent_op_is_not_lowered():
    r = {}
    census("LOWERED\taten.add\n", "aten.elu", r)
    assert r["aten.elu"] is False
