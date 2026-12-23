#!/usr/bin/env python3
"""Unit tests for census_ptf_functable._verdict — the runtime LOWERED/FALLBACK
verdict read from the backend's per-node log. _verdict carried the same tail
check census_ptf.census had before its fix: text.split(op)[-1] puts the
FALLBACK word itself before the split point, so an op that only ever appeared
on a FALLBACK line was verdict-ed LOWERED. It now delegates to the fixed
census_heuristic.lowered so the two censuses cannot drift again."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from census_ptf_functable import _verdict


def test_lowered_on_the_op_line():
    assert _verdict("LOWERED\taten.elu\talpha=1.2\n", "aten.elu") == "LOWERED"


def test_fallback_only_mention_is_fallback():
    assert _verdict("LOWERED\taten.add\nFALLBACK\taten.elu\tunsupported\n",
                    "aten.elu") == "FALLBACK"


def test_plain_mention_without_markers_is_lowered():
    assert _verdict("targeting aten.celu at node 2\n", "aten.celu") == "LOWERED"


def test_absent_op_is_fallback():
    assert _verdict("LOWERED\taten.add\n", "aten.elu") == "FALLBACK"
