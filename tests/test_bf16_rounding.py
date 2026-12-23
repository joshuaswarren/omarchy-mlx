#!/usr/bin/env python3
"""Headless unit check of defs.bf16: float32 -> bf16 grid, round-to-nearest-even.

The GPU device check (tools/kernel_recheck/bf16_numeric.py) exercises the real
bfloat16_t store on hardware; this pins the pure-numpy reference against a
round-to-nearest-even built independently in this file (hi/lo split, bump on
> midpoint or == midpoint with odd hi), so a regression in defs.bf16 fails here
without a GPU. No mlx import; the docstring in test_kernel_recheck_defs.py has
promised this test_bf16_* for a while.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.kernel_recheck import defs


def rne_to_bf16(bits):
    """Round-to-nearest-even to the bf16 grid, from the float32 bit pattern.
    Deliberately a different construction from defs.bf16's add-half-ulp form."""
    hi = bits >> np.uint32(16)
    lo = bits & np.uint32(0xFFFF)
    bump = (lo > np.uint32(0x8000)) | (
        (lo == np.uint32(0x8000)) & ((hi & np.uint32(1)) == np.uint32(1)))
    return ((hi + bump.astype(np.uint32)) << np.uint32(16))


CASES = [
    ("zero_positive", 0x00000000),
    ("zero_negative", 0x80000000),
    ("one", 0x3F800000),
    ("minus_pi", 0xC0490FDB),
    ("tie_to_even_down", 0x3F808000),
    ("tie_to_even_up", 0x3F818000),
    ("just_below_tie", 0x3F807FFF),
    ("just_above_tie", 0x3F808001),
    ("max_finite_rounds_to_inf", 0x7F7FFFFF),
    ("inf_positive", 0x7F800000),
    ("subnormal_tiny", 0x00000001),
]


@pytest.mark.parametrize("name,bits", CASES)
def test_bf16_round_to_nearest_even(name, bits):
    x = np.array([bits], dtype=np.uint32).view(np.float32)
    got = defs.bf16(x).view(np.uint32)[0]
    want = rne_to_bf16(np.uint32(bits))
    assert int(got) == int(want), \
        f"{name}: got {int(got):#010x}, want {int(want):#010x}"