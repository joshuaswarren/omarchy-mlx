# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The small top-k path changes the scatter, not the selected tokens."""

import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


@pytest.mark.parametrize("version", VERSIONS)
def test_top_k_sparse_scatter_is_bit_exact(tmp_path, version):
    pkg = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import sys
from pathlib import Path

import mlx.core as mx
from mlx_provenance import native_provenance, provenance_line

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from mlx_lm.sample_utils import apply_top_k

mx.set_default_device(mx.cpu)
provenance = native_provenance(upstream_cpu=True)
print(provenance_line(provenance), flush=True)
assert provenance["verified"] == "match", provenance


def reference(logits, k):
    drop = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., k:]
    return mx.put_along_axis(logits, drop, mx.array(-float("inf"), logits.dtype), axis=-1)


for dtype, bits in ((mx.float32, mx.uint32), (mx.float16, mx.uint16), (mx.bfloat16, mx.uint16)):
    # Duplicate logits and signed zeros pin ties and exact gathered bits.
    source = mx.array([float("inf"), 3, 3, 1, -0., 0., -5, float("nan"), -float("inf")], dtype)
    for row in (source, source[None, :], mx.stack([source, source[::-1]])):
        for k in range(1, 9):
            got = apply_top_k(row, k)
            expected = reference(row, k)
            assert got.shape == row.shape and got.dtype == row.dtype
            assert mx.array_equal(got.view(bits), expected.view(bits)).item(), (dtype, row.shape, k)

for bad in (0, -1, 9, 1.5):
    try:
        apply_top_k(source, bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"accepted invalid top-k: {bad}")
''', pkg)
