"""The sglang-native (oQ) checkpoint's loop_down maps to bf16 MessageGate down_proj weights.

Inkling-2-Mini-oQ4e-mtp ships ``model.layers.N.loop_down`` in float32. Kept in f32, MessageGate leaves the fused
``inkling_message_gate_pre_down`` route (taken only for a bf16 down_proj) for a dense f32 matmul whose bits depend on
how many rows it runs, so a k-row MTP verify stops matching one-row greedy decode from the second loop pass on (rowexact
on jw16: logits bit-equal 0/8 as loaded, 8/8 with down_proj in bf16). The mlx-community 4-bit conversion of the same
model stores this weight in bf16. The mapping runs on the stock MLX CPU wheel."""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

CODE = r"""
import sys, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
import mlx.core as mx
from mlx_lm.models.inkling2 import checkpoint

rank, hidden = 16, 64
mx.random.seed(11)
# one gate's slice of loop_down, as the checkpoint stores it: [2, hidden, rank], float32
down = mx.random.normal((2, hidden, rank)).astype(mx.float32)
w = checkpoint._message_gate_down(down, rank, hidden)
assert w.shape == (rank, 2 * hidden), w.shape
assert w.dtype == mx.bfloat16, w.dtype
expected = down.transpose(2, 0, 1).reshape(rank, 2 * hidden).astype(mx.bfloat16)
assert mx.array_equal(w, expected).item()
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("mgdown"), request.param)


def test_oq_loop_down_maps_to_bf16_message_gate_down_proj(site):
    _run_patched(CODE, site)
