"""mlx_lm.utils.load_model loads a checkpoint whose NVFP4 experts carry a global scale.

Inkling-2-Mini-4bit's config names only the affine 4-bit default. Its MoE experts
are NVFP4 with a per-expert global scale (layers 0-19) and MXFP8 (layers 20-23).
The loader must infer each layer's mode from the saved tensors and build the NVFP4
experts with a global scale. A random-weight inkling2 is packed the same way on the
stock MLX CPU wheel, saved, and loaded back through the real patched mlx-lm (both
series): every tensor must come back as saved."""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

CODE = r"""
import json, pathlib, sys, tempfile, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.inkling2.config import ModelArgs
from mlx_lm.models.inkling2.model import Model
from mlx_lm.utils import load_model

TEXT = dict(
    hidden_size=64, num_hidden_layers=24, vocab_size=128, unpadded_vocab_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=64,
    local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    d_rel=4, rel_extent=32, log_scaling_n_floor=8192, log_scaling_alpha=0.1,
    rms_norm_eps=1e-6, qk_l2_clip_threshold=22.627, rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4, n_layers_per_attn_res_block=6, n_routed_experts=8,
    num_experts_per_tok=2, intermediate_size=128, mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0, route_scale=8.0, final_logit_softcapping=30.0,
    loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16,
                 "is_varloop": False},
)
mx.random.seed(11)
model = Model(ModelArgs(model_type="inkling2", text_config=TEXT, vision_config=None))


def packing(path, module):
    if ".experts." not in path or not hasattr(module, "to_quantized"):
        return False
    if int(path.split(".layers.")[1].split(".")[0]) < 20:
        return {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
    return {"group_size": 32, "bits": 8, "mode": "mxfp8"}


nn.quantize(model, class_predicate=packing)
saved = dict(tree_flatten(model.parameters()))
assert sum(k.endswith(".global_scale") for k in saved) == 40, sorted(saved)[:5]
with tempfile.TemporaryDirectory() as d:
    path = pathlib.Path(d)
    mx.save_safetensors(str(path / "model.safetensors"), saved)
    config = {"model_type": "inkling2", "text_config": TEXT,
              "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
    (path / "config.json").write_text(json.dumps(config))
    loaded, _ = load_model(path)
got = dict(tree_flatten(loaded.parameters()))
assert sorted(got) == sorted(saved), sorted(set(got) ^ set(saved))[:6]
for key, value in saved.items():
    assert got[key].dtype == value.dtype and mx.array_equal(got[key], value).item(), key
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("loadgs"), request.param)


def test_nvfp4_experts_with_global_scale_load_as_saved(site):
    """NVFP4 experts with a global scale and MXFP8 experts load from a checkpoint
    whose config names only the affine default, and every tensor matches."""
    _run_patched(CODE, site)
