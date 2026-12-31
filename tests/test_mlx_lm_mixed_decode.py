# SPDX-License-Identifier: MIT
"""G24: mixed packed Qwen3 MoE checkpoint through load_model and generate_step.

Run with ``PYTHONPATH=overlay/python:. python tests/test_mlx_lm_mixed_decode.py``
on Omarchy Vulkan with patched mlx-lm. The installer
CI cases use upstream MLX CPU with the offline PAIR1 inverse in place of the
Vulkan primitive only; the production module has no CPU decoder.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.test_apply_mlxlm_series import REPO, VERSIONS, _patched_mlx_lm


@pytest.mark.parametrize('version', VERSIONS)
def test_mixed_decode(tmp_path, version):
    pytest.importorskip('transformers')
    site = _patched_mlx_lm(tmp_path, version).parent
    paths = site, REPO / 'overlay/python', REPO
    subprocess.run(
        [sys.executable, __file__, '--cpu-reference'], check=True, timeout=180,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths))),
    )


def run(cpu_reference):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.generate import generate_step
    from mlx_lm.models.qwen3_moe import Model, ModelArgs
    from mlx_lm.utils import load_model

    from scripts.mlx_provenance import native_provenance, provenance_line, require_match
    from tests.stq4_fixture import pack, unpack_reference

    if cpu_reference:
        assert mx.default_device() == mx.cpu
        prov = native_provenance(upstream_cpu=True)
        print(provenance_line(prov), flush=True)
        assert prov['verified'] == 'match', prov

        def decode(t, u, v, k, n, bits, table, *, out_dtype, stream):
            assert (k, n, bits, table, stream) == (128, 128, 4, 'pair1-w16-v1', mx.gpu)
            bank = unpack_reference(*(np.asarray(x)[None, :] for x in (t, u, v)))
            return mx.array(bank[0], dtype=out_dtype)

        mx.fast.stq_decode = decode
    else:
        print(require_match(), flush=True)
        assert mx.default_device() == mx.gpu and hasattr(mx.fast, 'stq_decode')

    args = {
        'model_type': 'qwen3_moe', 'hidden_size': 128, 'num_hidden_layers': 2,
        'intermediate_size': 256, 'num_attention_heads': 4, 'num_experts': 4,
        'num_experts_per_tok': 2, 'decoder_sparse_step': 1, 'mlp_only_layers': [],
        'moe_intermediate_size': 128, 'rms_norm_eps': 1e-6, 'vocab_size': 128,
        'num_key_value_heads': 2, 'head_dim': 32, 'rope_theta': 10000.0,
        'tie_word_embeddings': False, 'max_position_embeddings': 256, 'norm_topk_prob': True,
    }
    affine, stq = [f'model.layers.{i}.mlp.switch_mlp.down_proj' for i in range(2)]
    q = {'bits': 3, 'group_size': 64, 'mode': 'affine', affine: {'bits': 3},
         stq: {'bits': 4, 'group_size': 128, 'mode': 'pair1-w16-v1'}}
    mx.random.seed(11)
    dense = Model(ModelArgs.from_dict(args))
    dense.eval()
    weights = dict(tree_flatten(dense.parameters()))
    reference = dict(weights)
    planes = mx.quantize(weights.pop(affine + '.weight'), bits=3, group_size=64)
    for key, plane in zip(('weight', 'scales', 'biases'), planes):
        weights[f'{affine}.{key}'] = plane
    reference[affine + '.weight'] = mx.dequantize(*planes, bits=3, group_size=64)
    packed = pack(np.asarray(weights.pop(stq + '.weight')))
    reference[stq + '.weight'] = mx.array(unpack_reference(*packed).swapaxes(1, 2).copy())
    weights[stq + '.trellis'] = mx.array(packed[0].reshape(4, 8, 8, 64))
    weights[stq + '.suh'] = mx.array(packed[1])
    weights[stq + '.svh'] = mx.array(packed[2])
    explicit = Model(ModelArgs.from_dict(args))
    explicit.load_weights(list(reference.items()))
    explicit.eval()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'config.json').write_text(json.dumps(dict(args, quantization=q)))
        mx.save_safetensors(str(root / 'model.safetensors'), weights)
        mixed, cfg = load_model(root)
    assert cfg['quantization'] == q
    modules = dict(mixed.named_modules())
    assert (modules[affine].bits, modules[affine].group_size) == (3, 64)
    assert (modules[stq].bits, modules[stq].mode) == (4, 'pair1-w16-v1')
    assert 'weight' not in modules[stq]
    assert 'scales' not in modules['model.layers.0.mlp.switch_mlp.up_proj']
    ids = mx.array(np.random.default_rng(24).integers(0, 128, size=129, dtype=np.int32))

    def greedy(model):
        steps = list(generate_step(ids[:8], model, max_tokens=32))
        return [int(t) for t, _ in steps], np.asarray(mx.stack([p for _, p in steps]))

    tokens, log_probs = greedy(mixed)
    expected, expected_probs = greedy(explicit)
    assert len(tokens) == 32 and tokens == expected
    prob_error = np.max(np.abs(log_probs - expected_probs))
    assert prob_error <= 0.01, prob_error

    def score(model):
        logits = model(ids[None, :-1])[0].astype(mx.float32)
        targets = mx.take_along_axis(logits, ids[1:, None], axis=-1).squeeze(-1)
        loss = mx.logsumexp(logits, axis=-1) - targets
        return mx.exp(mx.mean(loss)).item(), np.asarray(logits)

    baseline, _ = score(dense)
    expected_ppl, expected_logits = score(explicit)
    ppl, logits = score(mixed)
    delta = 100 * (ppl / baseline - 1)
    error = np.max(np.abs(logits - expected_logits))
    print('greedy SHA256', hashlib.sha256(bytes(tokens)).hexdigest(),
          'max logprob error', prob_error, 'max logit error', error,
          'PPL dense, explicit, mixed', baseline, expected_ppl, ppl, 'delta %', delta)
    assert np.isfinite([baseline, expected_ppl, ppl]).all()
    assert error <= 0.01 and delta < 0.5


if __name__ == '__main__':
    run(sys.argv[1:] == ['--cpu-reference'])
