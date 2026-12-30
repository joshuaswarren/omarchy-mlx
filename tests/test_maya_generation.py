"""Exercise the installed generators on both pinned lines without a model download."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.omarchy_maya import AUTO_KV_START, PromptCopy, add_options, configure
from tests.test_apply_mlxlm_series import _patched_mlx_lm


def options(*args):
    parser = argparse.ArgumentParser()
    parser.add_argument('--kv-bits', type=int)
    parser.add_argument('--quantized-kv-start', type=int)
    parser.add_argument('--num-draft-tokens', type=int, default=3)
    parser.add_argument('--max-kv-size', type=int)
    add_options(parser)
    parsed = parser.parse_args(args)
    configure(parser, parsed, 5000)
    return parsed.kv_bits, parsed.quantized_kv_start


def test_cache_policy():
    assert options('--kv', 'auto') == (8, 512 * 1024)
    assert options('--kv', 'auto', '--quantized-kv-start', '23') == (8, 23)
    assert options('--kv', 'q8') == (8, 0)
    assert options('--kv', 'f16')[0] is None
    assert options('--kv-bits', '4') == (4, 5000)
    assert AUTO_KV_START == 512 * 1024


@pytest.mark.parametrize('extra', [('--kv-bits', '4'), ('--quantized-kv-start', '-1')])
def test_ambiguous_or_invalid_kv(extra):
    with pytest.raises(SystemExit):
        options('--kv', 'auto', *extra)


def test_copy_extends_longest_match_and_indexes_only_committed_tokens():
    draft = PromptCopy([0, 1, 2, 3, 8, 1, 2, 3, 9, 0, 1, 2, 3])
    assert draft.propose(1) == [8]
    assert draft.propose(3) == [8, 1, 2]
    draft.append(9)
    assert draft.propose(3) == [0, 1, 2]
    assert PromptCopy([1, 2, 3, 5, 1, 2, 3, 6, 1, 2, 3]).propose(1) == [6]
    assert PromptCopy([1, 2, 3, 1, 2]).propose(3) == []
    assert PromptCopy([7] * 8).propose(7) == [7]


def test_g24_single_invocation_cli():
    """G24: one command line carries drafting and quantization together."""
    assert options('--kv', 'q8', '--prompt-copy') == (8, 0)


@pytest.mark.parametrize('version', ['0.31.3', '0.32.0'])
def test_maya_generation(tmp_path, version):
    package = _patched_mlx_lm(tmp_path, version)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(package.parent), str(tmp_path)],
        env=dict(os.environ, HF_HUB_OFFLINE='1', MLX_OMARCHY_DFLASH2_KERNELS='0'),
        capture_output=True, text=True, timeout=150, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def exercise():
    import mlx.core as mx
    from mlx_lm.generate import (
        maybe_quantize_kv_cache,
        setup_arg_parser,
        speculative_generate_step,
    )
    from mlx_lm.models.cache import CacheList, KVCache, QuantizedKVCache
    from mlx_lm.models.deepseek_v32 import DeepseekV32Attention, ModelArgs

    mx.random.seed(33)
    parser = setup_arg_parser()
    args = parser.parse_args(['--kv', 'auto', '--quantized-kv-start', '4', '--prompt-copy'])
    configure(parser, args, 5000)
    assert args.prompt_copy
    pair = CacheList(KVCache(), KVCache())
    indexer = pair[1]
    cache = [pair]
    attn = DeepseekV32Attention(ModelArgs(
        hidden_size=64, index_head_dim=64, index_n_heads=2, index_topk=5, num_attention_heads=2,
        kv_lora_rank=64, q_lora_rank=64, qk_rope_head_dim=64, qk_nope_head_dim=64, v_head_dim=64,
    ))
    attn.set_dtype(mx.float16)
    for count in (3, 1):
        mx.eval(attn(mx.random.normal((1, count, 64)).astype(mx.float16), cache=pair))
        original = pair[0].state[:2]
        maybe_quantize_kv_cache(cache, args.quantized_kv_start, 64, args.kv_bits)
        if count == 3:
            assert type(pair[0]) is KVCache
    packed = pair[0]
    assert cache[0] is pair and pair[1] is indexer
    assert isinstance(packed, QuantizedKVCache) and packed.bits == 8 and packed.offset == 4
    assert indexer.keys.dtype == mx.float16 and indexer.offset == 4
    for before, after in zip(original, packed.state[:2], strict=True):
        restored = mx.dequantize(*after, bits=8, group_size=64)
        assert mx.allclose(before, restored, atol=0.03).item()
    for count in (1, 1, 2):  # No selection, sparse decode and sparse prefill.
        out = attn(mx.random.normal((1, count, 64)).astype(mx.float16), cache=pair)
        assert out.shape == (1, count, 64) and mx.isfinite(out).all().item()
        maybe_quantize_kv_cache(cache, 4, 64, 8)
        assert pair[0] is packed and pair[1] is indexer
    assert indexer.offset == packed.offset == 8

    class Cycle:
        layers = (None,)

        def __call__(self, x, cache):
            data = mx.zeros((1, 1, x.shape[1], 64), mx.float16)
            cache[0].update_and_fetch(data, data)
            return (mx.arange(6) == ((x[..., None] + 1) % 6)).astype(mx.float32)

    # The prompt suggests a wrong fourth token. No rejected row may enter the next lookup.
    prompt = mx.array([0, 1, 2, 3, 5, 0, 1, 2])
    cache = [KVCache()]
    rows = list(speculative_generate_step(
        prompt, Cycle(), None, prompt_cache=cache, max_tokens=17, num_draft_tokens=4,
        lookup_ngram_min=3, lookup_ngram_max=32, kv_bits=8, quantized_kv_start=7,
    ))
    assert [int(token) for token, _, _ in rows] == [(3 + i) % 6 for i in range(17)]
    assert rows[0][2] and not rows[1][2] and any(row[2] for row in rows[2:])
    assert isinstance(cache[0], QuantizedKVCache)


def exercise_dflash(root):
    import mlx.core as mx
    from mlx_lm.generate import generate_step, stream_generate
    from mlx_lm.models.inkling2 import Model
    from mlx_lm.models.inkling2.dflash2 import dflash2_generate_step

    from scripts.inkling2_micro import make_draft, micro_model_args, tokenizer

    target = Model(micro_model_args())
    target.eval()
    draft, vocab = make_draft(target, root)
    assert draft.sample_from_anchor and not draft.input_embed_norm
    context = mx.random.normal((1, 3, len(draft.target_layer_ids) * target.args.text.hidden_size))
    for from_anchor in (True, False):
        draft.sample_from_anchor = from_anchor
        full = draft.draft_block(1, context, draft.make_cache(), target, 8).tolist()
        assert len(full) == 7
        for count in (1, 3, 6):
            prefix = draft.draft_block(1, context, draft.make_cache(), target, 8, proposal_count=count)
            assert prefix.tolist() == full[:count]
    draft.sample_from_anchor = True
    for count in (0, 8):
        with pytest.raises(ValueError, match='proposal_count'):
            draft.draft_block(1, context, draft.make_cache(), target, 8, proposal_count=count)

    prompt = mx.array([1, 4, 3, 2, 1, 4, 3])
    reference = [int(t) for t, _ in generate_step(prompt, target, max_tokens=8)]
    rows = list(stream_generate(target, tokenizer(), prompt, draft_model=draft, max_tokens=8,
                                draft_vocab=vocab, prompt_copy=True, gate=False))
    assert [int(row.token) for row in rows] == reference

    # Force four misses after one accepted proposal, then accept the whole prefix.
    reference = [int(t) for t, _ in generate_step(prompt, target, max_tokens=32)]
    widths = []
    positions = []

    class TracedTarget:
        def __getattr__(self, name):
            return getattr(target, name)

        def __call__(self, x, cache, capture):
            if positions:
                widths.append(x.shape[1])
                assert cache[0][0].offset == prompt.size + positions[-1] - 1
            return target(x, cache=cache, capture=capture)

    def propose(anchor, ctx, cache, model, block_size, *args, proposal_count):
        draft.observe(ctx, cache)
        pos = cache[0].offset - prompt.size + 1
        positions.append(pos)
        assert anchor == reference[pos - 1]
        assert 1 <= proposal_count < block_size
        proposal = reference[pos:pos + proposal_count]
        if pos < 9 and proposal_count > 1:
            proposal[1] = (proposal[1] + 1) % 128
        return mx.array(proposal, mx.int32)

    draft.draft_block = propose
    for block_size in (None, 8):
        positions.clear()
        widths.clear()
        tokens = list(dflash2_generate_step(
            prompt, TracedTarget(), draft, max_tokens=len(reference), gate=False, block_size=block_size,
        ))
        assert [t for t, _, _ in tokens] == reference
        assert positions[:4] == [1, 3, 5, 7]
        assert all(2 <= w <= 8 for w in widths)
        if block_size is None:
            assert min(widths[:4]) < 8
        else:
            assert widths[:4] == [8] * 4


def exercise_g24(root):
    """G24: a single decode invocation produces tokens with the DFlash2
    drafter (and its PromptCopy suffix proposals) over mixed-precision
    layerwise weights — both features active in one request, no separate
    API calls."""
    from unittest.mock import patch

    import mlx.core as mx
    from mlx_lm.generate import generate_step, stream_generate
    from mlx_lm.models.inkling2 import Model
    from mlx_lm.omarchy_maya import PromptCopy as LoopPromptCopy

    from scripts.inkling2_micro import make_draft, micro_model_args, quantize_mixed
    from scripts.profile_dflash2 import bf16_target, speculative, weights_sha256

    target = Model(micro_model_args())
    target.eval()
    packed_bits = quantize_mixed(target)
    assert packed_bits['lm_head'][0] == 8, sorted(packed_bits)
    assert {b for b, _ in packed_bits.values()} == {4, 8}, sorted(packed_bits)

    prompt = mx.array([1, 2, 3, 4, 5, 6, 7])
    reference = [int(t) for t, _ in generate_step(prompt, target, max_tokens=12)]

    draft, vocab = make_draft(target, root / 'g24')
    drafted = []
    real_draft = draft.draft_block

    def counting_draft(*args, **kwargs):
        drafted.append(kwargs['proposal_count'])
        return real_draft(*args, **kwargs)

    draft.draft_block = counting_draft

    consulted = []
    real_propose = LoopPromptCopy.propose

    def counting_propose(self, count):
        found = real_propose(self, count)
        consulted.append(len(found))
        return found

    # Compare the trace to its own stream. Adaptive widths can change between
    # two calls even when the greedy token IDs are identical.
    rows = []

    def recording_stream(*args, **kwargs):
        for row in stream_generate(*args, **kwargs):
            rows.append(row)
            yield row

    with (
        patch.object(LoopPromptCopy, 'propose', counting_propose),
        patch('mlx_lm.generate.stream_generate', side_effect=recording_stream) as stream,
    ):
        tokens, trace = speculative(target, prompt, len(reference), draft, vocab)
    stream.assert_called_once()
    assert tokens == [int(row.token) for row in rows] == reference
    assert drafted, 'the DFlash2 drafter never proposed inside the decode'
    assert consulted, 'the suffix proposer never ran inside the decode'
    assert trace['overall']['accepted'] == sum(row.from_draft for row in rows)
    assert trace['dflash2']['proposed'] == sum(drafted) > 0
    assert trace['prompt_copy']['proposed'] == sum(consulted)

    # Verify the actual baseline and packing, without evaluating BF16 GatherMM.
    baseline = bf16_target()
    assert baseline.lm_head.weight.dtype == mx.bfloat16
    before = weights_sha256(baseline)
    assert quantize_mixed(baseline) == packed_bits
    assert weights_sha256(baseline) != before


if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1])
    exercise()
    exercise_dflash(Path(sys.argv[2]))
    exercise_g24(Path(sys.argv[2]))
