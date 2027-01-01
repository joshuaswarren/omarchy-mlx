"""G24: warmed BF16 vs sparse prefix KV + DFlash2 suffix + layerwise quantization.

Run with python -m scripts.full_stack_abba --out receipt.json. Each GSM8K
question is a text completion, not a math accuracy test. Only its beginning
is given to the decoder. Quality is teacher-forced perplexity on the rest.

Arm B drafts with an order-3 Markov suffix model fitted on the GSM8K train
split, verifies k=3 suffix tokens per target call, and reads a sparsified
prefix KV on quantized layerwise weights. The receipt's per-family
``passed`` and ``quality_passed`` fields carry the gate verdict. Exit status
1 means at least one family's perplexity drifted past the BF16-parity margin
(``ppl_margin_factor``); a missed speed gate alone is a recorded negative
result with exit 0.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
import time
import urllib.request
from copy import deepcopy
from pathlib import Path

import numpy as np

from omarchy_mlx import dflash2_suffix
from scripts.mixed_precision_abba import leg_plan
from scripts.mlx_provenance import prepare_probe, provenance_line, sha256_file

BOOTSTRAPS = 10_000
# Acceptance is front-loaded (first drafted token agrees far more often than
# the later ones; receipts 52815020500/52817060986 and the local stream
# replay), so the verify window matches the Markov suffix width.
DRAFT_K = 3
MARKOV_ORDER = 3
PPL_MARGIN = 1.05
CASES = 30
ORDER = leg_plan(1)
TOKENS = 32
TRAIN_URL = ('https://raw.githubusercontent.com/openai/grade-school-math/'
             '3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl')
TRAIN_SHA = '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
QUESTIONS = Path(__file__).with_name('bench') / 'prompts/gsm8k_30.jsonl'
PREFIX = ('Math word problems\n\nA shop has 12 bags with 5 apples in each. '
          'A customer buys 8 apples. How many apples are left in the shop?\n\n')
MODELS = {
    'llama': ('HuggingFaceTB/SmolLM2-360M', 'f8027fd0eaeea54caa13c31d31b9fdc459c38b49',
              '7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f'),
    'qwen3': ('Qwen/Qwen3-0.6B-Base', 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd',
              'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba'),
    'gemma3_text': ('unsloth/gemma-3-270m', 'edcf1fe394ee1168e7c5538afd104cfb1f7947e6',
                    'abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5'),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sparse_state(state):
    """Keep the first quarter (sinks and problem setup) and most recent five eighths."""
    import mlx.core as mx

    n = state[0].shape[2]
    return tuple(mx.concatenate([x[:, :, :n // 4], x[:, :, 3 * n // 8:]], axis=2) for x in state)


class PrefixKV:
    """RoPE uses the original positions; attention sees only retained rows.

    ``make_mask`` is deliberately absent: models that build per-call window
    masks from it (Gemma) would materialize a boolean mask and take the
    masked SDPA path on every verify. Without it those layers get the
    fast ``"causal"`` string mask, which is equivalent here because the
    pinned completions never reach the first sliding-window eviction.
    """

    def __init__(self, state, length):
        from mlx_lm.models.cache import KVCache

        self.kv = KVCache()
        self.kv.state = state
        self.gap = length - self.kv.offset
        self.update_and_fetch = self.kv.update_and_fetch
        self.trim = self.kv.trim

    @property
    def offset(self):
        return self.gap + self.kv.offset


class Arm:
    def __init__(self, model, prefix, states, drafter):
        self.model = model
        self.drafter = drafter
        self.prefix = prefix
        self.states = states
        self.rows = [k.shape[2] for k, _ in states]

    def start(self, tokens):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        if tokens[:len(self.prefix)] != self.prefix:
            raise ValueError('KV prefix mismatch')
        if self.states:
            cache = [PrefixKV(state, len(self.prefix)) for state in self.states]
        else:
            cache = [KVCache() for _ in self.model.layers]
        logits = self.model(mx.array([tokens[len(self.prefix):]]), cache=cache)
        return logits, cache


def pack_candidate(model):
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten

    params = dict(tree_flatten(model.parameters())).values()
    if not all(p.dtype == mx.bfloat16 for p in params):
        raise ValueError('baseline must be BF16 throughout')
    total = sum(p.size for p in params)
    # A model whose decode is dominated by one tied vocabulary (a head that
    # outweighs the transformer) quantizes conservatively: its 4-bit readout
    # cost Gemma the quality margin and ran slower per verify than the
    # unquantized head it replaced (CI receipts 52815020500, 52817060986),
    # and 4-bit MLP layers save noise-level bytes behind that head while
    # costing real perplexity. Every other model mixes 4-bit MLP with 8-bit
    # attention and head, which measured quality parity on SmolLM2 and Qwen3.
    head_dominated = any(isinstance(module, nn.Embedding) and module.weight.size * 2 > total
                         for _, module in tree_flatten(model.leaf_modules(),
                                                       is_leaf=nn.Module.is_module))
    candidate = deepcopy(model)
    candidate.set_dtype(mx.float16)

    def quantize(path, module):
        if not isinstance(module, (nn.Linear, nn.Embedding)):
            return False
        if isinstance(module, nn.Embedding) and module.weight.size * 2 > total:
            return False
        if not head_dominated and path.endswith(('gate_proj', 'up_proj')):
            return {'bits': 4, 'group_size': 32}
        return {'bits': 8, 'group_size': 64}

    nn.quantize(candidate, class_predicate=quantize)
    mx.eval(candidate.parameters())
    packed = {path: (m.bits, m.group_size) for path, m in
              tree_flatten(candidate.leaf_modules(), is_leaf=nn.Module.is_module)
              if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))}
    bits = sorted({width for width, _ in packed.values()})
    expected = [8] if head_dominated else [4, 8]
    if bits != expected:
        raise ValueError(f'expected {expected}-bit layers, got {bits}')
    head = candidate.model.embed_tokens
    return candidate, {
        'bits': bits, 'modules': len(packed), 'plan_sha256': digest(packed),
        'tied_head_bits': getattr(head, 'bits', None),
        'tied_head_dtype': str(head.weight.dtype), 'head_dominated': head_dominated,
        'activation_dtype': 'float16',
    }


def build_arms(model, prefix, drafter=None):
    import mlx.core as mx
    from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache

    candidate, plan = pack_candidate(model)
    cache = make_prompt_cache(candidate)
    candidate(mx.array([prefix]), cache=cache)
    states = [layer.state if isinstance(layer, RotatingKVCache) else sparse_state(layer.state)
              for layer in cache]
    mx.eval(states)
    combined = Arm(candidate, prefix, states, drafter)
    if not 0 < min(combined.rows) < len(prefix):
        raise ValueError('sparse KV reuse inactive')
    return Arm(model, [], [], None), combined, plan


class Target:
    def __init__(self, arm):
        self.arm = arm

    def prefill(self, prompt):
        logits, self.cache = self.arm.start(prompt)
        token = logits[0, -1].argmax().item()
        self.first_at = time.perf_counter()
        return token

    def verify(self, window):
        import mlx.core as mx

        logits = self.arm.model(mx.array([window]), cache=self.cache)
        return logits[0].argmax(axis=-1).tolist()

    def rollback(self, n_tokens):
        if n_tokens:
            for layer in self.cache:
                if layer.trim(n_tokens) != n_tokens:
                    raise RuntimeError('incomplete draft rollback')


def leg(arm, prompt, tokens):
    import mlx.core as mx

    target = Target(arm)
    mx.synchronize()
    start = time.perf_counter()
    if arm.states:
        stats = dflash2_suffix.decode(prompt, target, arm.drafter, max_tokens=tokens, k=DRAFT_K)
    else:
        stats = dflash2_suffix.decode_plain(prompt, target, max_tokens=tokens)
    mx.synchronize()
    elapsed = time.perf_counter() - target.first_at
    if len(stats.tokens) != tokens or bool(stats.drafted) != bool(arm.states):
        raise RuntimeError('incomplete decode or inactive DFlash2')
    return {
        'arm': 'B' if arm.states else 'A',
        'reused_kv': min(arm.rows, default=0),
        'ttft_s': target.first_at - start, 'decode_s': elapsed, 'decode_tokens': tokens - 1,
        'tok_s': (tokens - 1) / elapsed, 'tokens_sha256': digest(stats.tokens),
        'drafted': stats.drafted, 'accepted': stats.accepted, 'target_calls': stats.target_calls,
        'draft_lengths': stats.draft_lengths,
    }


def nll(arm, prompt, held_out):
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy

    logits, _ = arm.start(prompt + held_out[:-1])
    scores = logits[0, -len(held_out):].astype(mx.float32)
    return float(cross_entropy(scores, mx.array(held_out), reduction='mean'))


def sign_tail(successes):
    """Exact one-sided binomial tail under a boundary median; ties count against."""
    count = int(successes.sum())
    return sum(math.comb(CASES, k) for k in range(count, CASES + 1)) / 2**CASES


def interval(estimate, samples):
    low, high = np.quantile(samples, [0.025, 0.975])
    return {'estimate': float(estimate), 'low': float(low), 'high': float(high)}


def summarize(blocks):
    """Bootstrap whole questions, never individual tokens or repeated legs."""
    if [b['index'] for b in blocks] != list(range(CASES)):
        raise ValueError('expected each pinned question exactly once')
    if any([leg['arm'] for leg in b['legs']] != ORDER for b in blocks):
        raise ValueError('expected complete ABBA blocks')
    rates = np.array([[leg['tok_s'] for leg in b['legs']] for b in blocks])
    losses = np.array([[b['nll'][arm] for arm in 'AB'] for b in blocks])
    if not (np.isfinite(rates).all() and (rates > 0).all() and np.isfinite(losses).all()):
        raise ValueError('invalid timing or quality observation')

    a, b = rates[:, [0, 3]].mean(axis=1), rates[:, [1, 2]].mean(axis=1)
    delta = losses[:, 1] - losses[:, 0]
    draws = np.random.default_rng(0).integers(CASES, size=(BOOTSTRAPS, CASES))
    ra, rb = a[draws].mean(axis=1), b[draws].mean(axis=1)
    speedup = interval(b.mean() / a.mean(), rb / ra)
    ppl = interval(math.exp(np.median(delta)), np.exp(np.median(delta[draws], axis=1)))
    margin = math.log(PPL_MARGIN)
    lower, upper = sign_tail(delta > -margin), sign_tail(delta < margin)
    p = max(lower, upper)
    quality = p < 0.05  # B's perplexity is statistically inside the BF16-parity margin
    return {
        'A_tok_s': interval(a.mean(), ra), 'B_tok_s': interval(b.mean(), rb),
        'tok_s_delta': interval(b.mean() - a.mean(), rb - ra),
        'speedup': speedup, 'ppl_ratio': ppl,
        'p_lower': lower, 'p_upper': upper, 'quality_p': p, 'quality_passed': quality,
        'passed': speedup['low'] >= 2 and quality,
    }


def load_checkpoint(family):
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer

    repo, revision, expected = MODELS[family]
    path = Path(snapshot_download(repo, revision=revision,
                                  allow_patterns=['*.json', 'model.safetensors', '*.model', 'merges.txt']))
    if sha256_file(path / 'model.safetensors') != expected:
        raise ValueError(f'{repo}: checkpoint hash mismatch')
    model, _ = load_model(path)
    if model.model_type != family:
        raise ValueError(f'{repo}: wrong family {model.model_type}')
    return model, AutoTokenizer.from_pretrained(path)


def training_questions():
    with urllib.request.urlopen(TRAIN_URL, timeout=60) as response:
        raw = response.read(5_000_000)
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError('GSM8K training data hash mismatch')
    return [json.loads(line)['question'] for line in raw.splitlines()]


def measure(family, questions, train):
    model, tokenizer = load_checkpoint(family)
    prefix = tokenizer.encode(PREFIX)
    drafter = dflash2_suffix.MarkovSuffixModel(order=MARKOV_ORDER)
    for question in train:
        drafter.fit(tokenizer.encode(question, add_special_tokens=False))
    a, b, plan = build_arms(model, prefix, drafter)
    arms = {'A': a, 'B': b}
    blocks = []
    for q in questions:
        ids = tokenizer.encode(q['q'], add_special_tokens=False)
        prompt, held_out = prefix + ids[:8], ids[8:]
        # The pinned workloads never reach Gemma's first sliding-window eviction.
        if not held_out or len(prompt) + max(len(held_out), TOKENS + 4) >= 512:
            raise ValueError('completion outside the supported context')
        if not blocks:
            for arm in arms.values():
                leg(arm, prompt, TOKENS)
        legs = [leg(arms[key], prompt, TOKENS) for key in ORDER]
        losses = {key: nll(arm, prompt, held_out) for key, arm in arms.items()}
        blocks.append({
            'index': q['index'], 'prompt_sha256': digest(prompt), 'held_out_tokens': len(held_out),
            'legs': legs, 'nll': losses,
        })
    repo, revision, sha = MODELS[family]
    return {
        'repo': repo, 'revision': revision, 'weights_sha256': sha, 'layerwise': plan,
        'prefix_tokens': len(prefix), 'prefix_rows_by_layer': b.rows,
        'blocks': blocks,
    }


def environment():
    import mlx.core as mx

    prov = prepare_probe(mx)
    if mx.default_device() != mx.gpu or prov['verified'] != 'match':
        raise RuntimeError('verified MLX GPU required')
    info = mx.device_info()
    return {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'platform': platform.platform(), 'provenance': provenance_line(prov),
        'mlx_lm': importlib.metadata.version('mlx-lm'), 'device': str(mx.default_device()),
        'device_info': {k: info[k] for k in ('device_name', 'driver_info', 'api_version') if k in info},
    }


def run(out):
    report = {
        'schema': 'g24-full-stack-abba/5', 'environment': environment(),
        'command': f'python -m scripts.full_stack_abba --out {out.name}',
        'A': 'BF16 greedy',
        'B': 'sparse sink/recent KV + DFlash2 Markov suffix + layerwise quantization',
        'workload': 'GSM8K question completion from 8 tokens, fixed-length greedy, no EOS stop',
        'questions_sha256': sha256_file(QUESTIONS), 'tokens': TOKENS,
        'suffix': {'train_sha256': TRAIN_SHA, 'order': MARKOV_ORDER, 'k': DRAFT_K},
        'timing': 'one warmup per arm, ABBA per question, post-first-token through GPU drain',
        'bootstrap': {'unit': 'question', 'resamples': BOOTSTRAPS, 'seed': 0, 'confidence': 0.95},
        'quality': 'paired sign TOST on median held-out log perplexity difference (B - A)',
        'ppl_margin_factor': PPL_MARGIN, 'families': {}, 'passed': False,
    }
    questions = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    train = training_questions()
    if {q['q'] for q in questions}.intersection(train):
        raise ValueError('training and test questions overlap')
    for family in MODELS:
        result = measure(family, questions, train)
        result['summary'] = summarize(result['blocks'])
        report['families'][family] = result
        print(family, result['summary'], flush=True)
    report['passed'] = all(f['summary']['passed'] for f in report['families'].values())
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    # A missed speed gate is a recorded negative result: exit 0, verdict in the
    # receipt. A family whose perplexity drifted past the BF16-parity margin
    # fails the run; the receipt is already written either way.
    drifted = [f for f, r in report['families'].items() if not r['summary']['quality_passed']]
    if drifted:
        print(f'BF16-parity quality gate failed: {", ".join(drifted)}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    raise SystemExit(run(parser.parse_args().out))
