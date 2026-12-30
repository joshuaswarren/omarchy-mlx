"""G24: warmed BF16 vs sparse prefix KV + DFlash2 suffix + layerwise 4/8-bit.

Run with python -m scripts.full_stack_abba --out receipt.json. Each GSM8K
question is a text completion, not a math accuracy test. Only its beginning
is given to the decoder. Quality is teacher-forced perplexity on the rest.
"""
import hashlib
import json
import time
from copy import deepcopy
from dataclasses import dataclass

from omarchy_mlx import dflash2_suffix
from scripts.spec_quant_abba import make_mixed_predicate


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sparse_state(state):
    """Keep four attention sinks and the most recent half of a shared prefix."""
    import mlx.core as mx

    return tuple(mx.concatenate([x[:, :, :4], x[:, :, x.shape[2] // 2:]], axis=2)
                 for x in state)


class PrefixKV:
    """RoPE uses the original positions; attention sees only retained rows."""

    def __init__(self, state, length):
        from mlx_lm.models.cache import KVCache

        self.kv = KVCache()
        self.kv.state = state
        self.gap = length - self.kv.offset
        self.update_and_fetch = self.kv.update_and_fetch
        self.make_mask = self.kv.make_mask
        self.trim = self.kv.trim

    @property
    def offset(self):
        return self.gap + self.kv.offset


@dataclass
class Arm:
    model: object
    prefix: list
    states: list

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


def build_arms(model, prefix):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    if not all(p.dtype == mx.bfloat16 for _, p in tree_flatten(model.parameters())):
        raise ValueError('baseline must be BF16 throughout')
    candidate = deepcopy(model)
    linear = make_mixed_predicate(nn)

    def quantize(path, module):
        # The three checkpoints use the embedding as their output head.
        if isinstance(module, nn.Embedding):
            return {'bits': 8, 'group_size': 64}
        return linear(path, module)

    nn.quantize(candidate, class_predicate=quantize)
    mx.eval(candidate.parameters())
    packed = {path: (m.bits, m.group_size) for path, m in
              tree_flatten(candidate.leaf_modules(), is_leaf=nn.Module.is_module)
              if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))}
    bits = sorted({width for width, _ in packed.values()})
    if bits != [4, 8] or len(prefix) < 10:
        raise ValueError('expected mixed 4/8-bit layers and a sparsifiable prefix')
    _, cache = Arm(candidate, [], []).start(prefix)
    states = [sparse_state(layer.state) for layer in cache]
    mx.eval(states)
    return Arm(model, [], []), Arm(candidate, prefix, states), {
        'bits': bits, 'modules': len(packed), 'plan_sha256': digest(packed),
    }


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
        drafter = dflash2_suffix.MarkovSuffixModel().fit(prompt)
        stats = dflash2_suffix.decode(prompt, target, drafter, max_tokens=tokens)
    else:
        stats = dflash2_suffix.decode_plain(prompt, target, max_tokens=tokens)
    mx.synchronize()
    elapsed = time.perf_counter() - target.first_at
    if len(stats.tokens) != tokens or bool(stats.drafted) != bool(arm.states):
        raise RuntimeError('incomplete decode or inactive DFlash2')
    return {
        'arm': 'B' if arm.states else 'A', 'reused_kv': arm.states[0][0].shape[2] if arm.states else 0,
        'ttft_s': target.first_at - start, 'decode_s': elapsed, 'decode_tokens': tokens - 1,
        'tok_s': (tokens - 1) / elapsed, 'tokens_sha256': digest(stats.tokens),
        'drafted': stats.drafted, 'accepted': stats.accepted, 'target_calls': stats.target_calls,
    }


def nll(arm, prompt, held_out):
    import mlx.core as mx
    import mlx.nn as nn

    logits, _ = arm.start(prompt + held_out[:-1])
    scores = logits[0, -len(held_out):].astype(mx.float32)
    return nn.losses.cross_entropy(scores, mx.array(held_out), reduction='mean').item()
