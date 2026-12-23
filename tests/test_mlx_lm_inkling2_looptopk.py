"""LoopSpec draft/verify top_k scheduling for the looped Inkling2 MoE.

With ``loop_config["loopspec"]`` the draft passes route ``draft_top_k``
experts and the verification passes keep ``num_experts_per_tok``; the L1
renormalization still scales to ``route_scale``. The schedule is a
proposal only: LoopAhead verifies every drafted token at full k and rolls
the rows a wrong draft wrote, so greedy output stays identical to the
serial pass schedule. The anti-freeze guard is structural - the pass
index comes from the visit the layer call serves and every router call
recomputes under that pass's own top_k, so a loop-1 draft selection
cannot carry into loops 2-3. These run on the stock MLX CPU wheel."""
import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched

CODE = r"""
import sys, types
pkg = types.ModuleType("mlx_lm"); pkg.__path__ = [sys.argv[1]]; sys.modules["mlx_lm"] = pkg
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import generate_step
from mlx_lm.models.inkling2 import layers
from mlx_lm.models.inkling2.config import ModelArgs
from mlx_lm.models.inkling2.model import Model
from mlx_lm.models.inkling2.loopahead import loopahead_generate_step

TEXT = dict(
    hidden_size=64, num_hidden_layers=24, vocab_size=128, unpadded_vocab_size=128,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=64,
    local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
    d_rel=4, rel_extent=32, log_scaling_n_floor=8192, log_scaling_alpha=0.1,
    rms_norm_eps=1e-6, qk_l2_clip_threshold=0.5, rel_l2_clip_threshold=0.25,
    sconv_kernel_size=4, n_layers_per_attn_res_block=6, n_routed_experts=8,
    num_experts_per_tok=2, intermediate_size=128, mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0, route_scale=8.0, final_logit_softcapping=30.0,
    loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 16,
                 "is_varloop": False},
)
PROMPT = [1, 5, 9, 13, 42, 7, 3]
CORE = range(TEXT["loop_config"]["core_start"], TEXT["loop_config"]["core_end"])
WIDTH = len(CORE)
PASSES = TEXT["loop_config"]["num_passes"]
# MoE visits per decode token: every decoder layer owns a SparseMoeBlock, so
# prelude + num_passes core passes + coda all route, once per layer visit.
MOE_PER_TOKEN = TEXT["num_hidden_layers"] + WIDTH * (PASSES - 1)


def build(loopspec):
    cfg = dict(TEXT)
    cfg["loop_config"] = dict(TEXT["loop_config"])
    if loopspec is not None:
        cfg["loop_config"]["loopspec"] = loopspec
    mx.random.seed(11)
    model = Model(ModelArgs(model_type="inkling2", text_config=cfg, vision_config=None))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=32, bits=4,
                class_predicate=lambda p, m: hasattr(m, "to_quantized") and "experts" in p)
    model.eval()
    mx.eval(model.parameters())
    return model


def routed_calls(model):
    # (loop_pass, top_k, route_scale) seen by every Inkling2LoopTopKRouter call.
    record = []
    orig = layers.Inkling2LoopTopKRouter._route

    def spy(self, hidden_states, top_k, route_scale):
        record.append((layers._LOOP_PASS[0], top_k, route_scale))
        return orig(self, hidden_states, top_k, route_scale)

    layers.Inkling2LoopTopKRouter._route = spy
    try:
        yield record
    finally:
        layers.Inkling2LoopTopKRouter._route = orig


import contextlib
routed_calls = contextlib.contextmanager(routed_calls)


def decode(model, n=12):
    steps = generate_step(mx.array(PROMPT, dtype=mx.uint32), model, max_tokens=n)
    return [int(y) for y, _ in steps]


# Baseline: no loopspec section - every routing call selects the full k.
model = build(None)
assert not hasattr(model.model.language_model.args, "draft_passes") or \
    model.model.language_model.args.draft_top_k == 0
with routed_calls(model) as base_calls:
    base = decode(model)
assert base_calls, "no routing calls recorded"
assert all(k == TEXT["num_experts_per_tok"] for _, k, _ in base_calls), set(
    k for _, k, _ in base_calls
)
assert all(s == TEXT["route_scale"] for _, _, s in base_calls)

# Draft schedule: pass 0 routes draft_top_k, passes 1-2 keep the full k,
# every call renormalizes to route_scale.
DRAFT = 1
model = build({"draft_top_k": DRAFT, "draft_passes": [0]})
args = model.model.language_model.args
assert args.draft_top_k == DRAFT and args.draft_passes == (0,)
gates = [m for _, m in model.named_modules()
         if isinstance(m, layers.Inkling2LoopTopKRouter)]
assert gates, "MoE blocks did not get Inkling2LoopTopKRouter"
assert all(g.draft_top_k == DRAFT and g.draft_passes == frozenset((0,)) for g in gates)

with routed_calls(model) as calls:
    spec = decode(model)
by_pass = {}
for p, k, s in calls:
    assert s == TEXT["route_scale"], (p, k, s)
    by_pass.setdefault(p, set()).add(k)
assert by_pass.get(0) == {DRAFT}, by_pass
assert by_pass.get(1) == {TEXT["num_experts_per_tok"]}, by_pass
assert by_pass.get(2) == {TEXT["num_experts_per_tok"]}, by_pass
assert by_pass.get(None) == {TEXT["num_experts_per_tok"]}, by_pass

# Anti-freeze, explicit: a draft-pass routing call is followed by verify-pass
# calls at the full k on the same decode token. If loop-1 expert IDs froze
# across loops 2-3, those calls would read the draft width instead.
EXPECT_SEQ = (
    [None] * CORE.start
    + [0] * WIDTH
    + [1] * WIDTH
    + [2] * WIDTH
    + [None] * (TEXT["num_hidden_layers"] - CORE.stop)
)
assert len(EXPECT_SEQ) == MOE_PER_TOKEN
for token_calls in (
    calls[i : i + MOE_PER_TOKEN] for i in range(0, len(calls), MOE_PER_TOKEN)
):
    assert len(token_calls) == MOE_PER_TOKEN
    assert [p for p, _, _ in token_calls] == EXPECT_SEQ
    for (p, k, _), (p2, k2, _) in zip(token_calls, token_calls[1:]):
        if p == 0 and p2 != 0:
            assert k2 == TEXT["num_experts_per_tok"], (p, k, p2, k2)

# Lossless contract: LoopAhead verifies at the same schedule, so its
# committed greedy stream equals the serial pass schedule token for token.
stats = {}
with routed_calls(model):
    ahead = [
        int(y)
        for y, _, _ in loopahead_generate_step(
            mx.array(PROMPT, dtype=mx.uint32), model, max_tokens=12, stats=stats
        )
    ]
assert ahead == spec, (ahead, spec)

# A draft_passes entry naming the verification pass is dropped, and a k that
# is not strictly smaller than num_experts_per_tok disables the schedule.
model = build({"draft_top_k": DRAFT, "draft_passes": [0, 2]})
assert model.model.language_model.args.draft_passes == (0,)
model = build({"draft_top_k": TEXT["num_experts_per_tok"], "draft_passes": [0]})
assert model.model.language_model.args.draft_top_k == 0
with routed_calls(model) as guard_calls:
    decode(model, n=4)
assert all(k == TEXT["num_experts_per_tok"] for _, k, _ in guard_calls)

# On a trained checkpoint the L1-renormalized draft is expected to keep
# greedy parity with the unscheduled baseline; on random fixture weights
# pass-1's message bank drifts, so this is recorded, not asserted.
print(
    "looptopk: serial", spec, "base", base, "spec==base", spec == base,
    "loopahead==serial", ahead == spec,
    "draft/verify widths", sorted(by_pass.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])),
    "stats", stats, flush=True,
)
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("looptopk"), request.param)


def test_loopspec_draft_verify_topk(site):
    """Pass-1 drafts at draft_top_k under route_scale, verification passes keep
    num_experts_per_tok, no draft routing survives into loops 2-3, and
    LoopAhead's committed stream stays identical to the serial schedule."""
    _run_patched(CODE, site)
