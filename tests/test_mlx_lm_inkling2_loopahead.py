"""LoopAhead decoding of a looped Inkling2 model emits plain greedy decode's tokens.

The real patched mlx-lm runs on the stock MLX CPU wheel: a random-weight
inkling2 model with the real 24-layer / 48-visit loop (tiny dims, float32).
Besides the model's own early exits, scripted drafts that are always right,
right only after pass 2, or always wrong drive every accept and rollback path.
Each case must match generate_step token for token, also across the sliding
window, where drafting stops. Afterwards the cache must hold the prompt and
every yielded token, as generate_step's does: plain decode continues from it."""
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
from mlx_lm.generate import generate_step
from mlx_lm.models.inkling2 import loopahead
from mlx_lm.models.inkling2.config import ModelArgs
from mlx_lm.models.inkling2.model import Model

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
mx.random.seed(7)
model = Model(ModelArgs(model_type="inkling2", text_config=TEXT, vision_config=None))
mx.eval(model.parameters())
PROMPT = [1, 5, 9, 13, 42, 7, 3]
VOCAB = TEXT["vocab_size"]


def greedy(n, prompt=PROMPT, cache=None):
    steps = generate_step(mx.array(prompt, dtype=mx.uint32), model, max_tokens=n,
                          prompt_cache=cache)
    return [int(y) for y, _ in steps]


def ahead(n, cache=None, stats=None):
    out = list(loopahead.loopahead_generate_step(
        mx.array(PROMPT, dtype=mx.uint32), model, max_tokens=n, prompt_cache=cache,
        stats=stats))
    return [t for t, _, _ in out], [d for _, _, d in out]


def script_drafts(ref, rule):
    # Run the real early exit, then answer with the true next token where
    # rule(row) holds and a wrong one elsewhere.
    real = loopahead._Engine.draft

    def draft(self, row):
        real(self, row)
        i = row.pos + 1 - len(PROMPT)
        true = ref[i] if i < len(ref) else 0
        return true if rule(row) else (true + 1) % VOCAB

    loopahead._Engine.draft = draft
"""

OWN_EXITS = CODE + r"""
N = 32
ref = greedy(N + 5)
cache = model.make_cache()
stats = {}
toks, drafted = ahead(N, cache=cache, stats=stats)
assert toks == ref[:N], (toks, ref[:N])
assert stats["exits"] > 0 and stats["hits"] == sum(drafted), stats
assert greedy(4, prompt=[ref[N]], cache=cache) == ref[N + 1 : N + 5]

# max_tokens=-1 never stops, in both generators: take the same finite prefix.
from itertools import islice
prompt = mx.array(PROMPT, dtype=mx.uint32)
assert [int(y) for y, _ in islice(generate_step(prompt, model, max_tokens=-1), 12)] == ref[:12]
unlimited = loopahead.loopahead_generate_step(prompt, model, max_tokens=-1)
assert [t for t, _, _ in islice(unlimited, 12)] == ref[:12]
unlimited.close()
"""

SCRIPTED = CODE + r"""
N = 32
ref = greedy(N)
for name, rule in (("right", lambda row: True),
                   ("right after pass 2", lambda row: row.stage == 2),
                   ("wrong", lambda row: False)):
    script_drafts(ref, rule)
    stats = {}
    toks, drafted = ahead(N, stats=stats)
    assert toks == ref, (name, toks, ref)
    if name == "wrong":
        assert not any(drafted) and stats["dropped"] > 0, (name, drafted, stats)
    else:
        assert all(drafted), (name, drafted)
        assert (stats["dropped"] > 0) == (name == "right after pass 2"), (name, stats)
"""

WINDOW = CODE + r"""
N = 72  # positions 7..78 cross the 64-row sliding window
ref = greedy(N + 5)
script_drafts(ref, lambda row: row.stage == 2)  # every pass-1 row is rolled back
cache = model.make_cache()
toks, drafted = ahead(N, cache=cache)
assert toks == ref[:N], (toks, ref[:N])
assert all(drafted[:50]) and not any(drafted[60:]), drafted
assert greedy(4, prompt=[ref[N]], cache=cache) == ref[N + 1 : N + 5]
"""


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    return _patched_mlx_lm(tmp_path_factory.mktemp("loopahead"), request.param)


def test_own_early_exits_match_greedy(site):
    """The model's own pass-1 and pass-2 exits as drafts: generate_step's tokens, and
    plain decode continues from the cache afterwards."""
    _run_patched(OWN_EXITS, site)


def test_scripted_drafts_match_greedy(site):
    """Always-right drafts are all kept, right-after-pass-2 drafts replace the pass-1
    row, always-wrong drafts are all rolled back; the tokens never change."""
    _run_patched(SCRIPTED, site)


def test_drafting_stops_before_the_sliding_window_fills(site):
    """Past the point where a rotating cache could not undo a write, rows run without
    drafts; the tokens still match and the cache still continues plain decode."""
    _run_patched(WINDOW, site)
