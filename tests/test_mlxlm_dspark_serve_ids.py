"""DSpark serve-ids elision (mlx-lm 0.31.3 and 0.32 series).

ErgoMTPDraft (serve/mlx_omarchy_ergo/mtp.py) serves its draft proposals to
the stock speculative loop as peaked vocab-wide logits: an ``-1e9`` fill the
size of the vocabulary, one 30.0 peak, built per drafted token and then
logsumexp'd by ``_process_and_sample`` — whose result the draft side of the
loop discards. When the shim exposes ``serve_token_id``/``serve_token_ids``
and no ``logits_processors`` are installed, the patched ``_prefill`` and
``_draft_generate`` take the ids directly; the peaked array is still the
contract for any unpatched consumer. These tests pin that contract and,
where mlx imports, check the patched loop emits the same tokens through the
id path while never building the peaked array."""
import ast
import os
import subprocess
import sys

import pytest

from tests.test_apply_mlxlm_series import SCRIPT, _pristine_venv


@pytest.fixture(scope="module", params=["0.31.3", "0.32.0"])
def site(request, tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("dspark-serve"), request.param)
    r = subprocess.run(
        ["bash", str(SCRIPT), str(root)], capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    return root / "lib" / "python3.11" / "site-packages" / "mlx_lm"


def _fn_source(site, name):
    src = (site / "generate.py").read_text()
    fn = next(
        n
        for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef) and n.name == "speculative_generate_step"
    )
    body = ast.get_source_segment(src, fn)
    inner = ast.parse(body).body[0]
    for node in ast.walk(inner):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(body, node)
    raise AssertionError(f"{name} not found in speculative_generate_step")


def test_draft_generate_serves_ids_before_peaked(site):
    src = _fn_source(site, "_draft_generate")
    assert 'serve_ids = getattr(draft_model, "serve_token_ids", None)' in src
    assert "logits_processors is None" in src
    assert "return serve_ids(y, num_draft)" in src
    # After the lookup early-return, before the _step loop.
    assert src.index("if lookup:") < src.index("serve_ids") < src.index("ys = []")


def test_prefill_uses_serve_token_id(site):
    src = _fn_source(site, "_prefill")
    assert 'serve_step = getattr(model, "serve_token_id", None)' in src
    assert "serve_step(y[:n_to_process])" in src
    # The generic model call is still the fallback.
    assert "model(y[:n_to_process][None], cache=cache)" in src


SERVE_PROBE = r"""
import sys
from collections import deque

import mlx.core as mx
from mlx_lm.generate import speculative_generate_step
from mlx_lm.models.cache import KVCache

V = 11
NEXT = [3, 5, 7, 2, 9, 4, 1, 8, 6, 10, 0]


class Toy:
    def __init__(self):
        self.layers = [0, 0]

    def make_cache(self):
        return [KVCache(), KVCache()]

    def __call__(self, x, cache=None):
        toks = x[0].tolist()
        for kv in cache:
            kv.update_and_fetch(
                mx.zeros((1, 1, len(toks), 1)), mx.zeros((1, 1, len(toks), 1))
            )
        rows = [NEXT[t % V] for t in toks]
        logits = mx.full((1, len(toks), V), -1e4)
        for i, r in enumerate(rows):
            logits[0, i, r] = 0.0
        return logits


# The pre-patch contract: peaked logits, no id serve.
class PeakedDraft:

    def __init__(self, correct):
        self.layers = []
        self.correct = correct
        self.calls = 0
        self.serves = 0

    def make_cache(self):
        return []

    def _next(self, y):
        tok = int(y.reshape(-1)[-1])
        if self.correct:
            return NEXT[tok % V]
        return (NEXT[tok % V] + 1) % V  # always wrong: every round rejected

    def __call__(self, tokens, cache=None):
        self.calls += 1
        tok = self._next(tokens)
        return mx.where(mx.arange(V) == tok, 30.0, -1e9).astype(mx.float32)[
            None, None, :
        ]


class ServeDraft(PeakedDraft):
    def serve_token_id(self, tokens):
        self.serves += 1
        self._next(tokens)

    def serve_token_ids(self, y, num_draft):
        ids = [self._next(y) for _ in range(num_draft)]
        self.serves += num_draft
        return mx.array(ids, mx.uint32)


prompt = [3, 2, 7, 1, 3, 2]
t = prompt[-1]
want = []
for _ in range(24):
    t = NEXT[t % V]
    want.append(t)

for cls, correct in (
    (PeakedDraft, True),
    (ServeDraft, True),
    (PeakedDraft, False),
    (ServeDraft, False),
):
    m = Toy()
    d = cls(correct)
    got, drafted = [], 0
    for tok, _lp, from_draft in speculative_generate_step(
        mx.array(prompt), m, d, num_draft_tokens=3, max_tokens=24
    ):
        got.append(int(tok))
        drafted += bool(from_draft)
    assert got == want, (cls.__name__, correct, got, want)
    if isinstance(d, ServeDraft):
        # The peaked array path must never have run: prefill and every draft
        # round went through the id serve.
        assert d.calls == 0, d.calls
        assert d.serves > 0
    else:
        assert d.calls > 0
    if correct:
        assert drafted > 0, cls.__name__
print("ok")
"""


def test_serve_ids_path_is_bit_identical_to_peaked(site):
    pytest.importorskip("mlx.core")
    env = dict(
        os.environ,
        PYTHONPATH=str(site.parent) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    r = subprocess.run(
        [sys.executable, "-c", SERVE_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0 and "ok" in r.stdout, (
        r.stdout[-600:] + r.stderr[-1200:]
    )
