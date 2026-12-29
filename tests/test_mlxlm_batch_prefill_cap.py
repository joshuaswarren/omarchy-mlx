# SPDX-License-Identifier: MIT
"""Regression tests for mlx-lm-batch-prefill-cap.patch (PR #2949).

The first version of the patch had three defects that patch application
and syntax checks could not catch:

1. ``max()`` over ``prompt_cache`` ``.offset`` values —
   ``BatchKVCache``/``BatchRotatingKVCache.offset`` is an ``mx.array`` of
   per-request offsets, so the truth-value comparison raised before the
   first prefill chunk.
2. ``--prefill-step-size`` defaulting to ``None`` reached
   ``speculative_generate_step`` through ``stream_generate``'s real-draft
   branch and raised ``TypeError`` in ``min(None, y.size - 1)``.
3. The resolved auto step was used as the per-batch chunk directly, so a
   ``[B, step]`` eval submitted ``B`` times the single-stream fence/memory
   budget (4 x 256 = 1024 tokens on G17C vs the 256 cap).

The tests apply the real patch series to a pristine pinned mlx-lm wheel
and drive the patched functions through stubs, so they run without mlx.
"""

import ast
import contextlib
import os
import time
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv

REPO = Path(__file__).resolve().parents[1]
VERSIONS = ["0.31.3", "0.32.0"]


@pytest.fixture(scope="module", params=VERSIONS)
def patched(request, tmp_path_factory):
    root = _pristine_venv(
        tmp_path_factory.mktemp(f"batchcap-{request.param}"), request.param)
    r = _apply(root)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    return request.param, root / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "generate.py"


class _FakeArray:
    """The slice of mx.array the patched code touches."""

    def __init__(self, data):
        if isinstance(data, list) and data and isinstance(data[0], list):
            self.shape = (len(data), len(data[0]))
            self._flat = [v for row in data for v in row]
        elif isinstance(data, list):
            self.shape = (len(data),)
            self._flat = list(data)
        else:
            self.shape = ()
            self._flat = [data]

    @classmethod
    def shaped(cls, *dims):
        a = cls.__new__(cls)
        a.shape = tuple(dims)
        a._flat = []
        return a

    @property
    def size(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def abs(self):
        return _FakeArray([abs(v) for v in self._flat])

    def max(self):
        return _FakeArray(max(self._flat))

    def item(self):
        return self._flat[0]

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[1], slice):
            s = key[1]
            start = s.start or 0
            stop = self.shape[1] if s.stop is None else s.stop
            return _FakeArray.shaped(self.shape[0], max(0, stop - start))
        raise KeyError(key)


MX = SimpleNamespace(
    array=_FakeArray,
    Stream=object,
    ThreadLocalStream=object,
    eval=lambda _x: None,
    clear_cache=lambda: None,
    get_peak_memory=lambda: 0,
)


def _extract(source, name, **ns):
    """Compile one function/method def out of the patched source with the
    given globals, so it runs without importing mlx."""
    tree = ast.parse(Path(source).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            mod = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(mod)
            g = {**vars(typing), **ns}
            exec(compile(mod, str(source), "exec"), g)
            return g[name]
    raise AssertionError(f"{name} not found in {source}")


def _prompt_env(source):
    """prompt() plus the globals it references, stubbed."""
    chunks = []
    steps = []

    def fake_step(requested, context_tokens, headroom_bytes, retained_layers=0):
        steps.append((requested, context_tokens))
        return requested if requested is not None else 2048

    def batch_step(requested, rows, context_tokens, headroom_bytes, **kwargs):
        steps.append((requested, context_tokens))
        return requested if requested is not None else 2048

    ns = dict(
        mx=MX,
        _omarchy_prefill_step=fake_step,
        _omarchy_batch_prefill_step=batch_step,
        _omarchy_model_score_heads=lambda _m: 8,
        _omarchy_kv_prefill_rows=lambda n, *_: n,
        _omarchy_prefill_headroom_bytes=lambda: 1 << 60,
        _omarchy_prefill_retained_layers=lambda _m: 0,
        _omarchy_prefill_chunk=lambda n, _rem: n,
        _right_pad_prompts=lambda tokens, max_length=None: _FakeArray(tokens),
        _omarchy_batch_cache_offset=None,  # replaced below
    )
    ns["_omarchy_batch_cache_offset"] = _extract(
        source, "_omarchy_batch_cache_offset", mx=MX)
    fn = _extract(source, "prompt", **ns)
    return fn, chunks, steps


def _batch(chunks, cache, rows, prefill_step_size=None):
    """A PromptProcessingBatch-shaped self for prompt()."""
    return SimpleNamespace(
        uids=list(range(rows)),
        tokens=[[] for _ in range(rows)],
        prompt_cache=cache,
        kv_bits=None,
        quantized_kv_start=0,
        prefill_step_size=prefill_step_size,
        model=lambda tokens, cache=None: chunks.append(tokens.shape[1]),
    )


def test_scalar_offset_resolution(patched):
    """_omarchy_batch_cache_offset returns ints, never an array."""
    fn = _extract(patched[1], "_omarchy_batch_cache_offset", mx=MX)
    assert fn(SimpleNamespace(offset=640)) == 640
    assert fn(SimpleNamespace()) == 0
    # array offset, no keys: bound on resident padding
    assert fn(SimpleNamespace(offset=_FakeArray([-10, -32000, -5]), keys=None)) == 32000
    # keys allocated: the real width wins
    assert fn(SimpleNamespace(offset=_FakeArray([7, 9]),
                              keys=_FakeArray.shaped(2, 8, 1234, 64))) == 1234
    assert fn(SimpleNamespace(offset=_FakeArray([]), keys=None)) == 0


def test_packed_cache_uses_logical_size(patched):
    if patched[0] != "0.32.0":
        pytest.skip("batch KV compression is 0.32 only")
    fn = _extract(patched[1], "_omarchy_batch_cache_offset", mx=MX)
    assert fn(SimpleNamespace(size=lambda: 640, keys=())) == 640


def test_array_offsets_do_not_raise_and_size_context(patched):
    """The old max() over array offsets raised before the first chunk."""
    fn, chunks, steps = _prompt_env(patched[1])
    caches = [SimpleNamespace(offset=_FakeArray([-10, -32000, -5, -1]),
                              keys=None, state=None)]
    batch = _batch(chunks, caches, 4)
    fn(batch, [[1] * 1500 for _ in range(4)])
    assert steps[0][1] == 1500 + 32000


def test_auto_step_is_divided_across_batch_rows(patched):
    """B=4 rows of a 2048 auto step must not submit 4x the fence budget."""
    fn, chunks, _ = _prompt_env(patched[1])
    batch = _batch(chunks, [SimpleNamespace(offset=0, state=None)], 4)
    fn(batch, [[1] * 1500 for _ in range(4)])
    assert chunks == [512, 512, 476]


def test_explicit_step_is_never_divided(patched):
    fn, chunks, _ = _prompt_env(patched[1])
    batch = _batch(chunks, [SimpleNamespace(offset=0, state=None)], 4,
                   prefill_step_size=256)
    fn(batch, [[1] * 1500 for _ in range(4)])
    assert chunks == [256, 256, 256, 256, 256, 220]


def test_b1_keeps_the_full_auto_step(patched):
    fn, chunks, _ = _prompt_env(patched[1])
    batch = _batch(chunks, [SimpleNamespace(offset=0, state=None)], 1)
    fn(batch, [[1] * 1500])
    assert chunks == [1500]


def _stream_env(source):
    """stream_generate() with every name it needs before the first yield."""
    seen = []

    def fake_speculative(*args, **kwargs):
        seen.append(kwargs)
        return iter([(99, None, False)])

    @contextlib.contextmanager
    def _wired_limit(*a, **k):
        yield

    class _TokenizerWrapper:
        bos_token = "<s>"
        eos_token_ids = []

        def __init__(self):
            self.detokenizer = SimpleNamespace(
                last_segment="x",
                add_token=lambda _t: None,
                finalize=lambda: None,
            )

        def encode(self, _p, add_special_tokens=True):
            return [1, 2, 3]

    ns = dict(
        mx=MX,
        nn=SimpleNamespace(Module=object),
        PreTrainedTokenizer=object,
        os=os,
        time=time,
        math=__import__("math"),
        TokenizerWrapper=_TokenizerWrapper,
        wired_limit=_wired_limit,
        generation_stream=object(),
        generate_step=lambda *a, **k: iter(()),
        speculative_generate_step=fake_speculative,
        GenerationResponse=lambda **kw: SimpleNamespace(**kw),
        greedy_sampler=object(),
    )
    ns["_tok_cls"] = _TokenizerWrapper
    return _extract(source, "stream_generate", **ns), seen


def test_draft_branch_never_receives_none_prefill_step(patched):
    """An unset prefill_step_size must not reach speculative_generate_step."""
    fn, seen = _stream_env(patched[1])
    os.environ.pop("MLX_OMARCHY_PROMPT_LOOKUP", None)
    tok = fn.__globals__["_tok_cls"]()
    next(fn(object(), tok, [1, 2, 3], draft_model=object(),
            prefill_step_size=None), None)
    assert seen and "prefill_step_size" not in seen[0]


def test_draft_branch_forwards_an_explicit_prefill_step(patched):
    fn, seen = _stream_env(patched[1])
    tok = fn.__globals__["TokenizerWrapper"]()
    next(fn(object(), tok, [1, 2, 3], draft_model=object(),
            prefill_step_size=384), None)
    assert seen[0].get("prefill_step_size") == 384
