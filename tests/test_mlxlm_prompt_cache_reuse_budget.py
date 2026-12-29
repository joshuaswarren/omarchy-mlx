# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for patches/mlx-lm-0.32/mlx-lm-prompt-cache-reuse-budget.patch.

Covers:
- Single-pass BatchKVCache / BatchRotatingKVCache / ArraysCache merge parity
  (B=1 zero-copy with mutation isolation, B=4 even/uneven, mixed empty rows,
  and two-segment prefix_keys KVCache merging);
- LRUPromptCache O(1) entry-id CacheOrder, true LRU recency refresh on hits,
  oversized-entry / zero-capacity guards that preserve warm shared prefixes,
  touch_exact, and fast shallow-array-handle clone isolation;
- Server 32K/4 segment-checkpoint deduplication, already-cached skip, active-
  aware prompt_cache_bytes enforcement, disabled-cache zero-extraction, and
  run() wiring --prompt-cache-bytes into LRUPromptCache.
"""

from __future__ import annotations

import ast
import gc
import importlib
import logging
import os
import shutil
import sys
from collections import deque
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv, _tree_digest
from tests.test_mlxlm_generation_failure import extract

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def patched_032_site(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("mlxlm032-reuse-budget"), "0.32.0")
    r = _apply(root)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    assert "applied: mlx-lm-prompt-cache-reuse-budget.patch" in r.stdout
    return root, root / "lib" / "python3.11" / "site-packages" / "mlx_lm"


@pytest.fixture(scope="module")
def cache_mod(patched_032_site, tmp_path_factory):
    pytest.importorskip("mlx.core")
    _, site = patched_032_site
    pkg_root = tmp_path_factory.mktemp("mlxlm032_cache_pkg")
    pkg = pkg_root / "mlxlm032_budget_pkg"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models" / "__init__.py").write_text("")
    for name in ("base.py", "cache.py"):
        shutil.copy(site / "models" / name, pkg / "models" / name)
    sys.path.insert(0, str(pkg_root))
    try:
        mod = importlib.import_module("mlxlm032_budget_pkg.models.cache")
        mod.mx.set_default_device(mod.mx.cpu)
        yield mod
    finally:
        sys.path.remove(str(pkg_root))
        for name in list(sys.modules):
            if name == "mlxlm032_budget_pkg" or name.startswith("mlxlm032_budget_pkg."):
                del sys.modules[name]


def _make_kv(cache_mod, fill: float, length: int, heads: int = 2, dim: int = 8):
    mx = cache_mod.mx
    c = cache_mod.KVCache()
    if length > 0:
        base = mx.arange(heads * length * dim, dtype=mx.float32).reshape(1, heads, length, dim)
        k = base + fill * 1000.0
        v = base + fill * 2000.0 + 0.5
        c.update_and_fetch(k, v)
        mx.eval(c.keys, c.values)
    return c


def _ref_batch_kv_merge(cache_mod, caches):
    mx = cache_mod.mx
    lengths = [c.size() for c in caches]
    max_length = max(lengths)
    if max_length == 0:
        return cache_mod.BatchKVCache([0] * len(caches))
    padding = [max_length - l for l in lengths]
    B = len(caches)
    H = max(c.keys.shape[1] for c in caches if c.keys is not None)
    Dk = max(c.keys.shape[3] for c in caches if c.keys is not None)
    Dv = max(c.values.shape[3] for c in caches if c.values is not None)
    dt = next(iter(c.keys.dtype for c in caches if c.keys is not None))
    keys = mx.zeros((B, H, max_length, Dk), dtype=dt)
    values = mx.zeros((B, H, max_length, Dv), dtype=dt)
    for i, (p, l, c) in enumerate(zip(padding, lengths, caches)):
        if c.keys is None or l == 0:
            continue
        k, v = c.keys_and_values()
        keys[i : i + 1, :, p : p + l] = k
        values[i : i + 1, :, p : p + l] = v
    mx.eval(keys, values)
    return keys, values, padding


def test_series_fixed_point_with_reuse_budget_patch(patched_032_site):
    root, site = patched_032_site
    before = _tree_digest(site)
    second = _apply(root)
    assert second.returncode == 0, second.stdout[-800:] + second.stderr[-400:]
    assert "already applied: mlx-lm-prompt-cache-reuse-budget.patch" in second.stdout
    assert _tree_digest(site) == before


@pytest.mark.parametrize(
    "lengths",
    [
        [16],
        [32, 32, 32, 32],
        [32, 24, 19, 12],
        [20, 0, 15, 0],
    ],
)
def test_batch_kv_merge_parity_and_isolation(cache_mod, lengths):
    mx = cache_mod.mx
    caches = [_make_kv(cache_mod, i + 1, n) for i, n in enumerate(lengths)]
    orig_k0 = mx.array(caches[0].keys_and_values()[0]) if lengths[0] else None
    mx.eval(orig_k0) if orig_k0 is not None else None

    merged = cache_mod.BatchKVCache.merge(caches)
    ref_k, ref_v, ref_pad = _ref_batch_kv_merge(cache_mod, caches)
    mx.eval(merged.keys, merged.values)

    assert merged.left_padding_list == ref_pad
    assert merged.offset_list == lengths
    assert bool(mx.all(merged.keys == ref_k).item())
    assert bool(mx.all(merged.values == ref_v).item())

    # Mutating the merged cache (including B=1) must not corrupt the source KVCache.
    step = mx.full((len(lengths), 2, 1, 8), -99.0, dtype=mx.float32)
    merged.update_and_fetch(step, step)
    mx.eval(merged.keys)
    if orig_k0 is not None:
        cur_k0, _ = caches[0].keys_and_values()
        mx.eval(cur_k0)
        assert bool(mx.all(cur_k0 == orig_k0).item())


def test_batch_kv_merge_supports_twoseg_restored_prefix(cache_mod):
    mx = cache_mod.mx
    prefix = _make_kv(cache_mod, 1, 12)
    restored = cache_mod.KVCache()
    restored.state = (prefix.keys, prefix.values, prefix.offset)
    assert restored.prefix_keys is not None
    tail_k = mx.full((1, 2, 5, 8), 77.0, dtype=mx.float32)
    tail_v = mx.full((1, 2, 5, 8), 88.0, dtype=mx.float32)
    restored.update_and_fetch(tail_k, tail_v)
    assert restored.size() == 17

    other = _make_kv(cache_mod, 2, 10)
    for group in ([restored], [restored, other]):
        merged = cache_mod.BatchKVCache.merge(group)
        ref_k, ref_v, _ = _ref_batch_kv_merge(cache_mod, group)
        mx.eval(merged.keys, merged.values)
        assert merged.size() == 17
        assert bool(mx.all(merged.keys == ref_k).item())
        assert bool(mx.all(merged.values == ref_v).item())


def test_batch_rotating_and_arrays_merge_parity(cache_mod):
    mx = cache_mod.mx

    # BatchRotatingKVCache: B=1 and B=3 uneven including rotated cache
    rots = []
    for i, total in enumerate((6, 12, 9)):
        rc = cache_mod.RotatingKVCache(max_size=8, keep=0)
        for t in range(total):
            tok = mx.full((1, 2, 1, 4), float(i * 100 + t), dtype=mx.float32)
            rc.update_and_fetch(tok, tok + 0.25)
        mx.eval(rc.keys, rc.values)
        rots.append(rc)

    for subset in ([rots[1]], rots):
        br = cache_mod.BatchRotatingKVCache.merge(subset)
        mx.eval(br.keys, br.values, br.offset)
        assert br.offset_list == [c.offset for c in subset]
        for row, src in enumerate(subset):
            extracted = br.extract(row)
            exp_k = src._temporal_order(src.keys)[..., -src.size() :, :]
            exp_v = src._temporal_order(src.values)[..., -src.size() :, :]
            mx.eval(extracted.keys, extracted.values, exp_k, exp_v)
            assert bool(mx.all(extracted.keys == exp_k).item())
            assert bool(mx.all(extracted.values == exp_v).item())

    # ArraysCache: B=1 isolation + B=3 with partial None entries
    a0 = cache_mod.ArraysCache(2)
    a0[0] = mx.ones((1, 4), dtype=mx.float32) * 3.0
    a0[1] = mx.ones((1, 2, 2), dtype=mx.float32) * 5.0
    a1 = cache_mod.ArraysCache(2)
    a2 = cache_mod.ArraysCache(2)
    a2[0] = mx.ones((1, 4), dtype=mx.float32) * 7.0
    mx.eval(a0[0], a0[1], a2[0])

    m1 = cache_mod.ArraysCache.merge([a0])
    m1[0][0, 0] = -1.0
    mx.eval(m1[0], a0[0])
    assert float(a0[0][0, 0].item()) == 3.0

    m3 = cache_mod.ArraysCache.merge([a0, a1, a2])
    mx.eval(m3[0], m3[1])
    assert m3[0].tolist() == [[3.0] * 4, [0.0] * 4, [7.0] * 4]
    assert m3[1].tolist() == [[[5.0, 5.0], [5.0, 5.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]


def test_lru_prompt_cache_true_lru_oversized_guard_and_clone_isolation(cache_mod):
    mx = cache_mod.mx
    sys_a = [1, 2, 3, 4]
    sys_b = [1, 2, 5, 6]
    sys_c = [1, 2, 7, 8]

    # 1. True LRU: hitting sys_a refreshes its recency so sys_b is evicted first.
    lru = cache_mod.LRUPromptCache(max_size=2)
    lru.insert_cache("m", sys_a, [_make_kv(cache_mod, 1, 4)], cache_type="system")
    lru.insert_cache("m", sys_b, [_make_kv(cache_mod, 2, 4)], cache_type="system")
    hit_a, rest = lru.fetch_nearest_cache("m", sys_a)
    assert rest == [] and hit_a is not None
    # Mutating cloned KVCache must not corrupt the cached entry.
    hit_a[0].update_and_fetch(mx.full((1, 2, 1, 8), -1.0), mx.full((1, 2, 1, 8), -2.0))
    mx.eval(hit_a[0].keys)
    lru.insert_cache("m", sys_c, [_make_kv(cache_mod, 3, 4)], cache_type="system")
    assert lru.touch_exact("m", sys_a) is True
    assert lru.touch_exact("m", sys_b) is False
    assert lru.touch_exact("m", sys_c) is True
    fresh_a, _ = lru.fetch_nearest_cache("m", sys_a)
    assert fresh_a[0].offset == 4

    # 2. Oversized-entry protection: one large entry must not wipe warm prefixes.
    small = _make_kv(cache_mod, 1, 4)
    big = _make_kv(cache_mod, 9, 1024)
    assert big.nbytes > small.nbytes * 2
    budgeted = cache_mod.LRUPromptCache(max_size=10, max_bytes=small.nbytes * 2)
    budgeted.insert_cache("m", sys_a, [small], cache_type="system")
    assert len(budgeted) == 1 and budgeted.nbytes == small.nbytes
    budgeted.insert_cache("m", [9, 9, 9], [big], cache_type="assistant")
    assert len(budgeted) == 1 and budgeted.touch_exact("m", sys_a) is True
    assert budgeted.nbytes == small.nbytes

    # 3. Per-call max_bytes tightens active-aware budget without dropping entries that fit.
    budgeted.insert_cache("m", sys_b, [_make_kv(cache_mod, 2, 4)], cache_type="user", max_bytes=small.nbytes)
    assert budgeted.nbytes <= small.nbytes

    # 4. Zero capacity refuses inserts cleanly.
    zero_size = cache_mod.LRUPromptCache(max_size=0)
    zero_size.insert_cache("m", sys_a, [small], cache_type="system")
    assert len(zero_size) == 0 and zero_size.nbytes == 0
    zero_bytes = cache_mod.LRUPromptCache(max_size=10, max_bytes=0)
    zero_bytes.insert_cache("m", sys_a, [small], cache_type="system")
    assert len(zero_bytes) == 0 and zero_bytes.nbytes == 0

    # 5. ArraysCache + CacheList clone isolation.
    ac = cache_mod.ArraysCache(2, left_padding=[0])
    ac[0] = mx.ones((1, 4), dtype=mx.float32) * 11.0
    mx.eval(ac[0])
    cl = cache_mod.CacheList(_make_kv(cache_mod, 4, 4), ac)
    lru_hyb = cache_mod.LRUPromptCache(max_size=4)
    lru_hyb.insert_cache("m", [10, 11], [cl], cache_type="user")
    cloned, _ = lru_hyb.fetch_nearest_cache("m", [10, 11])
    cloned[0][1][0][0, 0] = -5.0
    cloned[0][1].left_padding_list[0] = 99
    mx.eval(cloned[0][1][0])
    again, _ = lru_hyb.fetch_nearest_cache("m", [10, 11])
    assert float(again[0][1][0][0, 0].item()) == 11.0
    assert again[0][1].left_padding_list == [0]


def test_run_wires_prompt_cache_bytes(patched_032_site):
    _, site = patched_032_site
    source = site / "server.py"
    tree = ast.parse(source.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)

    captured = []

    class FakeLRU:
        def __init__(self, max_size=10, max_bytes=1 << 63):
            captured.append((max_size, max_bytes))

    ns = {
        "mx": SimpleNamespace(distributed=SimpleNamespace(init=lambda: SimpleNamespace(rank=lambda: 1))),
        "LRUPromptCache": FakeLRU,
        "ResponseGenerator": lambda provider, cache: SimpleNamespace(join=lambda: None),
        "ModelProvider": object,
        "ThreadingHTTPServer": object,
        "APIHandler": object,
    }
    exec(compile(mod, str(source), "exec"), ns)  # noqa: S102

    for bytes_arg, expected in ((None, 1 << 63), (0, 0), (4 << 30, 4 << 30)):
        provider = SimpleNamespace(
            cli_args=SimpleNamespace(prompt_cache_size=6, prompt_cache_bytes=bytes_arg, alias="", api_key="")
        )
        ns["run"]("127.0.0.1", 0, provider)
        assert captured[-1] == (6, expected)


def _run_four_way_worker(server_source, cache_mod, *, max_size=10, prompt_cache_bytes=None, prewarm_before_eos=False):
    sys_tokens = [100 + i for i in range(16)]
    prompts = [sys_tokens + [200 + r, 300 + r] for r in range(4)]

    lru = cache_mod.LRUPromptCache(
        max_size=max_size,
        max_bytes=(1 << 63) if prompt_cache_bytes is None else prompt_cache_bytes,
    )

    extracted_calls = []
    batch_holder = {}
    budget_violations = []

    class _FakeSubBatch:
        def __init__(self):
            self.uids = []
            self.tokens = []
            self.prompt_cache = []

        def __len__(self):
            return len(self.uids)

    class FakeBatchGenerator:
        def __init__(self, *args, **kwargs):
            self.extract_finished_caches = True
            self._uid = 0
            self._prompt_batch = _FakeSubBatch()
            self._generation_batch = _FakeSubBatch()
            self._unprocessed_sequences = deque()
            self._step = 0
            batch_holder["bg"] = self

        @property
        def prompt_cache_nbytes(self):
            return sum(c.nbytes for c in self._prompt_batch.prompt_cache) + sum(
                c.nbytes for c in self._generation_batch.prompt_cache
            )

        def insert_segments(self, *, segments, caches, all_tokens, **kwargs):
            uid = self._uid
            self._uid += 1
            self._prompt_batch.uids.append(uid)
            self._prompt_batch.tokens.append(list(all_tokens[0]) + list(segments[0][0]))
            if not self._prompt_batch.prompt_cache:
                # 4-row BatchKVCache holding 16 tokens per row
                self._prompt_batch.prompt_cache = [
                    cache_mod.BatchKVCache.merge([_make_kv(cache_mod, i + 1, 16) for i in range(4)])
                ]
            return (uid,)

        def _find_uids(self, uids):
            s = set(uids)
            return {
                uid: (1, idx)
                for idx, uid in enumerate(self._prompt_batch.uids)
                if uid in s
            }

        def extract_cache(self, uids):
            extracted_calls.append(list(uids))
            out = {}
            for uid in uids:
                idx = self._prompt_batch.uids.index(uid)
                out[uid] = (
                    [c.extract(idx) for c in self._prompt_batch.prompt_cache],
                    self._prompt_batch.tokens[idx],
                )
            return out

        def next(self):
            self._step += 1
            if self._step == 1:
                # Simulate an earlier cohort finishing the same system prefix
                # while this cohort was still prefilling it.
                if prewarm_before_eos:
                    lru.insert_cache("model", sys_tokens[:], [_make_kv(cache_mod, 99, 16)], cache_type="system")
                # All 4 requests finish segment 0 ("system") on the same step
                return (
                    [
                        SimpleNamespace(uid=u, progress=(16, 18), end_of_segment=True, end_of_prompt=False)
                        for u in self._prompt_batch.uids
                    ],
                    [],
                )
            if self._step == 2:
                # Record active + idle budget after segment checkpoint
                if prompt_cache_bytes is not None:
                    total_now = self.prompt_cache_nbytes + lru.nbytes
                    if total_now > prompt_cache_bytes:
                        budget_violations.append(("after_segment", total_now, prompt_cache_bytes))
                # Finish all 4 requests
                uids = list(self._prompt_batch.uids)
                self._prompt_batch.uids.clear()
                self._prompt_batch.prompt_cache.clear()
                resps = []
                for idx, u in enumerate(uids):
                    pc = [_make_kv(cache_mod, idx + 10, 18)] if self.extract_finished_caches else None
                    resps.append(
                        SimpleNamespace(
                            uid=u,
                            token=7,
                            logprobs={7: SimpleNamespace(item=lambda: 0.0)},
                            finish_reason="length",
                            all_tokens=prompts[idx] + [7],
                            prompt_cache=pc,
                        )
                    )
                return [], resps
            return [], []

        def close(self):
            pass

    tokenizer = SimpleNamespace(
        has_tool_calling=False,
        has_thinking=False,
        tool_parser=None,
        detokenizer=SimpleNamespace(add_token=lambda t: None, finalize=lambda: None, last_segment="ok"),
    )
    provider = SimpleNamespace(
        load_default=lambda: None,
        model_key="model",
        request_key=lambda m, a, d: "model",
        load=lambda *a: (None, tokenizer),
        reset=lambda: None,
        cli_args=SimpleNamespace(
            decode_concurrency=4,
            prompt_concurrency=4,
            prefill_step_size=512,
            kv_group_size=64,
            quantized_kv_start=0,
            prompt_cache_bytes=prompt_cache_bytes,
        ),
    )
    namespace = {
        "mx": SimpleNamespace(
            default_stream=lambda d: None,
            default_device=lambda: None,
            clear_cache=lambda: None,
        ),
        "BatchGenerator": FakeBatchGenerator,
        "GenerationContext": lambda **kw: SimpleNamespace(**kw, _should_stop=False),
        "Response": lambda *a: a,
        "logging": logging,
        "_make_sampler": lambda *a: None,
        "_make_logits_processors": lambda *a: None,
        "_format_top_logprobs": lambda *a: (),
        "_LOGPROB_READ_FORCED": False,
        "gc": gc,
        "os": os,
    }
    methods = {"_generate", "cli_args", "_fail_batch", "_effective_kv_bits", "_fetch_prompt_cache"}
    cls = extract(server_source, "ResponseGenerator", methods, namespace)
    worker = cls()
    worker.model_provider = provider
    worker.prompt_cache = lru
    worker._is_distributed = False
    worker._stop = False
    worker._time_budget = [None, None, None]

    args = SimpleNamespace(
        model=SimpleNamespace(model="model", adapter=None, draft=None),
        stop_words=[],
        max_tokens=1,
        logprobs=False,
        top_logprobs=0,
    )
    reqs = deque([(Queue(), p, args) for p in prompts] + [None, "stop"])

    def next_request(timeout=None):
        item = reqs.popleft()
        if item == "stop":
            worker._stop = True
            return None
        return item

    worker._next_request = next_request
    worker._is_batchable = lambda a: True
    worker._tokenize = lambda tok, prompt, a: (
        prompt,
        [prompt[:16], prompt[16:]],
        ["system", "user"],
        "normal",
    )
    worker._make_state_machine = lambda *a: (None, None)
    worker._log_cache_stats = lambda: None
    worker._share_object = lambda v: v
    worker._generate()
    return extracted_calls, lru, batch_holder["bg"], budget_violations


def test_server_segment_dedup_warm_skip_budget_and_disabled(patched_032_site, cache_mod):
    _, site = patched_032_site
    server_source = site / "server.py"

    # 1. Cold 4-way shared-prefix burst: 1 segment extraction instead of 4.
    calls, lru, bg, _ = _run_four_way_worker(server_source, cache_mod, max_size=10)
    assert calls == [[0]], f"expected single deduplicated segment extract, got {calls}"
    assert bg.extract_finished_caches is True
    assert len(lru) >= 1

    # 2. Staggered warm burst: prefix already cached by an earlier cohort before eos -> 0 extractions!
    calls_warm, lru_warm, _, _ = _run_four_way_worker(
        server_source, cache_mod, max_size=10, prewarm_before_eos=True
    )
    assert calls_warm == [], f"expected 0 extractions on already-cached prefix, got {calls_warm}"
    assert len(lru_warm) >= 1

    # 3. Tight prompt_cache_bytes equal to active 4-row KV: 0 segment extractions and never exceeds budget!
    active_4row_bytes = cache_mod.BatchKVCache.merge(
        [_make_kv(cache_mod, i + 1, 16) for i in range(4)]
    ).nbytes
    tight_budget = active_4row_bytes  # exact active 4-row KV footprint -> 0 idle headroom during prefill
    calls_tight, lru_tight, _, violations = _run_four_way_worker(
        server_source, cache_mod, max_size=10, prompt_cache_bytes=tight_budget
    )
    assert calls_tight == [], f"expected budget gate to skip segment extraction, got {calls_tight}"
    assert not violations, f"active + idle exceeded budget: {violations}"
    assert lru_tight.nbytes <= tight_budget

    # 3b. Positive idle headroom smaller than one extracted row also skips extraction.
    sub_row_budget = active_4row_bytes + (active_4row_bytes // 8)
    calls_sub, lru_sub, _, viol_sub = _run_four_way_worker(
        server_source, cache_mod, max_size=10, prompt_cache_bytes=sub_row_budget
    )
    assert calls_sub == [], f"expected per-row budget gate to skip extraction, got {calls_sub}"
    assert not viol_sub
    assert lru_sub.nbytes <= sub_row_budget

    # 4. Disabled prompt cache (--prompt-cache-size 0): 0 segment extracts and extract_finished_caches=False.
    calls_off, lru_off, bg_off, _ = _run_four_way_worker(server_source, cache_mod, max_size=0)
    assert calls_off == []
    assert bg_off.extract_finished_caches is False
    assert len(lru_off) == 0 and lru_off.nbytes == 0


def test_generation_batch_extract_finished_caches_flag(patched_032_site):
    _, site = patched_032_site
    source = site / "generate.py"
    text = source.read_text()
    assert "extract_finished_caches: bool = True" in text
    assert "if self.extract_finished_caches" in text
    assert "gen_batch.extract_finished_caches = self._extract_finished_caches" in text
