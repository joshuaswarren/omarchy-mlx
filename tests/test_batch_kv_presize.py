# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Nested CacheList and BatchKVCache KV reserve tests (mlx-lm 0.31.3 and 0.32.0).

Covers single-stream nested CacheList leaves (e.g. Qwen4 full-attention main KV +
indexer KV), BatchKVCache pre-sized allocation and prefix-cache merge, filter/extend/
finalize invariants, two-segment KVCache tail sizing (0.32), and end-to-end
BatchGenerator token-for-token parity against MLX_OMARCHY_KV_PRESIZE=0.
"""

import ast
import contextlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tests.test_apply_mlxlm_series import REPO, SCRIPT, VERSIONS, _pristine_venv


def _extract_or_download(root: Path, version: str) -> Path:
    cache_dir = os.environ.get("MLX_OMARCHY_WHEEL_CACHE")
    if cache_dir:
        matches = list(Path(cache_dir).glob(f"mlx_lm-{version}-*.whl"))
        if matches:
            with zipfile.ZipFile(matches[0]) as z:
                z.extractall(root / "lib" / "python3.11" / "site-packages")
            return root
    return _pristine_venv(root, version)


@pytest.fixture(scope="module", params=VERSIONS)
def site(request, tmp_path_factory):
    version = request.param
    root = _extract_or_download(tmp_path_factory.mktemp(f"batch-kv-presize-{version}"), version)
    r = subprocess.run(["bash", str(SCRIPT), str(root)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    return root / "lib" / "python3.11" / "site-packages" / "mlx_lm", version


def _load_helpers(site_dir: Path, ns: dict):
    tree = ast.parse((site_dir / "generate.py").read_text())
    fn_names = {
        "_omarchy_prefill_step",
        "_omarchy_reserve_kv",
        "_omarchy_rechoose_step",
        "_omarchy_reserve_batch_kv",
        "_omarchy_stage_batch_reserves",
    }
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in fn_names)
        or (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "").startswith("_OMARCHY") for t in n.targets)
        )
    ]
    mod = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "generate.py", "exec"), ns)
    return ns


def _run_child(code: str, site_dir: Path, version: str, *, extra_env: dict | None = None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(site_dir.parent), str(REPO / "scripts"), env.get("PYTHONPATH", "")]
    )
    env["TEST_MLX_LM_VERSION"] = version
    if extra_env:
        env.update(extra_env)
    r = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, f"child failed on {version}:\nSTDOUT:\n{r.stdout[-1200:]}\nSTDERR:\n{r.stderr[-1200:]}"
    return r.stdout


def test_nested_cachelist_reserve_and_rechoose(site, monkeypatch):
    """_omarchy_reserve_kv and _omarchy_rechoose_step walk CacheList and tuple/list trees."""
    site_dir, _ = site
    monkeypatch.delenv("MLX_OMARCHY_KV_PRESIZE", raising=False)

    class KVCache:
        reserve = 0

        def __init__(self, offset=0):
            self.offset = offset

    class BatchKVCache:
        reserve = 0

        def __init__(self, idx=0):
            self._idx = idx

    class ArraysCache:
        pass

    class RotatingKVCache:
        def __init__(self, offset=0):
            self.offset = offset

    class CacheList:
        def __init__(self, *caches):
            self.caches = caches

    ns = _load_helpers(
        site_dir,
        {
            "KVCache": KVCache,
            "BatchKVCache": BatchKVCache,
            "os": os,
            "contextlib": contextlib,
            "_omarchy_prefill_headroom_bytes": lambda: None,
        },
    )
    reserve_kv = ns["_omarchy_reserve_kv"]
    rechoose = ns["_omarchy_rechoose_step"]

    main_kv = KVCache(offset=256)
    idx_kv = KVCache(offset=128)
    deep_kv = KVCache(offset=512)
    arr = ArraysCache()
    rot = RotatingKVCache(offset=64)

    prompt_cache = [
        arr,
        CacheList(main_kv, idx_kv),
        CacheList(arr, (rot, [deep_kv])),
    ]
    assert reserve_kv(prompt_cache, 4096, 512, None) is True
    assert main_kv.reserve == 256 + 4096 + 512
    assert idx_kv.reserve == 128 + 4096 + 512
    assert deep_kv.reserve == 512 + 4096 + 512
    assert not hasattr(arr, "reserve")
    assert not hasattr(rot, "reserve")

    # No KVCache leaves returns False.
    assert reserve_kv([arr, CacheList(arr, rot)], 4096, 512, None) is False

    # Kill switch and kv_bits leave nested leaves untouched.
    fresh_main, fresh_idx = KVCache(), KVCache()
    assert reserve_kv([CacheList(fresh_main, fresh_idx)], 4096, 512, 4) is False
    assert fresh_main.reserve == 0 and fresh_idx.reserve == 0

    monkeypatch.setenv("MLX_OMARCHY_KV_PRESIZE", "0")
    assert reserve_kv([CacheList(fresh_main, fresh_idx)], 4096, 512, None) is False
    assert fresh_main.reserve == 0 and fresh_idx.reserve == 0

    # Rechoose sees nested offsets without raising on ArraysCache.
    assert rechoose(512, prompt_cache, 1000) == 512


def test_reserve_batch_kv_and_staging_preserves_caller_caches(site, monkeypatch):
    """_omarchy_stage_batch_reserves restores caller caches and takes min on shared leaves."""
    site_dir, _ = site
    monkeypatch.delenv("MLX_OMARCHY_KV_PRESIZE", raising=False)

    class KVCache:
        reserve = 0

        def __init__(self, offset=0):
            self.offset = offset

    class BatchKVCache:
        reserve = 0

        def __init__(self, idx=0, reserve=0):
            self._idx = idx
            if reserve:
                self.reserve = reserve

    class CacheList:
        def __init__(self, *caches):
            self.caches = caches

    ns = _load_helpers(
        site_dir,
        {
            "KVCache": KVCache,
            "BatchKVCache": BatchKVCache,
            "os": os,
            "contextlib": contextlib,
            "_omarchy_prefill_headroom_bytes": lambda: None,
        },
    )
    stage = ns["_omarchy_stage_batch_reserves"]
    reserve_batch = ns["_omarchy_reserve_batch_kv"]

    shared_main, shared_idx = KVCache(offset=100), KVCache(offset=100)
    shared_cache = [CacheList(shared_main, shared_idx)]
    other_kv = KVCache(offset=50)
    other_kv.reserve = 77

    with stage([shared_cache, shared_cache, [other_kv]], [4096, 512, 1000], [2048, 128, 64]):
        # Shared leaf receives min(100 + 4096 + 1024, 100 + 512 + 128) = 740.
        assert shared_main.reserve == 740
        assert shared_idx.reserve == 740
        assert other_kv.reserve == 50 + 1000 + 64

    # Restored after context exit: no leaked attribute on shared_main, original value kept on other_kv.
    assert "reserve" not in shared_main.__dict__ and shared_main.reserve == 0
    assert "reserve" not in shared_idx.__dict__ and shared_idx.reserve == 0
    assert other_kv.reserve == 77

    # _omarchy_reserve_batch_kv raises surviving BatchKVCache leaves inside CacheList without shrinking.
    b_main, b_idx = BatchKVCache(idx=512, reserve=768), BatchKVCache(idx=512, reserve=9999)
    assert reserve_batch([CacheList(b_main, b_idx)], [3584, 7680], [2048, 128]) is True
    # extra = min(3584 + 1024, 7680 + 128) = 4608 -> target = 512 + 4608 = 5120.
    assert b_main.reserve == 5120
    assert b_idx.reserve == 9999

    monkeypatch.setenv("MLX_OMARCHY_KV_PRESIZE", "0")
    b_off = BatchKVCache(idx=512)
    assert reserve_batch([b_off], [3584], [128]) is False
    assert b_off.reserve == 0


def test_batch_kvcache_cold_prefill_and_merge_parity(site, tmp_path):
    """Real patched cache.py: cold BatchKVCache prefill, prefix-reuse merge, and 0.32 two-segment parity."""
    pytest.importorskip("mlx.core")
    site_dir, version = site
    pkg = tmp_path / "bkv_pkg"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models" / "__init__.py").write_text("")
    for name in ("base.py", "cache.py"):
        shutil.copy(site_dir / "models" / name, pkg / "models" / name)

    code = """
import os
import mlx.core as mx
from bkv_pkg.models.cache import BatchKVCache, CacheList, KVCache

mx.set_default_device(mx.cpu)
ver = os.environ["TEST_MLX_LM_VERSION"]

# 1. Cold chunked prefill: B=4, 8x256 prefill + 64 decode -> 1 allocation vs 9 upstream.
def run_cold(reserve):
    c = BatchKVCache([0, 0, 0, 0])
    c.reserve = reserve
    caps = []
    for i in range(8):
        k = mx.full((4, 2, 256, 16), float(i + 1), dtype=mx.bfloat16)
        v = mx.full((4, 2, 256, 16), float(-(i + 1)), dtype=mx.bfloat16)
        ko, vo = c.update_and_fetch(k, v)
        caps.append(c.keys.shape[2])
    for d in range(64):
        k = mx.full((4, 2, 1, 16), float(100 + d), dtype=mx.bfloat16)
        v = mx.full((4, 2, 1, 16), float(-(100 + d)), dtype=mx.bfloat16)
        ko, vo = c.update_and_fetch(k, v)
        caps.append(c.keys.shape[2])
    return c, ko, vo, caps

c0, k0, v0, caps0 = run_cold(0)
c1, k1, v1, caps1 = run_cold(2048 + 64)
assert caps0[:8] == [256 * (i + 1) for i in range(8)], caps0[:8]
assert caps0[-1] == 2304
assert len(set(caps1)) == 1 and caps1[0] == 2304, caps1
assert mx.array_equal(k0, k1).item() and mx.array_equal(v0, v1).item()
assert c0.offset.tolist() == c1.offset.tolist() == [2112] * 4
assert c0.left_padding.tolist() == c1.left_padding.tolist() == [0] * 4
for b in range(4):
    e0, e1 = c0.extract(b), c1.extract(b)
    assert e0.offset == e1.offset == 2112
    assert mx.array_equal(e0.keys, e1.keys).item()
    assert mx.array_equal(e0.values, e1.values).item()

# 2. Prefix-reuse merge (both uniform and staggered prefixes) + suffix + decode.
def build_prefixes(lengths):
    out = []
    for bi, L in enumerate(lengths):
        kv = KVCache()
        if L > 0:
            vals = mx.arange(L, dtype=mx.float32).reshape(1, 1, L, 1) + bi * 10000
            k = mx.broadcast_to(vals, (1, 2, L, 16)).astype(mx.bfloat16)
            v = (-k)
            kv.update_and_fetch(k, v)
        out.append(kv)
    return out

for lengths in ([1024, 1024, 1024, 1024], [1024, 512, 768, 0]):
    def run_merge(use_reserve):
        src = build_prefixes(lengths)
        if use_reserve:
            for c, L in zip(src, lengths):
                c.reserve = L + 512 + 64
        m = BatchKVCache.merge(src)
        caps = [m.keys.shape[2]]
        assert m.size() == max(lengths)
        assert m.offset.tolist() == lengths
        if hasattr(m, "_host_offset") and m._host_offset is not None:
            assert m._host_offset == lengths
        if hasattr(m, "offset_list") and m.offset_list is not None:
            assert m.offset_list == lengths
        for i in range(2):
            k = mx.full((4, 2, 256, 16), float(50 + i), dtype=mx.bfloat16)
            v = -k
            ko, vo = m.update_and_fetch(k, v)
            caps.append(m.keys.shape[2])
        for d in range(64):
            k = mx.full((4, 2, 1, 16), float(200 + d), dtype=mx.bfloat16)
            v = -k
            ko, vo = m.update_and_fetch(k, v)
            caps.append(m.keys.shape[2])
        return m, ko, vo, caps

    m0, mk0, mv0, mcaps0 = run_merge(False)
    m1, mk1, mv1, mcaps1 = run_merge(True)
    assert len(set(mcaps1)) == 1, f"expected 1 alloc on {lengths}, got {mcaps1}"
    assert len(set(mcaps0)) >= 4, f"expected >=4 allocs upstream on {lengths}, got {mcaps0}"
    assert mx.array_equal(mk0, mk1).item() and mx.array_equal(mv0, mv1).item()
    assert m0.offset.tolist() == m1.offset.tolist()
    assert m0.left_padding.tolist() == m1.left_padding.tolist()
    for b in range(4):
        e0, e1 = m0.extract(b), m1.extract(b)
        assert e0.offset == e1.offset == lengths[b] + 576
        assert mx.array_equal(e0.keys, e1.keys).item()
        assert mx.array_equal(e0.values, e1.values).item()

# 3. Empty merge propagates min reserve.
e_caches = [KVCache(), KVCache()]
e_caches[0].reserve = 1000
e_caches[1].reserve = 4000
em = BatchKVCache.merge(e_caches)
assert em.keys is None and em.reserve == 1000

# 4. 0.32 two-segment KVCache: tail sizing uses (reserve - offset) and BatchKVCache.merge copies prefix + tail cleanly.
if ver == "0.32.0":
    src = KVCache()
    pk = mx.arange(1024, dtype=mx.float32).reshape(1, 1, 1024, 1)
    pk = mx.broadcast_to(pk, (1, 2, 1024, 16)).astype(mx.bfloat16)
    src.update_and_fetch(pk, -pk)
    restored = KVCache()
    restored.state = src.state
    assert restored.prefix_keys is not None and restored.prefix_offset == 1024
    restored.reserve = 1024 + 512 + 64
    tk = mx.full((1, 2, 512, 16), 9.0, dtype=mx.bfloat16)
    restored.update_and_fetch(tk, -tk)
    # Tail must not over-allocate the 1024 prefix tokens; 256 initial + 768 = 1024 (vs 256 + 1792 = 2048 before fix).
    assert restored.keys.shape[2] <= 1024, restored.keys.shape[2]

    # Merge one prefix-only two-segment cache and one prefix+tail two-segment cache.
    restored_only = KVCache()
    restored_only.state = src.state
    restored_only.reserve = 1024 + 256
    restored_tail = KVCache()
    restored_tail.state = src.state
    restored_tail.update_and_fetch(tk[:, :, :128, :], -tk[:, :, :128, :])
    restored_tail.reserve = 1152 + 256
    merged_ts = BatchKVCache.merge([restored_only, restored_tail])
    assert merged_ts.size() == 1152
    assert merged_ts.keys.shape[2] == 1536  # min(128 + 1280, 0 + 1408) = 1408 -> ceil to 1536
    ex0, ex1 = merged_ts.extract(0), merged_ts.extract(1)
    assert ex0.offset == 1024 and mx.array_equal(ex0.keys, pk).item()
    assert ex1.offset == 1152 and mx.array_equal(ex1.keys[:, :, :1024, :], pk).item()
    assert mx.array_equal(ex1.keys[:, :, 1024:, :], tk[:, :, :128, :]).item()
"""
    env = dict(os.environ, PYTHONPATH=str(tmp_path), TEST_MLX_LM_VERSION=version)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"failed on {version}:\n{r.stderr[-1200:]}"


def test_batch_kvcache_finalize_filter_extend_with_reserve(site, tmp_path):
    """Real patched cache.py: finalize right-padding roll, filter shift, and extend with reserve."""
    pytest.importorskip("mlx.core")
    site_dir, version = site
    pkg = tmp_path / "bkv_ops_pkg"
    (pkg / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "models" / "__init__.py").write_text("")
    for name in ("base.py", "cache.py"):
        shutil.copy(site_dir / "models" / name, pkg / "models" / name)

    code = """
import mlx.core as mx
from bkv_ops_pkg.models.cache import BatchKVCache

mx.set_default_device(mx.cpu)

# 1. finalize() with right padding and reserve > _idx must match reserve == 0 bit-for-bit.
def run_finalize(reserve):
    c = BatchKVCache([0, 0])
    c.reserve = reserve
    # Existing tokens before staggered chunk
    k_pre = mx.arange(1, 101, dtype=mx.float32).reshape(1, 1, 100, 1)
    k_pre = mx.broadcast_to(k_pre, (2, 2, 100, 8)).astype(mx.bfloat16)
    c.update_and_fetch(k_pre, -k_pre)
    # Staggered chunk: row 0 has 150 valid tokens, row 1 has 40 valid tokens (right_padding=[0, 110]).
    c.prepare(lengths=[150, 40], right_padding=[0, 110])
    k_st = mx.arange(200, 350, dtype=mx.float32).reshape(1, 1, 150, 1)
    k_st = mx.broadcast_to(k_st, (2, 2, 150, 8)).astype(mx.bfloat16)
    c.update_and_fetch(k_st, -k_st)
    c.finalize()
    # One more decode step after finalize
    k_dec = mx.full((2, 2, 1, 8), 999.0, dtype=mx.bfloat16)
    ko, vo = c.update_and_fetch(k_dec, -k_dec)
    return c, ko, vo

f0, fk0, fv0 = run_finalize(0)
f1, fk1, fv1 = run_finalize(1024)
assert f1.keys.shape[2] == 1024
assert f0.offset.tolist() == f1.offset.tolist() == [251, 141]
assert f0.left_padding.tolist() == f1.left_padding.tolist() == [0, 110]
for b in (0, 1):
    e0, e1 = f0.extract(b), f1.extract(b)
    assert e0.offset == e1.offset
    assert mx.array_equal(e0.keys, e1.keys).item()
    assert mx.array_equal(e0.values, e1.values).item()

# 2. filter() with min_left_pad > 0 shifts reserve by -min_left_pad.
f1.filter([1])
assert f1.left_padding.tolist() == [0]
assert f1.size() == 141
assert f1.reserve == 1024 - 110

# 3. extend() with large unused reserve on left (right < 0 trim path) and larger reserve on right.
def run_extend(res_a, res_b):
    a = BatchKVCache([0])
    a.reserve = res_a
    ka = mx.full((1, 2, 100, 8), 3.0, dtype=mx.bfloat16)
    a.update_and_fetch(ka, -ka)

    b = BatchKVCache([0])
    b.reserve = res_b
    kb = mx.full((1, 2, 600, 8), 7.0, dtype=mx.bfloat16)
    b.update_and_fetch(kb, -kb)

    a.extend(b)
    kd = mx.full((2, 2, 1, 8), 11.0, dtype=mx.bfloat16)
    ko, vo = a.update_and_fetch(kd, -kd)
    return a, ko, vo

ex0, _, _ = run_extend(0, 0)
ex1, _, _ = run_extend(1024, 900)
# a shifted right by 500 -> r1 = 1024 + 500 = 1524; r2 = 900 -> min = 900.
assert ex1.reserve == 900, ex1.reserve
assert ex0.offset.tolist() == ex1.offset.tolist() == [101, 601]
assert ex0.left_padding.tolist() == ex1.left_padding.tolist() == [500, 0]
for row in (0, 1):
    r0, r1 = ex0.extract(row), ex1.extract(row)
    assert r0.offset == r1.offset
    assert mx.array_equal(r0.keys, r1.keys).item()
    assert mx.array_equal(r0.values, r1.values).item()

# Empty extend propagates min reserve.
ea, eb = BatchKVCache([0]), BatchKVCache([0])
ea.reserve, eb.reserve = 500, 2000
ea.extend(eb)
assert ea.reserve == 500
"""
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"failed on {version}:\n{r.stderr[-1200:]}"


def test_batch_generator_qwen4_cachelist_end_to_end(site):
    """End-to-end BatchGenerator with Qwen4-like hybrid CacheList + ArraysCache on CPU."""
    pytest.importorskip("mlx.core")
    pytest.importorskip("transformers")
    site_dir, version = site

    code = """
import os
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache

mx.set_default_device(mx.cpu)

VOCAB = 32
DIM = 16
H = 2
D_MAIN = 8
D_IDX = 4


class TinyQwen4Like(nn.Module):
    def __init__(self):
        super().__init__()
        mx.random.seed(0)
        self.embed = nn.Embedding(VOCAB, DIM)
        self.wq_main = nn.Linear(DIM, H * D_MAIN, bias=False)
        self.wk_main = nn.Linear(DIM, H * D_MAIN, bias=False)
        self.wv_main = nn.Linear(DIM, H * D_MAIN, bias=False)
        self.wk_idx = nn.Linear(DIM, 1 * D_IDX, bias=False)
        self.wv_idx = nn.Linear(DIM, 1 * D_IDX, bias=False)
        self.wk_plain = nn.Linear(DIM, H * D_MAIN, bias=False)
        self.wv_plain = nn.Linear(DIM, H * D_MAIN, bias=False)
        self.head = nn.Linear(DIM, VOCAB, bias=False)
        self.layers = [object(), object(), object()]
        mx.eval(self.parameters())

    def make_cache(self):
        return [ArraysCache(1), CacheList(KVCache(), KVCache()), KVCache()]

    def __call__(self, inputs, cache=None):
        B, L = inputs.shape
        x = self.embed(inputs)
        # Layer 0: recurrent ArraysCache (like Qwen4 GDN layer)
        if cache is not None:
            prev = cache[0][0]
            if prev is None:
                prev = mx.zeros((B, 1, DIM), dtype=x.dtype)
            x = x + 0.05 * prev
            cache[0][0] = x[:, -1:, :]
        # Layer 1: CacheList(main KV, indexer KV) (like Qwen4 full-attention layer)
        q = self.wq_main(x).reshape(B, L, H, D_MAIN).transpose(0, 2, 1, 3)
        km = self.wk_main(x).reshape(B, L, H, D_MAIN).transpose(0, 2, 1, 3)
        vm = self.wv_main(x).reshape(B, L, H, D_MAIN).transpose(0, 2, 1, 3)
        ki = self.wk_idx(x).reshape(B, L, 1, D_IDX).transpose(0, 2, 1, 3)
        vi = self.wv_idx(x).reshape(B, L, 1, D_IDX).transpose(0, 2, 1, 3)
        if cache is not None:
            mask = create_attention_mask(x, cache[1][0])
            km, vm = cache[1][0].update_and_fetch(km, vm)
            ki, vi = cache[1][1].update_and_fetch(ki, vi)
        else:
            mask = "causal" if L > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, km, vm, scale=D_MAIN ** -0.5, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, DIM)
        idx_summary = vi.mean(axis=2, keepdims=True).reshape(B, 1, D_IDX)
        x = x + out + mx.pad(idx_summary, [(0, 0), (0, 0), (0, DIM - D_IDX)]) * 0.05
        # Layer 2: plain KVCache
        kp = self.wk_plain(x).reshape(B, L, H, D_MAIN).transpose(0, 2, 1, 3)
        vp = self.wv_plain(x).reshape(B, L, H, D_MAIN).transpose(0, 2, 1, 3)
        if cache is not None:
            mask2 = create_attention_mask(x, cache[2])
            kp, vp = cache[2].update_and_fetch(kp, vp)
        else:
            mask2 = "causal" if L > 1 else None
        out2 = mx.fast.scaled_dot_product_attention(q, kp, vp, scale=D_MAIN ** -0.5, mask=mask2)
        x = x + out2.transpose(0, 2, 1, 3).reshape(B, L, DIM)
        return self.head(x)


model = TinyQwen4Like()

# Spy on BatchKVCache capacity transitions during update_and_fetch.
orig_uaf = BatchKVCache.update_and_fetch
cap_events = []

def spy_uaf(self, keys, values):
    before = None if self.keys is None else self.keys.shape[2]
    res = orig_uaf(self, keys, values)
    after = self.keys.shape[2]
    if after != before:
        cap_events.append((id(self), before, after, self.keys.shape[0]))
    return res

BatchKVCache.update_and_fetch = spy_uaf


def run_batch(prompts, max_tokens, caches=None, presize="1", prefill_step_size=128):
    os.environ["MLX_OMARCHY_KV_PRESIZE"] = presize
    cap_events.clear()
    gen = BatchGenerator(model, max_tokens=max_tokens, prefill_step_size=prefill_step_size, prefill_batch_size=4, completion_batch_size=4)
    uids = gen.insert(prompts, max_tokens=[max_tokens] * len(prompts), caches=caches)
    out = {u: [] for u in uids}
    while resps := gen.next_generated():
        for r in resps:
            out[r.uid].append(r.token)
    gen.close()
    return [out[u] for u in uids], list(cap_events)


# Scenario A: 4 uniform cold chats (len=512, step=128, decode=8).
prompts_a = [[(i * 13 + j * 7) % (VOCAB - 1) + 1 for i in range(512)] for j in range(4)]
toks_off, ev_off = run_batch(prompts_a, 8, presize="0")
toks_on, ev_on = run_batch(prompts_a, 8, presize="1")
assert toks_on == toks_off, "Scenario A token mismatch!"
# 3 BatchKVCache leaves (CacheList[0], CacheList[1], plain KVCache): 1 alloc each = 3 total vs 9+ upstream.
assert len(ev_on) == 3, f"expected 3 single-shot allocs (one per KV leaf), got {ev_on}"
assert len(ev_off) >= 9, f"expected >=9 upstream allocs, got {len(ev_off)}"

# Scenario B: 4 prefix-reused chats (prefix=512, suffix=256, decode=8).
def make_prefix_caches():
    caches = []
    for j in range(4):
        c = model.make_cache()
        p = mx.array([[(i * 11 + j * 5) % (VOCAB - 1) + 1 for i in range(512)]])
        model(p, cache=c)
        mx.eval([x.state for x in c])
        caches.append(c)
    return caches

suffix_b = [[(i * 17 + j * 3) % (VOCAB - 1) + 1 for i in range(256)] for j in range(4)]
c_off = make_prefix_caches()
c_on = make_prefix_caches()
toks_b_off, ev_b_off = run_batch(suffix_b, 8, caches=c_off, presize="0")
toks_b_on, ev_b_on = run_batch(suffix_b, 8, caches=c_on, presize="1")
assert toks_b_on == toks_b_off, "Scenario B prefix-reuse token mismatch!"
# Pre-sized merge allocates once up front -> ZERO update_and_fetch growth events during suffix + decode!
assert len(ev_b_on) == 0, f"expected 0 post-merge reallocs, got {ev_b_on}"
assert len(ev_b_off) >= 6, f"expected >=6 upstream post-merge reallocs, got {len(ev_b_off)}"
# Caller caches must not have leaked reserve attribute.
for seq_c in c_on:
    assert "reserve" not in seq_c[1][0].__dict__
    assert "reserve" not in seq_c[1][1].__dict__
    assert "reserve" not in seq_c[2].__dict__

# Scenario C: mixed short + long batch ([256, 1024], step=128, decode=8).
prompts_c = [
    [(i * 3 + 1) % (VOCAB - 1) + 1 for i in range(256)],
    [(i * 5 + 2) % (VOCAB - 1) + 1 for i in range(1024)],
]
toks_c_off, ev_c_off = run_batch(prompts_c, 8, presize="0")
toks_c_on, ev_c_on = run_batch(prompts_c, 8, presize="1")
assert toks_c_on == toks_c_off, "Scenario C mixed-length token mismatch!"
# While B=2 (short prompt still in batch), allocated capacity stays at 512 (never 1024+!).
b2_caps = [after for (_, _, after, bs) in ev_c_on if bs == 2]
assert b2_caps and max(b2_caps) == 512, f"B=2 over-allocated: {ev_c_on}"
# After short prompt splits out, surviving B=1 grows ONCE per leaf (3 allocs) -> total 6 vs 15+ upstream.
assert len(ev_c_on) == 6, f"expected 6 total allocs (3 at B=2 + 3 at B=1), got {ev_c_on}"
assert len(ev_c_off) >= 12, f"expected >=12 upstream allocs, got {len(ev_c_off)}"
print("ALL END-TO-END BATCHGENERATOR SCENARIOS PASSED!")
"""
    out = _run_child(code, site_dir, version)
    assert "ALL END-TO-END BATCHGENERATOR SCENARIOS PASSED!" in out
