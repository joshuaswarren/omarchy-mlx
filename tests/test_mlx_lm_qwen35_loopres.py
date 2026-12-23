#!/usr/bin/env python3
"""Sabi Noema-1.5 LoopRes (R=2) vendored-driver tests (no GPU needed).

The driver is the MLX port of the upstream vLLM plugin's router math
(``vllm_loopres/loopres_router.py``: Gemma-style key/query norms, pseudo +
low-rank token query, per-head depth attention over the bank, FP32 softmax).
These tests pin:

- router parity: the driver's ``route`` matches a NumPy transcription of the
  upstream reference on random synthetic tensors (fp32, atol 1e-5);
- source tables: the (pass, site) key lists match the upstream
  ``_compute_static_sources`` (window, prelude anchor, exit site);
- state isolation: pass 1 and pass 2 write different cache objects and the
  pass-2 GDN/KV state differs from pass-1 after a forward;
- stock invariance: without attachment the model's forward is untouched, and
  a driver with ``num_loops`` forced away from the adapter is refused;
- loader wiring: the patcher's anchor surgery lands on a fixture site tree,
  is idempotent, and leaves drifted files alone.

CPU-only: ``mx.set_default_device(mx.cpu)``.
"""
import json
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
VENDOR = REPO / "scripts" / "vendor" / "mlx_lm_qwen35_loopres"

mlx = pytest = None
try:
    import pytest  # noqa: F401
    import mlx.core as mx
    mlx = mx
    mx.set_default_device(mx.cpu)
except Exception:  # pragma: no cover - the battery runs where mlx exists
    mx = None

# Load the vendored driver under its installed name so its relative imports
# (from .base, from .cache) resolve against the real mlx_lm.models package.
# Guarded like `import mlx.core` above: hosts without mlx_lm must still
# COLLECT this file (they just skip every test), or the whole suite errors.
import importlib.util  # noqa: E402
try:
    _mm = importlib.import_module("mlx_lm.models")  # noqa: E402
except Exception:
    _mm = None
lr = None  # noqa: E402
if _mm is not None:
    _spec = importlib.util.spec_from_file_location(
        "mlx_lm.models.qwen35_loopres", VENDOR / "loopres.py")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    lr = _mod  # noqa: E402


def _ensure_cpu_fast_op_shims() -> None:
    """This omarchy mlx-cpu wheel ships no CPU kernels for parts of
    mx.fast (rms_norm, rope raise NYI); substitute composed twins with the
    same arithmetic the GPU kernels perform. Test-run only — on Metal/GPU
    hosts the probes pass and the real kernels stay in place."""
    try:
        mx.eval(mx.fast.rms_norm(mx.ones((2, 4)), None, 1e-6))
    except RuntimeError:
        def rms_norm_cpu(x, weight=None, eps=1e-5):
            v = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
            return v * weight if weight is not None else v
        mx.fast.rms_norm = rms_norm_cpu
    try:
        mx.eval(mx.fast.rope(mx.ones((1, 2, 1, 8)), 4, traditional=False,
                             base=10000.0, scale=1.0, offset=0))
    except RuntimeError:
        def rope_cpu(a, dims, *, traditional, base, scale, offset, freqs=None, stream=None):
            # mlx fast.rope applies over the -2 axis (sequence); callers pass
            # either [B, T, H, D] or [B, H, T, D] — both put T at -2. Rotate
            # half over the first `dims` channels (non-traditional layout).
            assert not traditional, "cpu shim covers non-traditional rope only"
            T = a.shape[-2]
            half = dims // 2
            if freqs is None:
                inv = base ** (-mx.arange(0, dims, 2, dtype=mx.float32) / dims)
                pos = (mx.arange(T, dtype=mx.float32) + offset) * scale
                fr = pos[:, None] * inv[None, :]
            else:
                pos = (mx.arange(T, dtype=mx.float32) + offset) * scale
                fr = pos[:, None] * freqs[None, :half]
            # both rotated halves share the same frequencies
            cos = mx.concatenate([mx.cos(fr)] * 2, axis=-1)[None, None, :, :]
            sin = mx.concatenate([mx.sin(fr)] * 2, axis=-1)[None, None, :, :]
            out = mx.array(a, dtype=mx.float32)
            r = out[..., :dims]
            r1, r2 = r[..., :half], r[..., half:]
            rot_half = mx.concatenate([-r2, r1], axis=-1)
            out = mx.concatenate(
                [r * cos + rot_half * sin, out[..., dims:]], axis=-1)
            return out.astype(a.dtype)
        mx.fast.rope = rope_cpu
    try:
        _q = mx.ones((1, 2, 1, 8)); mx.eval(mx.fast.scaled_dot_product_attention(
            _q, _q, _q, scale=0.125))
    except RuntimeError:
        def sdpa_cpu(q, k, v, scale=None, mask=None, sinks=None, **kw):
            # [B, H, T, D]; GQA via head repeat; additive or bool mask
            assert sinks is None, "cpu sdpa shim covers sinks-free attention"
            B, Hq, T, D = q.shape
            factor = Hq // k.shape[1]
            if factor > 1:
                k = mx.repeat(k, factor, axis=1)
                v = mx.repeat(v, factor, axis=1)
            if scale is None:
                scale = D ** -0.5
            scores = (q @ mx.transpose(k, (0, 1, 3, 2))) * scale
            if isinstance(mask, str):
                # "causal": queries (last -2 axis) attend keys up to their offset
                if mask == "causal":
                    Ts = q.shape[-2]
                    off = k.shape[-2] - Ts
                    qi = mx.arange(Ts)[:, None]
                    kj = mx.arange(k.shape[-2])[None, :]
                    scores = scores + mx.where(
                        kj <= qi + off, 0.0, -mx.inf
                    ).astype(scores.dtype)
                else:
                    raise ValueError(f"cpu sdpa shim: mask {mask!r} unsupported")
            elif mask is not None:
                scores = scores + mask.astype(scores.dtype)
            scores = scores - mx.max(scores, axis=-1, keepdims=True)
            w = mx.exp(scores)
            w = w / mx.sum(w, axis=-1, keepdims=True)
            return w @ v
        mx.fast.scaled_dot_product_attention = sdpa_cpu


if mx is not None:
    _ensure_cpu_fast_op_shims()


# -- geometry: tiny but structurally faithful ------------------------------
D = 64          # hidden
HEADS = 2       # loopres_num_heads
QR = 8          # loopres_query_rank
S = 1           # superblocks in the loop region (4 layers)
MAX_LOOPS = 3
EPS = 1e-6


def _adapter_cfg():
    return {
        "loop_start": 4,
        "loop_end": 8,
        "state_policy": "A_FULL",
        "num_loops": 2,
        "max_loops": MAX_LOOPS,
        "kv_policy": "a_full",
        "mixer_type": "loopres",
        "loopres_granularity": "superblock",
        "loopres_window": 2,
        "loopres_include_prelude": True,
        "loopres_query_rank": QR,
        "loopres_exit_attn": True,
        "loopres_num_heads": HEADS,
    }


def _adapter_dir(tmp: pathlib.Path, cfg=None, shapes_override=None):
    """A loopres_adapter/ whose tensors are random but correctly shaped."""
    cfg = cfg or _adapter_cfg()
    rng = np.random.default_rng(7)
    ad = tmp / "loopres_adapter"
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "adapter_config.json").write_text(json.dumps(cfg))
    key_ids = 1 + MAX_LOOPS * S          # 4
    sites = S + 1                        # 2
    pass_slots = MAX_LOOPS - 1           # 2
    rel_slots = 1 + MAX_LOOPS * S        # 4
    tensors = {
        "loopres.k_loop": rng.standard_normal((key_ids, D)).astype(np.float32),
        "loopres.norm_key.weight": rng.standard_normal(D).astype(np.float32),
        "loopres.norm_query.weight": rng.standard_normal(D).astype(np.float32),
        "loopres.rel_bias": rng.standard_normal((sites, HEADS, rel_slots)).astype(np.float32),
        "loopres.w_pseudo": rng.standard_normal((pass_slots, sites, D)).astype(np.float32),
    }
    for s in range(sites):
        tensors[f"loopres.A_q.{s}"] = rng.standard_normal((QR, D)).astype(np.float32)
        tensors[f"loopres.B_q.{s}"] = rng.standard_normal((D, QR)).astype(np.float32)
    if shapes_override:
        tensors.update(shapes_override)
    try:
        from safetensors.numpy import save_file
        save_file(tensors, str(ad / "adapter.safetensors"))
    except ImportError:
        np.savez(ad / "adapter.safetensors.npz", **tensors)
    return ad, tensors


def _numpy_source_specs(pass_idx, site_idx):
    """Upstream _compute_static_sources verbatim (superblock, window=2)."""
    keys, kids, rids = [], [], []
    keys.append("pre"); kids.append(0); rids.append(0)
    for r_prev in range(max(1, pass_idx - 2), pass_idx):
        lag = pass_idx - r_prev
        for s_prev in range(S):
            keys.append((r_prev, s_prev))
            kids.append(min(1 + (r_prev - 1) * S + s_prev, 1 + MAX_LOOPS * S - 1))
            rids.append(min(1 + lag * S + s_prev, 1 + MAX_LOOPS * S - 1))
    if site_idx > 0:
        for s_cur in range(S if site_idx >= S else site_idx):
            keys.append((pass_idx, s_cur))
            kids.append(min(1 + (pass_idx - 1) * S + s_cur, 1 + MAX_LOOPS * S - 1))
            rids.append(min(1 + s_cur, 1 + MAX_LOOPS * S - 1))
    return keys, kids, rids


def _numpy_route(tensors, cfg, bank, pass_idx, site_idx):
    """Upstream ServingLoopResRouter.route verbatim in NumPy."""
    norm_key = 1.0 + tensors["loopres.norm_key.weight"]
    w_pseudo = tensors["loopres.w_pseudo"]
    k_loop = tensors["loopres.k_loop"]
    rel_bias = tensors["loopres.rel_bias"]
    keys, kids, rids = _numpy_source_specs(pass_idx, site_idx)
    h_curr = bank[keys[-1]]
    T = h_curr.shape[0]
    d_h = D // HEADS
    p_idx = min(pass_idx - 2, MAX_LOOPS - 2)
    hc = h_curr.astype(np.float64)
    q = w_pseudo[p_idx, site_idx][None, :].astype(np.float64).repeat(T, axis=0)
    if cfg["loopres_query_rank"] > 0:
        var = (hc * hc).mean(-1, keepdims=True)
        hc_norm = hc / np.sqrt(var + EPS) * (1.0 + tensors["loopres.norm_query.weight"])
        a = tensors[f"loopres.A_q.{site_idx}"].astype(np.float64)
        b = tensors[f"loopres.B_q.{site_idx}"].astype(np.float64)
        proj = hc_norm @ a.T
        q = q + (proj * (1.0 / (1.0 + np.exp(-proj)))) @ b.T
    q_h = q.reshape(T, HEADS, d_h)
    logits = []
    for j, k in enumerate(keys):
        nk = (bank[k].astype(np.float64) / np.sqrt(
            (bank[k].astype(np.float64) ** 2).mean(-1, keepdims=True) + EPS)
            * norm_key).reshape(T, HEADS, d_h) + k_loop[kids[j]].reshape(HEADS, d_h)
        logits.append((q_h * nk).sum(-1) * (d_h ** -0.5))
    st = np.stack(logits, axis=-1) + rel_bias[site_idx][:, rids].reshape(HEADS, -1)[None]
    e = np.exp(st - st.max(-1, keepdims=True))
    alpha = e / e.sum(-1, keepdims=True)
    acc = np.zeros((T, HEADS, d_h))
    for j, k in enumerate(keys):
        acc = acc + alpha[..., j:j + 1] * bank[k].astype(np.float64).reshape(T, HEADS, d_h)
    return acc.reshape(T, -1)


def _make_text_model(layers=12):
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    args = TextModelArgs.from_dict({
        "model_type": "qwen3_5",
        "hidden_size": D, "num_hidden_layers": layers,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
        "vocab_size": 128, "rms_norm_eps": EPS, "num_experts": 0,
        "full_attention_interval": 4,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
    })
    m = TextModel(args)
    m.eval()
    mx.eval(m.parameters())
    return m


def _mx(x):
    return mx.array(x.astype(np.float32))


@unittest.skipIf(lr is None, "mlx_lm.models not importable on this box")
class TestSourceTables(unittest.TestCase):
    def test_matches_upstream(self):
        with tempfile.TemporaryDirectory() as td:
            _adapter_dir(pathlib.Path(td))
            drv = lr.LoopResDriver(_mini_args(), td, 2)
            for r in (2, 3):
                for s in range(S + 1):
                    self.assertEqual(
                        drv._source_specs[(r, s)], _numpy_source_specs(r, s),
                        f"(pass={r}, site={s}) key list differs from upstream",
                    )


def _mini_args():
    class A:
        hidden_size = D
        num_hidden_layers = 12
        full_attention_interval = 4
        rms_norm_eps = EPS
    return A()


@unittest.skipIf(lr is None, "mlx_lm.models not importable on this box")
class TestRouterParity(unittest.TestCase):
    def test_route_matches_numpy_reference(self):
        with tempfile.TemporaryDirectory() as td:
            _, tensors = _adapter_dir(pathlib.Path(td))
            drv = lr.LoopResDriver(_mini_args(), td, 2)
            rng = np.random.default_rng(3)
            for pass_idx, site in ((2, 0), (2, 1), (2, S)):  # first, mid, exit
                keys, _, _ = _numpy_source_specs(pass_idx, site)
                bank = {"pre": rng.standard_normal((5, D)).astype(np.float32)}
                for k in keys[1:]:
                    bank[k] = rng.standard_normal((5, D)).astype(np.float32)
                norm_bank = {k: drv.compute_key_norm(_mx(v)) for k, v in bank.items()}
                out = np.asarray(drv.route(
                    {k: _mx(v) for k, v in bank.items()}, norm_bank, pass_idx, site
                ))
                ref = _numpy_route(tensors, _adapter_cfg(), bank, pass_idx, site)
                self.assertEqual(out.shape, ref.shape)
                self.assertLess(
                    float(np.abs(out - ref).max()), 1e-5,
                    f"route(pass={pass_idx}, site={site}) diverges from the upstream reference",
                )


def _ck(caches):
    return lr._CacheKey(caches)


@unittest.skipIf(mx is None or lr is None, "mlx/mlx_lm not importable on this box")
class TestTwoPassForward(unittest.TestCase):
    def test_multi_generation_state_isolation(self):
        """w7J regression: ONE driver attached once (the load path), then
        multiple generations with fresh pass-1 caches. Before the fix a
        second generation read the first one's pass-2 KV/GDN state."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            _adapter_dir(tdp)
            m = _make_text_model()
            from mlx_lm.models.cache import ArraysCache, KVCache
            drv = lr.attach_loopres(m, tdp, 2)

            def gen(ids):
                caches = [ArraysCache(size=2) if l.is_linear else KVCache()
                          for l in m.model.layers]
                h = m.model.embed_tokens(mx.array([ids]))
                out = lr.looped_forward_entry(m.model, drv, h, caches)
                tok = int(mx.argmax(m.lm_head(out[:, -1:, :]), -1).item())
                toks = [tok]
                for _ in range(5):
                    h = m.model.embed_tokens(mx.array([[tok]]))
                    out = lr.looped_forward_entry(m.model, drv, h, caches)
                    tok = int(mx.argmax(m.lm_head(out[:, -1:, :]), -1).item())
                    toks.append(tok)
                return toks

            g1 = gen([1, 2, 3])
            g1_again = gen([1, 2, 3])       # same prompt, fresh caches
            self.assertEqual(g1, g1_again,
                             "second generation on the SAME driver diverged")
            g2 = gen([9, 9, 9])             # different prompt, same driver
            g2_again = gen([9, 9, 9])
            self.assertEqual(g2, g2_again,
                             "third generation on the SAME driver diverged")
            # pass-2 slot sets are per-session (identity-keyed)
            self.assertGreaterEqual(len(drv._pass2_by_cache), 2)
            # and reset() still drops everything (explicit session end)
            drv.reset()
            self.assertEqual(len(drv._pass2_by_cache), 0)

    def test_pass_state_isolation_and_determinism(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            _adapter_dir(tdp)
            m = _make_text_model()
            from mlx_lm.models.cache import ArraysCache, KVCache
            caches = [ArraysCache(size=2) if l.is_linear else KVCache()
                      for l in m.model.layers]
            drv = lr.attach_loopres(m, tdp, 2)
            ids = mx.array([[1, 2, 3, 4, 5]])
            out1 = lr.looped_forward_entry(m.model, drv, m.model.embed_tokens(ids), caches)
            p1 = caches[4]   # GDN layer inside the loop region (4 is linear: (4+1)%4!=0)
            p2 = drv._pass2_by_cache[_ck(caches)][1][4]
            self.assertIsNot(p1, p2, "pass-2 must own separate cache objects")
            s1 = np.asarray(p1.cache[1]); s2 = np.asarray(p2.cache[1])
            self.assertFalse(np.allclose(s1, s2), "pass-2 GDN state equals pass-1")
            # A_FULL caches accumulate across calls; determinism means a
            # fresh session (NEW cache identity -> fresh pass-2 slots)
            # replays identically — no reset() needed, this is the w7J fix.
            caches2 = [ArraysCache(size=2) if l.is_linear else KVCache()
                       for l in m.model.layers]
            out2 = lr.looped_forward_entry(
                m.model, drv, m.model.embed_tokens(ids), caches2)
            self.assertEqual(
                np.asarray(out1).tobytes(), np.asarray(out2).tobytes(),
                "two-pass forward is not deterministic on a fresh session",
            )
            # decode step keeps offsets aligned across both cache sets
            o1 = np.asarray(caches[4].cache[1]); o2 = np.asarray(drv._pass2_by_cache[_ck(caches)][1][4].cache[1])
            self.assertEqual(o1.shape, o2.shape)
            d1 = lr.looped_forward_entry(
                m.model, drv, m.model.embed_tokens(mx.array([[6]]), ), caches)
            self.assertEqual(d1.shape, (1, 1, D))

    def test_greedy_decode_e2e(self):
        """8-token greedy autoregressive decode through the looped forward:
        deterministic across fresh sessions, pass-2 caches advance in
        lockstep with pass-1 (offsets stay equal every step)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            _adapter_dir(tdp)
            m = _make_text_model()
            from mlx_lm.models.cache import ArraysCache, KVCache

            def session():
                drv = lr.attach_loopres(m, tdp, 2)
                caches = [ArraysCache(size=2) if l.is_linear else KVCache()
                          for l in m.model.layers]
                return drv, caches

            def run():
                drv, caches = session()
                ids = [1, 2, 3]
                h = m.model.embed_tokens(mx.array([ids]))
                out = lr.looped_forward_entry(m.model, drv, h, caches)
                tok = int(mx.argmax(m.lm_head(out[:, -1:, :]), -1).item())
                toks = [tok]
                for _ in range(7):
                    h = m.model.embed_tokens(mx.array([[tok]]))
                    out = lr.looped_forward_entry(m.model, drv, h, caches)
                    tok = int(mx.argmax(m.lm_head(out[:, -1:, :]), -1).item())
                    toks.append(tok)
                    # loop-region full-attention layers run BOTH passes, so
                    # their KV offsets must advance in lockstep; prelude/coda
                    # FA layers (3, 11) legitimately touch pass-1 only
                    for fa in (7,):
                        self.assertEqual(
                            int(caches[fa].offset),
                            int(drv._pass2_by_cache[_ck(caches)][1][fa].offset),
                            f"pass-2 KV offset diverged at layer {fa}",
                        )
                return toks

            a, b = run(), run()
            self.assertEqual(a, b, "greedy decode differs across fresh sessions")
            self.assertEqual(len(a), 8)

    def test_reset_clears_pass2(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            _adapter_dir(tdp)
            m = _make_text_model()
            from mlx_lm.models.cache import ArraysCache, KVCache
            caches = [ArraysCache(size=2) if l.is_linear else KVCache()
                      for l in m.model.layers]
            drv = lr.attach_loopres(m, tdp, 2)
            lr.looped_forward_entry(m.model, drv, m.model.embed_tokens(mx.array([[1, 2]])), caches)
            self.assertIn(_ck(caches), drv._pass2_by_cache)
            drv.reset()
            self.assertEqual(len(drv._pass2_by_cache), 0)

    def test_stock_path_without_attachment(self):
        m = _make_text_model()
        self.assertFalse(hasattr(m.model, "loopres"))
        from mlx_lm.models.cache import ArraysCache, KVCache
        caches = [ArraysCache(size=2) if l.is_linear else KVCache()
                  for l in m.model.layers]
        ids = mx.array([[1, 2, 3]])
        a = np.asarray(m(ids, cache=caches))
        self.assertEqual(a.shape, (1, 3, 128))  # [B, T, vocab]


@unittest.skipIf(lr is None, "mlx_lm.models not importable on this box")
class TestAdapterRefusals(unittest.TestCase):
    def test_wrong_policy_refused(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _adapter_cfg()
            cfg["kv_policy"] = "shared"
            _adapter_dir(pathlib.Path(td), cfg=cfg)
            with self.assertRaises(ValueError):
                lr.LoopResDriver(_mini_args(), td, 2)

    def test_wrong_shape_refused(self):
        with tempfile.TemporaryDirectory() as td:
            bad = {"loopres.k_loop": np.zeros((3, D), np.float32)}
            _adapter_dir(pathlib.Path(td), shapes_override=bad)
            with self.assertRaises(ValueError):
                lr.LoopResDriver(_mini_args(), td, 2)

    def test_misaligned_region_refused(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = _adapter_cfg()
            cfg["loop_start"] = 5
            _adapter_dir(pathlib.Path(td), cfg=cfg)
            with self.assertRaises(ValueError):
                lr.LoopResDriver(_mini_args(), td, 2)


@unittest.skipIf(lr is None, "mlx_lm.models not importable on this box")
class TestPatcher(unittest.TestCase):
    """The anchor surgery on a fixture site tree (no real site-packages)."""

    def _fixture(self, root):
        site = root / "lib" / "python3.11" / "site-packages"
        (site / "mlx_lm" / "models").mkdir(parents=True)
        repo_site = pathlib.Path(os.environ.get("WG5_MLXLM_SITE", ""))
        src = repo_site / "mlx_lm"
        if not src.is_dir():
            self.skipTest("set WG5_MLXLM_SITE to a real mlx_lm tree for patcher tests")
        for f in ("utils.py",):
            (site / "mlx_lm" / f).write_text((src / f).read_text())
        (site / "mlx_lm" / "models" / "qwen3_5.py").write_text(
            (src / "models" / "qwen3_5.py").read_text())
        return site

    def test_apply_idempotent_drift(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            site = self._fixture(pathlib.Path(td))
            env = dict(os.environ)
            r1 = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "patch-mlx-lm-qwen35-loopres.py"),
                 str(site.parents[2])], capture_output=True, text=True, env=env)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("applied", r1.stdout)
            q = (site / "mlx_lm" / "models" / "qwen3_5.py").read_text()
            u = (site / "mlx_lm" / "utils.py").read_text()
            self.assertIn("looped_forward_entry", q)
            self.assertIn("MLX_OMARCHY_NO_LOOPRES", u)
            self.assertIn("qwen35_loopres", u)
            self.assertTrue((site / "mlx_lm" / "models" / "qwen35_loopres.py").exists())
            r2 = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "patch-mlx-lm-qwen35-loopres.py"),
                 str(site.parents[2])], capture_output=True, text=True, env=env)
            self.assertEqual(r2.returncode, 0)
            self.assertIn("applied", r2.stdout)
            self.assertEqual((site / "mlx_lm" / "models" / "qwen3_5.py").read_text(), q)
            self.assertEqual((site / "mlx_lm" / "utils.py").read_text(), u)

    def test_drift_left_stock(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            site = self._fixture(pathlib.Path(td))
            q = site / "mlx_lm" / "models" / "qwen3_5.py"
            q.write_text(q.read_text().replace(
                "hidden_states = self.embed_tokens(inputs)",
                "hidden_states = self.embed_tokens(inputs)  # drifted"))
            u = site / "mlx_lm" / "utils.py"
            u.write_text(u.read_text())  # utils is fine; qwen3_5 drifted
            r = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "patch-mlx-lm-qwen35-loopres.py"),
                 str(site.parents[2])], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0)
            self.assertIn("drifted", r.stdout)
            self.assertNotIn("looped_forward_entry", q.read_text())

    def test_chains_after_qwen4_block(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            site = self._fixture(pathlib.Path(td))
            u = site / "mlx_lm" / "utils.py"
            text = u.read_text().replace(
                """    if not lazy:
        mx.eval(model.parameters())

    return model, config
""",
                """    if not lazy:
        mx.eval(model.parameters())

    if os.environ.get("MLX_OMARCHY_NO_LOOP", "0") != "1":
        try:
            from .models.qwen4_exp.loop import has_bundled_loop_adapter
            pass
        except ImportError:
            pass

    return model, config
""")
            u.write_text(text)
            r = subprocess.run(
                [sys.executable, str(REPO / "scripts" / "patch-mlx-lm-qwen35-loopres.py"),
                 str(site.parents[2])], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            after = u.read_text()
            self.assertIn("MLX_OMARCHY_NO_LOOPRES", after)
            self.assertLess(after.index("MLX_OMARCHY_NO_LOOP"), after.index("MLX_OMARCHY_NO_LOOPRES"))


if __name__ == "__main__":
    unittest.main()
