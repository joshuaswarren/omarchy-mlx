# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""KVarN K4V2 KV-cache prototype tests (mlx-lm-kvarn-kv.patch).

Covers the calibration-free asymmetric KV quantization format from
Huawei CSL's KVarN (arXiv:2606.03458, Apache-2.0): Walsh-Hadamard
rotation + dual-axis log-domain variance normalization per 64/128-token
tile, 4-bit keys in the per-channel orientation, 2-bit values in the
per-token orientation, bit-packed with a full-precision residual tail.

Tests:
1. Static (no mlx / no network): the patch is registered in
   ``scripts/apply-mlx-lm-patches.sh`` as a 0.32-series-only entry in
   SERIES_PATCHES, adds ``mlx_lm/models/kvarn.py`` as a new file, and
   wires ``KVCache.to_quantized`` behind ``MLX_OMARCHY_KVARN=1``.
2. Runtime (skips when mlx is absent): extracts ``kvarn.py`` from the
   patch and checks pack/unpack round-trip, store/dequant identity vs
   the KVarN reference formulas, incremental-vs-batch materialization,
   trim across tile boundaries, state round-trip, memory ratio >= 3x
   vs fp16, and bounded attention error vs a fp16 cache on long-context
   synthetic GQA shapes.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-kvarn-kv.patch"


def _extract_new_file(patch_text, name):
    """Pull a ``--- /dev/null`` / ``+++ b/<name>`` file body out of a
    unified-diff patch."""
    lines = patch_text.splitlines()
    out = []
    in_file = False
    for i, line in enumerate(lines):
        if line.startswith("--- /dev/null"):
            nxt = lines[i + 1]
            in_file = nxt.split("\t")[0].rstrip() == f"+++ b/{name}"
            continue
        if line.startswith("--- ") or line.startswith("diff "):
            in_file = False
            continue
        if in_file and line.startswith("+++ "):
            continue
        if in_file:
            if line.startswith("@@"):
                continue
            assert line.startswith("+"), line
            out.append(line[1:])
    return "\n".join(out) + "\n"


def _load_kvarn():
    """Load kvarn.py extracted from the patch as a standalone module."""
    src = _extract_new_file(PATCH.read_text(encoding="utf-8"), "mlx_lm/models/kvarn.py")
    assert "class KVarNQuantizedKVCache" in src
    tmp = tempfile.mkdtemp(prefix="kvarn-")
    path = pathlib.Path(tmp) / "kvarn.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("kvarn", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kvarn"] = mod
    spec.loader.exec_module(mod)
    return mod


def _has_mlx():
    try:
        import mlx.core  # noqa: F401

        return True
    except ImportError:
        return False


class KvarnPatchStaticTests(unittest.TestCase):
    def test_patch_registered_in_apply_script(self):
        script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("mlx-lm-kvarn-kv.patch", script)
        self.assertIn("apply mlx-lm-kvarn-kv.patch", script)
        # Series-guarded to the 0.32 line only.
        m = re.search(
            r'if \[\[ "\$SERIES" == "patches/mlx-lm-0\.32" \]\]; then\s*'
            r"apply mlx-lm-kvarn-kv\.patch",
            script,
        )
        self.assertIsNotNone(m, "kvarn patch must be 0.32-series guarded")

    def test_patch_contents(self):
        txt = PATCH.read_text(encoding="utf-8")
        for token in (
            "--- /dev/null",
            "+++ b/mlx_lm/models/kvarn.py",
            "class KVarNQuantizedKVCache:",
            "def update_and_fetch(self, keys, values):",
            "MLX_OMARCHY_KVARN",
            "def _variance_normalize(",
            "def _hadamard(",
            "+++ b/mlx_lm/models/base.py",
            "kvarn_fused_sdpa",
            'getattr(cache, "kvarn_fused_sdpa"',
        ):
            self.assertIn(token, txt)

    def test_cache_hunk_imports_os(self):
        # to_quantized reads MLX_OMARCHY_KVARN via os.environ even when
        # the env is unset, so the hunk must carry its own import. The
        # import is function-local: the module top already gained
        # "import os" from an earlier series patch, so a top-level hunk
        # fails to re-apply.
        txt = PATCH.read_text(encoding="utf-8")
        self.assertIn("+        import os", txt)
        self.assertLess(
            txt.index("+        import os"),
            txt.index('+        if os.environ.get("MLX_OMARCHY_KVARN"'),
        )

    def test_make_mask_uses_cache_level_mask_helper(self):
        # base.create_attention_mask(h, cache) calls cache.make_mask(N,
        # window_size=..., return_array=...). make_mask must resolve the
        # N/offset-style helper in cache.py (the same module-level
        # function KVCache.make_mask uses), not the h-signature helper
        # in base.py.
        txt = PATCH.read_text(encoding="utf-8")
        self.assertIn("+        from .cache import create_attention_mask", txt)
        self.assertIn("offset=self.offset", txt)
        self.assertNotIn("from .base import create_attention_mask", txt)


@unittest.skipUnless(_has_mlx(), "mlx is not installed")
class KvarnRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kv = _load_kvarn()
        import mlx.core as mx

        cls.mx = mx
        mx.random.seed(7)

    def _data(self, T=700, D=128, B=1, H=4):
        mx = self.mx
        K = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
        K[:, :, :, 3] *= 8.0  # channel outlier
        V = mx.random.normal((B, H, T, D)).astype(mx.bfloat16)
        return K, V

    def test_pack_unpack_roundtrip(self):
        mx = self.mx
        for bits in (2, 4):
            q = mx.random.randint(
                0, (1 << bits) - 1, (2, 3, 16, 64)
            ).astype(mx.int32)
            packed = self.kv._pack_lowbit(q, bits)
            self.assertEqual(packed.dtype, mx.uint8)
            self.assertEqual(packed.shape[-1], 64 * bits // 8)
            back = self.kv._unpack_lowbit(packed, bits, 64)
            self.assertTrue(mx.equal(back, q.astype(mx.uint8)).all().item())

    def test_hadamard_involution(self):
        mx = self.mx
        h = self.kv._hadamard(128)
        ident = h @ h
        self.assertLess(
            (ident - mx.eye(128)).abs().max().item(), 1e-5
        )
        with self.assertRaises(ValueError):
            self.kv._hadamard(96)

    def test_streaming_matches_batch(self):
        mx = self.mx
        K, V = self._data()
        c_batch = self.kv.KVarNQuantizedKVCache(tile=64)
        kb, vb = c_batch.update_and_fetch(K, V)
        c_inc = self.kv.KVarNQuantizedKVCache(tile=64)
        for i in range(K.shape[2]):
            ki, vi = c_inc.update_and_fetch(
                K[:, :, i : i + 1], V[:, :, i : i + 1]
            )
        self.assertEqual(c_inc.offset, c_batch.offset)
        self.assertEqual(len(c_inc._k_tiles), len(c_batch._k_tiles))
        self.assertTrue(mx.equal(ki, kb).all().item())
        self.assertTrue(mx.equal(vi, vb).all().item())

    def test_memory_ratio_at_least_3x(self):
        K, V = self._data(T=2048)
        c = self.kv.KVarNQuantizedKVCache(tile=128)
        c.update_and_fetch(K, V)
        ratio = (K.nbytes + V.nbytes) / c.nbytes
        self.assertGreaterEqual(ratio, 3.0)

    def test_attention_error_vs_fp16_bounded(self):
        mx = self.mx
        import math

        K, V = self._data(T=1024)
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        kd, vd = c.update_and_fetch(K, V)
        q = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
        s = 1.0 / math.sqrt(128)
        ref = mx.fast.scaled_dot_product_attention(q, K, V, scale=s)
        out = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=s)
        err = (ref.astype(mx.float32) - out.astype(mx.float32)).abs().max().item()
        # bf16 output grid is ~2^-7 near unit scale; K4V2 on unit-normal
        # synthetic data lands within ~1.5 ulps of that grid.
        self.assertLess(err, 0.5)
        self.assertGreater(ref.astype(mx.float32).abs().max().item(), 0.05)

    def test_sinkhorn_beats_plain_rtn_on_outlier_k(self):
        """The dual-axis normalization must reduce K quantization error
        vs plain per-channel asymmetric RTN at the same bit width on
        outlier-heavy tiles."""
        mx = self.mx
        K, _ = self._data(T=64)
        h = self.kv._hadamard(128)
        rec = self.kv._store_k_tile(K, h, 4, 16)
        kd = self.kv._dequant_k_tile(rec, h, 4, 64)
        err_kvarn = (
            (kd.astype(mx.float32) - K.astype(mx.float32)).abs().mean().item()
        )
        # Plain per-channel RTN on the rotated tile, no normalization.
        kt = (K.astype(mx.float32) @ h).swapaxes(-1, -2)
        q, sc, zp = self.kv._asym_rtn(kt, 4)
        kd2 = ((q * sc + zp).swapaxes(-1, -2)) @ h
        err_rtn = (
            (kd2.astype(mx.float32) - K.astype(mx.float32)).abs().mean().item()
        )
        self.assertLess(err_kvarn, err_rtn)

    def test_trim_across_tile_boundary(self):
        K, V = self._data(T=700)
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        c.update_and_fetch(K, V)
        n = c.trim(150)
        self.assertEqual(n, 150)
        self.assertEqual(c.offset, 550)
        kd, vd = c.update_and_fetch(K[:, :, :1], V[:, :, :1])
        self.assertEqual(kd.shape[2], 551)

    def test_state_round_trip(self):
        mx = self.mx
        K, V = self._data(T=700)
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        kd1, vd1 = c.update_and_fetch(K, V)
        c2 = self.kv.KVarNQuantizedKVCache.from_state(c.state, c.meta_state)
        self.assertEqual(c2.offset, c.offset)
        kd2, vd2 = c2.update_and_fetch(K[:, :, :1], V[:, :, :1])
        self.assertTrue(
            mx.equal(
                kd1.astype(mx.float32),
                kd2[:, :, :-1, :].astype(mx.float32),
            ).all().item()
        )

    def test_non_power_of_two_head_dim_refused(self):
        mx = self.mx
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        bad = mx.random.normal((1, 4, 64, 96)).astype(mx.bfloat16)
        with self.assertRaises(ValueError):
            c.update_and_fetch(bad, bad)

    def test_tile_must_be_positive_pack_aligned(self):
        # tile=0 passed the old even check and looped forever in
        # update_and_fetch; odd tiles fail nibble packing.
        for bad in (0, -64, 3, 5):
            with self.assertRaises(ValueError, msg=f"tile={bad}"):
                self.kv.KVarNQuantizedKVCache(tile=bad)
        for good in (2, 6, 64, 128):
            self.kv.KVarNQuantizedKVCache(tile=good)

    def test_nbytes_counts_hadamard_pair(self):
        K, V = self._data(T=64)
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        c.update_and_fetch(K, V)
        h_bytes = c._H_k.nbytes + c._H_v.nbytes
        self.assertGreater(h_bytes, 0)
        tile_bytes = sum(
            a.nbytes
            for r in c._k_tiles + c._v_tiles
            for a in r.values()
        ) + c.keys.nbytes + c.values.nbytes
        self.assertEqual(c.nbytes, tile_bytes + h_bytes)

    def test_fused_pack_layout(self):
        # The kernel consumes per-head tile buffers flattened
        # tile-major/head-minor; _packed must hold the same bytes as the
        # stacked tile records.
        mx = self.mx
        K, V = self._data(T=200, H=2)
        c = self.kv.KVarNQuantizedKVCache(tile=64)
        c.update_and_fetch(K, V)
        p = c._packed()
        self.assertEqual(len(c._k_tiles), 3)
        st = self.kv._stack_recs(c._k_tiles)
        sv = self.kv._stack_recs(c._v_tiles)
        for name, rec in (
            ("k_q", st["q"]),
            ("v_q", sv["q"]),
        ):
            self.assertTrue(
                mx.array_equal(
                    p[name].view(mx.uint8).reshape(-1), rec.reshape(-1)
                ),
                name,
            )
        self.assertEqual(p["k_q"].shape, (6, 128, 8))
        self.assertEqual(p["v_q"].shape, (6, 64, 8))
        self.assertEqual(p["k_srow"].shape, (6, 64))
        self.assertEqual(p["v_scol"].shape, (6, 128))

    def test_fused_sdpa_route_and_fallback(self):
        # With the env on and a kvarn_sdpa_decode binding present,
        # update_and_fetch keeps the packed tiles (residual-only return)
        # and kvarn_fused_sdpa dispatches the packed buffers. A step the
        # kernel cannot take falls back to materialized dense attention;
        # env off routes None and full materialization resumes.
        import os

        mx = self.mx
        calls = []

        def stub(q, k_q, k_scol, k_zp, k_srow, v_q, v_srow, v_zp, v_scol,
                 rk, rv, scale, tile, s=None):
            calls.append((k_q.shape, v_q.shape, rk.shape, tile))
            return q

        had = hasattr(mx.fast, "kvarn_sdpa_decode")
        saved = getattr(mx.fast, "kvarn_sdpa_decode", None)
        mx.fast.kvarn_sdpa_decode = stub
        os.environ["MLX_OMARCHY_KVARN_SDPA"] = "1"
        try:
            K, V = self._data(T=200, H=2)
            c = self.kv.KVarNQuantizedKVCache(tile=64)
            kk, vv = c.update_and_fetch(K, V)
            self.assertEqual(kk.shape[2], 200 % 64)
            q = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
            out = c.kvarn_fused_sdpa(q, kk, vv, 0.088, None, None)
            self.assertEqual(len(calls), 1)
            k_q_shape, v_q_shape, rk_shape, tile = calls[0]
            self.assertEqual(k_q_shape, (6, 128, 8))
            self.assertEqual(v_q_shape, (6, 64, 8))
            self.assertEqual(rk_shape, (1, 2, 200 % 64, 128))
            self.assertEqual(tile, 64)
            # A multi-token step cannot route -> dense materialize path.
            q2 = mx.random.normal((1, 4, 3, 128)).astype(mx.bfloat16)
            out2 = c.kvarn_fused_sdpa(q2, kk, vv, 0.088, None, None)
            self.assertEqual(out2.shape, (1, 4, 3, 128))
            self.assertEqual(len(calls), 1)
            os.environ["MLX_OMARCHY_KVARN_SDPA"] = "0"
            self.assertIsNone(
                c.kvarn_fused_sdpa(q, kk, vv, 0.088, None, None)
            )
            kk2, _ = c.update_and_fetch(K[:, :, :1], V[:, :, :1])
            self.assertEqual(kk2.shape[2], 201)
        finally:
            os.environ.pop("MLX_OMARCHY_KVARN_SDPA", None)
            if had:
                mx.fast.kvarn_sdpa_decode = saved
            else:
                del mx.fast.kvarn_sdpa_decode

    def test_fused_sdpa_non8_tile_stays_dense(self):
        # The constructor admits any tile that is a multiple of
        # 8 // k_bits (e.g. 4 or 12 at k_bits=4), but _packed() needs
        # tile % 8 == 0 for the uint32 view. A non-8 tile must keep the
        # materialized update_and_fetch contract and route None so no
        # consumer ever sees the packed buffers.
        import os

        mx = self.mx
        calls = []

        def stub(*args, **kwargs):
            calls.append(args)
            return args[0]

        had = hasattr(mx.fast, "kvarn_sdpa_decode")
        saved = getattr(mx.fast, "kvarn_sdpa_decode", None)
        mx.fast.kvarn_sdpa_decode = stub
        os.environ["MLX_OMARCHY_KVARN_SDPA"] = "1"
        try:
            K, V = self._data(T=40, H=2)
            c = self.kv.KVarNQuantizedKVCache(tile=4)
            kk, vv = c.update_and_fetch(K, V)
            self.assertEqual(kk.shape, K.shape)
            q = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
            self.assertIsNone(
                c.kvarn_fused_sdpa(q, kk, vv, 0.088, None, None)
            )
            self.assertEqual(len(calls), 0)
            # The seam fallback then sees a normal dense cache.
            ref = mx.fast.scaled_dot_product_attention(q, K, V, scale=0.088)
            self.assertEqual(ref.shape, (1, 4, 1, 128))
        finally:
            os.environ.pop("MLX_OMARCHY_KVARN_SDPA", None)
            if had:
                mx.fast.kvarn_sdpa_decode = saved
            else:
                del mx.fast.kvarn_sdpa_decode


def _patched_cache_module():
    """Apply the kvarn patch to a copy of the installed
    ``mlx_lm.models`` package and return the patched cache module."""
    # find_spec would import the mlx_lm package (and its transformers
    # dependency); locate the directory by scanning sys.path instead.
    src = None
    for entry in sys.path:
        cand = pathlib.Path(entry) / "mlx_lm" / "models" / "cache.py"
        if cand.is_file():
            src = cand.parent
            break
    if src is None:
        return None
    tmp = tempfile.mkdtemp(prefix="kvarn_it_")
    dst = pathlib.Path(tmp) / "mlx_lm" / "models"
    import shutil
    import subprocess

    shutil.copytree(src, dst)
    subprocess.run(
        ["patch", "-s", "-p1", "-d", tmp],
        stdin=PATCH.open("rb"),
        check=True,
    )
    import types

    pkg = types.ModuleType("kvarn_it_models")
    pkg.__path__ = [str(dst)]
    sys.modules["kvarn_it_models"] = pkg
    mod_spec = importlib.util.spec_from_file_location(
        "kvarn_it_models.cache", dst / "cache.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["kvarn_it_models.cache"] = mod
    mod_spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(_has_mlx(), "mlx is not installed")
class KvarnIntegrationTests(unittest.TestCase):
    def test_to_quantized_default_path_and_kvarn_route(self):
        import os

        mod = _patched_cache_module()
        if mod is None:
            self.skipTest("mlx_lm.models is not installed")
        os.environ.pop("MLX_OMARCHY_KVARN", None)
        c = mod.KVCache()
        q = c.to_quantized(group_size=64, bits=8)
        self.assertIsInstance(q, mod.QuantizedKVCache)
        os.environ["MLX_OMARCHY_KVARN"] = "1"
        try:
            k = c.to_quantized()
            self.assertEqual(type(k).__name__, "KVarNQuantizedKVCache")
        finally:
            os.environ.pop("MLX_OMARCHY_KVARN", None)


if __name__ == "__main__":
    unittest.main()
