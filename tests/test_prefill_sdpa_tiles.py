# SPDX-License-Identifier: MIT
"""Chunked prefill attention: parity, routing, tile-cache, patch contract.

omarchy_prefill_sdpa recomputes mx.fast.scaled_dot_product_attention's
dense contract over query x key tiles with an online softmax, so the
peak score buffer is a bounded tile instead of B*H*L*S. These tests pin
numeric parity against a composed f32 reference (and the fused primitive
itself), the sdpa_prefill routing gates, tile-pick precedence
(env > measured cache > heuristic), and the base.py patch's anchors.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import omarchy_prefill_sdpa as ops  # noqa: E402

HAS_MLX = importlib.util.find_spec("mlx") is not None

if HAS_MLX:
    import mlx.core as mx


PATCH_SERIES = ("patches", "patches/mlx-lm-0.32")


def _prefill_patch(series):
    return ROOT / series / "mlx-lm-prefill-sdpa-tiles.patch"


def _load_prefill_route(series):
    # The first hunk adds the complete helper, which can be exercised
    # without installing mlx-lm and all of its model dependencies.
    patch = _prefill_patch(series)
    helper_hunk = patch.read_text().split("\n@@ ", 2)[1]
    source = "\n".join(line[1:] for line in helper_hunk.splitlines() if line.startswith("+"))
    namespace = {"os": os}
    exec(compile(source, str(patch), "exec"), namespace)
    return namespace["_prefill_sdpa_route"]


class _EnvPatch(unittest.TestCase):
    def setUp(self):
        self._saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved)


class TileHelpersTests(_EnvPatch):
    def test_bucket_next_pow2_floor_256(self):
        self.assertEqual(ops._bucket(1), 256)
        self.assertEqual(ops._bucket(256), 256)
        self.assertEqual(ops._bucket(300), 512)
        self.assertEqual(ops._bucket(33000), 65536)

    def test_env_int(self):
        os.environ["X_T"] = "512"
        self.assertEqual(ops._env_int("X_T"), 512)
        for bad in ("0", "-4", "abc", ""):
            os.environ["X_T"] = bad
            self.assertIsNone(ops._env_int("X_T"))
        os.environ.pop("X_T")
        self.assertIsNone(ops._env_int("X_T"))

    def test_load_tile_cache_memo_follows_rewrite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "tiles.json"
            os.environ["MLX_OMARCHY_PREFILL_TILE_CACHE"] = str(path)
            # Missing file resolves to {} on every call.
            self.assertEqual(ops.load_tile_cache(), {})
            self.assertEqual(ops.load_tile_cache(), {})
            path.write_text(json.dumps({"k1": {"best": [1, 2]}}))
            self.assertEqual(ops.load_tile_cache()["k1"]["best"], [1, 2])
            # A rewrite bumps (mtime, size) and the next read is fresh.
            path.write_text(json.dumps({"k2": {"best": [333, 444]}}))
            got = ops.load_tile_cache()
            self.assertNotIn("k1", got)
            self.assertEqual(got["k2"]["best"], [333, 444])
            # Unparsable content still resolves to {}.
            path.write_text("{not json")
            self.assertEqual(ops.load_tile_cache(), {})
            path.unlink()
            self.assertEqual(ops.load_tile_cache(), {})

    def test_record_tile_failed_write_does_not_poison_memo(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "tiles.json"
            os.environ["MLX_OMARCHY_PREFILL_TILE_CACHE"] = str(path)
            path.write_text(json.dumps({"k1": {"entries": {"1x1": 5.0},
                                               "best": [1, 1]}}))
            before = ops.load_tile_cache()
            # A failed write must leave the memo matching disk: the unsaved
            # mutation must not be visible to later loads.
            with mock.patch.object(pathlib.Path, "write_text",
                                   side_effect=OSError("disk full")):
                best = ops.record_tile("k2", 4, 8, 1.5)
            self.assertEqual(best, [4, 8])  # computed result still returned
            after = ops.load_tile_cache()
            self.assertEqual(after, before)
            self.assertNotIn("k2", after)

    def test_record_tile_success_refreshes_memo(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "tiles.json"
            os.environ["MLX_OMARCHY_PREFILL_TILE_CACHE"] = str(path)
            self.assertEqual(ops.record_tile("k", 4, 8, 1.5), [4, 8])
            # Even if the file's stamp is forced back (coarse tick, same
            # size), the refreshed memo serves the written state.
            self.assertEqual(ops.load_tile_cache()["k"]["best"], [4, 8])

    def test_device_label_caches_only_success(self):
        saved = ops._DEVICE_LABEL
        try:
            ops._DEVICE_LABEL = None
            with mock.patch.object(ops, "_require_mlx",
                                   side_effect=RuntimeError("no driver")):
                self.assertEqual(ops._device_label(), "unknown")
            self.assertIsNone(ops._DEVICE_LABEL)
            mx_stub = SimpleNamespace(
                device_info=lambda: {"device_name": "Test GPU"})
            with mock.patch.object(ops, "_require_mlx",
                                   return_value=mx_stub) as req:
                self.assertEqual(ops._device_label(), "Test_GPU")
                self.assertEqual(ops._device_label(), "Test_GPU")
                req.assert_called_once()
        finally:
            ops._DEVICE_LABEL = saved

    def test_heuristic_tiles_bounded_and_capped(self):
        q_tile, kv_tile = ops.heuristic_tiles(1, 16, 8192, 8192)
        self.assertLessEqual(
            ops.estimate_tile_bytes(1, 16, q_tile, kv_tile),
            ops.TILE_TARGET_BYTES)
        self.assertGreaterEqual(q_tile, 64)
        # tiles never exceed the problem
        q_tile, kv_tile = ops.heuristic_tiles(1, 16, 300, 300)
        self.assertEqual((q_tile, kv_tile), (300, 300))
        # many heads squeeze kv_tile first, never below 512
        q_tile, kv_tile = ops.heuristic_tiles(1, 64, 32768, 32768)
        self.assertGreaterEqual(kv_tile, 512)

    def test_tile_key_buckets(self):
        a = ops.tile_key("M3", "bfloat16", 1, 16, 128, 4096, 4096)
        b = ops.tile_key("M3", "bfloat16", 1, 16, 128, 4000, 4096)
        self.assertEqual(a, b)  # same pow2 bucket
        c = ops.tile_key("M3", "bfloat16", 1, 16, 128, 8193, 4096)
        self.assertNotEqual(a, c)

    def test_resolve_tiles_precedence(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            os.environ["MLX_OMARCHY_PREFILL_TILE_CACHE"] = str(
                pathlib.Path(td) / "tiles.json")
            # heuristic first
            expected = ops.heuristic_tiles(1, 16, 8192, 8192)
            self.assertEqual(
                ops.resolve_tiles(1, 16, 128, 8192, 8192, "bf16",
                                  device="testdev"), expected)
            # measured cache beats heuristic
            key = ops.tile_key("testdev", "bf16", 1, 16, 128, 8192, 8192)
            ops.record_tile(key, 512, 2048, 9.0)
            ops.record_tile(key, 256, 1024, 4.0)
            self.assertEqual(
                ops.resolve_tiles(1, 16, 128, 8192, 8192, "bf16",
                                  device="testdev"), (256, 1024))
            self.assertTrue(json.loads(
                (pathlib.Path(td) / "tiles.json").read_text())[
                    key]["best"] == [256, 1024])
            # env override beats everything (capped to the problem)
            os.environ["MLX_OMARCHY_PREFILL_QTILE"] = "128"
            os.environ["MLX_OMARCHY_PREFILL_KVTILE"] = "99999"
            self.assertEqual(
                ops.resolve_tiles(1, 16, 128, 8192, 8192, "bf16",
                                  device="testdev"), (128, 8192))
            # one-sided env falls through to cache
            os.environ.pop("MLX_OMARCHY_PREFILL_KVTILE")
            self.assertEqual(
                ops.resolve_tiles(1, 16, 128, 8192, 8192, "bf16",
                                  device="testdev"), (256, 1024))


def _ref_sdpa(q, k, v, scale, causal=True, mask=None, sinks=None):
    """Composed f32 reference for chunked_attention's contract."""
    B, Hq, L, D = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    G = Hq // Hkv
    qf, kf, vf = (x.astype(mx.float32) for x in (q, k, v))
    if G > 1:
        qf = qf.reshape(B, Hkv, G, L, D)
        kt = kf.swapaxes(-1, -2)[:, :, None]
        vf = mx.broadcast_to(vf[:, :, None], (B, Hkv, G, S, v.shape[-1]))
    else:
        kt = kf.swapaxes(-1, -2)
    s = (qf @ kt) * scale
    if causal:
        i = mx.arange(L)[:, None]
        j = mx.arange(S)[None, :]
        s = s + mx.where(j <= (S - L) + i, 0.0, -float("inf"))
    elif mask is not None:
        m = mask
        if m.dtype == mx.bool_:
            m = mx.where(m, 0.0, -float("inf"))
        if G > 1 and m.ndim == 4:
            m_head = m.shape[1]
            m = m[:, :, None] if m_head in (1, Hkv) else \
                m.reshape(m.shape[0], Hkv, G, L, S)
        s = s + m.astype(mx.float32)
    if sinks is not None:
        sk = sinks.astype(mx.float32)
        sk = sk.reshape(B, Hkv, G, L, 1) if G > 1 else sk[..., None]
        s = mx.concatenate([s, sk], axis=-1)
        zv = mx.zeros(vf.shape[:-2] + (1, vf.shape[-1]), mx.float32)
        vf = mx.concatenate([vf, zv], axis=-2)
    p = mx.softmax(s, axis=-1, precise=True)
    out = p @ vf
    if G > 1:
        out = out.reshape(B, Hq, L, v.shape[-1])
    return out.astype(q.dtype)


@unittest.skipUnless(HAS_MLX, "requires mlx")
class ChunkedAttentionParityTests(_EnvPatch):
    def _close(self, out, ref, tol=2e-4):
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, ref.dtype)
        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))
        self.assertLess(float(diff), tol)

    def test_causal_matches_reference_multi_tile(self):
        mx.random.seed(3)
        q = mx.random.normal((1, 4, 96, 32), mx.float32)
        k = mx.random.normal((1, 4, 96, 32), mx.float32)
        v = mx.random.normal((1, 4, 96, 32), mx.float32)
        ref = _ref_sdpa(q, k, v, 32**-0.5)
        # tiny tiles exercise the online-softmax merge across many tiles
        out = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal",
                                    q_tile=17, kv_tile=13)
        self._close(out, ref)
        out = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal",
                                    q_tile=96, kv_tile=96)
        self._close(out, ref)

    def test_float16_long_prompt_does_not_lose_attention_rows(self):
        # A raw dot product is 128 * 23**2 = 67,712, above fp16's
        # 65,504 maximum, but its scaled value and attention are finite.
        q = mx.full((1, 2, 256, 128), 23, mx.float16)
        k = mx.full(q.shape, 23, mx.float16)
        v = mx.full(q.shape, 0.75, mx.float16)
        scale = 128**-0.5
        out = ops.chunked_attention(q, k, v, scale, mask="causal", q_tile=64, kv_tile=32)
        self._close(out, _ref_sdpa(q, k, v, scale), tol=1e-3)

    def test_gqa_and_sinks_match_reference(self):
        mx.random.seed(4)
        q = mx.random.normal((1, 8, 64, 32), mx.float32)
        k = mx.random.normal((1, 2, 64, 32), mx.float32)
        v = mx.random.normal((1, 2, 64, 32), mx.float32)
        sinks = mx.random.normal((1, 8, 64), mx.float32)
        ref = _ref_sdpa(q, k, v, 32**-0.5, sinks=sinks)
        out = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal",
                                    sinks=sinks, q_tile=24, kv_tile=40)
        self._close(out, ref, tol=4e-4)

    def test_continuation_prefill_kv_offset(self):
        """L < S with a causal mask: row i sees keys <= (S-L) + i."""
        mx.random.seed(5)
        q = mx.random.normal((1, 2, 10, 32), mx.float32)
        k = mx.random.normal((1, 2, 50, 32), mx.float32)
        v = mx.random.normal((1, 2, 50, 32), mx.float32)
        ref = _ref_sdpa(q, k, v, 32**-0.5)
        out = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal",
                                    q_tile=4, kv_tile=7)
        self._close(out, ref, tol=1e-4)

    def test_additive_and_bool_array_masks(self):
        mx.random.seed(6)
        q = mx.random.normal((1, 2, 32, 16), mx.float32)
        k = mx.random.normal((1, 2, 32, 16), mx.float32)
        v = mx.random.normal((1, 2, 32, 16), mx.float32)
        bias = mx.random.normal((1, 1, 32, 32), mx.float32) * 0.5
        keep = mx.random.uniform(0, 1, (1, 1, 32, 32)) > 0.3
        keep[:, :, mx.arange(32), mx.arange(32)] = True  # no all-masked rows
        for m in (bias, keep):
            ref = _ref_sdpa(q, k, v, 16**-0.5, causal=False, mask=m)
            out = ops.chunked_attention(q, k, v, 16**-0.5, mask=m,
                                        q_tile=12, kv_tile=11)
            self._close(out, ref, tol=1e-4)

    def test_gqa_batch_shared_per_query_head_mask(self):
        mx.random.seed(7)
        q = mx.random.normal((2, 4, 12, 32), mx.float32)
        k = mx.random.normal((2, 2, 16, 32), mx.float32)
        v = mx.random.normal((2, 2, 16, 32), mx.float32)
        mask = mx.random.normal((1, 4, 12, 16), mx.float32)
        scale = 32**-0.5
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"
        with mock.patch.object(ops, "resolve_tiles", return_value=(5, 7)):
            out = ops.sdpa_prefill(q, k, v, scale, mask=mask, min_bytes=1)
        self.assertIsNotNone(out)
        self._close(out, _ref_sdpa(q, k, v, scale, causal=False, mask=mask), tol=1e-4)

    def test_empty_mask_rows_are_zero_but_invalid_visible_scores_are_not_hidden(self):
        q = mx.array([[[[1.0], [float("inf")]]]])
        k = mx.ones((1, 1, 2, 1))
        mask = mx.array([[False, False], [True, True]])
        out = ops.chunked_attention(q, k, k, 1.0, mask=mask, q_tile=1, kv_tile=1)
        self.assertEqual(out[0, 0, 0, 0].item(), 0.0)
        self.assertTrue(mx.isnan(out[0, 0, 1, 0]).item())

    def test_matches_fused_primitive(self):
        mx.random.seed(7)
        q = mx.random.normal((1, 4, 64, 32), mx.float32)
        k = mx.random.normal((1, 4, 64, 32), mx.float32)
        v = mx.random.normal((1, 4, 64, 32), mx.float32)
        ref = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=32**-0.5, mask="causal")
        out = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal",
                                    q_tile=16, kv_tile=16)
        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))
        self.assertLess(float(diff), 5e-3)


@unittest.skipUnless(HAS_MLX, "requires mlx")
class SdpaPrefillRouteTests(_EnvPatch):
    def setUp(self):
        super().setUp()
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"

    def _mk(self, l=64, s=64, hq=4, hkv=4, dtype=None):
        dtype = dtype or mx.bfloat16
        mx.random.seed(8)
        return (mx.random.normal((1, hq, l, 32), dtype),
                mx.random.normal((1, hkv, s, 32), dtype),
                mx.random.normal((1, hkv, s, 32), dtype))

    def test_under_budget_and_decode_rows_keep_upstream(self):
        q, k, v = self._mk()
        self.assertIsNone(ops.sdpa_prefill(q, k, v, 32**-0.5,
                                           mask="causal"))  # under budget
        q1 = mx.random.normal((1, 4, 1, 32), mx.bfloat16)
        self.assertIsNone(ops.sdpa_prefill(q1, k, v, 32**-0.5, mask=None,
                                           min_bytes=1))
        q, k, v = self._mk(hkv=3)
        self.assertIsNone(ops.sdpa_prefill(q, k, v, 32**-0.5, mask="causal",
                                           min_bytes=1))  # Hq % Hkv != 0

    def test_over_budget_routes_and_matches_chunked(self):
        q, k, v = self._mk()
        out = ops.sdpa_prefill(q, k, v, 32**-0.5, mask="causal", min_bytes=1)
        self.assertIsNotNone(out)
        ref = ops.chunked_attention(q, k, v, 32**-0.5, mask="causal")
        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))
        self.assertEqual(float(diff), 0.0)

    def test_env_kill_switch_and_bad_mask_fallback(self):
        q, k, v = self._mk()
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "0"
        self.assertIsNone(ops.sdpa_prefill(q, k, v, 32**-0.5, mask="causal",
                                           min_bytes=1))
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"
        bad = mx.random.normal((1, 1, 16, 16), mx.float32)  # wrong shape
        self.assertIsNone(ops.sdpa_prefill(q, k, v, 32**-0.5, mask=bad,
                                           min_bytes=1))


@unittest.skipUnless(HAS_MLX, "requires mlx")
class CompiledTrainingTests(_EnvPatch):
    def test_enabled_tiling_does_not_enter_compiled_cacheless_training(self):
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"
        mx.random.seed(9)
        q = mx.random.normal((1, 2, 16, 32), mx.float32)
        k = mx.random.normal(q.shape, mx.float32)
        v = mx.random.normal(q.shape, mx.float32)
        scale = 32**-0.5

        def upstream_loss(queries):
            return mx.fast.scaled_dot_product_attention(
                queries, k, v, scale=scale, mask="causal").sum()

        # Force a small shape above the route's byte threshold if the helper
        # accidentally enters the eager path under mx.compile.
        def eager_route(queries, keys, values, scale, mask=None, sinks=None):
            return ops.sdpa_prefill(queries, keys, values, scale, mask=mask,
                                    sinks=sinks, min_bytes=1)

        def compiled_gradient(route):
            def training_loss(queries):
                out = route(queries, k, v, "causal", None, scale, cache=None)
                return upstream_loss(queries) if out is None else out.sum()

            return mx.compile(mx.grad(training_loss))(q)

        ref = mx.grad(upstream_loss)(q)
        module = SimpleNamespace(sdpa_prefill=eager_route)
        with mock.patch.dict(sys.modules, {"mlx_lm.omarchy_prefill_sdpa": module}):
            for series in PATCH_SERIES:
                with self.subTest(series=series):
                    grad = compiled_gradient(_load_prefill_route(series))
                    self.assertTrue(mx.allclose(grad, ref, atol=1e-5, rtol=1e-5).item())


class CausalShapeTests(_EnvPatch):
    def test_short_kv_causal_falls_back_before_tiling(self):
        os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"
        q = SimpleNamespace(shape=(1, 4, 64, 32), dtype="float16")
        k = SimpleNamespace(shape=(1, 4, 8, 32), dtype="float16")
        v = SimpleNamespace(shape=k.shape, dtype=k.dtype)
        with (
            mock.patch.object(ops, "_require_mlx"),
            mock.patch.object(ops, "resolve_tiles", return_value=(16, 8)) as tiles,
            mock.patch.object(ops, "chunked_attention") as chunked,
        ):
            self.assertIsNone(ops.sdpa_prefill(q, k, v, 1, mask="causal", min_bytes=1))
            tiles.assert_not_called()
            chunked.assert_not_called()
            # The same shape is valid with full attention.
            self.assertIs(ops.sdpa_prefill(q, k, v, 1, min_bytes=1), chunked.return_value)

    def test_direct_chunked_causal_rejects_short_kv(self):
        q = SimpleNamespace(shape=(1, 4, 64, 32))
        k = SimpleNamespace(shape=(1, 4, 8, 32))
        with (
            mock.patch.object(ops, "_require_mlx"),
            self.assertRaisesRegex(ValueError, "at least as many keys as queries"),
        ):
            ops.chunked_attention(q, k, k, 1, mask="causal", q_tile=16, kv_tile=8)


class PatchContractTests(_EnvPatch):
    def test_cacheless_and_default_serving_skip_eager_attention(self):
        for series in PATCH_SERIES:
            route = _load_prefill_route(series)
            eager = mock.Mock()
            module = SimpleNamespace(sdpa_prefill=eager)
            args = (object(), object(), object(), "causal", None, 1.0)
            with mock.patch.dict(sys.modules, {"mlx_lm.omarchy_prefill_sdpa": module}):
                os.environ.pop("MLX_OMARCHY_PREFILL_CHUNK", None)
                self.assertIsNone(route(*args, cache=object()))
                os.environ["MLX_OMARCHY_PREFILL_CHUNK"] = "1"
                self.assertIsNone(route(*args, cache=None))
                eager.assert_not_called()
                self.assertIs(route(*args, cache=object()), eager.return_value)

    def test_patch_anchors_and_apply_registration(self):
        for series in PATCH_SERIES:
            patch = _prefill_patch(series).read_text()
            # models/base.py imports the helper installed at the package root.
            self.assertIn("from mlx_lm.omarchy_prefill_sdpa import sdpa_prefill", patch)
            # hunk 2 lands before the upstream single-call fallback
            self.assertIn(
                "out = _prefill_sdpa_route(queries, keys, values, mask, sinks, scale, cache)",
                patch)
            helper = patch.index("def _prefill_sdpa_route")
            call = patch.index("out = _prefill_sdpa_route(")
            fused = patch.index("mx.fast.scaled_dot_product_attention(")
            self.assertLess(helper, call)
            self.assertLess(call, fused)
        # 0.32 hunk anchors on the post-sealkv hook
        patch32 = (ROOT / "patches" / "mlx-lm-0.32"
                   / "mlx-lm-prefill-sdpa-tiles.patch").read_text()
        self.assertIn("out = fused(queries, keys, values, scale, mask, sinks)",
                      patch32)
        # Keep both main's two-segment SealKV repair and the tiled route.
        script = (ROOT / "scripts" / "apply-mlx-lm-patches.sh").read_text()
        list_pos = script.index("  mlx-lm-prefill-sdpa-tiles.patch\n")
        repair_pos = script.index("  mlx-lm-twoseg-sealkv.patch\n")
        self.assertGreater(list_pos, repair_pos)
        self.assertGreater(script.index("apply mlx-lm-prefill-sdpa-tiles.patch"),
                           script.index("apply mlx-lm-twoseg-sealkv.patch"))
        self.assertIn("omarchy_prefill_sdpa.py", script)


if __name__ == "__main__":
    unittest.main()
