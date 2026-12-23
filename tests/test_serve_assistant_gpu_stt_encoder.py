# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fewer-dispatch Conformer encoder: equivalence against the reference.

The reference Conformer spends a submit turnaround per eager primitive;
``gpu_stt_encoder.fast_conformer_encode`` produces the same output with
fused q/k/v, a gather-based rel_shift, BatchNorm folded into the
depthwise conv, and the 0.5 feed-forward scales folded into the second
linears. Tests build a real tiny Conformer with fixed-seed weights and
compare both paths.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "serve"))

HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_MLX_AUDIO = importlib.util.find_spec("mlx_audio") is not None


def _load_module():
    from mlx_omarchy_assistant import gpu_stt_encoder

    return gpu_stt_encoder


@unittest.skipUnless(HAS_MLX and HAS_MLX_AUDIO, "mlx and mlx_audio required")
class FastConformerEncodeEqualityTest(unittest.TestCase):
    """fast_conformer_encode must match encoder(mel) within fold rounding."""

    @classmethod
    def setUpClass(cls):
        cls.enc = _load_module()
        from mlx_audio.stt.models.parakeet.conformer import (
            Conformer,
            ConformerArgs,
        )

        cls.Conformer = Conformer
        cls.args = ConformerArgs(
            feat_in=80,
            n_layers=2,
            d_model=32,
            n_heads=4,
            ff_expansion_factor=4,
            subsampling_factor=8,
            self_attention_model="rel_pos",
            subsampling="dw_striding",
            conv_kernel_size=9,
            subsampling_conv_channels=16,
            pos_emb_max_len=5000,
            xscaling=True,
        )
        cls.args_no_bias = ConformerArgs(
            feat_in=80,
            n_layers=2,
            d_model=32,
            n_heads=4,
            ff_expansion_factor=4,
            subsampling_factor=8,
            self_attention_model="rel_pos",
            subsampling="dw_striding",
            conv_kernel_size=9,
            subsampling_conv_channels=16,
            pos_emb_max_len=5000,
            xscaling=True,
            use_bias=False,
        )

    def _encoder(self, seed, args=None):
        import mlx.core as mx
        import mlx.nn as nn

        encoder = self.Conformer(args or self.args)
        mx.random.seed(seed)
        new_flat = []
        for path, tensor in nn.utils.tree_flatten(encoder.parameters()):
            mx.random.seed(sum(ord(c) for c in path) + tensor.size + seed)
            if "running_var" in path:
                # BatchNorm variance must stay positive or eval mode NaNs.
                new_flat.append((path, mx.abs(mx.random.uniform(
                    low=-0.08, high=0.08, shape=tensor.shape,
                    dtype=tensor.dtype)) + 0.5))
            else:
                new_flat.append((path, mx.random.uniform(
                    low=-0.08, high=0.08, shape=tensor.shape,
                    dtype=tensor.dtype)))
        encoder.update(nn.utils.tree_unflatten(new_flat))
        encoder.eval()
        return encoder

    def _mel(self, frames, seed):
        import mlx.core as mx

        mx.random.seed(seed)
        return mx.random.uniform(
            low=-1.0, high=1.0, shape=(1, frames, 80), dtype=mx.float32
        )

    def test_supports_real_conformer(self):
        model = type("M", (), {"encoder": self._encoder(7)})()
        self.assertTrue(self.enc.supports(model))
        self.assertFalse(self.enc.supports(type("X", (), {})()))

    def test_output_matches_reference(self):
        import mlx.core as mx

        encoder = self._encoder(7)
        mel = self._mel(400, 11)

        ref_out, ref_lengths = encoder(mel)
        mx.eval(ref_out, ref_lengths)
        fast_out, fast_lengths = self.enc.fast_conformer_encode(encoder, mel)
        mx.eval(fast_out, fast_lengths)

        self.assertEqual(ref_out.shape, fast_out.shape)
        self.assertEqual(ref_out.dtype, fast_out.dtype)
        self.assertTrue(mx.array_equal(ref_lengths, fast_lengths))
        self.assertTrue(
            mx.allclose(ref_out, fast_out, rtol=1e-4, atol=1e-5),
            f"max |diff| = {float(mx.abs(ref_out - fast_out).max())}",
        )

    def test_output_matches_reference_other_shapes(self):
        import mlx.core as mx

        encoder = self._encoder(13)
        for frames in (120, 321):
            mel = self._mel(frames, frames)
            ref_out, _ = encoder(mel)
            fast_out, _ = self.enc.fast_conformer_encode(encoder, mel)
            mx.eval(ref_out, fast_out)
            self.assertTrue(
                mx.allclose(ref_out, fast_out, rtol=1e-4, atol=1e-5),
                f"frames={frames} max |diff| = "
                f"{float(mx.abs(ref_out - fast_out).max())}",
            )

    def test_output_matches_reference_no_bias(self):
        """use_bias=False (parakeet-tdt-0.6b-v3's config) must also match."""
        import mlx.core as mx

        encoder = self._encoder(17, args=self.args_no_bias)
        mel = self._mel(300, 19)

        ref_out, _ = encoder(mel)
        fast_out, _ = self.enc.fast_conformer_encode(encoder, mel)
        mx.eval(ref_out, fast_out)
        self.assertTrue(
            mx.allclose(ref_out, fast_out, rtol=1e-4, atol=1e-5),
            f"max |diff| = {float(mx.abs(ref_out - fast_out).max())}",
        )

    def test_ref_encode_still_works_after_prep(self):
        """Prepping the fast path must not disturb the reference module."""
        import mlx.core as mx

        encoder = self._encoder(7)
        mel = self._mel(200, 5)
        ref1, _ = encoder(mel)
        mx.eval(ref1)
        self.enc.fast_conformer_encode(encoder, mel)
        ref2, _ = encoder(mel)
        mx.eval(ref2)
        self.assertTrue(mx.array_equal(ref1, ref2))

    def test_compute_dtype_fp16_matches_reference(self):
        """The worker's fp16 opt-in: close to reference, constants are fp16.

        On the production checkpoint the fp16 chains measured
        max |diff| = 0.0046 vs the fp32 reference and token-equal decode
        over 40 clips; this pins the contract on the tiny model.
        """
        import mlx.core as mx

        encoder = self._encoder(7)
        mel = self._mel(300, 11)

        ref_out, _ = encoder(mel)
        fast_out, _ = self.enc.fast_conformer_encode(
            encoder, mel, compute_dtype=mx.float16
        )
        mx.eval(ref_out, fast_out)

        self.assertEqual(ref_out.shape, fast_out.shape)
        prep = encoder._w70_fast_v2[mx.float16]
        self.assertEqual(prep["layers"][0]["ff1_w1"].dtype, mx.float16)
        self.assertTrue(
            mx.allclose(ref_out, fast_out, rtol=1e-1, atol=1e-2),
            f"max |diff| = {float(mx.abs(ref_out - fast_out).max())}",
        )


@unittest.skipUnless(HAS_MLX and HAS_MLX_AUDIO, "mlx and mlx_audio required")
class FastEncoderFallbackTest(unittest.TestCase):
    """The worker swap falls back to the reference encoder per call."""

    def _worker(self):
        from mlx_omarchy_assistant import gpu_stt_worker

        return gpu_stt_worker

    def _encoder_module(self):
        from mlx_omarchy_assistant import gpu_stt_encoder

        return gpu_stt_encoder

    def test_failing_fast_call_uses_reference(self):
        import io
        import os
        from contextlib import redirect_stderr
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        calls = []

        def reference(mel, lengths=None):
            calls.append("ref")
            return "reference-out"

        model = type("M", (), {})()
        model.encoder = reference
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "1"}), \
             mock.patch.object(enc_mod, "supports", return_value=True), \
             mock.patch.object(enc_mod, "fast_conformer_encode",
                               side_effect=RuntimeError("boom")) as fast:
            worker._install_fast_encoder(model)
            err = io.StringIO()
            with redirect_stderr(err):
                out = model.encoder("mel")
        self.assertEqual(out, "reference-out")
        self.assertEqual(calls, ["ref"])
        fast.assert_called_once()
        self.assertIn("fell back", err.getvalue())

    def test_fallback_does_not_pass_compute_dtype(self):
        """The reference encoder takes no compute_dtype: it must be popped
        before the fallback call."""
        import io
        import os
        from contextlib import redirect_stderr
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()

        def reference(mel, lengths=None):
            return "reference-out"

        model = type("M", (), {})()
        model.encoder = reference
        seen = {}

        def fast(*a, **k):
            seen.update(k)
            raise RuntimeError("boom")

        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "1"}), \
             mock.patch.object(enc_mod, "supports", return_value=True), \
             mock.patch.object(enc_mod, "fast_conformer_encode",
                               side_effect=fast):
            worker._install_fast_encoder(model)
            err = io.StringIO()
            with redirect_stderr(err):
                out = model.encoder("mel")
        self.assertEqual(out, "reference-out")
        import mlx.core as mx
        self.assertIs(seen["compute_dtype"], mx.float16)

    def test_auto_mode_gates_long_inputs_to_reference(self):
        import os
        import types
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        calls = []

        def reference(mel, lengths=None):
            calls.append("ref")
            return "reference-out"

        model = type("M", (), {})()
        model.encoder = reference
        env = {k: v for k, v in os.environ.items()
               if k != "MLX_OMARCHY_GPU_STT_FAST_ENCODER"}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(enc_mod, "supports", return_value=True), \
             mock.patch.object(enc_mod, "fast_conformer_encode",
                               side_effect=lambda e, *a, **k: calls.append("fast")
                               or "fast-out") as fast:
            worker._install_fast_encoder(model)
            long_mel = types.SimpleNamespace(
                shape=(1, enc_mod.AUTO_MAX_MEL_FRAMES + 1, 128))
            short_mel = types.SimpleNamespace(
                shape=(1, enc_mod.AUTO_MAX_MEL_FRAMES - 100, 128))
            self.assertEqual(model.encoder(long_mel), "reference-out")
            self.assertEqual(model.encoder(short_mel), "fast-out")
        self.assertEqual(calls, ["ref", "fast"])
        fast.assert_called_once()

    def test_on_mode_ignores_the_length_gate(self):
        import os
        import types
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        calls = []

        def reference(mel, lengths=None):
            calls.append("ref")
            return "reference-out"

        model = type("M", (), {})()
        model.encoder = reference
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "on"}), \
             mock.patch.object(enc_mod, "supports", return_value=True), \
             mock.patch.object(enc_mod, "fast_conformer_encode",
                               side_effect=lambda e, *a, **k: calls.append("fast")
                               or "fast-out") as fast:
            worker._install_fast_encoder(model)
            long_mel = types.SimpleNamespace(
                shape=(1, enc_mod.AUTO_MAX_MEL_FRAMES + 1, 128))
            self.assertEqual(model.encoder(long_mel), "fast-out")
        self.assertEqual(calls, ["fast"])
        fast.assert_called_once()

    def test_off_mode_leaves_reference(self):
        import os
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        model = type("M", (), {})()
        sentinel = object()
        model.encoder = sentinel
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "off"}), \
             mock.patch.object(enc_mod, "supports", return_value=True):
            worker._install_fast_encoder(model)
        self.assertIs(model.encoder, sentinel)

    def test_unrecognized_mode_leaves_reference(self):
        import os
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        model = type("M", (), {})()
        sentinel = object()
        model.encoder = sentinel
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "sometimes"}), \
             mock.patch.object(enc_mod, "supports", return_value=True):
            worker._install_fast_encoder(model)
        self.assertIs(model.encoder, sentinel)

    def test_default_off_leaves_reference(self):
        import os
        from unittest import mock

        worker = self._worker()
        model = type("M", (), {})()
        sentinel = object()
        model.encoder = sentinel
        env = {k: v for k, v in os.environ.items()
               if k != "MLX_OMARCHY_GPU_STT_FAST_ENCODER"}
        with mock.patch.dict(os.environ, env, clear=True):
            worker._install_fast_encoder(model)
        self.assertIs(model.encoder, sentinel)

    def test_unsupported_model_leaves_reference(self):
        import os
        from unittest import mock

        worker = self._worker()
        enc_mod = self._encoder_module()
        model = type("M", (), {})()
        sentinel = object()
        model.encoder = sentinel
        with mock.patch.dict(os.environ, {"MLX_OMARCHY_GPU_STT_FAST_ENCODER": "1"}), \
             mock.patch.object(enc_mod, "supports", return_value=False):
            worker._install_fast_encoder(model)
        self.assertIs(model.encoder, sentinel)


class RelShiftIndexTest(unittest.TestCase):
    """The gather index matches the pad/reshape rel_shift. No mlx."""

    def test_index_matches_pad_chain(self):
        import numpy as np

        def pad_chain(bd, k_len):
            batch, heads, t_q, pos_len = bd.shape
            padded = np.pad(bd, [(0, 0), (0, 0), (0, 0), (1, 0)])
            shifted = padded.reshape(batch, heads, pos_len + 1, t_q)[:, :, 1:]
            return shifted.reshape(batch, heads, t_q, pos_len)[:, :, :, :k_len]

        rng = np.random.default_rng(0)
        for t_q in (1, 2, 8, 17):
            pos_len = 2 * t_q - 1
            bd = rng.normal(size=(2, 3, t_q, pos_len))
            t = np.arange(t_q)
            idx = t.reshape(1, t_q) - t.reshape(t_q, 1) + (t_q - 1)
            got = np.take_along_axis(bd, idx.reshape(1, 1, t_q, t_q), axis=-1)
            self.assertTrue(np.allclose(got, pad_chain(bd, t_q)))


if __name__ == "__main__":
    unittest.main()
