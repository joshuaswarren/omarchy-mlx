# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Fast TDT greedy decode: exact-contract equality against the reference loop.

The reference greedy TDT loop syncs the GPU once per frame. The fast decoder
evaluates the joint network over the whole remaining tail per emitted token
and walks the argmax results on the host, so the token and timestamp output
must be identical. Tests build a real tiny ParakeetTDT with fixed-seed random
weights and compare both decoders exactly.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "serve"))

HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_MLX_AUDIO = importlib.util.find_spec("mlx_audio") is not None


def _load_tdt_module():
    from mlx_omarchy_assistant import gpu_stt_tdt

    return gpu_stt_tdt


@unittest.skipUnless(HAS_MLX and HAS_MLX_AUDIO, "mlx and mlx_audio required")
class FastTdtDecodeEqualityTest(unittest.TestCase):
    """fast_tdt_decode(model, mel) must equal ParakeetTDT.decode(mel)[0]."""

    @classmethod
    def setUpClass(cls):
        cls.tdt = _load_tdt_module()
        from mlx_audio.stt.models.parakeet.parakeet import (
            ParakeetTDT,
            ParakeetTDTArgs,
            TDTDecodingArgs,
        )
        from mlx_audio.stt.models.parakeet.conformer import ConformerArgs
        from mlx_audio.stt.models.parakeet.rnnt import (
            JointArgs,
            JointNetworkArgs,
            PredictArgs,
            PredictNetworkArgs,
        )
        from mlx_audio.stt.models.parakeet.audio import PreprocessArgs

        cls.ParakeetTDT = ParakeetTDT
        cls.tdt_args = ParakeetTDTArgs(
            preprocessor=PreprocessArgs(
                sample_rate=16_000,
                normalize="per_feature",
                window_size=0.025,
                window_stride=0.01,
                window="hann",
                features=80,
                n_fft=400,
                dither=0.0,
            ),
            encoder=ConformerArgs(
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
            ),
            decoder=PredictArgs(
                blank_as_pad=True,
                vocab_size=16,
                prednet=PredictNetworkArgs(
                    pred_hidden=32, pred_rnn_layers=2, rnn_hidden_size=None
                ),
            ),
            joint=JointArgs(
                num_classes=16,
                vocabulary=[chr(ord("a") + i) for i in range(16)],
                jointnet=JointNetworkArgs(
                    joint_hidden=32,
                    activation="relu",
                    encoder_hidden=32,
                    pred_hidden=32,
                ),
                num_extra_outputs=4,
            ),
            decoding=TDTDecodingArgs(
                model_type="tdt", durations=[0, 1, 2, 4], greedy=None
            ),
        )

    def _model(self, max_symbols=None, favor_duration_index=1, blank_bias=-1.0):
        import mlx.core as mx
        import mlx.nn as nn

        model = self.ParakeetTDT(self.tdt_args)
        mx.random.seed(7)
        # Deterministic in-place init: every weight gets a fixed value.
        flat = nn.utils.tree_flatten(model.parameters())
        new_flat = []
        for path, tensor in flat:
            mx.random.seed(sum(ord(c) for c in path) + tensor.size)
            if "running_var" in path:
                # BatchNorm variance must stay positive or eval mode NaNs.
                new_flat.append((path, mx.abs(mx.random.uniform(
                    low=-0.08, high=0.08, shape=tensor.shape,
                    dtype=tensor.dtype)) + 0.5))
            else:
                new_flat.append((path, mx.random.uniform(
                    low=-0.08, high=0.08, shape=tensor.shape,
                    dtype=tensor.dtype)))
        model.update(nn.utils.tree_unflatten(new_flat))
        # The joint's final linear drives both heads. Build its bias explicitly
        # (mlx slice assignment does not write through): tokens beat blank by a
        # small margin, and one duration index dominates so the walk always
        # advances - or, with index 0, the max_symbols cap advances it.
        final_linear = model.joint.joint_net[2]
        n_classes = final_linear.bias.shape[0]
        n_durations = n_classes - model.blank_id - 1
        values = [0.05] * model.blank_id + [blank_bias]
        values += [-1.0 if i != favor_duration_index else 50.0
                   for i in range(n_durations)]
        final_linear.bias = mx.array(values, dtype=final_linear.bias.dtype)
        model.max_symbols = max_symbols
        model.eval()
        return model

    def _mel(self, seconds, seed):
        import mlx.core as mx

        mx.random.seed(seed)
        return mx.random.uniform(
            low=-1.0, high=1.0, shape=(1, seconds * 100, 80), dtype=mx.float32
        )

    def _reference_tokens(self, model, mel):
        """(id, start, duration) per emitted token from the reference loop."""
        import mlx.core as mx

        batch_features, lengths = model.encoder(mel)
        mx.eval(batch_features, lengths)
        features = batch_features[0:1]
        max_length = int(lengths[0])
        vocabulary = model.vocabulary
        blank_id = model.blank_id
        durations = model.durations
        from mlx_audio.stt.models.parakeet import tokenizer

        subsampling = model.encoder_config.subsampling_factor
        sample_rate = model.preprocessor_config.sample_rate
        hop_length = model.preprocessor_config.hop_length

        hypothesis = []
        last_token = blank_id
        decoder_hidden = model._make_initial_decoder_state(1, features.dtype)
        time = 0
        new_symbols = 0
        while time < max_length:
            feature = features[:, time : time + 1]
            current_token = mx.array([[last_token]], dtype=mx.int32)
            pred_token, decision, hidden, cell = model._compiled_tdt_step(
                feature, current_token, decoder_hidden[0], decoder_hidden[1]
            )
            mx.eval(pred_token, decision, hidden, cell)
            pred_token_i = int(pred_token)
            decision_i = int(decision)
            duration_i = durations[decision_i]
            if pred_token_i != blank_id:
                last_token = pred_token_i
                decoder_hidden = (hidden, cell)
                if not tokenizer.is_special_token(last_token, vocabulary):
                    hypothesis.append((
                        pred_token_i,
                        time * subsampling / sample_rate * hop_length,
                        duration_i * subsampling / sample_rate * hop_length,
                    ))
            time += duration_i
            new_symbols += 1
            if duration_i != 0:
                new_symbols = 0
            elif model.max_symbols is not None and model.max_symbols <= new_symbols:
                time += 1
                new_symbols = 0
        return hypothesis

    def _check_equal(self, model, mel, windows=(32,)):
        reference = model.decode(mel)[0]
        # Independent walk of the reference loop: ids and visited positions.
        ref_walk = [t[0] for t in self._reference_tokens(model, mel)]
        # Full assembly-level comparison on both sides' results, timestamps
        # included: both token lists have passed through the same
        # tokens_to_sentences assembly, so like is compared with like.
        ref_tokens = [
            (t.id, round(t.start, 6), round(t.duration, 6))
            for s in reference.sentences
            for t in s.tokens
        ]
        for window in windows:
            fast = self.tdt.fast_tdt_decode(model, mel, window)
            fast_tokens = [
                (t.id, round(t.start, 6), round(t.duration, 6))
                for s in fast.sentences
                for t in s.tokens
            ]
            self.assertEqual([t[0] for t in fast_tokens], ref_walk)
            self.assertEqual(fast_tokens, ref_tokens)
            self.assertEqual(fast.text, reference.text)

    def test_equals_reference_loop(self):
        for seed in (11, 12, 13):
            model = self._model(blank_bias=0.05)
            mel = self._mel(seconds=2, seed=seed)
            self._check_equal(model, mel, windows=(1, 2, 8, 32))

    def test_equals_reference_loop_blank_heavy(self):
        """Blank-favored arms walk the skip path: after a blank with duration
        d the reference re-enters at time + d, so the tail must be indexed by
        absolute frame. Timestamps are asserted per token. Duration indices
        1, 2, 3 map to durations 1, 2, 4 in the test's durations list; every
        window size must produce identical output."""
        for blank_bias in (0.05, 0.3, 1.0):
            for favor in (1, 2, 3):
                model = self._model(blank_bias=blank_bias,
                                    favor_duration_index=favor)
                mel = self._mel(seconds=2, seed=21)
                self._check_equal(model, mel, windows=(1, 2, 8, 32))

    def test_equals_reference_loop_with_max_symbols(self):
        model = self._model(max_symbols=3, favor_duration_index=0)
        mel = self._mel(seconds=2, seed=14)
        self._check_equal(model, mel, windows=(1, 8, 32))

    def test_equals_reference_loop_with_max_symbols_blank_heavy(self):
        """Duration-0 blanks under the cap: the walk must stay in bounds and
        match the reference frame-for-frame at every window size."""
        for blank_bias in (0.3, 1.0):
            model = self._model(max_symbols=3, favor_duration_index=0,
                                blank_bias=blank_bias)
            mel = self._mel(seconds=2, seed=15)
            self._check_equal(model, mel, windows=(1, 8, 32))

    def test_supports_rejects_non_tdt_models(self):
        class NotTDT:
            pass

        self.assertFalse(self.tdt.supports(NotTDT()))


@unittest.skipUnless(HAS_MLX and HAS_MLX_AUDIO, "mlx and mlx_audio required")
class SparseTdtDecodeEqualityTest(FastTdtDecodeEqualityTest):
    """sparse_tdt_decode(model, mel) must equal ParakeetTDT.decode(mel)[0].

    Same fixtures and walk assertions as the fast-path suite; the sparse
    variant runs embed+RNN once per emitted token and every visited frame
    gets one stacked argmax read.
    """

    def _check_equal(self, model, mel, windows=(32,)):
        reference = model.decode(mel)[0]
        ref_walk = [t[0] for t in self._reference_tokens(model, mel)]
        ref_tokens = [
            (t.id, round(t.start, 6), round(t.duration, 6))
            for s in reference.sentences
            for t in s.tokens
        ]
        sparse = self.tdt.sparse_tdt_decode(model, mel)
        sparse_tokens = [
            (t.id, round(t.start, 6), round(t.duration, 6))
            for s in sparse.sentences
            for t in s.tokens
        ]
        self.assertEqual([t[0] for t in sparse_tokens], ref_walk)
        self.assertEqual(sparse_tokens, ref_tokens)
        self.assertEqual(sparse.text, reference.text)


@unittest.skipUnless(HAS_MLX and HAS_MLX_AUDIO, "mlx and mlx_audio required")
class FusedTdtDecodeEqualityTest(FastTdtDecodeEqualityTest):
    """fused_tdt_decode(model, mel, window) must equal ParakeetTDT.decode.

    Same fixtures and walk assertions as the fast-path suite; the fused
    variant runs embed+RNN+joint+argmaxes in one compiled call per
    emission, so every visited frame and emitted token must still match
    the reference exactly at every window size.
    """

    def _check_equal(self, model, mel, windows=(8,)):
        reference = model.decode(mel)[0]
        ref_walk = [t[0] for t in self._reference_tokens(model, mel)]
        ref_tokens = [
            (t.id, round(t.start, 6), round(t.duration, 6))
            for s in reference.sentences
            for t in s.tokens
        ]
        for window in windows:
            fused = self.tdt.fused_tdt_decode(model, mel, window)
            fused_tokens = [
                (t.id, round(t.start, 6), round(t.duration, 6))
                for s in fused.sentences
                for t in s.tokens
            ]
            self.assertEqual([t[0] for t in fused_tokens], ref_walk)
            self.assertEqual(fused_tokens, ref_tokens)
            self.assertEqual(fused.text, reference.text)

    def test_blank_exhausted_windows_commit_the_live_state(self):
        """Regression for the joint_only state clobber (w7W review).

        A window that exhausts on blanks leaves ``decoder_output`` cached;
        the next window takes the ``joint_only`` branch, which must commit
        the out-state of the step that produced that output. Scripting the
        joint so every third frame is blank and every emitted token's score
        is a high-frequency function of ``decoder_output`` makes any stale
        state visible as a wrong token (the fixture decoder's outputs differ
        by ~1e-4 across states, too small for a linear argmax to reveal)."""
        import mlx.core as mx

        model = self._model()
        mel = self._mel(seconds=2, seed=30)
        blank_id = model.blank_id
        n_dur = len(model.durations)
        H = 8
        mx.random.seed(4)
        w_pred = mx.random.uniform(
            low=-1.0, high=1.0, shape=(32, H - 1), dtype=mx.float32
        )
        w_tok = mx.random.uniform(
            low=-1.0, high=1.0, shape=(H - 1, blank_id), dtype=mx.float32
        )
        dur_cols = mx.array(
            [-1.0, 50.0] + [-1.0] * (n_dur - 2), dtype=mx.float32
        )
        # The fixture encoder yields near-identical rows, so absolute
        # position cannot be recovered by correlation. Stub it instead:
        # channel 0 carries the row's own frame index.
        frames = 24
        f_idx = mx.arange(frames, dtype=mx.float32)
        features = mx.concatenate(
            [f_idx[None, :, None],
             mx.zeros((1, frames, 31))], axis=-1
        )
        model.encoder = lambda mel: (
            features, mx.array([frames], dtype=mx.int32))

        class ScriptedJoint:
            def enc(self, f):
                idx = f[0, :, 0]
                return mx.concatenate(
                    [idx[:, None], mx.zeros((idx.shape[0], H - 1))], axis=-1
                )[None]

            def pred(self, d):
                flat = d.reshape(d.shape[0], d.shape[1], -1)
                pad = mx.zeros((flat.shape[0], flat.shape[1], 1))
                return mx.concatenate([pad, flat @ w_pred], axis=-1)

            @staticmethod
            def _finish(x):
                idx = x[0, :, 0, 0]
                drive = x[0, :, 0, 1:]
                tok = mx.sin(drive @ w_tok * 100.0)
                is_blank = (idx % 3.0) == 1.0
                blank_col = mx.where(is_blank, 60.0, -60.0)[:, None]
                durs = mx.broadcast_to(dur_cols, (idx.shape[0], n_dur))
                return mx.concatenate([tok, blank_col, durs], axis=-1)[
                    None, :, None, :
                ]

            @property
            def joint_net(self):
                return [lambda x: x, ScriptedJoint._finish]

            def __call__(self, f, pred):
                x = mx.expand_dims(self.enc(f), 2) + mx.expand_dims(
                    self.pred(pred), 1
                )
                for layer in self.joint_net:
                    x = layer(x)
                return x

        model.joint = ScriptedJoint()
        self._check_equal(model, mel, windows=(1, 2, 8, 32))


class WindowedSparseTdtDecodeEqualityTest(SparseTdtDecodeEqualityTest):
    """sparse_tdt_decode(model, mel, window=W) must equal the reference too.

    Same fixtures and assertions as the sparse suite; the windowed walk
    batches the joint over W candidate frames against the cached decoder
    output and recomputes from the first emission, so visited frames,
    tokens and timestamps still match the reference exactly.
    """

    def _check_equal(self, model, mel, windows=(4, 32)):
        reference = model.decode(mel)[0]
        ref_walk = [t[0] for t in self._reference_tokens(model, mel)]
        ref_tokens = [
            (t.id, round(t.start, 6), round(t.duration, 6))
            for s in reference.sentences
            for t in s.tokens
        ]
        for w in windows:
            got = self.tdt.sparse_tdt_decode(model, mel, w)
            got_tokens = [
                (t.id, round(t.start, 6), round(t.duration, 6))
                for s in got.sentences
                for t in s.tokens
            ]
            self.assertEqual([t[0] for t in got_tokens], ref_walk)
            self.assertEqual(got_tokens, ref_tokens)
            self.assertEqual(got.text, reference.text)

    def test_equals_reference_loop_blank_dur0_stalls(self):
        """Forced blank+duration-0 events mid-window: after a blank whose
        duration is 0 the time does not advance, and the reference
        re-consults the same frame's joint slice until the max_symbols cap
        advances it. The windowed walk must re-consult that frame too
        (absolute indexing), or every later decision is taken from the
        wrong frame's logits. Every 5th frame is biased blank + duration-0
        between normal emission frames, so stalls land inside windows."""

        import mlx.core as mx

        model = self._model(max_symbols=2)
        mel = self._mel(seconds=2, seed=30)
        features, lengths = model.encoder(mel)
        mx.eval(features, lengths)
        features = features[0:1]
        blank_id = model.blank_id
        orig_joint = model.joint

        def stalled_joint(f, pred):
            logits = orig_joint(f, pred)
            # The slice carries no absolute position; rows of the encoded
            # features are distinct, so the inner product against the
            # slice's first frame peaks at the matching frame.
            dots = (features[0] * f[0, 0]).sum(axis=-1)
            start = int(mx.argmax(dots))
            n = logits.shape[1]
            absolute = mx.arange(start, start + n)
            stall = ((absolute % 5) == 3).astype(logits.dtype)
            add = (mx.eye(logits.shape[-1])[blank_id]
                   + mx.eye(logits.shape[-1])[blank_id + 1]) * 60.0
            return logits + (stall * 60.0).reshape(1, n, 1, 1) * add.reshape(
                1, 1, -1)

        model.joint = stalled_joint
        self._check_equal(model, mel, windows=(1, 4, 8, 32))


if __name__ == "__main__":
    unittest.main()
