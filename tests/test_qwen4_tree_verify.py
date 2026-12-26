import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_dflash2_tree import TREE_MODULE, _apply, _load
from test_vendored_qwen4_models import QWEN4_MOE_CONFIG, REPO, VENDOR_MODELS


class Qwen4TreeVerifyTest(unittest.TestCase):
    def test_packed_rows_and_committed_caches_match_causal_paths(self):
        import mlx.core as mx
        import mlx_lm.models

        mlx_lm.models.__path__.insert(0, str(VENDOR_MODELS))
        self.addCleanup(mlx_lm.models.__path__.remove, str(VENDOR_MODELS))
        from mlx_lm.models.qwen4_exp.config import ModelArgs
        from mlx_lm.models.qwen4_exp.model import Model

        mx.random.seed(17)
        config = dict(QWEN4_MOE_CONFIG)
        config["text_config"] = dict(config["text_config"], indexer_budget=8)
        model = Model(ModelArgs.from_dict(config))
        model.eval()
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        root = Path(fixture.name)
        (root / "mlx_lm/models/inkling2").mkdir(parents=True)
        for name in ("mlx-lm-inkling2-dflash2.patch", "mlx-lm-dflash2-tree.patch"):
            _apply(root, REPO / "patches/mlx-lm-0.32" / name)
        geometry = _load(TREE_MODULE, root / "mlx_lm/models/omarchy_dflash2_tree.py")
        with patch.dict(sys.modules, {TREE_MODULE: geometry}):
            from mlx_lm.models.qwen4_exp.speculative import speculative_step

        tree = geometry.VerificationTree((7, 22, 36, 9, 41), (-1, 0, 0, 2, 1))
        paths = ((7,), (7, 22), (7, 36), (7, 36, 9), (7, 22, 41))

        def forward(tokens, cache):
            return model(mx.array([tokens], dtype=mx.uint32), cache=cache)

        def prefix_cache(prefix):
            cache = model.make_cache()
            for token in prefix:
                mx.eval(forward([token], cache), [c.state for c in cache])
            return cache

        for prefix in ([], [3, 4, 6, 1, 5, 8, 2, 16]):
            with self.subTest(prefix_length=len(prefix)):
                prefix_state = prefix_cache(prefix)
                logits, states = model.verify_tree(tree, prefix_state)
                mx.eval(logits)
                for row, path in enumerate(paths):
                    oracle = prefix_cache(prefix + list(path[:-1]))
                    expected = forward(path[-1:], oracle)
                    self.assertTrue(mx.allclose(logits[:, row : row + 1], expected, atol=2e-5).item())
                    self.assertEqual(mx.argmax(logits[:, row]).item(), mx.argmax(expected).item())
                    self.assertTrue(mx.allclose(forward([51], states[row]), forward([51], oracle), atol=2e-5).item())
                self.assertTrue(mx.allclose(forward([52], prefix_state), forward([52], prefix_cache(prefix)), atol=2e-5).item())

        oracle = model.make_cache()
        first = mx.argmax(forward([7], oracle)).item()
        bonus = mx.argmax(forward([first], oracle)).item()
        accepted = geometry.VerificationTree((7, (first + 1) % 128, first), (-1, 0, 0))
        emitted, cache = speculative_step(model, accepted, model.make_cache())
        self.assertEqual(emitted, (first, bonus))
        self.assertTrue(mx.allclose(forward([bonus], cache), forward([bonus], oracle), atol=2e-5).item())
        emitted, _ = speculative_step(model, geometry.VerificationTree((7,), (-1,)), model.make_cache())
        self.assertEqual(emitted, (first,))
