"""Both packaged MLX-LM series, with real Linux MLX tensor numerics in CI."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    import mlx.core as mx
    import mlx.nn as nn
except (ImportError, OSError):
    mx = nn = None

REPO = Path(__file__).resolve().parents[1]
TREE_MODULE = "mlx_lm.models.omarchy_dflash2_tree"
BRANCH_TOKENS = (9, 10, 20, 30, 40, 110, 120, 130)
BRANCH_PARENTS = (-1, 0, 0, 0, 0, 1, 2, 3)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: mod}):
        spec.loader.exec_module(mod)
    return mod


def _apply(directory, patch_file, *options):
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", *options,
                    "-d", str(directory), "-i", str(patch_file)],
                   check=True, capture_output=True, text=True)


class TreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.fixture = Path(tmp.name)
        # The two series intentionally share the new module and DFlash2 hunk.
        p31, p32 = REPO / "patches", REPO / "patches/mlx-lm-0.32"
        extension = "mlx-lm-dflash2-tree.patch"
        for series in (p31, p32):
            directory = cls.fixture / series.name
            (directory / "mlx_lm/models/inkling2").mkdir(parents=True)
            _apply(directory, series / "mlx-lm-inkling2-dflash2.patch")
            _apply(directory, series / extension)
            _apply(directory, series / extension, "--dry-run", "--reverse", "--force")
        cls.same_patch = (p31 / extension).read_bytes() == (p32 / extension).read_bytes()
        cls.models = cls.fixture / "patches/mlx_lm/models"
        cls.api = _load(TREE_MODULE, cls.models / "omarchy_dflash2_tree.py")

    def setUp(self):
        self.tree = self.api.VerificationTree(BRANCH_TOKENS, BRANCH_PARENTS)

    def test_patch_series_and_install_order(self):
        self.assertTrue(self.same_patch)
        apply = (REPO / "scripts/apply-mlx-lm-patches.sh").read_text()
        self.assertIn("apply mlx-lm-inkling2-dflash2.patch\napply mlx-lm-dflash2-tree.patch", apply)

    def test_budget_ties_and_parent_reconditioning(self):
        calls = []

        def score(depth, parent):
            calls.append((depth, parent))
            if depth == 0:
                return [(40, 0.0), (10, 0.0), (30, 0.0), (20, 0.0), (50, 0.0)]
            return [(parent + 100, 0.0)]

        self.assertEqual(self.api.build_tree(9, score), self.tree)
        self.assertEqual(calls[:5], [(0, 9), (1, 10), (1, 20), (1, 30), (1, 40)])
        self.assertEqual(len(self.tree.tokens), 8)
        no_drafts = self.api.build_tree(9, lambda *_: self.fail("unexpected score call"), budget=0)
        self.assertEqual(no_drafts.parents, (-1,))
        self.assertEqual(self.api.build_tree(9, lambda *_: [], budget=7), no_drafts)

    def test_frontier_uses_normalized_path_probability(self):
        rows = {1: [(10, 0), (20, -0.3)], 10: [(11, 900), (12, 900)], 20: [(21, -900)], 21: []}
        tree = self.api.build_tree(1, lambda depth, parent: rows[parent], budget=3, temperature=1)
        self.assertEqual(tree.tokens, (1, 10, 20, 21))
        self.assertEqual(tree.parents, (-1, 0, 0, 2))
        # A narrow fanout must not renormalize after pruning the shortlist.
        rows = {1: [(10, 0.6), (20, 0)], 10: [(i, 0) for i in range(11, 15)],
                20: [(21, 0), (22, 0)]}
        pruned = self.api.build_tree(1, lambda depth, parent: rows[parent], budget=3,
                                     fanout=2, temperature=1)
        self.assertEqual(pruned.tokens, (1, 10, 20, 21))

    def test_mask_offsets_and_history_windows(self):
        self.assertEqual(self.tree.positions(99), (99, 100, 100, 100, 100, 101, 101, 101))
        mask = self.tree.attention_mask(2)
        self.assertEqual(mask[0], (True, True, True, False, False, False, False, False, False, False))
        self.assertEqual([i for i, allowed in enumerate(mask[6]) if allowed], [0, 1, 2, 4, 8])
        taps = self.tree.conv_sources(4)
        self.assertEqual(taps[0], (0, 1, 2, 3))  # whole committed history + anchor
        self.assertEqual(taps[2], (1, 2, 3, 5))  # skip row 1 (a sibling)
        self.assertEqual(taps[6], (2, 3, 5, 9))  # skip all non-ancestors
        self.assertEqual(self.tree.conv_sources(1), tuple((i,) for i in range(8)))

    def test_replay_and_commit_later_sibling_only(self):
        calls = []
        predictions = {(9,): 20, (9, 20): 120, (9, 20, 120): 88}

        def target(path):
            calls.append(path)
            return predictions.get(path, 77), (5, 6) + path

        outputs = self.api.replay_rows(self.tree, target)
        self.assertEqual(calls[6], (9, 20, 120))
        self.assertEqual(len(set(calls)), 8)
        commit = self.api.greedy_commit(self.tree, [t for t, _ in outputs])
        self.assertEqual(commit.rows, (0, 2, 6))
        self.assertEqual(outputs[commit.rows[-1]][1], (5, 6, 9, 20, 120))
        self.assertEqual(commit.next_token, 88)
        self.assertEqual(self.api.greedy_commit(self.tree, [0] * 8).rows, (0,))
        chain = self.api.VerificationTree(tuple(range(8)), tuple(range(-1, 7)))
        self.assertEqual(self.api.greedy_commit(chain, range(1, 9)), self.api.GreedyCommit(tuple(range(8)), 8))

    def test_rejects_invalid_metadata(self):
        for args in [((), ()), ((1, 2), (-1, 1)), ((1, 2, 2), (-1, 0, 0)),
                     ((-1,), (-1,)), ((1,), (0,)), ((1, 2), (-1, True)),
                     (tuple(range(9)), tuple(range(-1, 8)))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.api.VerificationTree(*args)
        for options in ({"budget": 8}, {"fanout": 0}, {"temperature": 0}, {"temperature": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.api.build_tree(9, lambda *_: [(1, 1)], **options)
        for invalid in ([(1, 0), (1, 1)], [(1, float("inf"))], [(True, 0)]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.api.build_tree(9, lambda *_: invalid)
        with self.assertRaises(ValueError):
            self.api.greedy_commit(self.tree, [9])

    @staticmethod
    def _conv_fixture(width, dtype):
        conv = nn.Conv1d(3, 3, width, groups=3, bias=False)
        conv.weight = ((mx.arange(3 * width).reshape(3, width, 1) % 7 - 3) / 8).astype(dtype)
        raw = ((mx.arange(48).reshape(2, 8, 3) % 11 - 5) / 8).astype(dtype)
        history = ((mx.arange(6 * (width - 1)).reshape(2, width - 1, 3) % 5 - 2) / 4).astype(dtype)
        return conv, history, raw

    @unittest.skipIf(mx is None, "requires MLX")
    def test_corrx0_matches_independent_serial_path_windows(self):
        for width in (1, 2, 4, 6):
            for dtype in (mx.float32, mx.bfloat16):
                with self.subTest(width=width, dtype=dtype):
                    conv, history, raw = self._conv_fixture(width, dtype)
                    states, expected = [], []
                    for i, parent in enumerate(self.tree.parents):
                        past = history if parent < 0 else states[parent]
                        window = mx.concatenate((past, raw[:, i:i + 1, :]), axis=1)
                        expected.append(conv(window))
                        states.append(window[:, 1:, :])
                    want = mx.concatenate(expected, axis=1)
                    got = self.api.deltanet_corrx0(conv, history, raw, self.tree)
                    self.assertEqual(got.dtype, dtype)
                    self.assertTrue(mx.array_equal(got, want).item())
                    commit = self.api.greedy_commit(self.tree, [20, 0, 120, 0, 0, 0, 88, 0])
                    carried = self.api.deltanet_commit_history(history, raw, self.tree, commit)
                    if width > 1:
                        self.assertTrue(mx.array_equal(carried, states[6]).item())
                        follow = self.api.VerificationTree((88,), (-1,))
                        future = self.api.deltanet_corrx0(conv, carried, raw[:, :1], follow)
                        expected_future = conv(mx.concatenate((states[6], raw[:, :1]), axis=1))
                        self.assertTrue(mx.array_equal(future, expected_future).item())
                        served = conv(mx.concatenate((history, raw), axis=1))
                        self.assertFalse(mx.array_equal(served[:, 2:, :], want[:, 2:, :]).item())
                        self.assertTrue(mx.array_equal(served[:, :2, :], got[:, :2, :]).item())

    @unittest.skipIf(mx is None, "requires MLX")
    def test_corrx0_chain_uses_the_unmodified_served_conv(self):
        chain = self.api.VerificationTree(tuple(range(8)), tuple(range(-1, 7)))
        conv, history, raw = self._conv_fixture(4, mx.bfloat16)
        served = conv(mx.concatenate((history, raw), axis=1))
        got = self.api.deltanet_corrx0(conv, history, raw, chain)
        self.assertTrue(mx.array_equal(got.view(mx.uint16), served.view(mx.uint16)).item())
        with self.assertRaises(ValueError):
            self.api.deltanet_corrx0(conv, history[:, :-1], raw, chain)
        with self.assertRaises(ValueError):
            self.api.deltanet_commit_history(history, raw, self.tree, self.api.GreedyCommit((0, 6), 88))

    @unittest.skipIf(mx is None, "requires MLX")
    def test_selector_scores_different_parents_from_one_shortlist(self):
        cache = types.ModuleType("mlx_lm.models.cache")
        cache.RotatingKVCache = object
        mtp = types.ModuleType("mlx_lm.models.inkling2.mtp")
        mtp.MAX_VERIFY_ROWS = 8
        for name in ("_greedy_sampler", "_rewind_conv_states", "_rewind_kv_cache", "_set_conv_capture"):
            setattr(mtp, name, None)
        with patch.dict(sys.modules, {cache.__name__: cache, mtp.__name__: mtp, TREE_MODULE: self.api}):
            df = _load("mlx_lm.models.inkling2.dflash2", self.models / "inkling2/dflash2.py")
            selector = df._DFlash2Selector({"dflash_config": {"selector_top_k": 2, "selector_rank": 1},
                                           "hidden_size": 1, "vocab_size": 8})
            selector.hidden_projection.weight = mx.ones((1, 1))
            selector.predecessor_codebook.weight = mx.array([[0], [0], [0], [10], [-10], [0], [0], [0]], dtype=mx.float32)
            selector.successor_codebook.weight = mx.array([[0], [0], [0], [0], [0], [1], [-1], [0]], dtype=mx.float32)
            # Actual IDs are 3,4 / 5,6, not the columns of the shortlist projection.
            ids = mx.array([3, 4, 5, 6])
            logits = mx.array([[[0.0, 0.0, -100.0, -100.0], [-100.0, -100.0, 0.0, 0.0]]])
            tree = selector.select_tree(mx.ones((1, 2, 1)), logits, 1, id_map=ids)
            self.assertEqual(tree.tokens, (1, 3, 4))
            self.assertEqual(tree.parents, (-1, 0, 0))
            # The two edges are accessible separately in a larger budget.
            logits = mx.concatenate((logits, mx.broadcast_to(logits[:, 1:], (1, 5, 4))), axis=1)
            tree = selector.select_tree(mx.ones((1, 7, 1)), logits, 1, id_map=ids)
            paths = {tuple(tree.tokens[i] for i in path) for path in tree.paths()}
            self.assertIn((1, 3, 5), paths)
            self.assertIn((1, 4, 6), paths)
            self.assertNotIn((1, 4, 5), paths)

            # Read every parent row, including nonzero rows at the last depth.
            # Compare the packed read to eager conversion of the score tensor.
            original = self.api.build_tree
            for id_map in (None, ids):
                row_logits = logits[0]
                columns = mx.argpartition(-row_logits, kth=1, axis=-1)[:, :2]
                candidates = columns if id_map is None else id_map[columns]
                unary = mx.take_along_axis(row_logits, columns, axis=-1)
                predecessors = mx.concatenate((mx.full((1, 2), 1), candidates[:-1]))
                pred = selector.predecessor_codebook.weight[predecessors]
                succ = selector.successor_codebook.weight[candidates]
                scores = (unary[:, None, :] + pred @ succ.transpose(0, 2, 1)).tolist()
                tokens = candidates.tolist()

                def check_rows(anchor, children, *, budget, tokens=tokens, scores=scores):
                    for depth in range(budget):
                        parents = [anchor] if depth == 0 else tokens[depth - 1]
                        for row, parent in enumerate(parents):
                            self.assertEqual(
                                list(children(depth, parent)),
                                list(zip(tokens[depth], scores[depth][row])),
                            )
                    return original(anchor, children, budget=budget)

                with patch.object(self.api, "build_tree", side_effect=check_rows) as build:
                    selector.select_tree(mx.ones((1, 7, 1)), logits, 1, id_map=id_map)
                    build.assert_called_once()

    @unittest.skipIf(mx is None, "requires MLX")
    def test_benchmark_replay_commits_only_selected_taps_and_honors_limit(self):
        bench = _load("wb376_bench", REPO / "scripts/inkling2_dflash2_bench.py")
        tree_type = self.api.VerificationTree

        class Target:
            def make_cache(self):
                return [types.SimpleNamespace(state=None, tokens=())]

            def __call__(self, tokens, cache, capture=None):
                logits = []
                for token in tokens.tolist()[0]:
                    cache[0].tokens += (token,)
                    nxt = ((token + 1) % 16) if cache[0].tokens[:2] == (8, 9) else 15
                    logits.append([float(i == nxt) for i in range(16)])
                cache[0].state = mx.array(cache[0].tokens)
                if capture is not None:
                    capture["out"] = tokens[:, :, None]
                return mx.array([logits])

        class Drafter:
            block_size = 8
            target_layer_ids = (0,)

            def __init__(self):
                self.received = []

            def make_cache(self):
                return [types.SimpleNamespace(state=())]

            def observe(self, taps, cache):
                cache[0].state = taps

            def draft_tree(self, anchor, ctx, *unused, proposal_count):
                self.received.append((ctx.reshape(-1).tolist(), proposal_count))
                return tree_type((anchor, 1, (anchor + 1) % 16), (-1, 0, 0))

        drafter = Drafter()
        with patch.dict(sys.modules, {TREE_MODULE: self.api}):
            got, counts = bench.tree_replay(Target(), drafter, [8, 9], 6)
        self.assertEqual(got, [10, 11, 12, 13, 14, 15])
        self.assertEqual(drafter.received, [([9], 4), ([10, 11], 2)])
        self.assertEqual(counts, {"cycles": 3, "branched_cycles": 2, "target_rows": 7, "accepted_drafts": 2})


if __name__ == "__main__":
    unittest.main()
