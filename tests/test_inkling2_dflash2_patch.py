"""Contract tests for the Inkling-2 Vulkan DFlash2 drafter patches."""

from __future__ import annotations

import ast
import contextlib
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

try:
    import mlx.core as mx
except (ImportError, OSError):
    mx = None

REPO = Path(__file__).resolve().parents[1]
PATCH_031 = REPO / "patches" / "mlx-lm-inkling2-dflash2.patch"
PATCH_032 = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-dflash2.patch"
APPLY_SH = REPO / "scripts" / "apply-mlx-lm-patches.sh"
BENCH = REPO / "scripts" / "inkling2_dflash2_bench.py"


def _extract_added_file(patch_path: Path) -> str:
    lines: list[str] = []
    in_hunk = False
    for raw in patch_path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and raw.startswith("+"):
            lines.append(raw[1:])
    return "\n".join(lines) + "\n"


# RedHatAI/Inkling-2-Mini-speculator.dflash2 @9098214c config.json, trimmed to
# the fields the loader reads (speculators schema).
REDHAT_DFLASH2_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "speculators_model_type": "dflash2",
    "aux_hidden_state_layer_ids": [0, 41, 42, 47, 48],
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "draft_vocab_size": 201024,
    "mask_token_id": 200058,
    "sample_from_anchor": True,
    "selector_rank": 256,
    "selector_top_k": 16,
    "sliding_window_non_causal": True,
    "target_hidden_size": None,
    "transformer_layer_config": {
        "hidden_size": 2304,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "num_hidden_layers": 3,
        "rms_norm_eps": 1e-06,
        "sliding_window": 1024,
        "vocab_size": 201024,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
    },
}


@contextlib.contextmanager
def _stubbed_dflash2(src: str):
    """Exec the patched dflash2 module against stubbed mlx/mlx_lm imports so
    tests run in pure CPU dev environments without libmlx installed."""
    stub_mx = types.ModuleType("mlx")
    stub_core = types.ModuleType("mlx.core")
    stub_core.array = object
    stub_nn = types.ModuleType("mlx.nn")
    stub_nn.Module = object
    stub_mx.core = stub_core
    stub_mx.nn = stub_nn

    pkg_root = types.ModuleType("mlx_lm")
    pkg_models = types.ModuleType("mlx_lm.models")
    pkg_cache = types.ModuleType("mlx_lm.models.cache")
    pkg_cache.RotatingKVCache = object
    pkg_ink = types.ModuleType("mlx_lm.models.inkling2")
    pkg_mtp = types.ModuleType("mlx_lm.models.inkling2.mtp")
    pkg_mtp.MAX_VERIFY_ROWS = 8
    pkg_mtp._greedy_sampler = lambda x: x
    pkg_mtp._rewind_conv_states = lambda *a, **k: None
    pkg_mtp._rewind_kv_cache = lambda *a, **k: None
    pkg_mtp._set_conv_capture = lambda *a, **k: None

    injected = {
        "mlx": stub_mx,
        "mlx.core": stub_core,
        "mlx.nn": stub_nn,
        "mlx_lm": pkg_root,
        "mlx_lm.generate": types.ModuleType("mlx_lm.generate"),
        "mlx_lm.models": pkg_models,
        "mlx_lm.models.cache": pkg_cache,
        "mlx_lm.models.inkling2": pkg_ink,
        "mlx_lm.models.inkling2.mtp": pkg_mtp,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        mod = types.ModuleType("mlx_lm.models.inkling2.dflash2")
        mod.__package__ = "mlx_lm.models.inkling2"
        exec(compile(src, "dflash2.py", "exec"), mod.__dict__)
        yield mod
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old


class TestInkling2DFlash2Patch(unittest.TestCase):
    def test_both_series_present_identical_and_registered(self) -> None:
        self.assertTrue(PATCH_031.is_file(), f"missing {PATCH_031}")
        self.assertTrue(PATCH_032.is_file(), f"missing {PATCH_032}")
        self.assertEqual(
            PATCH_031.read_text(encoding="utf-8"),
            PATCH_032.read_text(encoding="utf-8"),
            "0.31.3 and 0.32 dflash2 patches must stay in sync",
        )
        script = APPLY_SH.read_text(encoding="utf-8")
        self.assertIn("mlx-lm-inkling2-dflash2.patch", script)
        self.assertIn("apply mlx-lm-inkling2-dflash2.patch", script)

    def test_patch_applies_and_reverses_cleanly(self) -> None:
        for patch_path in (PATCH_031, PATCH_032):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "mlx_lm" / "models" / "inkling2").mkdir(parents=True)
                res = subprocess.run(
                    ["patch", "-p1", "-d", str(root)],
                    input=patch_path.read_bytes(),
                    capture_output=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr.decode("utf-8", "replace"))
                target = root / "mlx_lm" / "models" / "inkling2" / "dflash2.py"
                self.assertTrue(target.is_file())
                ast.parse(target.read_text(encoding="utf-8"))
                rev = subprocess.run(
                    ["patch", "--dry-run", "--reverse", "--force", "--fuzz=0", "-p1", "-d", str(root)],
                    input=patch_path.read_bytes(),
                    capture_output=True,
                )
                self.assertEqual(rev.returncode, 0, rev.stderr.decode("utf-8", "replace"))

    def test_stream_contract_and_no_simd_broadcast(self) -> None:
        src = _extract_added_file(PATCH_031)
        tree = ast.parse(src)
        funcs = {
            n.name: n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
        }
        self.assertIn("load_dflash2", funcs)
        self.assertIn("dflash2_generate_step", funcs)
        # Vulkan subgroup-32 translation must not call simd_broadcast().
        self.assertNotIn("simd_broadcast(", src)
        # stream=None must default to mx.default_device() (never hardcoded gpu).
        self.assertIn("mx.default_device()", src)
        # Must obey MAX_VERIFY_ROWS cap for 0-ULP greedy exactness.
        self.assertIn("MAX_VERIFY_ROWS", src)

    @unittest.skipIf(mx is None, "requires MLX")
    def test_verify_reports_the_distribution_used_for_sampling(self) -> None:
        raw = mx.array([3.0, 2.0, 1.0, 0.0])

        class Target:
            def make_cache(self):
                return []

            def __call__(self, tokens, *, cache, capture):
                capture["out"] = mx.zeros((*tokens.shape, 1))
                return mx.broadcast_to(raw, (*tokens.shape, raw.size))

        cases = (
            ((0,), [(1, False), (2, False)]),  # first draft rejected
            ((2, 0), [(1, False), (2, True), (3, False)]),  # partial acceptance
            ((2, 3), [(1, False), (2, True), (3, True), (0, False)]),  # full acceptance
        )
        for drafts, expected in cases:
            with self.subTest(drafts=drafts), _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
                mod.mx = mx
                histories, sampled = [], []
                ids = mx.arange(raw.size)

                def processor(history, logits):
                    histories.append(history.tolist())
                    chosen = (history.size - 1) % raw.size
                    return mx.where(
                        ids == (chosen + 1) % raw.size, -float("inf"),
                        logits + 8.0 * (ids == chosen),
                    )

                def sampler(logprobs):
                    sampled.append(logprobs[0])
                    return mx.argmax(logprobs, axis=-1)

                drafter = types.SimpleNamespace(
                    block_size=3, target_layer_ids=(), draft_vocab=None,
                    make_cache=list, observe=lambda *_: None,
                    draft_block=lambda *_, proposal_count: mx.array(drafts[:proposal_count]),
                )
                prompt = [0, 3]
                results = list(mod.dflash2_generate_step(
                    mx.array(prompt), Target(), drafter, block_size=3, gate=False,
                    max_tokens=len(expected), sampler=sampler, logits_processors=[processor],
                ))
                self.assertEqual([(token, accepted) for token, _, accepted in results], expected)
                tokens = [token for token, _ in expected]
                self.assertEqual(histories, [prompt + tokens[:i] for i in range(len(tokens))])
                self.assertEqual(len(sampled), len(results))
                for (token, reported, _), used in zip(results, sampled):
                    self.assertTrue(mx.array_equal(reported, used).item(), f"token {token}")
                    self.assertEqual(reported[(token + 1) % raw.size].item(), -float("inf"))

    @unittest.skipIf(mx is None, "requires MLX")
    def test_repair_preserves_target_conditionals_and_cache(self) -> None:
        mtp_patch = REPO / "patches/mlx-lm-0.32/mlx-lm-inkling2-mtp.patch"
        mtp_file = mtp_patch.read_text(encoding="utf-8").split("+++ b/mlx_lm/models/inkling2/mtp.py\n", 1)[1]
        mtp_file = mtp_file.split("\ndiff --git ", 1)[0]
        mtp_tree = ast.parse("\n".join(line[1:] for line in mtp_file.splitlines() if line.startswith("+")))
        rollback_names = {"_rewind_kv_cache", "_rewind_conv_states", "_set_conv_capture"}
        rollback = ast.Module(
            [n for n in mtp_tree.body if isinstance(n, ast.FunctionDef) and n.name in rollback_names],
            type_ignores=[],
        )
        helpers = {"mx": mx}
        exec(compile(rollback, "mtp.py", "exec"), helpers)
        vocab, length, prompt = 23, 12, [2]

        def next_logits(history):
            peak = (sum(history[-3:]) * 3 + len(history) * 5) % vocab
            ids = mx.arange(vocab)
            return mx.where(ids == peak, 4.0, mx.where(ids == (peak + 2) % vocab, 3.8, -5.0))

        def penalize(history, logits):
            return logits.at[:, history[-1:]].add(-0.5)

        def greedy(lp):
            return mx.argmax(lp, axis=-1)

        def top_p(lp):
            order = mx.argsort(-lp, axis=-1)
            ranked = mx.take_along_axis(lp, order, axis=-1)
            before = mx.cumsum(mx.exp(ranked), axis=-1, inclusive=False)
            pick = mx.random.categorical(mx.where(before < 0.8, ranked, -float("inf")))
            return mx.take_along_axis(order, pick[:, None], axis=-1)[:, 0]

        class KV:
            def __init__(self):
                self.tokens = []

            def trim(self, rejected):
                del self.tokens[-rejected:]

        class Conv(list):
            mtp_capture = False
            mtp_windows = None

        class Target:
            def __init__(self):
                self.kv, self.conv = KV(), Conv([mx.zeros((1, 2, 1), dtype=mx.uint32)])
                self.calls = []

            def make_cache(self):
                return [(self.kv, self.conv)]

            def __call__(self, tokens, *, cache, capture):
                # Both cache roles must agree before any target forward.
                expected = ([0, 0] + self.kv.tokens)[-2:]
                if self.conv[0].reshape(-1).tolist() != expected:
                    raise AssertionError("conv state includes a rejected suffix")
                rows = tokens[0].tolist()
                self.calls.append((tuple(self.kv.tokens), tuple(rows)))
                result = []
                for token in rows:
                    self.kv.tokens.append(token)
                    result.append(next_logits(self.kv.tokens))
                x = tokens[:, :, None]
                if self.conv.mtp_capture:
                    self.conv.mtp_windows = [(self.conv[0], x)]
                self.conv[0] = mx.concatenate([self.conv[0], x], axis=1)[:, -2:, :]
                capture["out"] = x
                return mx.stack(result)[None]

        def run_oracle(sampler, processor):
            history, lps, want = list(prompt), [], []
            mx.random.seed(97)
            for _ in range(length):
                raw = next_logits(history)
                if processor:
                    raw = processor(mx.array(history), raw[None])[0]
                lp = raw - mx.logsumexp(raw)
                token = sampler(lp[None])[0].item()
                lps.append(lp)
                want.append(token)
                history.append(token)
            return want, mx.stack(lps)

        def run_dflash(sampler, processor, want, faults, repair, stop_after=None):
            with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
                mod.mx, mod._greedy_sampler = mx, greedy
                for name in rollback_names:
                    setattr(mod, name, helpers[name])
                target, stats, proposals = Target(), {}, []

                def draft_block(anchor, ctx_h, cache, *unused, proposal_count):
                    cache.extend(ctx_h.reshape(-1).tolist())
                    self.assertEqual(cache, target.kv.tokens)
                    start = len(cache)
                    self.assertEqual(anchor, want[start - 1])
                    ids = want[start:start + proposal_count]
                    if not proposals:
                        ids = [((x + 1) % vocab if i in faults else x)
                               for i, x in enumerate(ids)]
                    proposals.append(ids)
                    return mx.array(ids)

                drafter = types.SimpleNamespace(
                    block_size=5, target_layer_ids=(), draft_vocab=None,
                    make_cache=list, observe=lambda *_: None, draft_block=draft_block,
                )
                mx.random.seed(97)
                stream = mod.dflash2_generate_step(
                    mx.array(prompt), target, drafter, block_size=5, gate=False,
                    max_tokens=length, sampler=sampler,
                    logits_processors=[processor] if processor else None,
                    internal_repair=repair, repair_stats=stats,
                )
                if stop_after is not None:
                    outputs = [next(stream) for _ in range(stop_after)]
                    stream.close()
                else:
                    outputs = list(stream)
                return outputs, stats, target.calls, target.kv.tokens

        for sampler, processor in ((greedy, None), (top_p, penalize)):
            want, oracle_lps = run_oracle(sampler, processor)
            for faults, attempts, hits, recovered in (
                ((), 0, 0, 0), ((0,), 0, 0, 0), ((3,), 0, 0, 0),
                ((1,), 1, 1, 2), ((1, 2), 1, 0, 0),
            ):
                with self.subTest(sampler=sampler.__name__, faults=faults):
                    for repair in (False, True):
                        out, stats, calls, committed = run_dflash(
                            sampler, processor, want, faults, repair,
                        )
                        self.assertEqual([token for token, _, _ in out], want)
                        self.assertTrue(mx.array_equal(
                            mx.stack([lp for _, lp, _ in out]).view(mx.uint32),
                            oracle_lps.view(mx.uint32),
                        ).item())
                        self.assertEqual(committed, prompt + (want if out[-1][2] else want[:-1]))
                        self.assertEqual(stats["accepted_drafts"], sum(accept for _, _, accept in out))
                        self.assertEqual(stats["repair_attempts"], attempts if repair else 0)
                        self.assertEqual(stats["repair_hits"], hits if repair else 0)
                        self.assertEqual(stats["recovered_drafts"], recovered if repair else 0)
                        self.assertEqual(stats["verify_passes"],
                                         stats["proposals"] + stats["repair_attempts"])
                        if repair and attempts:
                            self.assertEqual(calls[2][0], tuple(prompt + want[:2]))
                            self.assertEqual(calls[2][1][0], want[2])
                            self.assertFalse(out[2][2])  # target replacement is never accepted draft

        # A consumer that stops at the replacement must not pay for a repair.
        want, _ = run_oracle(greedy, None)
        out, _, calls, committed = run_dflash(greedy, None, want, (1,), True, stop_after=3)
        self.assertEqual([token for token, _, _ in out], want[:3])
        self.assertEqual(len(calls), 2)  # anchor plus the initial verification pass
        self.assertEqual(committed, prompt + want[:2])  # replacement is the unprocessed anchor

    def test_gate_stays_on_for_fast_runs_and_triggers_plain_for_slow(self) -> None:
        src = _extract_added_file(PATCH_031)
        with _stubbed_dflash2(src) as mod:
            gate = mod._DFlash2Gate(enabled=True)
            gate.time_plain(12.0)  # 83.3 tok/s plain
            # Fast run (~130 tok/s: 5 tokens in 38 ms) stays in draft mode.
            for _ in range(5):
                gate.record_round(5, 38.0)
                self.assertFalse(gate.should_go_plain())
            # Slow run (~60 tok/s: 2 tokens in 38 ms) triggers plain stretch
            # after MIN_RUN rounds and backs off exponentially.
            slow = mod._DFlash2Gate(enabled=True)
            slow.time_plain(12.0)
            for _ in range(3):
                slow.record_round(2, 38.0)
                self.assertFalse(slow.should_go_plain())
            slow.record_round(2, 38.0)
            self.assertTrue(slow.should_go_plain())
            self.assertEqual(slow.next_stretch(), 16)
            for _ in range(4):
                slow.record_round(2, 38.0)
            self.assertTrue(slow.should_go_plain())
            self.assertEqual(slow.next_stretch(), 32)
            # Disabled gate never triggers plain decode.
            off = mod._DFlash2Gate(enabled=False)
            off.time_plain(12.0)
            for _ in range(5):
                off.record_round(1, 40.0)
                self.assertFalse(off.should_go_plain())

    def test_speculators_config_maps_to_the_nested_schema(self) -> None:
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            cfg = mod._normalize_dflash2_config(copy.deepcopy(REDHAT_DFLASH2_CONFIG))
        # Every key the drafter reads, with RedHatAI's 3-layer geometry.
        self.assertEqual(
            (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"]),
            (2304, 3, 24),
        )
        self.assertEqual(
            (cfg["num_key_value_heads"], cfg["head_dim"], cfg["intermediate_size"]),
            (8, 128, 9216),
        )
        self.assertEqual((cfg["sliding_window"], cfg["vocab_size"]), (1024, 201024))
        self.assertEqual(cfg["rope_parameters"]["rope_theta"], 1000000.0)
        self.assertEqual(
            cfg["dflash_config"],
            {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 200058,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0, 41, 42, 47, 48],
                "sample_from_anchor": True,
                "input_embed_norm": False,
            },
        )
        self.assertNotIn("quantization_config", cfg)

    def test_nested_schema_passes_through_and_fp8_config_is_carried(self) -> None:
        nested = {"hidden_size": 2304, "dflash_config": {"target_layer_ids": [5, 23, 41, 48]}}
        fp8 = copy.deepcopy(REDHAT_DFLASH2_CONFIG)
        fp8["quantization_config"] = {"format": "float-quantized"}
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            self.assertIs(mod._normalize_dflash2_config(nested), nested)
            self.assertEqual(
                mod._normalize_dflash2_config(fp8)["quantization_config"],
                {"format": "float-quantized"},
            )

    def test_invalid_speculator_taps_and_missing_fields(self) -> None:
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            for taps in ([], [-1, 48], [41, 41, 48], [42, 41, 48]):
                with self.assertRaisesRegex(ValueError, "tap positions"):
                    mod._normalize_dflash2_config(dict(REDHAT_DFLASH2_CONFIG, aux_hidden_state_layer_ids=taps))
            cfg = REDHAT_DFLASH2_CONFIG.copy()
            del cfg["mask_token_id"]
            with self.assertRaisesRegex(ValueError, "mask_token_id"):
                mod._normalize_dflash2_config(cfg)

    def test_unsupported_speculators_variants_are_refused(self) -> None:
        cases = {
            "sliding_window_non_causal": (False, NotImplementedError),
            "draft_vocab_size": (32000, NotImplementedError),
            "target_hidden_size": (4096, NotImplementedError),
            "speculators_model_type": ("eagle3", ValueError),
        }
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            for key, (value, exc) in cases.items():
                with self.subTest(key=key):
                    cfg = copy.deepcopy(REDHAT_DFLASH2_CONFIG)
                    cfg[key] = value
                    with self.assertRaises(exc):
                        mod._normalize_dflash2_config(cfg)

    def test_fp8_dequant_refuses_foreign_formats_and_mistiled_scales(self) -> None:
        block_fp8 = {
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": "block",
                        "block_structure": [128, 128],
                    }
                }
            },
        }
        packed = copy.deepcopy(block_fp8)
        packed["format"] = "pack-quantized"
        # A 256x384 weight tiles into 2x3 blocks of 128; a 3x2 scale is transposed.
        mistiled = {
            "w.weight": types.SimpleNamespace(shape=(256, 384)),
            "w.weight_scale": types.SimpleNamespace(shape=(3, 2)),
        }
        with _stubbed_dflash2(_extract_added_file(PATCH_031)) as mod:
            with self.assertRaises(NotImplementedError):
                mod._dequantize_fp8_blocks({}, packed)
            with self.assertRaisesRegex(ValueError, "does not tile"):
                mod._dequantize_fp8_blocks(mistiled, block_fp8)

    def test_bench_self_test_runs_and_unpinned_drafter_is_refused(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(BENCH), "--self-test"], capture_output=True, text=True, check=False
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("self-test: OK", proc.stdout)
        proc = subprocess.run(
            [sys.executable, str(BENCH), "--target", "t@r", "--drafter", "d=RedHatAI/x"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("NAME=REPO@REVISION", proc.stderr)

    def test_last_tap_prefers_out_raw_and_falls_back_to_out(self) -> None:
        spec = importlib.util.spec_from_file_location("dflash2_bench", BENCH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        raw, out = object(), object()
        self.assertIs(mod._last_tap({"out_raw": raw, "out": out}), raw)
        self.assertIs(mod._last_tap({"out": out}), out)
        with self.assertRaises(KeyError):
            mod._last_tap({"taps": []})


if __name__ == "__main__":
    unittest.main()
