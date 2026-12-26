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
