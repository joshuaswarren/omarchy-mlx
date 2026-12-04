# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for Wave 7E:
- scripts/bench_decode.py --kv-bits / --kv-group-size support (plain + --mtp)
- mlx_lm/models/inkling2/mtp.py:
  * RotatingQuantizedKVCache tuple-slice rewind in _rewind_kv_cache
  * mask="causal" in draft_tokens() (no explicit global BF16 mask build)
  * Preallocated zero-copy chunked KV ring in observe() / draft_tokens()
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_DECODE = ROOT / "scripts" / "bench_decode.py"
MTP_PATCHES = (
    ROOT / "patches" / "mlx-lm-inkling2-mtp.patch",
    ROOT / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-mtp.patch",
)


def _extract_mtp_source(patch_path: pathlib.Path) -> str:
    lines = patch_path.read_text(encoding="utf-8").splitlines(keepends=True)
    out: list[str] = []
    cap = False
    in_hunk = False
    for i, line in enumerate(lines):
        if line.startswith("diff --git "):
            if cap:
                break
            continue
        if (
            line.startswith("--- /dev/null")
            and i + 1 < len(lines)
            and "mlx_lm/models/inkling2/mtp.py" in lines[i + 1]
        ):
            cap = True
            continue
        if not cap:
            continue
        if line.startswith("+++ "):
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and line.startswith("+"):
            out.append(line[1:])
    assert out, f"mtp.py not found in {patch_path}"
    return "".join(out)


class Wave7EMtpKv8ContractTests(unittest.TestCase):
    def test_both_series_carry_identical_mtp_patch_with_fast_ring_and_kv8_rewind(self):
        t31 = MTP_PATCHES[0].read_text(encoding="utf-8")
        t32 = MTP_PATCHES[1].read_text(encoding="utf-8")
        self.assertEqual(t31, t32)
        src = _extract_mtp_source(MTP_PATCHES[0])
        self.assertIn('global_mask = "causal"', src)
        self.assertIn("isinstance(kv.keys, tuple)", src)
        self.assertIn("ctx_len: int | None = None", src)
        self.assertIn("return_kv: bool = False", src)

    def test_bench_decode_supports_kv_bits_cli_and_result_line(self):
        src = BENCH_DECODE.read_text(encoding="utf-8")
        self.assertIn('"--kv-bits"', src)
        self.assertIn('"--kv-group-size"', src)
        self.assertIn('gen_kwargs["quantized_kv_start"] = 0', src)
        self.assertIn("to_quantized(", src)

        sys.path.insert(0, str(ROOT / "scripts"))
        import bench_decode

        line_plain = json.loads(bench_decode.result_line(25.0, [1, 2, 3], 1_000_000))
        self.assertNotIn("kv_bits", line_plain)
        line_kv8 = json.loads(
            bench_decode.result_line(25.0, [1, 2, 3], 1_000_000, kv_bits=8)
        )
        self.assertEqual(line_kv8["kv_bits"], 8)


def run_runtime_checks(require_runtime: bool = False) -> None:
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except ImportError:
        if require_runtime:
            raise
        print("SKIP runtime checks: mlx unavailable")
        return

    sys.path.insert(0, str(ROOT / "scripts"))
    from mlx_provenance import installed_provenance, provenance_line

    prov = installed_provenance()
    print(provenance_line(prov), flush=True)
    if require_runtime:
        assert prov["verified"] == "match", prov
        assert mx.default_device() == mx.gpu, f"expected GPU, got {mx.default_device()}"
    elif mx.default_device() != mx.gpu:
        print(f"SKIP runtime checks: default device is {mx.default_device()}")
        return

    added_stubs: list[str] = []
    if "mlx_lm.models.base" not in sys.modules:
        for mn in ("mlx_lm", "mlx_lm.models", "mlx_lm.models.base"):
            if mn not in sys.modules:
                m = types.ModuleType(mn)
                if mn == "mlx_lm.models.base":
                    m.BaseModelArgs = type(
                        "BaseModelArgs",
                        (),
                        {"from_dict": classmethod(lambda cls, d: cls(**d))},
                    )
                sys.modules[mn] = m
                added_stubs.append(mn)
    try:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "mtp.py"
            p.write_text(_extract_mtp_source(MTP_PATCHES[0]), encoding="utf-8")
            spec = importlib.util.spec_from_file_location("wave7e_mtp_mod", p)
            assert spec is not None and spec.loader is not None
            mtp_mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mtp_mod
            added_stubs.append(spec.name)
            spec.loader.exec_module(mtp_mod)

        # 1. RotatingQuantizedKVCache tuple-slice rewind past max_size.
        class _FakeRotQKV:
            def __init__(self):
                self.max_size = 16
                self.offset = 20
                self._idx = 18
                self.keys = (
                    mx.zeros((1, 2, 18, 8), mx.uint32),
                    mx.zeros((1, 2, 18, 2), mx.bfloat16),
                    mx.zeros((1, 2, 18, 2), mx.bfloat16),
                )
                self.values = (
                    mx.zeros((1, 2, 18, 8), mx.uint32),
                    mx.zeros((1, 2, 18, 2), mx.bfloat16),
                    mx.zeros((1, 2, 18, 2), mx.bfloat16),
                )

            def trim(self, n):
                self.offset -= n
                self._idx -= n

        fk = _FakeRotQKV()
        mtp_mod._rewind_kv_cache([(fk, None)], 3)
        assert fk.offset == 17 and fk._idx == 15
        assert fk.keys[0].shape[2] == 15 and fk.values[2].shape[2] == 15
        print("PASS _rewind_kv_cache tuple-slice rewind", flush=True)

        # 2. Preallocated ring + causal mask round-trip across window boundary.
        vocab, H, I, nh, nkv, hd, nlayers, win, block = 64, 128, 256, 4, 2, 32, 2, 48, 4
        cfg = dict(
            block_size=block, hidden_size=H, intermediate_size=I,
            num_hidden_layers=nlayers, num_attention_heads=nh,
            num_key_value_heads=nkv, head_dim=hd, sliding_window_size=win,
            rope_theta=10000.0, rms_norm_eps=1e-6, markov_rank=32,
            target_layer_ids=[0, 1, 2], local_layer_ids=[0],
            q_bias=False, o_bias=False, markov_head_type="gru",
        )
        mx.random.seed(5)
        mtp = mtp_mod.Inkling2MTP(mtp_mod.MTPArgs.from_dict(cfg), vocab)
        mtp._embed = nn.Embedding(vocab, H)
        mtp._lm_head = nn.Linear(H, vocab, bias=False)
        mtp._embed.weight = mtp._embed.weight.astype(mx.bfloat16)
        mtp._lm_head.weight = mtp._lm_head.weight.astype(mx.bfloat16)
        mtp._mup = None
        mtp._softcap = None
        mtp._vocab_limit = vocab
        mtp._fold_weight = mx.random.normal((vocab, 32), dtype=mx.float32) * 0.05
        mtp._fold_bias = mx.zeros((vocab,), dtype=mx.float32)
        mtp._fold_mode = "f32"
        mtp._fuse_alpha = [mx.ones((3,), dtype=mx.float32) / 3.0 for _ in range(nlayers + 1)]
        mtp.reset()

        taps0 = mx.random.normal((44, 3, H), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
        mtp.observe(taps0, mx.arange(44, dtype=mx.int32), start_pos=0)
        mtp.stage_f_rnn(taps0[-1])
        pos = 44
        for step in range(4):
            toks = mtp.draft_tokens(step % vocab, pos)
            mx.eval(toks)
            assert toks.shape == (block - 1,)
            t_step = mx.random.normal((3, 3, H), dtype=mx.bfloat16) * mx.array(0.2, dtype=mx.bfloat16)
            mtp.observe(t_step, pos + mx.arange(3, dtype=mx.int32), start_pos=pos)
            mtp.stage_f_rnn(t_step[-1])
            pos += 3
        assert mtp._ctx_len == win and mtp._ctx_k[0].shape[2] == win + block
        print(f"PASS Inkling2MTP preallocated ring + causal mask across window={win}", flush=True)
    finally:
        for mn in added_stubs:
            sys.modules.pop(mn, None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args, _ = ap.parse_known_args()
    if args.require_runtime:
        run_runtime_checks(require_runtime=True)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Wave7EMtpKv8ContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    run_runtime_checks(require_runtime=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
