# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, idempotency, routing, and numerical parity tests for
scripts/patch-mlx-lm-qwen4-gdn-fast.py."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
VENDOR_LAYERS = (
    REPO / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models" / "qwen4_exp" / "layers.py"
)
PATCH_GDN = REPO / "scripts" / "patch-mlx-lm-qwen4-gdn-fast.py"
PATCH_HC = REPO / "scripts" / "patch-mlx-lm-qwen4-hc-mix.py"
PATCH_MOE = REPO / "scripts" / "patch-mlx-lm-qwen4-moe-combine.py"
APPLY_SCRIPT = REPO / "scripts" / "apply-mlx-lm-patches.sh"


class Qwen4GdnFastPatchContract(unittest.TestCase):
    def _make_venv(self, layers_src: str):
        td = tempfile.TemporaryDirectory()
        venv = pathlib.Path(td.name)
        target = (
            venv
            / "lib"
            / "python3.12"
            / "site-packages"
            / "mlx_lm"
            / "models"
            / "qwen4_exp"
            / "layers.py"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(layers_src, encoding="utf-8")
        return td, venv, target

    def test_apply_idempotent_and_chains_with_hc_and_moe_patchers(self):
        td, venv, target = self._make_venv(VENDOR_LAYERS.read_text(encoding="utf-8"))
        try:
            for script in (PATCH_HC, PATCH_MOE, PATCH_GDN):
                r = subprocess.run(
                    [sys.executable, str(script), str(venv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("applied", r.stdout, script.name)

            patched = target.read_text(encoding="utf-8")
            self.assertIn("mx.fast.rms_norm_scaled(", patched)
            self.assertIn("mx.fast.rms_norm_gated(", patched)
            self.assertIn("mx.fast.gdn_conv_delta_update(", patched)
            self.assertIn("mx.fast.gdn_conv_update(", patched)
            self.assertIn("qk_eps=1e-6 * (inv_scale**2)", patched)
            self.assertIn("rms_eps = 1e-6 * (inv_scale**2)", patched)
            compile(patched, str(target), "exec")

            for script in (PATCH_HC, PATCH_MOE, PATCH_GDN):
                r2 = subprocess.run(
                    [sys.executable, str(script), str(venv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("already applied", r2.stdout, script.name)
            self.assertEqual(target.read_text(encoding="utf-8"), patched)
        finally:
            td.cleanup()

    def test_registered_in_apply_script_after_vendored_install(self):
        text = APPLY_SCRIPT.read_text(encoding="utf-8")
        self.assertIn('python3 "$ROOT/scripts/patch-mlx-lm-qwen4-gdn-fast.py" "$VENV"', text)
        idx_install = text.index('bash "$ROOT/scripts/install-vendored-mlx-lm-models.sh" "$VENV"')
        idx_gdn = text.index('python3 "$ROOT/scripts/patch-mlx-lm-qwen4-gdn-fast.py" "$VENV"')
        self.assertGreater(idx_gdn, idx_install)

    def test_routing_and_parity_against_composed_ops(self):
        if importlib.util.find_spec("mlx.core") is None:
            self.skipTest("requires mlx.core")
        import mlx.core as mx
        import mlx.nn as nn

        # Verify patched layers.py imports cleanly and dispatches all 4 fused
        # entry points with exact shapes/eps when GPU + mx.fast hooks are active,
        # while producing identical outputs to MLX_OMARCHY_QWEN4_GDN_FAST=0.
        spec = importlib.util.spec_from_file_location("patch_gdn", PATCH_GDN)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        patched_src, status = mod.patch_text(VENDOR_LAYERS.read_text(encoding="utf-8"))
        self.assertEqual(status, "applied")

        calls = []

        def fake_rms_norm_scaled(x, weight, scale, eps):
            calls.append(("rms_norm_scaled", tuple(x.shape), float(scale), float(eps)))
            return (scale * mx.fast.rms_norm(x, weight, eps)).astype(x.dtype)

        def fake_rms_norm_gated(x, gate, weight, eps):
            calls.append(("rms_norm_gated", tuple(x.shape), float(eps)))
            y = mx.fast.rms_norm(x, weight, eps)
            return (y * nn.silu(gate.astype(mx.float32))).astype(x.dtype)

        def fake_gdn_conv_update(
            conv_state, x, w, *, activate=False, qk_key_dim=0, qk_scale_q=1.0, qk_scale_k=1.0, qk_eps=0.0
        ):
            calls.append(("gdn_conv_update", tuple(x.shape), bool(activate), int(qk_key_dim), float(qk_eps)))
            conv_in = mx.concatenate([conv_state, x], axis=1)
            new_state = mx.contiguous(conv_in[:, -(w.shape[1] - 1) :])
            # Exact depthwise conv1d matching nn.Conv1d(C, C, K, groups=C, bias=False)
            out = mx.conv1d(conv_in, w, groups=w.shape[0])
            if activate:
                out = nn.silu(out)
            if qk_key_dim > 0:
                B, S, _ = out.shape
                q, k, v = mx.split(out, [qk_key_dim, 2 * qk_key_dim], axis=-1)
                q = fake_rms_norm_scaled(q.reshape(B, S, -1, 128), None, qk_scale_q, qk_eps).reshape(B, S, -1)
                k = fake_rms_norm_scaled(k.reshape(B, S, -1, 128), None, qk_scale_k, qk_eps).reshape(B, S, -1)
                out = mx.concatenate([q, k, v], axis=-1)
            return out, new_state

        def fake_gated_delta_update(q, k, v, *, a, b, A_log, dt_bias, state=None, mask=None, use_kernel=True):
            B, S, Hk, Dk = q.shape
            Hv, Dv = v.shape[2], v.shape[3]
            if state is None:
                state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
            # Deterministic lightweight delta step for parity testing
            g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a.astype(mx.float32) + dt_bias.astype(mx.float32)))
            beta = mx.sigmoid(b.astype(mx.float32))
            rep = Hv // Hk
            q_e = mx.repeat(q, rep, axis=2) if rep > 1 else q
            k_e = mx.repeat(k, rep, axis=2) if rep > 1 else k
            outs = []
            for t in range(S):
                qt = q_e[:, t].astype(mx.float32)
                kt = k_e[:, t].astype(mx.float32)
                vt = v[:, t].astype(mx.float32)
                gt = g[:, t, :, None, None]
                bt = beta[:, t, :, None]
                state = state * gt
                kv_mem = (state * kt[:, :, None, :]).sum(axis=-1)
                delta = (vt - kv_mem) * bt
                state = state + delta[:, :, :, None] * kt[:, :, None, :]
                ot = (state * qt[:, :, None, :]).sum(axis=-1)
                outs.append(ot[:, None].astype(q.dtype))
            return mx.concatenate(outs, axis=1), state

        def fake_gdn_conv_delta_update(
            conv_state, qkv, w, a, b, A_log, dt_bias, state, key_dim, sq, sk, qk_eps, *norm_args
        ):
            calls.append(("gdn_conv_delta_update", tuple(qkv.shape), len(norm_args), float(qk_eps)))
            conv_out, new_conv = fake_gdn_conv_update(
                conv_state, qkv, w, activate=True, qk_key_dim=key_dim, qk_scale_q=sq, qk_scale_k=sk, qk_eps=qk_eps
            )
            B = qkv.shape[0]
            q, k, v = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
            q = q.reshape(B, 1, key_dim // 128, 128)
            k = k.reshape(B, 1, key_dim // 128, 128)
            v = v.reshape(B, 1, -1, 128)
            out, new_state = fake_gated_delta_update(
                q, k, v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state
            )
            if norm_args:
                z, nw, neps = norm_args
                out = fake_rms_norm_gated(out, z, nw, neps)
            return out, new_state, new_conv

        # Build isolated module namespace executing patched layers.py
        saved_mods = {}
        stub_names = [
            "mlx_lm",
            "mlx_lm.models",
            "mlx_lm.models.base",
            "mlx_lm.models.switch_layers",
            "mlx_lm.models.gated_delta",
            "mlx_lm.models.qwen4_exp",
            "mlx_lm.models.qwen4_exp._sparse_attention",
            "mlx_lm.models.qwen4_exp.config",
        ]
        for n in stub_names:
            saved_mods[n] = sys.modules.get(n)
            sys.modules[n] = types.ModuleType(n)
        base = sys.modules["mlx_lm.models.base"]
        base.scaled_dot_product_attention = lambda *a, **k: None
        base.quantized_scaled_dot_product_attention = base.scaled_dot_product_attention
        sys.modules["mlx_lm.models.switch_layers"].SwitchGLU = object
        sys.modules["mlx_lm.models.gated_delta"].gated_delta_update = fake_gated_delta_update
        sys.modules["mlx_lm.models.qwen4_exp.config"].TextArgs = object

        ns = {"__name__": "mlx_lm.models.qwen4_exp.layers"}
        orig_default_device = mx.default_device
        orig_fast = {
            k: getattr(mx.fast, k, None)
            for k in ("rms_norm_scaled", "rms_norm_gated", "gdn_conv_update", "gdn_conv_delta_update")
        }
        saved_env = dict(os.environ)
        try:
            exec(compile(patched_src, "patched_qwen4_layers.py", "exec"), ns)
            mx.default_device = lambda: mx.gpu
            mx.fast.rms_norm_scaled = fake_rms_norm_scaled
            mx.fast.rms_norm_gated = fake_rms_norm_gated
            mx.fast.gdn_conv_update = fake_gdn_conv_update
            mx.fast.gdn_conv_delta_update = fake_gdn_conv_delta_update

            class FakeCache:
                def __init__(self, c0, c1):
                    self.d = [c0, c1]
                    self.lengths = None
                def __getitem__(self, i): return self.d[i]
                def __setitem__(self, i, v): self.d[i] = v
                def advance(self, n): pass

            mx.random.seed(11)
            for act in ("silu", "sigmoid"):
                args = types.SimpleNamespace(
                    hidden_size=128,
                    linear_num_key_heads=2,
                    linear_num_value_heads=4,
                    linear_key_head_dim=128,
                    linear_value_head_dim=128,
                    linear_conv_kernel_dim=4,
                    output_gate_type=act,
                    rms_norm_eps=1e-6,
                )
                gdn = ns["GatedDeltaNet"](args)
                gdn.set_dtype(mx.bfloat16)
                gdn.eval()
                mx.eval(gdn.parameters())

                # 1) B=1, S=1 decode (hits gdn_conv_delta_update: mode 2 for silu, mode 1 for sigmoid)
                x1 = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
                c0 = mx.random.normal((1, 3, gdn.conv_dim)).astype(mx.bfloat16)
                c1 = mx.random.normal((1, 4, 128, 128)).astype(mx.float32) * 0.1
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "0"
                ref_c = FakeCache(c0, c1)
                ref1 = gdn(x1, None, ref_c)
                mx.eval(ref1, ref_c[0], ref_c[1])

                calls.clear()
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "1"
                os.environ["MLX_OMARCHY_GDN_CONV_DELTA"] = "2"
                fast_c = FakeCache(c0, c1)
                got1 = gdn(x1, None, fast_c)
                mx.eval(got1, fast_c[0], fast_c[1])
                self.assertTrue(any(c[0] == "gdn_conv_delta_update" for c in calls), calls)
                expected_norm_args = 3 if act == "silu" else 0
                cd_call = next(c for c in calls if c[0] == "gdn_conv_delta_update")
                self.assertEqual(cd_call[2], expected_norm_args)
                self.assertAlmostEqual(cd_call[3], 1e-6 / 128.0, places=12)
                self.assertLessEqual(mx.max(mx.abs(ref1.astype(mx.float32) - got1.astype(mx.float32))).item(), 1e-2)
                self.assertTrue(mx.array_equal(ref_c[0], fast_c[0]).item())

                # 2) B=4, S=1 batched decode (hits gdn_conv_update with F4 qk-norm epilogue!)
                x4 = mx.random.normal((4, 1, 128)).astype(mx.bfloat16)
                c0_4 = mx.random.normal((4, 3, gdn.conv_dim)).astype(mx.bfloat16)
                c1_4 = mx.random.normal((4, 4, 128, 128)).astype(mx.float32) * 0.1
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "0"
                ref_c4 = FakeCache(c0_4, c1_4)
                ref4 = gdn(x4, None, ref_c4)
                mx.eval(ref4, ref_c4[0], ref_c4[1])

                calls.clear()
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "1"
                fast_c4 = FakeCache(c0_4, c1_4)
                got4 = gdn(x4, None, fast_c4)
                mx.eval(got4, fast_c4[0], fast_c4[1])
                conv_calls = [c for c in calls if c[0] == "gdn_conv_update"]
                self.assertEqual(len(conv_calls), 1, calls)
                self.assertEqual(conv_calls[0][3], gdn.key_dim)
                self.assertEqual(
                    any(c[0] == "rms_norm_gated" for c in calls),
                    act == "silu",
                )
                self.assertLessEqual(mx.max(mx.abs(ref4.astype(mx.float32) - got4.astype(mx.float32))).item(), 1e-2)

                # 3) B=2, S=8 prefill (hits rms_norm_scaled + silu rms_norm_gated!)
                xp = mx.random.normal((2, 8, 128)).astype(mx.bfloat16)
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "0"
                refp = gdn(xp, None, None)
                mx.eval(refp)

                calls.clear()
                os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = "1"
                gotp = gdn(xp, None, None)
                mx.eval(gotp)
                self.assertEqual(sum(1 for c in calls if c[0] == "rms_norm_scaled"), 2)
                self.assertEqual(
                    sum(1 for c in calls if c[0] == "rms_norm_gated"),
                    1 if act == "silu" else 0,
                )
                self.assertLessEqual(mx.max(mx.abs(refp.astype(mx.float32) - gotp.astype(mx.float32))).item(), 1e-2)

                # 4) 64-step autoregressive decode parity (B=1 and B=4): exact token-for-token match!
                proj_head = nn.Linear(128, 32, bias=False)
                proj_head.set_dtype(mx.bfloat16)
                mx.eval(proj_head.parameters())
                for batch in (1, 4):
                    c0_init = mx.zeros((batch, 3, gdn.conv_dim), dtype=mx.bfloat16)
                    c1_init = mx.zeros((batch, 4, 128, 128), dtype=mx.float32)
                    toks_by_mode = {}
                    for mode in ("0", "1"):
                        os.environ["MLX_OMARCHY_QWEN4_GDN_FAST"] = mode
                        os.environ["MLX_OMARCHY_GDN_CONV_DELTA"] = "2"
                        cache = FakeCache(c0_init, c1_init)
                        h = mx.random.normal((batch, 1, 128), key=mx.random.key(77)).astype(mx.bfloat16)
                        seq_toks = []
                        for step in range(64):
                            h = gdn(h, None, cache)
                            logits = proj_head(h[:, 0, :])
                            tok = mx.argmax(logits, axis=-1)
                            mx.eval(tok, h, cache[0], cache[1])
                            seq_toks.append(tuple(int(t) for t in tok.tolist()))
                        toks_by_mode[mode] = seq_toks
                    self.assertEqual(
                        toks_by_mode["1"],
                        toks_by_mode["0"],
                        f"64-step greedy parity mismatch for act={act} batch={batch}",
                    )
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
            mx.default_device = orig_default_device
            for k, v in orig_fast.items():
                if v is None:
                    if hasattr(mx.fast, k):
                        delattr(mx.fast, k)
                else:
                    setattr(mx.fast, k, v)
            for n, old in saved_mods.items():
                if old is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = old


if __name__ == "__main__":
    unittest.main()
