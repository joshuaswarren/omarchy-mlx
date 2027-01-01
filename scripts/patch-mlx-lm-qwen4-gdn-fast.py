#!/usr/bin/env python3
"""Route qwen4_exp GatedDeltaNet (30/40 layers of Qwen4-35B-A3B) through
omarchy-mlx's fused Vulkan GDN primitives:

- normalize_qk -> mx.fast.rms_norm_scaled (all B >= 1, S >= 1, bf16 GPU)
- RMSNormGated (silu) -> mx.fast.rms_norm_gated (all B >= 1, S >= 1, bf16 GPU)
- GatedDeltaNet decode B == 1, S == 1 -> mx.fast.gdn_conv_delta_update
  (single dispatch for conv + silu + qk-norm + gated-delta + optional gated norm,
  plus automatic in_proj_a/b fold on supported Vulkan devices; mode 2 when silu
  and mode 1 + self.norm when sigmoid)
- GatedDeltaNet decode B >= 1, S == 1 -> mx.fast.gdn_conv_update with F4
  qk-norm epilogue (fuses concat + state update + conv1d + silu + q/k norm into
  one dispatch across all batch sizes B = 1, 2, 4, ...)

Idempotent patch for mlx-lm builds that ship mlx_lm/models/qwen4_exp/layers.py;
no-op where the file or target anchors are absent. Every site checks
mx.default_device() == mx.gpu and hasattr(mx.fast, ...), so CPU and older
wheels run the exact stock composed path unchanged.
Opt-in flag (w71 point 2 on PR #3002: the fused path ships OFF until a
full-model real-kernel greedy receipt lands on a Vulkan device; flip to 1
with that receipt):
  MLX_OMARCHY_QWEN4_GDN_FAST=1   enables the fused path (default 0 = stock)
  MLX_OMARCHY_GDN_CONV_DELTA=0   disables single-dispatch conv+delta fusion
  MLX_OMARCHY_GDN_QKNORM_FUSE=0  disables F4 q/k norm epilogue in conv update

Usage: python3 patch-mlx-lm-qwen4-gdn-fast.py /path/to/venv
"""
from __future__ import annotations

import pathlib
import sys

RESOLVER_MARKER = "def _qwen4_gdn_conv_delta_default_mode():"

RESOLVER_BLOCK = """def _qwen4_gdn_conv_delta_default_mode():
    \"\"\"Per-chip default for mx.fast.gdn_conv_delta_update ("0", "1", or "2").\"\"\"
    try:
        import ctypes

        base = os.path.dirname(mx.__file__)
        for candidate in (os.path.join(base, "lib", "libmlx.so"), mx.__file__):
            try:
                lib = ctypes.CDLL(candidate)
                lib.mlx_omarchy_gdn_conv_delta_default.restype = ctypes.c_int
                mode = int(lib.mlx_omarchy_gdn_conv_delta_default())
                return {0: "0", 1: "1", 2: "2"}.get(mode, "0")
            except (OSError, AttributeError):
                continue
    except Exception:
        pass
    return "0"


_QWEN4_GDN_CONV_DELTA_DEFAULT = _qwen4_gdn_conv_delta_default_mode()


"""

NORM_QK_OLD = """    rms_eps = eps * inv_scale**2
    q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
    k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
    return q, k"""

NORM_QK_NEW = """    rms_eps = eps * inv_scale**2
    if (
        os.environ.get("MLX_OMARCHY_QWEN4_GDN_FAST", "0") != "0"
        and q.dtype == mx.bfloat16
        and k.dtype == mx.bfloat16
        and mx.default_device() == mx.gpu
        and hasattr(mx.fast, "rms_norm_scaled")
    ):
        q = mx.fast.rms_norm_scaled(q, None, inv_scale * inv_scale, rms_eps)
        k = mx.fast.rms_norm_scaled(k, None, inv_scale, rms_eps)
        return q, k
    q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
    k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
    return q, k"""

GATED_NORM_OLD = """    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return (out * act(gate.astype(mx.float32))).astype(x.dtype)"""

GATED_NORM_NEW = """    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        if (
            self.activation != "sigmoid"
            and os.environ.get("MLX_OMARCHY_QWEN4_GDN_FAST", "0") != "0"
            and x.dtype == mx.bfloat16
            and gate.dtype == mx.bfloat16
            and self.weight.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
            and hasattr(mx.fast, "rms_norm_gated")
        ):
            return mx.fast.rms_norm_gated(x, gate, self.weight, self.eps)
        act = mx.sigmoid if self.activation == "sigmoid" else nn.silu
        out = mx.fast.rms_norm(x, self.weight, eps=self.eps)
        return (out * act(gate.astype(mx.float32))).astype(x.dtype)"""

GDN_CALL_OLD = """        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)

        q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

        state = cache[1] if cache is not None else None
        out, state = gated_delta_update(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=state,
            mask=mask,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)

        return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))"""

GDN_CALL_NEW = """        gdn_fast = (
            os.environ.get("MLX_OMARCHY_QWEN4_GDN_FAST", "0") != "0"
            and not self.training
            and mask is None
            and S == 1
            and cache is not None
            and cache.lengths is None
            and conv_state.dtype == mx.bfloat16
            and mixed_qkv.dtype == mx.bfloat16
            and self.conv1d.weight.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        )
        gdn_fuse = os.environ.get("MLX_OMARCHY_GDN_CONV_DELTA") or _QWEN4_GDN_CONV_DELTA_DEFAULT
        if (
            gdn_fast
            and B == 1
            and gdn_fuse in ("1", "2")
            and cache[1] is not None
            and self.dk == 128
            and self.dv == 128
            and self.conv_kernel_size == 4
            and self.n_v >= self.n_k
            and self.n_v % self.n_k == 0
            and hasattr(mx.fast, "gdn_conv_delta_update")
        ):
            inv_scale = self.dk**-0.5
            rms_eps = 1e-6 * (inv_scale**2)
            use_norm = (
                gdn_fuse == "2"
                and self.norm.activation != "sigmoid"
                and z.dtype == mx.bfloat16
                and self.norm.weight.dtype == mx.bfloat16
            )
            out, state, new_conv_state = mx.fast.gdn_conv_delta_update(
                conv_state,
                mixed_qkv,
                self.conv1d.weight,
                a,
                b,
                self.A_log,
                self.dt_bias,
                cache[1],
                self.key_dim,
                inv_scale * inv_scale,
                inv_scale,
                rms_eps,
                *((z, self.norm.weight, self.norm.eps) if use_norm else ()),
            )
            cache[0] = new_conv_state
            cache[1] = state
            cache.advance(S)
            if not use_norm:
                out = self.norm(out, gate=z)
            return self.out_proj(out.reshape(B, S, -1))

        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        qknorm_fused = False
        if gdn_fast and hasattr(mx.fast, "gdn_conv_update"):
            if (
                os.environ.get("MLX_OMARCHY_GDN_QKNORM_FUSE", "1") != "0"
                and self.dk == 128
                and self.key_dim % 256 == 0
                and (B * self.conv_dim) % 256 == 0
            ):
                inv_scale = self.dk**-0.5
                conv_out, new_state = mx.fast.gdn_conv_update(
                    conv_state,
                    mixed_qkv,
                    self.conv1d.weight,
                    activate=True,
                    qk_key_dim=self.key_dim,
                    qk_scale_q=inv_scale * inv_scale,
                    qk_scale_k=inv_scale,
                    qk_eps=1e-6 * (inv_scale**2),
                )
                qknorm_fused = True
            else:
                conv_out, new_state = mx.fast.gdn_conv_update(
                    conv_state, mixed_qkv, self.conv1d.weight, activate=True
                )
            cache[0] = new_state
        else:
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                cache[0] = _keep_last(conv_input, n=n_keep, lengths=cache.lengths)
            conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)

        if not qknorm_fused:
            q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)

        state = cache[1] if cache is not None else None
        out, state = gated_delta_update(
            q,
            k,
            v,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            state=state,
            mask=mask,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)

        return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))"""


def patch_text(text: str) -> tuple[str, str]:
    if (
        RESOLVER_MARKER in text
        and NORM_QK_NEW in text
        and GATED_NORM_NEW in text
        and GDN_CALL_NEW in text
    ):
        return text, "already applied"

    out = text
    if "\nimport os\n" not in out and not out.startswith("import os\n"):
        lines = out.splitlines(keepends=True)
        last_import = -1
        for i, line in enumerate(lines):
            if line.startswith(("import ", "from ")):
                last_import = i
        if last_import < 0:
            raise RuntimeError("no import line to anchor 'import os'")
        lines.insert(last_import + 1, "import os\n")
        out = "".join(lines)

    if RESOLVER_MARKER not in out:
        anchor = "def normalize_qk(\n"
        if out.count(anchor) != 1:
            raise RuntimeError("normalize_qk anchor not unique")
        out = out.replace(anchor, RESOLVER_BLOCK + anchor, 1)

    for name, old, new in (
        ("normalize_qk", NORM_QK_OLD, NORM_QK_NEW),
        ("RMSNormGated", GATED_NORM_OLD, GATED_NORM_NEW),
        ("GatedDeltaNet", GDN_CALL_OLD, GDN_CALL_NEW),
    ):
        if new in out:
            continue
        if out.count(old) != 1:
            raise RuntimeError(f"{name} body drifted")
        out = out.replace(old, new, 1)

    return out, "applied"


def main() -> int:
    venv = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        print("qwen4-gdn-fast: no site-packages under", venv, "- skipped")
        return 0
    target = site / "mlx_lm" / "models" / "qwen4_exp" / "layers.py"
    if not target.exists():
        print("qwen4-gdn-fast: no qwen4_exp/layers.py - skipped")
        return 0
    text = target.read_text(encoding="utf-8")
    try:
        updated, status = patch_text(text)
    except RuntimeError as exc:
        print(f"qwen4-gdn-fast: {exc}; left stock")
        return 0
    if status == "already applied":
        print("qwen4-gdn-fast: already applied")
        return 0
    target.write_text(updated, encoding="utf-8")
    print("qwen4-gdn-fast: applied to", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
