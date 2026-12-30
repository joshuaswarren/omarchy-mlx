# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, parity, and dispatch-accounting tests for stock mlx-lm auto-routes.

Exercises the real overlay shims (``mlx._omarchy_gdn_route`` and
``mlx._omarchy_qwen4_route``) against:
- stock ``mlx_lm.layers.recurrent`` (upstream ba37bdb7 / 0.33+ layout) and
  ``mlx_lm.models.gated_delta`` (0.31.3 / 0.32.x layout),
- verbatim vendored ``qwen4_exp/layers.py`` and ``qwen4_exp/model.py``,
- upstream ``_hc_combine`` ``GatedResidual`` layout,
- pre-patched ``qwen4_exp/layers.py`` (verifying zero double-wrapping), and
- full 40-layer Qwen4-35B-A3B (30 GDN + 10 full-attn + 40 MoE) decode op/sync
  accounting.

Stdlib + pytest only (no Apple GPU or CMake build required).
"""

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GDN_SHIM = REPO / "overlay" / "python" / "mlx" / "_omarchy_gdn_route.py"
QWEN4_SHIM = REPO / "overlay" / "python" / "mlx" / "_omarchy_qwen4_route.py"
VENDOR_QWEN4 = (
    REPO / "scripts" / "vendor" / "mlx_lm_qwen4_exp" / "models" / "qwen4_exp"
)
PATCH_HC = REPO / "scripts" / "patch-mlx-lm-qwen4-hc-mix.py"
PATCH_MOE = REPO / "scripts" / "patch-mlx-lm-qwen4-moe-combine.py"


_MLX_CORE_STUB = textwrap.dedent(
    """
    calls = []
    sigmoid_calls = []

    bfloat16 = "bf16"
    float16 = "f16"
    float32 = "f32"
    int32 = "i32"
    int64 = "i64"
    bool_ = "bool"
    Dtype = str
    inf = float("inf")

    class _Metal:
        @staticmethod
        def is_available():
            return False

    metal = _Metal()

    gpu = object()
    cpu = object()
    _device = gpu


    def default_device():
        return _device


    def set_default_device(dev):
        global _device
        _device = dev


    class array:
        def __init__(self, shape, dtype=bfloat16, tag="arr"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.tag = tag

        @property
        def ndim(self):
            return len(self.shape)

        @property
        def size(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def astype(self, dt):
            return array(self.shape, dt, f"astype({self.tag},{dt})")

        def reshape(self, *shape):
            if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
                shape = tuple(shape[0])
            known = 1
            neg = -1
            for i, d in enumerate(shape):
                if d == -1:
                    neg = i
                else:
                    known *= d
            out = list(shape)
            if neg >= 0:
                out[neg] = self.size // known if known else 0
            return array(tuple(out), self.dtype, self.tag)

        def transpose(self, *axes):
            if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
                axes = tuple(axes[0])
            sh = tuple(self.shape[a] for a in axes)
            return array(sh, self.dtype, self.tag)

        def mean(self, axis=-1):
            ax = axis if axis >= 0 else self.ndim + axis
            sh = self.shape[:ax] + self.shape[ax + 1 :]
            return array(sh, self.dtype, f"mean({self.tag})")

        def sum(self, axis=-1, keepdims=False):
            ax = axis if axis >= 0 else self.ndim + axis
            if keepdims:
                sh = self.shape[:ax] + (1,) + self.shape[ax + 1 :]
            else:
                sh = self.shape[:ax] + self.shape[ax + 1 :]
            return array(sh, self.dtype, f"sum({self.tag})")

        def __getitem__(self, key):
            if (
                isinstance(key, tuple)
                and len(key) >= 2
                and key[0] == slice(None)
                and isinstance(key[1], slice)
                and key[1] == slice(-1, None, None)
            ):
                return array(
                    (self.shape[0], 1) + self.shape[2:],
                    self.dtype,
                    f"last({self.tag})",
                )
            if isinstance(key, tuple) and key and key[0] is Ellipsis:
                last = key[-1]
                if isinstance(last, slice):
                    start = last.start or 0
                    stop = self.shape[-1] if last.stop is None else last.stop
                    return array(
                        self.shape[:-1] + (max(0, stop - start),),
                        self.dtype,
                        self.tag,
                    )
                if last is None:
                    return array(self.shape + (1,), self.dtype, self.tag)
            return array(self.shape, self.dtype, self.tag)

        def __neg__(self):
            return array(self.shape, self.dtype, self.tag)

        def __add__(self, other):
            return array(self.shape, self.dtype, f"add({self.tag})")

        def __mul__(self, other):
            return array(self.shape, self.dtype, f"mul({self.tag})")

        def __rmul__(self, other):
            return array(self.shape, self.dtype, f"rmul({self.tag})")

        def __truediv__(self, other):
            return array(self.shape, self.dtype, f"div({self.tag})")


    class _Fast:
        @staticmethod
        def gated_delta_update(q, k, v, g, beta, state, mask):
            calls.append(("gated_delta_update", q.shape, v.shape))
            return [array(v.shape, q.dtype, "gdu_y"), state]

        @staticmethod
        def gated_delta_update_raw(q, k, v, a, b, A_log, dt_bias, state, mask):
            calls.append(("gated_delta_update_raw", q.shape, v.shape))
            return [array(v.shape, q.dtype, "gdu_raw_y"), state]

        @staticmethod
        def hc_residual_mix(
            hyper,
            norm_w,
            wd,
            sd,
            bd,
            wu,
            su,
            bu,
            lowrank,
            hc,
            eps,
        ):
            calls.append(("hc_residual_mix", hyper.shape, lowrank, hc))
            d = hyper.shape[-1] // hc
            mixed = array(hyper.shape[:-1] + (d,), hyper.dtype, "hc_mixed")
            inject = array(hyper.shape[:-1] + (hc,), hyper.dtype, "hc_inject")
            return mixed, inject

        @staticmethod
        def hc_inject(hyper, x, inject, hc):
            calls.append(("hc_inject", hyper.shape, x.shape, hc))
            return array(hyper.shape, hyper.dtype, "hc_inj_out")

        @staticmethod
        def inkling_moe_combine(expert_states, weights):
            calls.append(("inkling_moe_combine", expert_states.shape, weights.shape))
            sh = expert_states.shape[:-2] + (expert_states.shape[-1],)
            return array(sh, expert_states.dtype, "moe_comb")

        @staticmethod
        def moe_shared_residual(out, shared_expert, shared_gate):
            calls.append(("moe_shared_residual", out.shape, shared_gate.shape))
            return array(out.shape, out.dtype, "moe_shr_out")

        @staticmethod
        def rms_norm(x, weight, eps=1e-6):
            calls.append(("rms_norm", x.shape))
            return array(x.shape, x.dtype, "rms")


    fast = _Fast()


    def sigmoid(x):
        sigmoid_calls.append(x)
        return array(x.shape, x.dtype, "sig")


    def zeros(shape, dtype=bfloat16):
        if isinstance(shape, int):
            shape = (shape,)
        return array(shape, dtype, "zeros")


    def ones(shape, dtype=bfloat16):
        if isinstance(shape, int):
            shape = (shape,)
        return array(shape, dtype, "ones")


    def compile(fn=None, **_kw):
        if fn is None:
            return lambda f: f
        return fn


    def repeat(x, n, axis=-2):
        ax = axis if axis >= 0 else x.ndim + axis
        sh = list(x.shape)
        sh[ax] *= n
        return array(tuple(sh), x.dtype, "repeat")


    def argpartition(x, kth, axis=-1):
        return array(x.shape, int32, "argpart")


    def stop_gradient(x):
        return x


    def take_along_axis(x, idx, axis=-1):
        return array(idx.shape, x.dtype, "take")


    def softmax(x, axis=-1):
        return array(x.shape, x.dtype, "softmax")


    def concatenate(xs, axis=1):
        return array(xs[0].shape, xs[0].dtype, "concat")


    def contiguous(x):
        return x


    def split(x, indices_or_sections, axis=-1):
        if isinstance(indices_or_sections, int):
            d = x.shape[-1] // indices_or_sections
            return [
                array(x.shape[:-1] + (d,), x.dtype, "split")
                for _ in range(indices_or_sections)
            ]
        i0, i1 = indices_or_sections
        return (
            array(x.shape[:-1] + (i0,), x.dtype, "q"),
            array(x.shape[:-1] + (i1 - i0,), x.dtype, "k"),
            array(x.shape[:-1] + (x.shape[-1] - i1,), x.dtype, "v"),
        )


    def tile(x, reps):
        sh = tuple(a * b for a, b in zip(x.shape, reps))
        return array(sh, x.dtype, "tile")
    """
)

_MLX_NN_STUB = textwrap.dedent(
    """
    import mlx.core as mx


    class Module:
        def __init__(self):
            self.training = False

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            self.training = False
            return self


    class Linear(Module):
        def __init__(self, in_dims, out_dims, bias=False):
            super().__init__()
            self.in_dims = in_dims
            self.out_dims = out_dims
            self.calls = []

        def __call__(self, x):
            self.calls.append(x.shape)
            return mx.array(x.shape[:-1] + (self.out_dims,), x.dtype, "linear")


    class QuantizedLinear(Module):
        def __init__(
            self,
            in_dims,
            out_dims,
            *,
            group_size=64,
            bits=4,
            mode="affine",
            has_biases=True,
        ):
            super().__init__()
            self.in_dims = in_dims
            self.out_dims = out_dims
            self.group_size = group_size
            self.bits = bits
            self.mode = mode
            self.weight = mx.array((out_dims, in_dims // 8), mx.int32, "qw")
            self.scales = mx.array((out_dims, in_dims // group_size), mx.bfloat16, "qs")
            self.biases = (
                mx.array((out_dims, in_dims // group_size), mx.bfloat16, "qb")
                if has_biases
                else None
            )
            self.calls = []

        def __call__(self, x):
            self.calls.append(x.shape)
            return mx.array(x.shape[:-1] + (self.out_dims,), x.dtype, "qlinear")


    class Embedding(Module):
        def __init__(self, vocab_size, dims):
            super().__init__()
            self.vocab_size = vocab_size
            self.dims = dims
            self.as_linear_calls = []

        def __call__(self, ids):
            return mx.array(ids.shape + (self.dims,), mx.bfloat16, "emb")

        def as_linear(self, x):
            self.as_linear_calls.append(x.shape)
            return mx.array(x.shape[:-1] + (self.vocab_size,), x.dtype, "tied_logits")


    class Conv1d(Module):
        def __init__(self, in_c, out_c, **kw):
            super().__init__()
            self.out_c = out_c

        def __call__(self, x):
            return mx.array((x.shape[0], 1, self.out_c), x.dtype, "conv")


    class RoPE(Module):
        def __init__(self, dims, **kw):
            super().__init__()

        def __call__(self, x, offset=0):
            return x


    def silu(x):
        return mx.array(x.shape, x.dtype, "silu")
    """
)

_RECURRENT_STUB = textwrap.dedent(
    """
    import mlx.core as mx

    compute_g_calls = []
    ops_calls = []


    def compute_g(A_log, a, dt_bias):
        compute_g_calls.append((A_log, a, dt_bias))
        return mx.array(a.shape, mx.float32, "g")


    def gated_delta_ops(q, k, v, g, beta, state, mask=None):
        ops_calls.append((q.shape, v.shape))
        return mx.array(v.shape, q.dtype, "ops_y"), state


    def gated_delta_update(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state=None,
        mask=None,
        *,
        use_kernel=True,
        lower_bound=None,
        allow_neg_eigval=False,
    ):
        beta = mx.sigmoid(b)
        g = compute_g(A_log, a, dt_bias)
        if state is None:
            state = mx.zeros(
                (q.shape[0], v.shape[-2], v.shape[-1], q.shape[-1]),
                dtype=mx.float32,
            )
        return gated_delta_ops(q, k, v, g, beta, state, mask)


    def normalize_qk(q, k, *, inv_scale, eps):
        rms_eps = eps * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)
        return q, k
    """
)

_MLX_LM_BASE_STUB = textwrap.dedent(
    """
    from dataclasses import fields


    class BaseModelArgs:
        @classmethod
        def from_dict(cls, params):
            valid = {f.name for f in fields(cls) if f.init}
            return cls(**{k: v for k, v in params.items() if k in valid})


    def create_attention_mask(h, cache=None):
        return None


    def create_ssm_mask(h, cache=None):
        return None


    def scaled_dot_product_attention(q, k, v, cache=None, scale=1.0, mask=None):
        return q


    def quantized_scaled_dot_product_attention(q, k, v, *, scale, mask, group_size, bits):
        # Imported by tiled prefill, but these route fixtures use dense KV.
        raise AssertionError("unexpected quantized attention in a dense route")
    """
)

_MLX_LM_CACHE_STUB = textwrap.dedent(
    """
    class KVCache:
        def __init__(self):
            self.offset = 0


    class CacheList:
        def __init__(self, *caches):
            self.caches = list(caches)

        def __getitem__(self, idx):
            return self.caches[idx]


    class ArraysCache:
        def __init__(self, size):
            self.state = [None] * size
            self.lengths = None

        def __getitem__(self, idx):
            return self.state[idx]

        def __setitem__(self, idx, val):
            self.state[idx] = val

        def advance(self, n):
            pass
    """
)

_MLX_LM_SWITCH_STUB = textwrap.dedent(
    """
    import mlx.core as mx
    import mlx.nn as nn


    class SwitchGLU(nn.Module):
        def __init__(self, input_dims, hidden_dims, num_experts):
            super().__init__()
            self.input_dims = input_dims
            self.calls = []

        def __call__(self, x, indices):
            self.calls.append((x.shape, indices.shape))
            top_k = indices.shape[-1]
            return mx.array(
                x.shape[:-1] + (top_k, self.input_dims),
                x.dtype,
                "switch_out",
            )
    """
)

_UPSTREAM_GATED_RESIDUAL_LAYERS = textwrap.dedent(
    """
    import mlx.core as mx
    import mlx.nn as nn


    def _hc_combine(normed, up, inject_raw, hc):
        mixed = (mx.sigmoid(up) * normed).mean(axis=-2)
        inject = 2 * mx.sigmoid(inject_raw / hc)
        return mixed, inject


    class RMSNorm(nn.Module):
        def __init__(self, dim, *, group_size=None, eps=1e-6):
            super().__init__()
            self.weight = mx.ones((dim,), mx.bfloat16)
            self.eps = eps
            self.group_size = group_size

        def __call__(self, x):
            return mx.fast.rms_norm(x, self.weight, eps=self.eps)


    class GatedResidual(nn.Module):
        def __init__(self, d=64, hc=4, lowrank=16, *, use_combine=True):
            super().__init__()
            self.hc = hc
            self.d = d
            self.lowrank = lowrank
            self.use_combine = use_combine
            hc_dim = hc * d
            self.hc_norm = RMSNorm(hc_dim, group_size=d, eps=1e-6)
            down = lowrank + (hc if use_combine else 0)
            self.input_mix_weight_down = nn.QuantizedLinear(hc_dim, down, group_size=64, bits=4)
            self.input_mix_weight_up = nn.QuantizedLinear(lowrank, hc_dim, group_size=64, bits=4)

        def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
            normed = self.hc_norm(hyper)
            down = self.input_mix_weight_down(normed)
            up = self.input_mix_weight_up(nn.silu(down[..., : self.lowrank] / self.hc))
            hs = hyper.shape[:-1]
            mixed, inject = _hc_combine(
                normed.reshape(*hs, self.hc, self.d),
                up.reshape(*hs, self.hc, self.d),
                down[..., self.lowrank :],
                self.hc,
            )
            if not self.use_combine:
                return mixed
            return mixed, inject


    def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
        return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


    class DecoderLayer(nn.Module):
        pass
    """
)


def _stage_package(root: Path, *, use_layers_recurrent: bool = False):
    """Stage stub mlx + stock vendored qwen4_exp tree + real overlay shims."""
    mlx_dir = root / "mlx"
    mlx_dir.mkdir(parents=True)
    (mlx_dir / "__init__.py").write_text("")
    (mlx_dir / "core.py").write_text(_MLX_CORE_STUB)
    (mlx_dir / "nn.py").write_text(_MLX_NN_STUB)
    (mlx_dir / "_omarchy_gdn_route.py").write_text(GDN_SHIM.read_text())
    (mlx_dir / "_omarchy_qwen4_route.py").write_text(QWEN4_SHIM.read_text())

    mlxlm = root / "mlx_lm"
    models = mlxlm / "models"
    models.mkdir(parents=True)
    (mlxlm / "__init__.py").write_text("")
    (models / "__init__.py").write_text("")
    (models / "base.py").write_text(_MLX_LM_BASE_STUB)
    (models / "cache.py").write_text(_MLX_LM_CACHE_STUB)
    (models / "switch_layers.py").write_text(_MLX_LM_SWITCH_STUB)

    if use_layers_recurrent:
        layers_pkg = mlxlm / "layers"
        layers_pkg.mkdir(parents=True)
        (layers_pkg / "__init__.py").write_text("")
        (layers_pkg / "recurrent.py").write_text(_RECURRENT_STUB)
    else:
        (models / "gated_delta.py").write_text(_RECURRENT_STUB)

    qwen4_dst = models / "qwen4_exp"
    shutil.copytree(VENDOR_QWEN4, qwen4_dst)
    if use_layers_recurrent:
        layers_py = qwen4_dst / "layers.py"
        layers_py.write_text(
            layers_py.read_text().replace(
                "from mlx_lm.models.gated_delta import gated_delta_update",
                "from mlx_lm.layers.recurrent import gated_delta_update",
            )
        )


def _tiny_qwen4_args(config_mod, *, tie_word_embeddings: bool = False):
    return config_mod.ModelArgs.from_dict(
        {
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 128,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10000.0},
                "eos_token_id": 1,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "hc_count": 4,
                "hc_lowrank": 16,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 64,
                "indexer_compress_ratio": 2,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 64,
                "ple_embed_dim": 8,
                "ple_layer_ids": [],
                "tie_word_embeddings": tie_word_embeddings,
            },
        }
    )


def _quantize_hc(gr, nn, *, bits=4, group_size=64, mode="affine", has_biases=True):
    hc_dim = gr.hc * gr.d
    down = gr.lowrank + (gr.hc if gr.use_combine else 0)
    gr.input_mix_weight_down = nn.QuantizedLinear(
        hc_dim,
        down,
        group_size=group_size,
        bits=bits,
        mode=mode,
        has_biases=has_biases,
    )
    gr.input_mix_weight_up = nn.QuantizedLinear(
        gr.lowrank,
        hc_dim,
        group_size=group_size,
        bits=bits,
        mode=mode,
        has_biases=has_biases,
    )


class StockMlxLmQwen4RouteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._root = Path(self._tmp.name)
        self._saved_path = list(sys.path)
        self._saved_meta_path = list(sys.meta_path)
        self._saved_modules = dict(sys.modules)
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "MLX_OMARCHY_NO_GDN_ROUTE",
                "MLX_OMARCHY_NO_QWEN4_ROUTE",
                "MLX_OMARCHY_HC_MIX",
                "MLX_OMARCHY_MOE_COMBINE",
                "MLX_OMARCHY_FULL_LOGITS",
            )
        }
        self.addCleanup(self._restore)
        for k in self._saved_env:
            os.environ.pop(k, None)

    def _restore(self):
        sys.path[:] = self._saved_path
        sys.meta_path[:] = self._saved_meta_path
        for name in list(sys.modules):
            if name.split(".")[0] in ("mlx", "mlx_lm"):
                del sys.modules[name]
        sys.modules.update(
            {
                k: v
                for k, v in self._saved_modules.items()
                if k.split(".")[0] in ("mlx", "mlx_lm")
            }
        )
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _activate_root(self, root: Path):
        for name in list(sys.modules):
            if name.split(".")[0] in ("mlx", "mlx_lm"):
                del sys.modules[name]
        sys.path[:] = [str(root)] + self._saved_path

    def test_auto_routes_install_from_gdn_init_on_upstream_layers_recurrent(self):
        _stage_package(self._root, use_layers_recurrent=True)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        importlib.import_module("mlx._omarchy_gdn_route")
        rec = importlib.import_module("mlx_lm.layers.recurrent")
        q4_cfg = importlib.import_module("mlx_lm.models.qwen4_exp.config")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        self.assertIsNotNone(
            getattr(rec.gated_delta_update, "_omarchy_route", None)
        )
        self.assertIsNotNone(
            getattr(q4_layers.GatedResidual.__call__, "_omarchy_route", None)
        )
        self.assertIsNotNone(getattr(q4_layers._inject, "_omarchy_route", None))
        self.assertIsNotNone(
            getattr(q4_layers.SparseMoeBlock.__call__, "_omarchy_route", None)
        )

        args = _tiny_qwen4_args(q4_cfg).text
        gdn = q4_layers.GatedDeltaNet(args)
        x = mx.array((1, 1, args.hidden_size), mx.bfloat16, "x")
        mx.calls.clear()
        gdn(x)
        ops = [c[0] for c in mx.calls]
        self.assertIn("gated_delta_update_raw", ops)
        self.assertEqual(rec.compute_g_calls, [])
        self.assertEqual(rec.ops_calls, [])

        gr = q4_layers.GatedResidual(args)
        _quantize_hc(gr, nn, bits=4)
        hyper = mx.array((1, 1, args.hc_count * args.hidden_size), mx.bfloat16)
        mx.calls.clear()
        mixed, inject = gr(hyper)
        self.assertEqual([c[0] for c in mx.calls], ["hc_residual_mix"])
        self.assertEqual(mixed.shape, (1, 1, args.hidden_size))
        self.assertEqual(inject.shape, (1, 1, args.hc_count))

        mx.calls.clear()
        injected = q4_layers._inject(hyper, mixed, inject)
        self.assertEqual([c[0] for c in mx.calls], ["hc_inject"])
        self.assertEqual(injected.shape, hyper.shape)

        moe = q4_layers.SparseMoeBlock(args)
        mx.calls.clear()
        moe_out = moe(x)
        self.assertEqual(
            [c[0] for c in mx.calls],
            ["inkling_moe_combine", "moe_shared_residual"],
        )
        self.assertEqual(moe_out.shape, x.shape)

    def test_already_imported_qwen4_rebinds_gdn_and_wraps_layers(self):
        _stage_package(self._root, use_layers_recurrent=True)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        q4_cfg = importlib.import_module("mlx_lm.models.qwen4_exp.config")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        # Simulate importing mlx._omarchy_gdn_route AFTER qwen4_exp.layers.
        importlib.import_module("mlx._omarchy_gdn_route")

        args = _tiny_qwen4_args(q4_cfg).text
        gdn = q4_layers.GatedDeltaNet(args)
        mx.calls.clear()
        gdn(mx.array((1, 1, args.hidden_size), mx.bfloat16))
        self.assertIn("gated_delta_update_raw", [c[0] for c in mx.calls])
        self.assertIsNotNone(
            getattr(q4_layers.GatedResidual.__call__, "_omarchy_route", None)
        )

    def test_upstream_hc_combine_layout_routes_and_guards_fall_back(self):
        _stage_package(self._root, use_layers_recurrent=False)
        (
            self._root / "mlx_lm" / "models" / "qwen4_exp" / "layers.py"
        ).write_text(_UPSTREAM_GATED_RESIDUAL_LAYERS)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        importlib.import_module("mlx._omarchy_gdn_route")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        gr = q4_layers.GatedResidual(d=64, hc=4, lowrank=16, use_combine=True)
        hyper1 = mx.array((1, 1, 256), mx.bfloat16)
        hyper8 = mx.array((1, 8, 256), mx.bfloat16)
        hyper9 = mx.array((1, 9, 256), mx.bfloat16)

        mx.calls.clear()
        gr(hyper1)
        gr(hyper8)
        self.assertEqual(
            [c[0] for c in mx.calls],
            ["hc_residual_mix", "hc_residual_mix"],
        )

        # > 8 rows falls back to composed path.
        mx.calls.clear()
        gr(hyper9)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])

        # use_combine=False (final hyper_connection_mixer) falls back.
        gr_final = q4_layers.GatedResidual(
            d=64, hc=4, lowrank=16, use_combine=False
        )
        mx.calls.clear()
        gr_final(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])

        # Non-affine / unsupported bits / training / CPU / kill switch fall back.
        _quantize_hc(gr, nn, bits=2)
        mx.calls.clear()
        gr(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])

        _quantize_hc(gr, nn, bits=8, mode="mxfp4")
        mx.calls.clear()
        gr(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])

        _quantize_hc(gr, nn, bits=8, mode="affine")
        mx.calls.clear()
        gr(hyper1)
        self.assertEqual([c[0] for c in mx.calls], ["hc_residual_mix"])

        gr.train(True)
        mx.calls.clear()
        gr(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])
        gr.eval()

        os.environ["MLX_OMARCHY_HC_MIX"] = "0"
        mx.calls.clear()
        gr(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])
        os.environ.pop("MLX_OMARCHY_HC_MIX")

        mx.set_default_device(mx.cpu)
        mx.calls.clear()
        gr(hyper1)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])

    def test_kill_switches_are_independent_and_disable_cleanly(self):
        _stage_package(self._root, use_layers_recurrent=True)
        self._activate_root(self._root)

        os.environ["MLX_OMARCHY_NO_GDN_ROUTE"] = "1"
        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        importlib.import_module("mlx._omarchy_gdn_route")
        rec = importlib.import_module("mlx_lm.layers.recurrent")
        q4_cfg = importlib.import_module("mlx_lm.models.qwen4_exp.config")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        # NO_GDN_ROUTE=1 disables GDN hook only; Qwen4 HC/MoE hooks stay active.
        self.assertIsNone(
            getattr(rec.gated_delta_update, "_omarchy_route", None)
        )
        self.assertIsNotNone(
            getattr(q4_layers.GatedResidual.__call__, "_omarchy_route", None)
        )

        args = _tiny_qwen4_args(q4_cfg).text
        moe = q4_layers.SparseMoeBlock(args)
        x = mx.array((1, 1, args.hidden_size), mx.bfloat16)

        os.environ["MLX_OMARCHY_MOE_COMBINE"] = "0"
        mx.calls.clear()
        moe(x)
        self.assertEqual(mx.calls, [])
        os.environ.pop("MLX_OMARCHY_MOE_COMBINE")

        os.environ["MLX_OMARCHY_NO_QWEN4_ROUTE"] = "1"
        gr = q4_layers.GatedResidual(args)
        _quantize_hc(gr, nn, bits=4)
        mx.calls.clear()
        gr(mx.array((1, 1, args.hc_count * args.hidden_size), mx.bfloat16))
        moe(x)
        self.assertNotIn("hc_residual_mix", [c[0] for c in mx.calls])
        self.assertNotIn("inkling_moe_combine", [c[0] for c in mx.calls])
        self.assertNotIn("moe_shared_residual", [c[0] for c in mx.calls])

    def test_prepatched_disk_layers_are_not_double_wrapped(self):
        venv_root = self._root / "venv"
        site = venv_root / "lib" / "python3.11" / "site-packages"
        _stage_package(site, use_layers_recurrent=False)

        for patcher in (PATCH_HC, PATCH_MOE):
            res = subprocess.run(
                [sys.executable, str(patcher), str(venv_root)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

        self._activate_root(site)
        importlib.import_module("mlx.core")
        importlib.import_module("mlx._omarchy_gdn_route")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        self.assertIsNone(
            getattr(q4_layers.GatedResidual.__call__, "_omarchy_route", None)
        )
        self.assertIsNone(getattr(q4_layers._inject, "_omarchy_route", None))
        self.assertIsNone(
            getattr(q4_layers.SparseMoeBlock.__call__, "_omarchy_route", None)
        )

    def test_model_cached_prefill_last_logits_and_full_logits_guards(self):
        _stage_package(self._root, use_layers_recurrent=True)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        importlib.import_module("mlx._omarchy_gdn_route")
        q4_cfg = importlib.import_module("mlx_lm.models.qwen4_exp.config")
        q4_model = importlib.import_module("mlx_lm.models.qwen4_exp.model")

        self.assertIsNotNone(
            getattr(q4_model.Model.__call__, "_omarchy_route", None)
        )

        args = _tiny_qwen4_args(q4_cfg, tie_word_embeddings=False)
        model = q4_model.Model(args)
        model.model = lambda ids, cache=None, emb=None: mx.array(
            (ids.shape[0], ids.shape[1], args.text.hidden_size),
            mx.bfloat16,
            "hidden",
        )
        prompt = mx.array((1, 64), mx.int32, "prompt")
        cache = [object()]

        # Cached prefill (S=64): slices hidden to S=1 before lm_head.
        out_cached = model(prompt, cache=cache)
        self.assertEqual(out_cached.shape, (1, 1, args.text.vocab_size))
        self.assertEqual(model.lm_head.calls[-1], (1, 1, args.text.hidden_size))

        # cache=None (scoring/perplexity/training): keeps full S=64 logits.
        out_uncached = model(prompt, cache=None)
        self.assertEqual(out_uncached.shape, (1, 64, args.text.vocab_size))
        self.assertEqual(
            model.lm_head.calls[-1], (1, 64, args.text.hidden_size)
        )

        # MLX_OMARCHY_FULL_LOGITS=1 (verify pass / opt-out): keeps full S=64 logits.
        os.environ["MLX_OMARCHY_FULL_LOGITS"] = "1"
        out_full = model(prompt, cache=cache)
        self.assertEqual(out_full.shape, (1, 64, args.text.vocab_size))
        self.assertEqual(
            model.lm_head.calls[-1], (1, 64, args.text.hidden_size)
        )
        os.environ.pop("MLX_OMARCHY_FULL_LOGITS")

        # Single-token decode (S=1): does not wrap in an extra slice.
        tok = mx.array((1, 1), mx.int32, "tok")
        out_dec = model(tok, cache=cache)
        self.assertEqual(out_dec.shape, (1, 1, args.text.vocab_size))
        self.assertEqual(model.lm_head.calls[-1], (1, 1, args.text.hidden_size))

        # Tied embeddings head also slices cached prefill.
        tied_args = _tiny_qwen4_args(q4_cfg, tie_word_embeddings=True)
        tied_model = q4_model.Model(tied_args)
        tied_embed = tied_model.model.embed_tokens
        tied_model.model = lambda ids, cache=None, emb=None: mx.array(
            (ids.shape[0], ids.shape[1], tied_args.text.hidden_size),
            mx.bfloat16,
            "hidden",
        )
        tied_model.model.embed_tokens = tied_embed
        out_tied = tied_model(prompt, cache=cache)
        self.assertEqual(out_tied.shape, (1, 1, tied_args.text.vocab_size))
        self.assertEqual(
            tied_embed.as_linear_calls[-1], (1, 1, tied_args.text.hidden_size)
        )

    def test_qwen4_35b_40layer_decode_dispatch_accounting(self):
        """Full 40-layer Qwen4-35B-A3B decode geometry (30 GDN + 10 full-attn
        + 40 MoE + 80 GatedResidual + 80 _inject): verify every fused fast op
        fires across all 40 layers with zero gated_delta_ops fallbacks and zero
        dead compute_g/sigmoid traces."""
        _stage_package(self._root, use_layers_recurrent=True)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        importlib.import_module("mlx._omarchy_gdn_route")
        rec = importlib.import_module("mlx_lm.layers.recurrent")
        q4_cfg = importlib.import_module("mlx_lm.models.qwen4_exp.config")
        q4_layers = importlib.import_module("mlx_lm.models.qwen4_exp.layers")

        cfg = q4_cfg.ModelArgs.from_dict(
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "hidden_size": 64,
                    "num_hidden_layers": 40,
                    "full_attention_interval": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "vocab_size": 128,
                    "rms_norm_eps": 1e-6,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "eos_token_id": 1,
                    "num_experts": 16,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 16,
                    "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4,
                    "hc_count": 4,
                    "hc_lowrank": 16,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 16,
                    "indexer_budget": 64,
                    "indexer_compress_ratio": 2,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 64,
                    "ple_embed_dim": 8,
                    "ple_layer_ids": [],
                },
            }
        ).text

        layers = [q4_layers.DecoderLayer(cfg, layer_idx=i) for i in range(40)]
        for layer in layers:
            _quantize_hc(layer.attn_hyper_connection, nn, bits=4)
            _quantize_hc(layer.mlp_hyper_connection, nn, bits=4)

        h = mx.array((1, 1, cfg.hc_count * cfg.hidden_size), mx.bfloat16)
        ids = mx.array((1, 1), mx.int32)

        # Arm A: unrouted stock behavior (both auto-routes disabled).
        os.environ["MLX_OMARCHY_NO_GDN_ROUTE"] = "1"
        os.environ["MLX_OMARCHY_NO_QWEN4_ROUTE"] = "1"
        mx.calls.clear()
        mx.sigmoid_calls.clear()
        rec.compute_g_calls.clear()
        rec.ops_calls.clear()
        cur = h
        for layer in layers:
            cur = layer(cur, mask=None, conv_mask=None, cache=None, ids=ids)
        unrouted_counts = {}
        for c in mx.calls:
            unrouted_counts[c[0]] = unrouted_counts.get(c[0], 0) + 1
        self.assertEqual(len(rec.ops_calls), 30)
        self.assertEqual(len(rec.compute_g_calls), 30)
        self.assertEqual(unrouted_counts.get("gated_delta_update_raw", 0), 0)
        self.assertEqual(unrouted_counts.get("hc_residual_mix", 0), 0)
        self.assertEqual(unrouted_counts.get("hc_inject", 0), 0)
        self.assertEqual(unrouted_counts.get("inkling_moe_combine", 0), 0)
        self.assertEqual(unrouted_counts.get("moe_shared_residual", 0), 0)

        # Arm B: stock mlx-lm with auto-routes active (default ON).
        os.environ.pop("MLX_OMARCHY_NO_GDN_ROUTE")
        os.environ.pop("MLX_OMARCHY_NO_QWEN4_ROUTE")
        mx.calls.clear()
        mx.sigmoid_calls.clear()
        rec.compute_g_calls.clear()
        rec.ops_calls.clear()
        cur = h
        for layer in layers:
            cur = layer(cur, mask=None, conv_mask=None, cache=None, ids=ids)
        routed_counts = {}
        for c in mx.calls:
            routed_counts[c[0]] = routed_counts.get(c[0], 0) + 1

        self.assertEqual(len(rec.ops_calls), 0)
        self.assertEqual(len(rec.compute_g_calls), 0)
        self.assertEqual(routed_counts.get("gated_delta_update_raw", 0), 30)
        self.assertEqual(routed_counts.get("hc_residual_mix", 0), 80)
        self.assertEqual(routed_counts.get("hc_inject", 0), 80)
        self.assertEqual(routed_counts.get("inkling_moe_combine", 0), 40)
        self.assertEqual(routed_counts.get("moe_shared_residual", 0), 40)

    def test_real_installed_mlxlm_gated_delta_source_routes_cleanly(self):
        """If stock mlx_lm is installed in the test environment, copy its real
        models/gated_delta.py source verbatim and verify _omarchy_gdn_route
        intercepts decode and GQA prefill cleanly."""
        orig_path = sys.path
        try:
            sys.path = self._saved_path
            spec = importlib.util.find_spec("mlx_lm")
        finally:
            sys.path = orig_path
        if spec is None or spec.origin is None:
            self.skipTest("mlx_lm not installed in this Python environment")
        real_gd = Path(spec.origin).parent / "models" / "gated_delta.py"
        if not real_gd.exists():
            self.skipTest("installed mlx_lm has no models/gated_delta.py")
        src = real_gd.read_text()
        if "gated_delta_update_raw" in src:
            self.skipTest("installed mlx_lm is already patched with _raw")

        _stage_package(self._root, use_layers_recurrent=False)
        (self._root / "mlx_lm" / "models" / "gated_delta.py").write_text(src)
        self._activate_root(self._root)

        mx = importlib.import_module("mlx.core")
        importlib.import_module("mlx._omarchy_gdn_route")
        gd = importlib.import_module("mlx_lm.models.gated_delta")

        self.assertIsNotNone(
            getattr(gd.gated_delta_update, "_omarchy_route", None)
        )
        q_dec = mx.array((1, 1, 16, 128), mx.bfloat16)
        v_dec = mx.array((1, 1, 32, 128), mx.bfloat16)
        a_dec = mx.array((1, 1, 32), mx.bfloat16)
        st = mx.array((1, 32, 128, 128), mx.float32)
        mx.calls.clear()
        mx.sigmoid_calls.clear()
        out, st_out = gd.gated_delta_update(
            q_dec,
            q_dec,
            v_dec,
            a=a_dec,
            b=a_dec,
            A_log=mx.ones((32,), mx.bfloat16),
            dt_bias=mx.ones((32,), mx.bfloat16),
            state=st,
            use_kernel=True,
            lower_bound=None,
            allow_neg_eigval=False,
        )
        self.assertEqual([c[0] for c in mx.calls], ["gated_delta_update_raw"])
        self.assertEqual(mx.sigmoid_calls, [])
        self.assertEqual(out.shape, v_dec.shape)
        self.assertIs(st_out, st)

        # Prefill T=16 with Hk=16, Hv=32 repeats q/k to 32 heads.
        q_pf = mx.array((1, 16, 16, 128), mx.bfloat16)
        v_pf = mx.array((1, 16, 32, 128), mx.bfloat16)
        a_pf = mx.array((1, 16, 32), mx.bfloat16)
        mx.exp = lambda x: mx.array(x.shape, mx.float32, "exp")
        nn = importlib.import_module("mlx.nn")

        nn.softplus = lambda x: mx.array(x.shape, mx.float32, "softplus")
        mx.calls.clear()
        gd.gated_delta_update(
            q_pf,
            q_pf,
            v_pf,
            a=a_pf,
            b=a_pf,
            A_log=mx.ones((32,), mx.bfloat16),
            dt_bias=mx.ones((32,), mx.bfloat16),
            state=st,
            use_kernel=True,
        )
        self.assertEqual(mx.calls[-1][0], "gated_delta_update")
        self.assertEqual(mx.calls[-1][1], (1, 16, 32, 128))


if __name__ == "__main__":
    unittest.main()
