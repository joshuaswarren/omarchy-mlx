#!/usr/bin/env python3
"""Route qwen4_exp GatedResidual and _inject to mx.fast.hc_residual_mix,
mx.fast.hc_combine and mx.fast.hc_inject (fused HcMixDownGate +
HcMixUpCombine, HcCombine and HcInject).

Idempotent patch for mlx-lm builds that ship
mlx_lm/models/qwen4_exp/layers.py; the patcher is a no-op where the
file or the class is absent (older pins). Supports both Q4-g64 and
Q8-g64 affine mixers on decode and multi-row verify geometry (1..8 rows,
bf16, use_combine), the bf16 GPU combine behind the up projection for
every other row count (vendored layers only), and bf16 GPU _inject
across all sequence lengths.
Every other shape or dtype keeps the composed path, and a wheel without
the ops composes the same ops, so applying it everywhere is safe.
Kill switch MLX_OMARCHY_HC_MIX=0. Usage: python3
patch-mlx-lm-qwen4-hc-mix.py /path/to/venv
"""
import pathlib
import sys

OLD_VENDORED = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return mixed
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed, inject"""

NEW_VENDORED = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        w_down = self.input_mix_weight_down
        w_up = self.input_mix_weight_up
        hd = self.hc * self.d
        if (
            self.use_combine
            and os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_residual_mix")
            and hyper.dtype == mx.bfloat16
            and self.hc_norm.weight.dtype == mx.bfloat16
            and hyper.size > 0
            and hyper.size <= 8 * hd
            and hyper.size % hd == 0
            and isinstance(w_down, nn.QuantizedLinear)
            and isinstance(w_up, nn.QuantizedLinear)
            and getattr(w_down, "mode", "affine") == "affine"
            and getattr(w_up, "mode", "affine") == "affine"
            and w_down.biases is not None
            and w_up.biases is not None
            and w_down.group_size == 64
            and w_up.group_size == 64
            and w_down.bits in (4, 8)
            and w_up.bits in (4, 8)
            and mx.default_device() == mx.gpu
        ):
            return mx.fast.hc_residual_mix(
                hyper,
                self.hc_norm.weight,
                w_down.weight,
                w_down.scales,
                w_down.biases,
                w_up.weight,
                w_up.scales,
                w_up.biases,
                self.lowrank,
                self.hc,
                self.hc_norm.eps,
            )
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        if not self.use_combine:
            return mixed
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed, inject"""

OLD_TAIL = """        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
"""

NEW_TAIL = """        up = self.input_mix_weight_up(w)
        if (
            os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_combine")
            and up.dtype == mx.bfloat16
            and normed.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            mixed = mx.fast.hc_combine(up, normed, self.hc)
        else:
            w = mx.sigmoid(up).reshape(*up.shape[:-1], self.hc, self.d)
            mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
"""

# A venv patched before mx.fast.hc_combine has the first form.
NEW_VENDORED_PREV = NEW_VENDORED
NEW_VENDORED = NEW_VENDORED_PREV.replace(OLD_TAIL, NEW_TAIL)

OLD_UPSTREAM = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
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
        return mixed, inject"""

OLD_UPSTREAM_PREV = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        w_down = self.input_mix_weight_down
        w_up = self.input_mix_weight_up
        if (
            self.use_combine
            and os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_residual_mix")
            and hyper.dtype == mx.bfloat16
            and hyper.size == self.hc * self.d
            and isinstance(w_down, nn.QuantizedLinear)
            and isinstance(w_up, nn.QuantizedLinear)
            and w_down.group_size == 64
            and w_up.group_size == 64
            and w_down.bits == 8
            and w_up.bits == 8
            and mx.default_device() == mx.gpu
        ):
            return mx.fast.hc_residual_mix(
                hyper,
                self.hc_norm.weight,
                w_down.weight,
                w_down.scales,
                w_down.biases,
                w_up.weight,
                w_up.scales,
                w_up.biases,
                self.lowrank,
                self.hc,
                self.hc_norm.eps,
            )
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
        return mixed, inject"""

NEW_UPSTREAM = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        w_down = self.input_mix_weight_down
        w_up = self.input_mix_weight_up
        hd = self.hc * self.d
        if (
            self.use_combine
            and os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
            and hasattr(mx.fast, "hc_residual_mix")
            and hyper.dtype == mx.bfloat16
            and self.hc_norm.weight.dtype == mx.bfloat16
            and hyper.size > 0
            and hyper.size <= 8 * hd
            and hyper.size % hd == 0
            and isinstance(w_down, nn.QuantizedLinear)
            and isinstance(w_up, nn.QuantizedLinear)
            and getattr(w_down, "mode", "affine") == "affine"
            and getattr(w_up, "mode", "affine") == "affine"
            and w_down.biases is not None
            and w_up.biases is not None
            and w_down.group_size == 64
            and w_up.group_size == 64
            and w_down.bits in (4, 8)
            and w_up.bits in (4, 8)
            and mx.default_device() == mx.gpu
        ):
            return mx.fast.hc_residual_mix(
                hyper,
                self.hc_norm.weight,
                w_down.weight,
                w_down.scales,
                w_down.biases,
                w_up.weight,
                w_up.scales,
                w_up.biases,
                self.lowrank,
                self.hc,
                self.hc_norm.eps,
            )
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
        return mixed, inject"""

OLD_INJECT = """def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    \"\"\"Add `x` to every hyper-connection stream, scaled per stream.\"\"\"
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)"""

NEW_INJECT = """def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    \"\"\"Add `x` to every hyper-connection stream, scaled per stream.\"\"\"
    if (
        os.environ.get("MLX_OMARCHY_HC_MIX", "1") != "0"
        and hasattr(mx.fast, "hc_inject")
        and hyper.dtype == mx.bfloat16
        and x.dtype == mx.bfloat16
        and inject.dtype == mx.bfloat16
        and hyper.size > 0
        and mx.default_device() == mx.gpu
        and inject.ndim >= 1
        and x.ndim >= 1
        and hyper.ndim >= 1
        and hyper.shape[-1] == inject.shape[-1] * x.shape[-1]
    ):
        return mx.fast.hc_inject(hyper, x, inject, inject.shape[-1])
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)"""


def _ensure_import_os(text: str) -> str:
    if "\nimport os\n" in text or text.startswith("import os\n"):
        return text
    lines = text.splitlines(keepends=True)
    last_import = -1
    for i, line in enumerate(lines):
        if line.startswith(("import ", "from ")):
            last_import = i
    if last_import >= 0:
        lines.insert(last_import + 1, "import os\n")
        return "".join(lines)
    return "import os\n" + text


def main() -> int:
    venv = pathlib.Path(sys.argv[1])
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        print("hc-mix: no site-packages under", venv, "- skipped")
        return 0
    target = site / "mlx_lm" / "models" / "qwen4_exp" / "layers.py"
    if not target.exists():
        print("hc-mix: no qwen4_exp/layers.py - skipped")
        return 0
    text = target.read_text()
    changed = False

    if NEW_VENDORED in text or NEW_UPSTREAM in text:
        gr_status = "already"
    elif OLD_VENDORED in text:
        text = text.replace(OLD_VENDORED, NEW_VENDORED, 1)
        changed = True
        gr_status = "applied"
    elif NEW_VENDORED_PREV in text:
        text = text.replace(NEW_VENDORED_PREV, NEW_VENDORED, 1)
        changed = True
        gr_status = "applied"
    elif OLD_UPSTREAM in text:
        text = text.replace(OLD_UPSTREAM, NEW_UPSTREAM, 1)
        changed = True
        gr_status = "applied"
    elif OLD_UPSTREAM_PREV in text:
        text = text.replace(OLD_UPSTREAM_PREV, NEW_UPSTREAM, 1)
        changed = True
        gr_status = "applied"
    else:
        gr_status = "drifted"

    if NEW_INJECT in text:
        inj_status = "already"
    elif OLD_INJECT in text:
        text = text.replace(OLD_INJECT, NEW_INJECT, 1)
        changed = True
        inj_status = "applied"
    else:
        inj_status = "drifted"

    if changed:
        text = _ensure_import_os(text)
        target.write_text(text)
        print("hc-mix: applied to", target)
    elif gr_status == "already" and inj_status in ("already", "drifted"):
        print("hc-mix: already applied")
    else:
        print("hc-mix: GatedResidual body drifted; left stock")
    return 0


if __name__ == "__main__":
    sys.exit(main())
