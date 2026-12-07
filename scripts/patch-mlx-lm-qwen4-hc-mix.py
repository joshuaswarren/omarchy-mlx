#!/usr/bin/env python3
"""Route qwen4_exp GatedResidual (hyper-connection mixer) to
mx.fast.hc_residual_mix (fused HcMixDownGate + HcMixUpCombine pair).

Idempotent patch for mlx-lm builds that ship
mlx_lm/models/qwen4_exp/layers.py; the patcher is a no-op where the
file or the class is absent (older pins). The fused route is decode
geometry only: one row, bf16, Q8-g64 affine mixers, use_combine
(checkpoint inject rows present). Every other shape or dtype keeps the
composed path, and a wheel without mx.fast.hc_residual_mix composes
the same ops, so applying it everywhere is safe. Kill switch
MLX_OMARCHY_HC_MIX=0. Usage: python3
patch-mlx-lm-qwen4-hc-mix.py /path/to/venv
"""
import os
import pathlib
import sys

OLD = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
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
NEW = """    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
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
    if NEW in text:
        print("hc-mix: already applied")
        return 0
    if OLD not in text:
        print("hc-mix: GatedResidual body drifted; left stock")
        return 0
    if "\nimport os\n" not in text and not text.startswith("import os\n"):
        text = text.replace("import math\n", "import math\nimport os\n", 1)
    target.write_text(text.replace(OLD, NEW, 1))
    print("hc-mix: applied to", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
