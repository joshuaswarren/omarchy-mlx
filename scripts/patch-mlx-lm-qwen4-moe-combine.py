#!/usr/bin/env python3
"""Route qwen4_exp SparseMoeBlock expert combine to the Vulkan fast ops.
Prefill with more than 16 token rows combines routed and shared experts
without storing the routed BF16 intermediate.

Idempotent patch for mlx-lm builds that ship
mlx_lm/models/qwen4_exp/layers.py; the patcher is a no-op where the
file or the class is absent (older pins). The fused route is
bit-exact with the composed (e * w).sum(-2).astype chain it replaces
and composes back to the same ops on wheels without
mx.fast.inkling_moe_combine, so applying it everywhere is safe.
Kill switch MLX_OMARCHY_MOE_COMBINE=0. Usage: python3
patch-mlx-lm-qwen4-moe-combine.py /path/to/venv
"""
import pathlib
import sys

OLD = """        out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)"""
OLD_PREV = """        expert_states = self.switch_mlp(x, idx)
        if (
            os.environ.get("MLX_OMARCHY_MOE_COMBINE", "1") != "0"
            and hasattr(mx.fast, "inkling_moe_combine")
            and expert_states.dtype == mx.bfloat16
            and w.dtype == mx.float32
            and x.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            out = mx.fast.inkling_moe_combine(expert_states, w)
        else:
            out = (expert_states * w[..., None]).sum(axis=-2).astype(x.dtype)
        return out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)"""
OLD_SHARED = """        expert_states = self.switch_mlp(x, idx)
        if (
            os.environ.get("MLX_OMARCHY_MOE_COMBINE", "1") != "0"
            and hasattr(mx.fast, "inkling_moe_combine")
            and expert_states.dtype == mx.bfloat16
            and w.dtype == mx.float32
            and x.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            out = mx.fast.inkling_moe_combine(expert_states, w)
        else:
            out = (expert_states * w[..., None]).sum(axis=-2).astype(x.dtype)
        shared_gate = self.shared_expert_gate(x)
        shared_expert = self.shared_expert(x)
        if (
            os.environ.get("MLX_OMARCHY_MOE_COMBINE", "1") != "0"
            and hasattr(mx.fast, "moe_shared_residual")
            and out.dtype == mx.bfloat16
            and shared_expert.dtype == mx.bfloat16
            and shared_gate.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            return mx.fast.moe_shared_residual(out, shared_expert, shared_gate)
        return out + mx.sigmoid(shared_gate) * shared_expert"""


NEW = OLD_SHARED.replace(
    "        expert_states = self.switch_mlp(x, idx)\n",
    """        expert_states = self.switch_mlp(x, idx)
        if (
            os.environ.get("MLX_OMARCHY_MOE_COMBINE", "1") != "0"
            and hasattr(mx.fast, "qwen4_moe_combine_shared")
            and expert_states.dtype == x.dtype == mx.bfloat16
            and w.dtype == mx.float32
            and mx.default_device() == mx.gpu
        ):
            shared_gate = self.shared_expert_gate(x)
            shared_expert = self.shared_expert(x)
            return mx.fast.qwen4_moe_combine_shared(expert_states, w, shared_expert, shared_gate)
""",
    1,
)


def with_os_import(text: str) -> str | None:
    if "\nimport os\n" in text or text.startswith("import os\n"):
        return text
    lines = text.splitlines(keepends=True)
    last_import = max(
        (i for i, line in enumerate(lines) if line.startswith(("import ", "from "))),
        default=-1,
    )
    if last_import < 0:
        return None
    lines.insert(last_import + 1, "import os\n")
    return "".join(lines)


def main() -> int:
    venv = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        print("moe-combine: no site-packages under", venv, "- skipped")
        return 0
    target = site / "mlx_lm" / "models" / "qwen4_exp" / "layers.py"
    if not target.exists():
        print("moe-combine: no qwen4_exp/layers.py - skipped")
        return 0
    text = target.read_text()
    if NEW in text:
        print("moe-combine: already applied")
        return 0
    src = next((body for body in (OLD, OLD_PREV, OLD_SHARED) if body in text), None)
    if src is None:
        print("moe-combine: SparseMoeBlock body drifted; left stock")
        return 0
    text = with_os_import(text)
    if text is None:
        print("moe-combine: no import line to anchor 'import os'; left stock")
        return 1
    target.write_text(text.replace(src, NEW, 1))
    print("moe-combine: applied to", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
