#!/usr/bin/env python3
"""Let the GEMV store-epilogue fold fire on the Qwen3-Next family's decode MLP, and the SG8 tile on its prefill MLP.

mlx_lm's Qwen3NextMLP (Qwen3.5 dense, Qwen3.8, the Qwen3.6 MoE shared expert) calls the
compiled swiglu(gate, up) of mlx_lm/models/activations.py, defined there as swiglu(gate, x) = nn.silu(gate) * x. The compiled function reaches the omarchy backend as ONE Compiled
node, so the backend's SwiGLU store-epilogue fold (fused_chain.cpp: the gate and up GEMVs
compute silu(gate) * up in one dispatch) never matches it: a standalone Swiglu dispatch runs
per layer per token (32 per Qwen3.5-9B decode token). The fold's planner matches eager
Sigmoid and Multiply nodes, so for single-token rows this patch writes the same product as
raw ops: gate * sigmoid(gate) * up. silu is gate * sigmoid(gate) and the product order is
(gate * sigmoid) * up, so the operands and the bf16 rounding sequence equal the compiled
swiglu. Wider decode rows keep the compiled function unchanged.
Prefill rows (128 or more) take the same raw ops where the backend folds gate, up and SwiGLU
into one SG8 Q4 tile (fused_chain.cpp sg8_swiglu_enabled): Q4 group-64 weights, N a multiple of
32, K a multiple of 64; by default on the M1 (G13G) and on the M2 Max for the Qwen3-4B FFN at
2048 or 4096 rows. MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU=1 forces it on both, =0 turns it off.
Multi-token decode rows widen the gate only on explicit opt-in: MLX_OMARCHY_EAGER_SWIGLU_ROWS=N
(1..8, e.g. 8 for speculative decode). The single-row default is unchanged.
MLX_OMARCHY_EAGER_SWIGLU=0 keeps the compiled function for decode too.
Idempotent; refuses unrecognized content. Usage: patch <venv>
"""
import glob
import sys

OLD = """    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); wider rows keep the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0. Multi-token decode rows
        # opt in with MLX_OMARCHY_EAGER_SWIGLU_ROWS=N (1..8). Prefill rows the
        # SG8 Q4 tile folds (MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU) take the same ops.
        rows = x.shape[-2]
        k = x.shape[-1]
        prefill_fold = (
            rows >= 128 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
            and getattr(self.up_proj, "bits", None) == 4
            and getattr(self.up_proj, "group_size", None) == 64
            and (n := self.gate_proj.weight.shape[0]) % 32 == 0
            and self.gate_proj.weight.shape == (n, k // 8)
            and self.up_proj.weight.shape == (n, k // 8)
            and (mode := os.environ.get("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU")) != "0"
            and (device := mx.device_info().get("device_name")) in ("Apple M2 Max (G14C B1)", "Apple M1 (G13G B1)")
            and (mode == "1" or (mode is None and (
                device == "Apple M1 (G13G B1)" or (rows in (2048, 4096) and n == 9728 and k == 2560))))
        )
        if (_EAGER_SWIGLU and rows <= _EAGER_SWIGLU_ROWS) or prefill_fold:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# STQ-4 reports bits=4 but has trellis planes instead of an affine weight.
PREV_BITS_ONLY_UP = NEW.replace('            and getattr(self.up_proj, "group_size", None) == 64\n', "")

# The block this script installed while it read gate_proj.weight on every call, which fails
# on a LoRA-wrapped gate_proj or up_proj: the wrapper has no weight of its own.
PREV_UNGUARDED_NEW = PREV_BITS_ONLY_UP.replace(
    """        k = x.shape[-1]
        prefill_fold = (
            rows >= 128 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
            and getattr(self.up_proj, "bits", None) == 4
            and (n := self.gate_proj.weight.shape[0]) % 32 == 0
""",
    """        n, k = self.gate_proj.weight.shape[0], x.shape[-1]
        prefill_fold = (
            rows >= 128 and n % 32 == 0 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
""",
)

# The block this script installed before prefill rows could take the SG8 tile.
PREV_ROWS_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); wider rows keep the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0. Multi-token decode rows
        # opt in with MLX_OMARCHY_EAGER_SWIGLU_ROWS=N (1..8).
        if _EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed with an unconditional <= 8 row gate.
PREV8_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: decode rows (up to 8 tokens) write silu(gate) * up as
        # raw ops so the backend can fold them into the gate/up dispatch (the
        # compiled swiglu is one opaque node the fold cannot match). Same
        # operands and rounding as swiglu(); wider batches keep the compiled
        # function. Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] <= 8:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed before the row gate covered multi-token decode.
PREV_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); prefill keeps the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] == 1:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

FLAG_ANCHOR = "class Qwen3NextMLP(nn.Module):\n"
FLAG_LINE = '_EAGER_SWIGLU = os.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n'
ROWS_LINE = '_EAGER_SWIGLU_ROWS = min(8, max(1, int(os.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))\n'
FLAG_NEW = FLAG_LINE + ROWS_LINE + "\n\n" + FLAG_ANCHOR
MARKER = "_EAGER_SWIGLU"

venv = sys.argv[1] if len(sys.argv) > 1 else "."
site = glob.glob(venv.rstrip("/") + "/lib/python3*/site-packages/mlx_lm/models")
if not site:
    sys.exit("mlx_lm/models not found under " + venv)
path = site[0] + "/qwen3_next.py"
text = open(path).read()
if MARKER in text:
    if NEW in text and ROWS_LINE in text:
        print("already patched:", path)
        sys.exit(0)
    for prev in (PREV_BITS_ONLY_UP, PREV_UNGUARDED_NEW, PREV_ROWS_NEW, PREV8_NEW, PREV_NEW):
        if text.count(prev) == 1:
            new_text = text.replace(prev, NEW, 1)
            if ROWS_LINE not in new_text:
                if new_text.count(FLAG_LINE) != 1:
                    sys.exit("flag line not unique in " + path + "; refusing to repatch")
                new_text = new_text.replace(FLAG_LINE, FLAG_LINE + ROWS_LINE, 1)
            open(path, "w").write(new_text)
            print("repatched (rows env-gated):", path)
            sys.exit(0)
    sys.exit("patched content not recognized in " + path + "; refusing to patch")
if text.count(OLD) != 1:
    sys.exit("MLP anchor not unique in " + path + "; refusing to patch")
if text.count(FLAG_ANCHOR) != 1:
    sys.exit("class anchor not unique in " + path + "; refusing to patch")
if "\nimport os\n" not in text:
    sys.exit("qwen3_next.py does not import os; refusing to patch")
text = text.replace(FLAG_ANCHOR, FLAG_NEW, 1).replace(OLD, NEW, 1)
open(path, "w").write(text)
print("patched:", path)
