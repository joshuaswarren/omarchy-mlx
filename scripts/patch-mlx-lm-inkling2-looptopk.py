"""LoopSpec draft/verify top_k scheduling for the looped Inkling2 model.

Adds a per-loop-pass expert width to the MoE router: a loop pass listed in
``loop_config["loopspec"]["draft_passes"]`` routes ``draft_top_k`` experts
(default: pass 0 -> top_k 4), the verification passes keep the full
``num_experts_per_tok`` (8). The L1 renormalization still scales to
``route_scale`` (8.0 on Inkling-2), so the draft pass keeps the verify
path's expert mass instead of sagging to half — the draft is only a
proposal; the committed token always comes from the full-k passes.

Anti-freeze guard: the pass index is derived from the visit the layer call
serves (``_LOOP_PASS``, set by ``TextModel._run_layers`` from
``first_visit``), never from a stored routing result. Every router call
recomputes under the current pass's own ``top_k``, so a loop-1 draft
selection cannot be carried — frozen — into loops 2-3.

With no ``loopspec`` section in ``loop_config`` the patched tree is
byte-for-byte the stock path. Idempotent: reports and skips an applied
patch; a file whose anchors drifted is left stock. Usage:
python3 patch-mlx-lm-inkling2-looptopk.py /path/to/venv
"""
import pathlib
import sys

_LAYERS_OLD = """_LAST_NORMED: list[mx.array | None] = [None, None]
"""
_LAYERS_NEW = """_LAST_NORMED: list[mx.array | None] = [None, None]

_LOOP_PASS: list[int | None] = [None]
\"\"\"Loop pass a core-layer call serves, or None outside the looped core.

Set by ``TextModel._run_layers`` from the visit index before each pass and
restored afterwards. ``Inkling2LoopTopKRouter`` reads it per call: routing
is always recomputed under the serving pass's own ``top_k`` — the
anti-freeze guard against a loop-1 draft selection leaking into loops
2-3.\"\"\"
"""

_ROUTER_OLD = """    def __call__(self, hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        if (
            not self.training
            and not _use_kernels()
            and hidden_states.dtype == mx.bfloat16
            and self.weight.dtype == mx.float32
            and self.e_score_correction_bias.dtype == mx.float32
            and hasattr(mx.fast, "inkling_moe_router")
        ):
            indices, weights = mx.fast.inkling_moe_router(
                hidden_states,
                self.weight,
                self.e_score_correction_bias,
                self.top_k,
                self.routed_scaling_factor,
                _ROUTER_SCORE_EPS,
            )
            return indices, weights
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        if not self.training and _use_kernels():
            return expert_routing(
                logits,
                self.e_score_correction_bias,
                top_k=self.top_k,
                multiplier=1.0,
                score_eps=_ROUTER_SCORE_EPS,
                route_scale=self.routed_scaling_factor,
            )
        scores = mx.sigmoid(logits)
        biased = scores + self.e_score_correction_bias
        k = self.top_k
        indices = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
        return indices, weights * self.routed_scaling_factor


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate = TopKRouter(args)
"""
_ROUTER_NEW = """    def _route(
        self, hidden_states: mx.array, top_k: int, route_scale: float
    ) -> tuple[mx.array, mx.array]:
        if (
            not self.training
            and not _use_kernels()
            and hidden_states.dtype == mx.bfloat16
            and self.weight.dtype == mx.float32
            and self.e_score_correction_bias.dtype == mx.float32
            and hasattr(mx.fast, "inkling_moe_router")
        ):
            indices, weights = mx.fast.inkling_moe_router(
                hidden_states,
                self.weight,
                self.e_score_correction_bias,
                top_k,
                route_scale,
                _ROUTER_SCORE_EPS,
            )
            return indices, weights
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        if not self.training and _use_kernels():
            return expert_routing(
                logits,
                self.e_score_correction_bias,
                top_k=top_k,
                multiplier=1.0,
                score_eps=_ROUTER_SCORE_EPS,
                route_scale=route_scale,
            )
        scores = mx.sigmoid(logits)
        biased = scores + self.e_score_correction_bias
        k = top_k
        indices = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + _ROUTER_SCORE_EPS)
        return indices, weights * route_scale

    def __call__(self, hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        return self._route(
            hidden_states, self.top_k, self.routed_scaling_factor
        )


class Inkling2LoopTopKRouter(TopKRouter):
    \"\"\"LoopSpec draft/verify router for the looped core.

    On a draft loop pass (``args.draft_passes``) it selects
    ``args.draft_top_k`` experts; verification passes route the full
    ``num_experts_per_tok``. Either way the L1 renormalization scales to
    ``routed_scaling_factor`` (8.0 on Inkling-2), so the draft keeps the
    verify path's expert mass instead of sagging to half.
    \"\"\"

    def __init__(self, args: TextArgs):
        super().__init__(args)
        self.draft_top_k = getattr(args, "draft_top_k", 0)
        self.draft_passes = frozenset(getattr(args, "draft_passes", ()))

    def __call__(self, hidden_states: mx.array) -> tuple[mx.array, mx.array]:
        loop_pass = _LOOP_PASS[0]
        if (
            self.draft_top_k
            and loop_pass is not None
            and loop_pass in self.draft_passes
        ):
            return self._route(
                hidden_states, self.draft_top_k, self.routed_scaling_factor
            )
        return super().__call__(hidden_states)


class SparseMoeBlock(nn.Module):
    def __init__(self, args: TextArgs):
        super().__init__()
        self.gate = Inkling2LoopTopKRouter(args)
"""

_CONFIG_OLD = """    def __post_init__(self):
        loop = self.loop_config or {}
        self.loop_core = range(loop.get("core_start", 0), loop.get("core_end", 0))
"""
_CONFIG_NEW = """    def __post_init__(self):
        loop = self.loop_config or {}
        self.loop_core = range(loop.get("core_start", 0), loop.get("core_end", 0))
        spec = loop.get("loopspec") or {}
        self.draft_top_k = int(spec.get("draft_top_k", 0) or 0)
        num_passes = int(loop.get("num_passes", 1) or 1)
        # The last pass is always the verification pass; a draft entry for it
        # is dropped rather than let a reduced-k pass commit tokens.
        self.draft_passes = tuple(
            p for p in spec.get("draft_passes", (0,)) if 0 <= p < num_passes - 1
        )
        if not 0 < self.draft_top_k < self.num_experts_per_tok:
            self.draft_top_k = 0
"""

_MODEL_IMPORT_OLD = """from mlx_lm.models.inkling2.layers import (
    BlockAttentionResidual,
    DecoderLayer,
    FullDecoderLayer,
    MessageInput,
    ShortConvolution,
    SlidingDecoderLayer,
    unweighted_rms_norm,
)
"""
_MODEL_IMPORT_NEW = """from mlx_lm.models.inkling2.layers import (
    _LOOP_PASS,
    BlockAttentionResidual,
    DecoderLayer,
    FullDecoderLayer,
    MessageInput,
    ShortConvolution,
    SlidingDecoderLayer,
    unweighted_rms_norm,
)
"""

_RUN_LAYERS_OLD = """        tap_visits = None if capture is None else capture.get("tap_visits", ())
        for i, (layer, cache) in enumerate(zip(layers, caches)):
            if tap_visits is not None and first_visit + i in tap_visits:
                capture["taps"].append(hidden_states)
            messages = None if bank is None else self.message_input(bank, i)
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=cache,
                conv_mask=conv_mask,
                messages=messages,
            )
        return hidden_states, block_states
"""
_RUN_LAYERS_NEW = """        tap_visits = None if capture is None else capture.get("tap_visits", ())
        # LoopSpec draft scheduling: the visit index encodes the loop pass
        # (visit = core.start + pass * width + layer), so the router learns
        # which pass a call serves without an argument thread through every
        # layer signature.
        loop_pass = None
        loop_cfg = self.args.loop_config
        if loop_cfg is not None:
            core = self.args.loop_core
            width = len(core)
            passes = loop_cfg["num_passes"]
            if core.start <= first_visit < core.start + passes * width:
                loop_pass = (first_visit - core.start) // width
        prev_pass, _LOOP_PASS[0] = _LOOP_PASS[0], loop_pass
        try:
            for i, (layer, cache) in enumerate(zip(layers, caches)):
                if tap_visits is not None and first_visit + i in tap_visits:
                    capture["taps"].append(hidden_states)
                messages = None if bank is None else self.message_input(bank, i)
                hidden_states, block_states = layer(
                    hidden_states,
                    block_states,
                    cache=cache,
                    conv_mask=conv_mask,
                    messages=messages,
                )
        finally:
            _LOOP_PASS[0] = prev_pass
        return hidden_states, block_states
"""


def _state(text: str, old: str, new: str) -> str:
    # "applied" first: a NEW anchor that extends its OLD text would otherwise
    # re-report "clean" on the second run.
    if new in text:
        return "applied"
    if old in text:
        return "clean"
    return "drifted"


def main() -> int:
    venv = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    site = next(venv.glob("lib/python*/site-packages"), None)
    if site is None:
        print("inkling2-looptopk: no site-packages under", venv, "- skipped")
        return 0
    pkg = site / "mlx_lm" / "models" / "inkling2"
    targets = {
        pkg / "layers.py": [(_LAYERS_OLD, _LAYERS_NEW), (_ROUTER_OLD, _ROUTER_NEW)],
        pkg / "config.py": [(_CONFIG_OLD, _CONFIG_NEW)],
        pkg / "model.py": [(_MODEL_IMPORT_OLD, _MODEL_IMPORT_NEW),
                           (_RUN_LAYERS_OLD, _RUN_LAYERS_NEW)],
    }
    for path in targets:
        if not path.exists():
            print(f"inkling2-looptopk: no {path.name} - skipped")
            return 0
    # Validate every anchor before writing anything: a half-applied draft
    # schedule is worse than a stock tree.
    states = {}
    for path, anchors in targets.items():
        text = path.read_text()
        for i, (old, new) in enumerate(anchors):
            states[(path, i)] = _state(text, old, new)
            if states[(path, i)] == "drifted":
                print(f"inkling2-looptopk: {path.name} anchor {i} drifted; left stock")
                return 0
    for path, anchors in targets.items():
        text = path.read_text()
        dirty = False
        for i, (old, new) in enumerate(anchors):
            if states[(path, i)] == "clean":
                text = text.replace(old, new, 1)
                dirty = True
        if dirty:
            path.write_text(text)
            print(f"inkling2-looptopk: {path.name} patched")
        else:
            print(f"inkling2-looptopk: {path.name} already applied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
