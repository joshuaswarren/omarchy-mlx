"""Sabi Noema-1.5 LoopRes (R=2) driver for mlx-lm's qwen3_5.

Loads a model directory that bundles ``loopres_adapter/adapter_config.json`` +
``loopres_adapter/adapter.safetensors`` (sabicap/sabi-noema-1.5 shape:
``loop_start``..``loop_end`` core in 4-layer superblocks, ``num_loops`` passes,
per-pass KV + Gated-DeltaNet state slots, FP32 depth-wise router) and replays
the core for the extra passes exactly as the upstream vLLM plugin
(``vllm-loopres``) does:

- Prelude layers ``[0, loop_start)`` run once on the model's own caches.
- Pass 1 runs the core unmodified and banks every super-block output.
- Passes ``2..num_loops`` start each super-block from the FP32 router's
  depth-attention over the bank (prelude anchor + prior passes' super-blocks
  + current pass's earlier super-blocks, sliding window W), run the same
  layers against SEPARATE per-pass caches (kv_policy A_FULL), bank their
  outputs, and finish with an exit route before the Coda layers
  ``[loop_end, num_hidden_layers)``.
- Router math follows ``ServingLoopResRouter.route`` verbatim: Gemma-style
  key/query RMS norms (scale = 1 + weight), pseudo-query plus low-rank
  token-conditioned query, per-head logits against pre-normed bank keys plus
  per-key-id ``k_loop`` embeddings, per-site relative bias, FP32 softmax,
  weighted bank sum, cast back to the stream dtype.

Without a bundled adapter the patched loader attaches nothing and the model
runs byte-for-byte the stock path. The routed two-pass output is NOT the
stock model's output (it is a different network); the lossless contract this
module keeps is: pass-1-only operation is bit-identical to stock, per-pass
state never collides (separate cache objects), and COMMIT/RESET drop the
pass-2 state so a trimmed context always recomputes rather than reading
stale state.

Env: ``MLX_OMARCHY_LOOPRES`` overrides the pass count (``1`` disables the
adapter; any other value must equal the adapter's ``num_loops``).
``MLX_OMARCHY_NO_LOOPRES=1`` skips attachment entirely.
"""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx

from .base import create_attention_mask

try:
    from .base import create_ssm_mask
except ImportError:  # older mlx-lm pins fold the ssm mask into base helpers
    create_ssm_mask = None

from .cache import ArraysCache, KVCache

ADAPTER_DIR = "loopres_adapter"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter.safetensors"


def has_bundled_loopres_adapter(model_path: str | Path) -> bool:
    d = Path(model_path) / ADAPTER_DIR
    return (d / ADAPTER_CONFIG).is_file() and (d / ADAPTER_WEIGHTS).is_file()


def read_loopres_passes(model_path: str | Path) -> int | None:
    cfg = _adapter_config(model_path)
    n = int(cfg.get("num_loops", 1))
    return n if n >= 2 else None


def _adapter_config(model_path: str | Path) -> dict[str, Any]:
    return json.loads((Path(model_path) / ADAPTER_DIR / ADAPTER_CONFIG).read_text())


class _CacheKey:
    """Hashable wrapper treating a cache list by identity, not contents:
    mlx_lm mutates cache arrays in place, so value hashing would alias
    distinct sessions; identity is exactly the session key."""

    __slots__ = ("ref", "__weakref__")

    def __init__(self, cache: list[Any]):
        self.ref = cache

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _CacheKey) and self.ref is other.ref

    def __hash__(self) -> int:
        return id(self.ref)


class LoopResDriver:
    """Attached per-text-model: geometry, FP32 router tensors, pass-2 caches."""

    def __init__(self, args: Any, model_path: str | Path, num_loops: int):
        cfg = _adapter_config(model_path)
        self.model_path = str(model_path)
        self.num_loops = int(num_loops)
        self.loop_start = int(cfg["loop_start"])
        self.loop_end = int(cfg["loop_end"])
        self.max_loops = int(cfg.get("max_loops", self.num_loops))
        self.granularity = str(cfg.get("loopres_granularity", "superblock"))
        self.window = int(cfg.get("loopres_window", 2))
        self.include_prelude = bool(cfg.get("loopres_include_prelude", True))
        self.query_rank = int(cfg.get("loopres_query_rank", 0))
        self.exit_attn = bool(cfg.get("loopres_exit_attn", True))
        self.num_heads = int(cfg.get("loopres_num_heads", 1))

        if self.num_loops < 2 or self.num_loops > self.max_loops:
            raise ValueError(
                f"LoopRes num_loops={self.num_loops} outside 2..max_loops={self.max_loops}"
            )
        for key, want in (
            ("state_policy", "A_FULL"),
            ("kv_policy", "a_full"),
            ("mixer_type", "loopres"),
            ("loopres_granularity", "superblock"),
        ):
            got = str(cfg.get(key, ""))
            if got != want:
                raise ValueError(
                    f"LoopRes adapter {key}={got!r} unsupported (need {want!r})"
                )
        if args.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"LoopRes num_heads={self.num_heads} does not divide "
                f"hidden_size={args.hidden_size}"
            )
        if args.num_hidden_layers <= self.loop_end or self.loop_start < 0:
            raise ValueError("LoopRes loop region outside the model's layers")
        interval = int(args.full_attention_interval)
        if (
            (self.loop_end - self.loop_start) % interval != 0
            or (self.loop_start % interval) != 0
        ):
            raise ValueError(
                "LoopRes loop region must align to full_attention_interval super-blocks"
            )
        for i in range(self.loop_start + interval - 1, self.loop_end, interval):
            if (i + 1) % interval != 0:
                raise ValueError(
                    "LoopRes loop region does not end on full-attention layers"
                )

        self.interval = interval
        self.num_superblocks = (self.loop_end - self.loop_start) // interval
        self.num_sites = self.num_superblocks + 1  # + the exit site
        self.num_pass_slots = max(1, self.max_loops - 1)
        self.num_key_ids = 1 + self.max_loops * self.num_superblocks
        self.num_rel_slots = 1 + self.max_loops * self.num_superblocks
        self.hidden_size = args.hidden_size
        self.head_dim = args.hidden_size // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.eps = float(args.rms_norm_eps)

        weights = mx.load(str(Path(model_path) / ADAPTER_DIR / ADAPTER_WEIGHTS))
        shapes = {
            "loopres.k_loop": (self.num_key_ids, args.hidden_size),
            "loopres.norm_key.weight": (args.hidden_size,),
            "loopres.norm_query.weight": (args.hidden_size,),
            "loopres.rel_bias": (self.num_sites, self.num_heads, self.num_rel_slots),
            "loopres.w_pseudo": (self.num_pass_slots, self.num_sites, args.hidden_size),
        }
        for name, want in shapes.items():
            got = tuple(weights[name].shape)
            if got != want:
                raise ValueError(f"LoopRes adapter {name} shape {got} != expected {want}")
        self.norm_key_scale = 1.0 + weights["loopres.norm_key.weight"].astype(mx.float32)
        self.k_loop = weights["loopres.k_loop"].astype(mx.float32)
        self.w_pseudo = weights["loopres.w_pseudo"].astype(mx.float32)
        self.rel_bias = weights["loopres.rel_bias"].astype(mx.float32)
        if self.query_rank > 0:
            self.norm_query_scale = (
                1.0 + weights["loopres.norm_query.weight"].astype(mx.float32)
            )
            self.A_q = [
                weights[f"loopres.A_q.{s}"].astype(mx.float32)
                for s in range(self.num_sites)
            ]
            self.B_q = [
                weights[f"loopres.B_q.{s}"].astype(mx.float32)
                for s in range(self.num_sites)
            ]
            for s in range(self.num_sites):
                if tuple(self.A_q[s].shape) != (self.query_rank, args.hidden_size):
                    raise ValueError(f"LoopRes A_q.{s} shape mismatch")
                if tuple(self.B_q[s].shape) != (args.hidden_size, self.query_rank):
                    raise ValueError(f"LoopRes B_q.{s} shape mismatch")

        self._source_specs: dict[tuple[int, int], tuple[list[Any], list[int], list[int]]] = {}
        for r in range(2, self.max_loops + 1):
            for s in range(self.num_sites):
                self._source_specs[(r, s)] = self._compute_static_sources(r, s)
        self._k_loop_g: dict[tuple[int, int], mx.array] = {}
        self._rel_bias_g: dict[tuple[int, int], mx.array] = {}
        for (r, s), (_keys, kids, rids) in self._source_specs.items():
            self._k_loop_g[(r, s)] = self.k_loop[kids].reshape(
                len(kids), self.num_heads, self.head_dim
            )
            # rel_bias[s] is [heads, rel_slots]; gather per key on the slot axis
            self._rel_bias_g[(r, s)] = mx.take(
                self.rel_bias[s], mx.array(rids), axis=1
            )
        # pass-2 slots are keyed to the *caller's* pass-1 cache list: one
        # driver serves many sessions, and one driver-global slot set would
        # leak pass-2 KV/GDN state across generations (w7J).
        self._pass2_by_cache: "weakref.WeakKeyDictionary[Any, list[Any]]" = (
            weakref.WeakKeyDictionary()
        )
        mx.eval(self.norm_key_scale, self.k_loop, self.w_pseudo, self.rel_bias)

    # -- source tables (upstream _compute_static_sources) -----------------
    def _compute_static_sources(self, pass_idx: int, site_idx: int):
        S = self.num_superblocks
        keys: list[Any] = []
        key_ids: list[int] = []
        rel_ids: list[int] = []
        if self.include_prelude:
            keys.append("pre")
            key_ids.append(0)
            rel_ids.append(0)
        r_start = 1 if self.window == 0 else max(1, pass_idx - self.window)
        for r_prev in range(r_start, pass_idx):
            lag = pass_idx - r_prev
            for s_prev in range(S):
                keys.append((r_prev, s_prev))
                key_ids.append(min(1 + (r_prev - 1) * S + s_prev, self.num_key_ids - 1))
                rel_ids.append(min(1 + lag * S + s_prev, self.num_rel_slots - 1))
        if site_idx > 0:
            s_upper = S if site_idx >= S else site_idx
            for s_cur in range(s_upper):
                keys.append((pass_idx, s_cur))
                key_ids.append(
                    min(1 + (pass_idx - 1) * S + s_cur, self.num_key_ids - 1)
                )
                rel_ids.append(min(1 + s_cur, self.num_rel_slots - 1))
        return keys, key_ids, rel_ids

    # -- router (upstream compute_key_norm + route) -----------------------
    def compute_key_norm(self, v: mx.array) -> mx.array:
        v_f = v.astype(mx.float32)
        var_k = mx.mean(v_f * v_f, axis=-1, keepdims=True)
        return v_f * mx.rsqrt(var_k + self.eps) * self.norm_key_scale

    def route(
        self,
        bank: dict[Any, mx.array],
        norm_bank: dict[Any, mx.array],
        pass_idx: int,
        site_idx: int,
    ) -> mx.array:
        keys, _kids, _rids = self._source_specs[(pass_idx, site_idx)]
        h_curr = bank[keys[-1]]
        out_shape = h_curr.shape
        T = h_curr.size // self.hidden_size  # rows, upstream's 2-D convention
        H, d_h = self.num_heads, self.head_dim
        p_idx = min(pass_idx - 2, self.num_pass_slots - 1)

        hc_f = h_curr.reshape(T, self.hidden_size).astype(mx.float32)
        q = self.w_pseudo[p_idx, site_idx][None, :]  # [1, D]
        if self.query_rank > 0:
            var_q = mx.mean(hc_f * hc_f, axis=-1, keepdims=True)
            hc_norm = hc_f * mx.rsqrt(var_q + self.eps) * self.norm_query_scale
            a_proj = mx.matmul(hc_norm, self.A_q[site_idx].T)
            q_tok = mx.matmul(mx.sigmoid(a_proj) * a_proj, self.B_q[site_idx].T)
            q = q + q_tok
        q_h = q.reshape(T, H, d_h)
        norm_view = {k: v.reshape(T, self.hidden_size) for k, v in norm_bank.items()}
        bank_view = {k: v.reshape(T, self.hidden_size) for k, v in bank.items()}
        k_loop_g = self._k_loop_g[(pass_idx, site_idx)]
        rel_bias_g = self._rel_bias_g[(pass_idx, site_idx)]

        logits = []
        for j, k in enumerate(keys):
            nk = norm_view[k].reshape(T, H, d_h) + k_loop_g[j]
            logits.append(mx.sum(q_h * nk, axis=-1) * self.scale)  # [T, H]
        stacked = mx.stack(logits, axis=-1) + rel_bias_g[None]
        alpha = mx.softmax(stacked, axis=-1)
        h_acc = mx.zeros((T, H, d_h), dtype=mx.float32)
        for j, k in enumerate(keys):
            h_acc = h_acc + alpha[..., j : j + 1] * bank_view[k].reshape(T, H, d_h)
        return h_acc.reshape(T, -1).astype(h_curr.dtype).reshape(out_shape)

    # -- pass-2 cache slots (A_FULL) --------------------------------------
    def _ensure_pass2_caches(self, layers: list[Any], cache: list[Any]) -> list[Any]:
        """One pass-2 slot set per pass-1 cache identity: a fresh session
        (new cache list) gets fresh pass-2 KV/GDN slots; an explicit
        reset() drops them all. After a COMMIT/RESET trim, offsets.py
        calls reset(), so the next forward rebuilds from the trimmed
        position — never reading pass-2 state from the trimmed-away tail.
        """
        key = _CacheKey(cache)
        entry = self._pass2_by_cache.get(key)
        if entry is None:
            slots = [ArraysCache(size=2) if l.is_linear else KVCache() for l in layers]
            # the VALUE holds the only strong ref to the key object, so the
            # weak-key entry lives exactly as long as the slots it owns
            entry = (key, slots)
            self._pass2_by_cache[key] = entry
        return entry[1]

    def reset(self) -> None:
        """Drop all per-pass state (all sessions)."""
        self._pass2_by_cache.clear()

    # -- the looped forward ------------------------------------------------
    def forward(
        self,
        text_model: Any,
        hidden_states: mx.array,
        cache: list[Any] | None,
    ) -> mx.array:
        if text_model.pipeline_size != 1:
            raise ValueError("LoopRes driver requires single-stage (no pipeline) models")
        layers = text_model.layers
        if cache is None:
            cache = [None] * len(layers)
        ls = self.loop_start
        le = self.loop_end
        S = self.num_superblocks
        R = self.num_loops
        interval = self.interval

        fa_idx = next((i for i, l in enumerate(layers) if not l.is_linear), None)
        ssm_idx = next((i for i, l in enumerate(layers) if l.is_linear), None)
        fa_mask = ssm_mask = None
        if fa_idx is not None:
            fa_mask = create_attention_mask(hidden_states, cache[fa_idx])
        if ssm_idx is not None and create_ssm_mask is not None:
            ssm_mask = create_ssm_mask(hidden_states, cache[ssm_idx])
        p2 = self._ensure_pass2_caches(layers, cache)
        fa_mask2 = ssm_mask2 = None
        if fa_idx is not None:
            fa_mask2 = create_attention_mask(hidden_states, p2[fa_idx])
        if ssm_idx is not None and create_ssm_mask is not None:
            ssm_mask2 = create_ssm_mask(hidden_states, p2[ssm_idx])

        def _mask(i: int, second: bool = False):
            if second:
                return ssm_mask2 if layers[i].is_linear else fa_mask2
            return ssm_mask if layers[i].is_linear else fa_mask

        # 1. Prelude
        for i in range(0, ls):
            hidden_states = layers[i](hidden_states, _mask(i), cache[i])
        bank: dict[Any, mx.array] = {"pre": hidden_states}
        norm_bank: dict[Any, mx.array] = {"pre": self.compute_key_norm(hidden_states)}

        # 2. Pass 1 (unmodified weights, the model's own caches)
        for s in range(S):
            for k in range(interval):
                i = ls + s * interval + k
                hidden_states = layers[i](hidden_states, _mask(i), cache[i])
            bank[(1, s)] = hidden_states
            norm_bank[(1, s)] = self.compute_key_norm(hidden_states)
        h_core_r1 = hidden_states

        # 3. Passes 2..R (routed, per-pass caches)
        h_core_last = h_core_r1
        for r in range(2, R + 1):
            for s in range(S):
                if self.granularity == "superblock" or s == 0:
                    hidden_states = self.route(bank, norm_bank, pass_idx=r, site_idx=s)
                for k in range(interval):
                    i = ls + s * interval + k
                    hidden_states = layers[i](hidden_states, _mask(i, True), p2[i])
                bank[(r, s)] = hidden_states
                norm_bank[(r, s)] = self.compute_key_norm(hidden_states)
            h_core_last = (
                self.route(bank, norm_bank, pass_idx=r, site_idx=self.num_sites - 1)
                if self.exit_attn
                else hidden_states
            )

        # 4. Coda
        hidden_states = h_core_last
        for i in range(le, len(layers)):
            hidden_states = layers[i](hidden_states, _mask(i), cache[i])
        return text_model.norm(hidden_states)


def looped_forward_entry(
    text_model: Any,
    driver: LoopResDriver,
    hidden_states: mx.array,
    cache: list[Any] | None,
) -> mx.array:
    """The qwen3_5.py hook calls this when ``text_model.loopres`` is set."""
    return driver.forward(text_model, hidden_states, cache)


def attach_loopres(model: Any, model_path: str | Path, num_loops: int) -> LoopResDriver:
    """Attach a LoopResDriver to a loaded qwen3_5 Model (or TextModel)."""
    text_model = getattr(model, "language_model", None)
    if text_model is None:
        text_model = model  # a bare TextModel
    inner = text_model.model
    # args lives on TextModel, not on the inner Qwen3_5TextModel
    driver = LoopResDriver(text_model.args, model_path, num_loops)
    inner.loopres = driver
    return driver
