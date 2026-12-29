"""Gated workspace recurrence for qwen4_exp loop adapters.

Loads a ``loop_adapter_mlx.safetensors`` sidecar plus its
``loop_adapter_mlx.json`` manifest and replays the middle-layer core
(``core_start``..``core_end``) for ``num_passes`` total passes against a
frozen base model. The ``commit_p1`` cache policy commits only the
Pass-1 anchor state: extra passes run against zero-allocation
read-only shadow views, so cache memory stays at the stock 1x count.
An optional zero-parameter 4-stream hyper-connection pairwise
unit-residual syndrome early-exits easy tokens after Pass 1 or 2.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache

FORMAT = "mlx_serve_looped_qwen4_exp_v1"
BUNDLED_ADAPTER_MANIFEST = "loop_adapter_mlx.json"
BUNDLED_ADAPTER_WEIGHTS = "loop_adapter_mlx.safetensors"


class _ShadowKVCache:
    """Zero-allocation read-only shadow view over a Pass-1 committed KVCache.

    Pass 1 writes positions ``[pre_idx : pre_idx + T]`` without modifying any
    historical entry ``< pre_idx``. Passes 2+ read ``[:pre_idx]`` from the live
    cache and concatenate only the current pass's ``(keys, values)``, avoiding
    both buffer duplication during Pass 1 and in-place mutation of Pass-1 state.
    """

    def __init__(
        self,
        live_kv: Any,
        pre_idx: int,
        pre_offset: Any,
        left_padding: Any = None,
    ):
        self._live_kv = live_kv
        self.prefix_keys = getattr(live_kv, "prefix_keys", None)
        self.prefix_values = getattr(live_kv, "prefix_values", None)
        self.prefix_offset = getattr(live_kv, "prefix_offset", 0)
        self._idx = pre_idx
        self.offset = (
            mx.array(pre_offset) if isinstance(pre_offset, mx.array) else pre_offset
        )
        self.left_padding = None if left_padding is None else mx.array(left_padding)
        if pre_idx == 0 or live_kv.keys is None or live_kv.values is None:
            self.keys = None
            self.values = None
        else:
            self.keys = live_kv.keys[..., :pre_idx, :]
            self.values = live_kv.values[..., :pre_idx, :]

    def size(self) -> int:
        return self.prefix_offset + self._idx

    def empty(self) -> bool:
        return self.size() == 0

    @property
    def nbytes(self) -> int:
        buffers = (self.prefix_keys, self.prefix_values, self.keys, self.values)
        return sum(int(buffer.nbytes) for buffer in buffers if buffer is not None)

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        prev = self._idx
        step_len = int(keys.shape[2] if keys is not None else values.shape[2])
        self._idx = prev + step_len
        self.offset = self.offset + step_len
        if prev == 0 or self._live_kv.keys is None or self._live_kv.values is None:
            self.keys = keys
            self.values = values
        else:
            self.keys = mx.concatenate(
                [self._live_kv.keys[..., :prev, :], keys], axis=2
            )
            self.values = mx.concatenate(
                [self._live_kv.values[..., :prev, :], values], axis=2
            )
        return self.keys, self.values


def snapshot_core_cache(layer_cache: Any) -> Any:
    """Capture a lightweight pre-Pass-1 snapshot for ``commit_p1`` rollback."""
    if layer_cache is None:
        return None
    if isinstance(layer_cache, ArraysCache):
        return (
            "arrays",
            len(layer_cache.cache),
            [None if x is None else mx.array(x) for x in layer_cache.cache],
            (
                None
                if layer_cache.left_padding is None
                else mx.array(layer_cache.left_padding)
            ),
            None if layer_cache.lengths is None else mx.array(layer_cache.lengths),
        )
    if isinstance(layer_cache, CacheList):
        snaps = []
        for sub in layer_cache.caches:
            if type(sub) not in (KVCache, BatchKVCache):
                raise TypeError(
                    f"Unsupported sub-cache type for commit_p1: {type(sub)}"
                )
            # In a dense batch, size() includes left padding while offset
            # is a vector of logical positions. Allocated capacity can exceed both.
            # Serial disk restores keep the frozen prefix outside the tail buffers.
            offset = sub.offset
            snaps.append(
                (
                    sub,
                    sub.size() - getattr(sub, "prefix_offset", 0),
                    mx.array(offset) if isinstance(offset, mx.array) else offset,
                    getattr(sub, "left_padding", None),
                )
            )
        return ("cachelist", snaps)
    raise TypeError(f"Unsupported core cache type for commit_p1: {type(layer_cache)}")


def make_shadow_core_cache(snap: Any) -> Any:
    """Materialize a disposable shadow cache from a ``snapshot_core_cache`` handle."""
    if snap is None:
        return None
    kind = snap[0]
    if kind == "arrays":
        _, size, arrs, lp, lengths = snap
        shadow = ArraysCache(size=size)
        shadow.cache = [None if x is None else mx.array(x) for x in arrs]
        shadow.left_padding = None if lp is None else mx.array(lp)
        shadow.lengths = None if lengths is None else mx.array(lengths)
        return shadow
    if kind == "cachelist":
        shadows = [
            _ShadowKVCache(live, pre_idx, pre_offset, lp)
            for live, pre_idx, pre_offset, lp in snap[1]
        ]
        return CacheList(*shadows)
    raise ValueError(f"Unknown core cache snapshot kind: {kind}")


def compute_hc_syndrome(hidden_states: mx.array, hc_count: int) -> mx.array:
    """Zero-parameter 4-stream HC pairwise unit-residual syndrome.

    Given ``hidden_states`` of shape ``[B, T, H * D]``, unit-normalizes each
    stream ``u_a = z_a / sqrt(||z_a||_2^2 + 1e-12)`` in ``float32`` and returns
    ``(1 / H) * sum_{a < b} ||u_a - u_b||_2^2 = H - ||sum_a u_a||_2^2 / H``
    of shape ``[B, T]``. Orthogonal streams yield ``H - 1`` (``3.0`` for
    ``H = 4``); identical streams yield ``0.0``.
    """
    batch, length, width = hidden_states.shape
    head_dim = width // hc_count
    streams = hidden_states.astype(mx.float32).reshape(
        batch, length, hc_count, head_dim
    )
    inv_norm = mx.rsqrt(mx.sum(mx.square(streams), axis=-1, keepdims=True) + 1e-12)
    unit = streams * inv_norm
    summed = mx.sum(unit, axis=-2)
    return float(hc_count) - mx.sum(mx.square(summed), axis=-1) / float(hc_count)


class Qwen4Loop(nn.Module):
    def __init__(
        self,
        args,
        num_passes,
        meta,
        tensors,
        *,
        cache_policy_override: str | None = None,
        syndrome_early_exit_override: bool | None = None,
        syndrome_taus_override: tuple[float, ...] | None = None,
    ):
        super().__init__()
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise ValueError(f"Qwen4 loop adapter format must be {FORMAT}")
        if meta.get("num_passes") != num_passes or num_passes < 2:
            raise ValueError(
                f"Qwen4 loop adapter num_passes must match --loop {num_passes}"
            )
        if meta.get("loop_cd_omega", 0) != 0:
            raise ValueError("Qwen4 loop adapter requires loop_cd_omega=0")
        modes = (meta.get("mixer_source"), meta.get("s_hat_mode"))
        if modes != ("core_exit", "rms_match"):
            raise ValueError(
                "Qwen4 loop adapter requires core_exit and rms_match modes"
            )

        start, end = meta.get("core_start"), meta.get("core_end")
        mixers = meta.get("mixer_layers")
        shape = (args.hc_count, args.hidden_size)
        if (
            (meta.get("hc_count"), meta.get("hidden_size")) != shape
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= args.num_hidden_layers
            or not isinstance(mixers, list)
            or any(type(i) is not int or not start <= i < end for i in mixers)
            or len(set(mixers)) != len(mixers)
        ):
            raise ValueError("Qwen4 loop adapter geometry does not match the model")
        self.core = range(start, end)
        self.extra_passes = num_passes - 1
        self.num_passes = num_passes
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        self.delta_rms_match = meta.get("delta_rms_match", False)
        if type(self.delta_rms_match) is not bool:
            raise ValueError("Qwen4 loop adapter delta_rms_match must be a boolean")

        policy = (
            cache_policy_override
            if cache_policy_override is not None
            else meta.get("cache_policy", "multi_pass")
        )
        if policy == "commit_p1_1x_anchor":
            policy = "commit_p1"
        if policy != "commit_p1":
            raise ValueError(
                "Qwen4 loop adapter cache_policy must be 'commit_p1' on this stack"
            )
        self.cache_policy: str = policy

        syndrome_meta = meta.get("syndrome_early_exit")
        if syndrome_meta is not None and not isinstance(syndrome_meta, dict):
            raise ValueError("Qwen4 loop adapter syndrome_early_exit must be a dict")
        enabled = (
            syndrome_early_exit_override
            if syndrome_early_exit_override is not None
            else bool((syndrome_meta or {}).get("enabled", False))
        )
        taus: tuple[float, ...] = ()
        if syndrome_taus_override is not None:
            taus = tuple(float(x) for x in syndrome_taus_override)
        elif syndrome_meta:
            if "taus" in syndrome_meta:
                taus = tuple(float(x) for x in syndrome_meta["taus"])
            else:
                parsed = []
                for pass_idx in range(1, num_passes):
                    key = f"tau_p{pass_idx}"
                    if key in syndrome_meta:
                        parsed.append(float(syndrome_meta[key]))
                taus = tuple(parsed)
        if enabled:
            if len(taus) < self.extra_passes or any(math.isnan(t) for t in taus):
                raise ValueError(
                    f"Qwen4 loop syndrome_early_exit requires {self.extra_passes} non-NaN thresholds"
                )
        self.syndrome_early_exit: bool = enabled
        self.syndrome_taus: tuple[float, ...] = (
            taus[: self.extra_passes] if enabled else ()
        )
        self.reset_telemetry()

        suffix = "_tanh" if self.delta_rms_match else ""
        # Some compact exports store already tanh-folded gates under unsuffixed
        # names while setting gate_folded=True + delta_rms_match=True.
        gate_folded = bool(meta.get("gate_folded", False))
        if gate_folded and self.delta_rms_match:
            suffix = ""
        width = shape[0] * shape[1]

        used = set()

        def tensor(key, expected_shape=None):
            used.add(key)
            if key not in tensors:
                raise ValueError(f"Qwen4 loop adapter missing tensor {key}")
            value = tensors[key]
            if expected_shape is not None and value.shape != expected_shape:
                raise ValueError(
                    f"Qwen4 loop adapter geometry: {key} has shape {value.shape}, expected {expected_shape}"
                )
            return value.astype(mx.float32)

        def vector(key):
            return tensor(key, shape).reshape(-1)

        def projection(prefix, input_width):
            first = tensor(f"{prefix}_a_t")
            if first.ndim != 2 or first.shape[0] != input_width or first.shape[1] == 0:
                raise ValueError(f"Qwen4 loop adapter geometry: invalid {prefix}_a_t")
            return [first, tensor(f"{prefix}_b_t", (first.shape[1], width))]

        self.entry = projection("workspace_entry.entry", 2 * width)
        self.norm_a = vector("workspace_entry.norm_a.weight")
        self.norm_s = vector("workspace_entry.norm_s.weight")
        self.mixer_weights = {
            str(i): [
                *projection(f"mixer.{i}.mix", width),
                vector(f"mixer.{i}.norm.weight"),
            ]
            for i in mixers
        }

        def gates(prefix, *names):
            return [vector(f"{prefix}.{name}") for name in names]

        self.entry_gates = [
            gates(f"pass.{p}.workspace_entry", "gs_tanh", f"gm{suffix}")
            for p in range(1, num_passes)
        ]
        self.mixer_gates = [
            {
                str(i): gates(
                    f"pass.{p}.mixer.{i}", f"gamma{suffix}", f"one_plus_dkappa{suffix}"
                )
                for i in mixers
            }
            for p in range(1, num_passes)
        ]
        # Packs ship both raw and tanh-folded gates; the unused form of a gate
        # we consumed is redundant. Anything else (e.g. layer LoRAs or gates
        # for passes/layers outside the manifest) changes the reference math,
        # so only all-zero extras are safe.
        for key in sorted(set(tensors) - used):
            match = _RAW_GATE.fullmatch(key)
            if match and (match[1] + ("" if match[2] else "_tanh") in used):
                continue
            if not mx.any(tensors[key]).item():
                continue
            raise ValueError(f"Qwen4 loop adapter has unsupported tensor {key}")

    def reset_telemetry(self) -> None:
        self._decode_tokens = 0
        self._decode_passes = 0
        self._pass_counts = [0] * self.num_passes

    def record_decode_passes(self, passes_per_row: list[int]) -> None:
        for count in passes_per_row:
            self._decode_tokens += 1
            self._decode_passes += count
            if 1 <= count <= self.num_passes:
                self._pass_counts[count - 1] += 1

    @property
    def telemetry(self) -> dict[str, Any]:
        tokens = self._decode_tokens
        return {
            "cache_policy": self.cache_policy,
            "syndrome_early_exit": self.syndrome_early_exit,
            "decode_tokens": tokens,
            "mean_passes": (self._decode_passes / tokens) if tokens else 0.0,
            "pass_counts": list(self._pass_counts),
            "pass_histogram": (
                [c / tokens for c in self._pass_counts]
                if tokens
                else [0.0] * self.num_passes
            ),
        }

    def syndrome(self, hidden_states: mx.array) -> mx.array:
        return compute_hc_syndrome(hidden_states, self.hc_count)

    def _group(self, x):
        return x.reshape(*x.shape[:-1], -1, self.hidden_size)

    def _rms(self, x):
        return mx.sqrt(
            mx.mean(mx.square(self._group(x)), axis=-1, keepdims=True) + 1e-6
        )

    def _scale(self, x, scale):
        return (self._group(x) * scale).reshape(x.shape)

    def _norm(self, x, weight):
        return self._scale(x, 1 / self._rms(x)) * weight

    def _match(self, delta, rms):
        return (
            self._scale(delta, rms / self._rms(delta))
            if self.delta_rms_match
            else delta
        )

    def workspace_entry(self, anchor, previous, pass_index):
        a, s = anchor.astype(mx.float32), previous.astype(mx.float32)
        ns, na = self._norm(s, self.norm_s), self._norm(a, self.norm_a)
        rms = self._rms(a)
        first, second = self.entry
        delta = (mx.concatenate([ns, na], axis=-1) @ first) @ second
        gs, gm = self.entry_gates[pass_index]
        out = a + gs * (self._scale(ns, rms) - a) + gm * self._match(delta, rms)
        return out.astype(anchor.dtype)

    def mix(self, hidden, previous, pass_index, layer_index):
        weights = self.mixer_weights.get(str(layer_index))
        if weights is None:
            return hidden
        x, prev = hidden.astype(mx.float32), previous.astype(mx.float32)
        first, second, weight = weights
        gamma, gain = self.mixer_gates[pass_index][str(layer_index)]
        delta = (self._norm(prev, weight) @ first) @ second
        return (x * gain + gamma * self._match(delta, self._rms(x))).astype(
            hidden.dtype
        )


_RAW_GATE = re.compile(
    r"(pass\.\d+\.(?:workspace_entry\.gm|mixer\.\d+\.(?:gamma|one_plus_dkappa)))(_tanh)?"
)
LOOP_MODEL_TYPES = frozenset({"qwen4_exp", "qwen4_moe", "qwen4_moe_text"})


def has_bundled_loop_adapter(model_path, *, require_weights: bool = True) -> bool:
    if not model_path:
        return False
    root = Path(model_path).expanduser()
    if not (root / BUNDLED_ADAPTER_MANIFEST).is_file():
        return False
    return not require_weights or (root / BUNDLED_ADAPTER_WEIGHTS).is_file()


def read_bundled_loop_passes(model_path, *, require_weights: bool = True):
    if not has_bundled_loop_adapter(model_path, require_weights=require_weights):
        return None
    try:
        manifest = json.loads(
            (Path(str(model_path)).expanduser() / BUNDLED_ADAPTER_MANIFEST).read_text()
        )
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    passes = manifest.get("num_passes")
    return passes if type(passes) is int and passes >= 2 else None


def load_loop_adapter(
    model,
    num_passes,
    source=None,
    *,
    cache_policy: str | None = None,
    syndrome_early_exit: bool | None = None,
    syndrome_taus: tuple[float, ...] | None = None,
):
    if getattr(model, "model_type", None) not in LOOP_MODEL_TYPES:
        raise ValueError("--loop requires a qwen4_exp model")
    path = Path(source).expanduser() if source else None
    if (
        path is None
        or not path.is_dir()
        or not (path / BUNDLED_ADAPTER_WEIGHTS).is_file()
    ):
        raise FileNotFoundError(
            f"Qwen4 loop adapter weights missing in local directory: {path}"
        )
    manifest = json.loads((path / BUNDLED_ADAPTER_MANIFEST).read_text())
    weights = mx.load(str(path / BUNDLED_ADAPTER_WEIGHTS))
    text_args = getattr(model.model, "args", None) or getattr(
        getattr(model, "args", None), "text", None
    )
    loop = Qwen4Loop(
        text_args,
        num_passes,
        manifest,
        weights,
        cache_policy_override=cache_policy,
        syndrome_early_exit_override=syndrome_early_exit,
        syndrome_taus_override=syndrome_taus,
    )
    mx.eval(loop.parameters())
    model.model.loop = loop
    return loop
