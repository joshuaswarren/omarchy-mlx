"""Two-node, batch-one expert parallelism for converted Qwen3.5 MoE weights.

Only the driver runs attention, the global router, shared experts and KV cache.
Each device owns a disjoint range of SwitchGLU rows in its local unified memory.
The peer receives one activation and local expert IDs, never model weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lumi_expert_cache import _load_weight_map, _read_safetensors_header

_BANK = re.compile(
    r"language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"((?:gate|up|down)_proj\.(?:weight|scales|biases))"
)
# BF16 is transported as bits. Never round it through a host float conversion.
_DTYPES = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U32": np.uint32}


def _array(raw, dtype, shape):
    import mlx.core as mx

    x = mx.array(np.frombuffer(raw, dtype=_DTYPES[dtype]).reshape(shape))
    return x.view(mx.bfloat16) if dtype == "BF16" else x


@dataclass(frozen=True)
class Span:
    file: Path
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]


class Checkpoint:
    """Compute the two read plans from headers before touching any weight data."""

    def __init__(self, root: Path, split: int | None = None):
        self.config = json.loads((root / "config.json").read_text())
        if self.config.get("model_type") != "qwen3_5_moe":
            raise ValueError("expected a converted qwen3_5_moe checkpoint")
        text = self.config["text_config"]
        self.experts = text["num_experts"]
        self.top_k = text["num_experts_per_tok"]
        self.layers = text["num_hidden_layers"]
        self.width = text["hidden_size"]
        self.split = self.experts // 2 if split is None else split
        if not (0 < self.split < self.experts and 0 < self.top_k < self.experts):
            raise ValueError("need a sparse router and two non-empty expert ranges")

        self.spans = [{}, {}]
        self.parameters = 0
        headers = {}
        manifest = {}
        for name, filename in sorted(_load_weight_map(root).items()):
            if name.startswith("vision_tower."):
                continue
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("invalid checkpoint shard name")
            path = root / filename
            if path not in headers:
                headers[path] = (*_read_safetensors_header(path), path.stat().st_size)
            base, header, length = headers[path]
            meta = header[name]
            manifest[name] = [filename, meta]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            dtype = meta["dtype"]
            if (
                dtype not in _DTYPES
                or not 0 <= start < end <= length - base
                or any(dim <= 0 for dim in shape)
                or end - start != math.prod(shape) * np.dtype(_DTYPES[dtype]).itemsize
            ):
                raise ValueError(f"invalid tensor extent or dtype: {name}")
            if dtype == "U32":
                # Count logical weights, not packed words or affine metadata.
                q = self.config.get("quantization", {})
                bits = q.get(name.removesuffix(".weight"), q).get("bits")
                if not bits or not name.endswith(".weight") or shape[-1] * 32 % bits:
                    raise ValueError(f"invalid packed weight or missing bit width: {name}")
                self.parameters += math.prod(shape) * 32 // bits
            elif not name.endswith((".scales", ".biases")):
                self.parameters += math.prod(shape)
            if match := _BANK.fullmatch(name):
                layer, part = match.groups()
                if len(shape) != 3 or shape[0] != self.experts or int(layer) >= self.layers:
                    raise ValueError(f"invalid stacked expert axis: {name}")
                row = (end - start) // self.experts
                cut = start + row * self.split
                self.spans[0][name] = Span(
                    path, base + start, cut - start, dtype, (self.split, *shape[1:])
                )
                self.spans[1][f"banks.{layer}.{part}"] = Span(
                    path, base + cut, end - cut, dtype, (self.experts - self.split, *shape[1:])
                )
            else:
                if ".experts." in name or ".switch_mlp." in name:
                    raise ValueError(f"unsupported expert layout: {name}")
                self.spans[0][name] = Span(path, base + start, end - start, dtype, shape)

        for layer in range(self.layers):
            for proj in ("gate", "up", "down"):
                key = f"banks.{layer}.{proj}_proj.weight"
                if key not in self.spans[1]:
                    raise ValueError(f"missing expert bank: {key}")
        self.sizes = [sum(s.size for s in spans.values()) for spans in self.spans]
        self.identity = hashlib.sha256(
            json.dumps([self.config, manifest, self.split], sort_keys=True).encode()
        ).hexdigest()

    def load(self, rank: int, budget: int):
        """Read only owned bytes, preserving packed weights, scales and biases."""
        if rank not in (0, 1):
            raise ValueError("rank must be 0 or 1")
        if self.sizes[rank] > budget:
            raise MemoryError(f"rank {rank} needs {self.sizes[rank]} bytes for weights alone")
        import mlx.core as mx

        digest = hashlib.sha256()
        weights = {}
        for key, span in self.spans[rank].items():
            with span.file.open("rb", buffering=0) as f:
                f.seek(span.offset)
                raw = f.read(span.size)
            if len(raw) != span.size:
                raise EOFError(f"truncated checkpoint tensor: {key}")
            digest.update(raw)
            value = _array(raw, span.dtype, span.shape)
            mx.eval(value)
            weights[key] = value
            del raw
        model = self._bind(rank, weights)
        mx.eval(model.parameters())
        return model, digest.hexdigest()

    def _bind(self, rank, weights):
        from mlx import nn
        from mlx_lm.models.qwen3_5_moe import Model, ModelArgs
        from mlx_lm.models.switch_layers import SwitchGLU

        text = self.config["text_config"]
        if rank == 0:
            # Construct *local* banks even before quantization. Restore the global
            # gate, not the full SwitchGLU, before strict weight shape checking.
            local = dict(text, num_experts=self.split)
            model = Model(ModelArgs.from_dict(dict(self.config, text_config=local)))
            for layer in model.layers:
                layer.mlp.num_experts = self.experts
                layer.mlp.gate = nn.Linear(self.width, self.experts, bias=False)
        else:
            model = nn.Module()
            model.banks = [
                SwitchGLU(self.width, text["moe_intermediate_size"], self.experts - self.split)
                for _ in range(self.layers)
            ]

        # The Omarchy mlx-lm series splits fused Q/gate rows here. Quantize
        # after sanitization so both projections see their scales.
        if rank == 0:
            weights = model.sanitize(weights)
        if q := self.config.get("quantization"):

            def quantized(key, module):
                if not hasattr(module, "to_quantized") or key + ".scales" not in weights:
                    return False
                if rank:
                    _, layer, proj = key.split(".")
                    key = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
                return q.get(key, True)

            nn.quantize(
                model,
                group_size=q["group_size"],
                bits=q["bits"],
                mode=q.get("mode", "affine"),
                class_predicate=quantized,
            )

        model.load_weights(list(weights.items()), strict=True)
        model.eval()
        return model


def read_message(stream):
    line = stream.readline(16384)
    if not line.endswith(b"\n"):
        raise EOFError("missing or oversized expert peer message")
    return json.loads(line)


def send_message(stream, message):
    stream.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
    stream.flush()


def _receive(stream, dtype, shape):
    if dtype not in ("BF16", "F16", "F32"):
        raise ValueError("invalid activation dtype")
    size = math.prod(shape) * np.dtype(_DTYPES[dtype]).itemsize
    raw = stream.read(size)
    if len(raw) != size:
        raise EOFError("truncated expert activation")
    return _array(raw, dtype, shape)


def serve_banks(plan, banks, reader, writer):
    """Run the expert-only side on a buffered, ordered duplex stream."""
    import mlx.core as mx

    count = 0
    while True:
        request = read_message(reader)
        if request == "stop":
            send_message(writer, {"routes": count, "peak_bytes": mx.get_peak_memory()})
            return
        layer, ids, dtype = request
        if (
            type(layer) is not int
            or not 0 <= layer < plan.layers
            or not 0 < len(ids) <= plan.top_k
            or any(type(i) is not int or not 0 <= i < plan.experts - plan.split for i in ids)
        ):
            raise ValueError("invalid peer expert request")
        x = _receive(reader, dtype, (1, 1, plan.width))
        y = banks[layer](x, mx.array([[ids]], dtype=mx.uint32))
        mx.eval(y)
        if y.dtype != x.dtype or y.shape != (1, 1, len(ids), plan.width):
            raise ValueError("unexpected expert result shape or dtype")
        writer.write(memoryview(y).cast("B"))
        writer.flush()
        count += len(ids)


class ExpertPeer:
    def __init__(self, plan, reader, writer):
        self.plan = plan
        self.reader = reader
        self.writer = writer
        self.routes = [0, 0]

    def install(self, model):
        # Leave mlx-lm's original router, top-k normalization, weighted reduction
        # and shared expert untouched. Its switch expects results in pick order.
        for index, layer in enumerate(model.layers):
            layer.mlp.switch_mlp = RoutedSwitch(self, index, layer.mlp.switch_mlp)

    def dispatch(self, layer, x, ids):
        import mlx.core as mx

        dtype = {mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32"}[x.dtype]
        send_message(self.writer, [layer, ids, dtype])
        self.writer.write(memoryview(x).cast("B"))
        self.writer.flush()
        return _receive(self.reader, dtype, (1, 1, len(ids), self.plan.width))

    def finish(self):
        send_message(self.writer, "stop")
        result = read_message(self.reader)
        if result["routes"] != self.routes[1]:
            raise ValueError("peer route count mismatch")
        return result


class RoutedSwitch:
    def __init__(self, peer, layer, local):
        self.peer, self.layer, self.local = peer, layer, local

    def __call__(self, x, indices):
        import mlx.core as mx

        plan = self.peer.plan
        if x.shape != (1, 1, plan.width) or indices.shape != (1, 1, plan.top_k):
            raise ValueError("expert sharding requires one token per forward pass")
        picks = indices.tolist()[0][0]
        local, remote = [], []
        remote_start = sum(i < plan.split for i in picks)
        order = []
        for i in picks:
            if not 0 <= i < plan.experts:
                raise ValueError("global expert ID outside router range")
            if i < plan.split:
                order.append(len(local))
                local.append(i)
            else:
                order.append(remote_start + len(remote))
                remote.append(i - plan.split)
        self.peer.routes[0] += len(local)
        self.peer.routes[1] += len(remote)
        if not remote:
            return self.local(x, indices)
        if not local:
            return self.peer.dispatch(self.layer, x, remote)
        here = self.local(x, mx.array([[local]], dtype=mx.uint32))
        mx.async_eval(here)
        there = self.peer.dispatch(self.layer, x, remote)
        return mx.take(mx.concatenate([here, there], axis=2), mx.array(order), axis=2)
