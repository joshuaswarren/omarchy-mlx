"""Batch-one expert parallelism for Qwen3.5 MoE, Qwen4-Exp, and Ergo weights.

Only the driver runs attention, the global router, dense blocks, shared experts
and KV cache. Each GPU owns a disjoint range of expert rows, resident or
file-backed. The peer receives one activation and local expert IDs, never model
weights.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._checkpoint_headers import _load_weight_map, _read_safetensors_header

_BANK = re.compile(
    r"language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"((?:gate|up|down)_proj\.(?:weight|scales|biases))"
)
_ERGO_BANK = re.compile(r"layers\.(\d+)\.feed_forward\.((?:up|down)_proj(?:_scale)?)")
# BF16 is transported as bits. Never round it through a host float conversion.
_DTYPES = {
    "BF16": np.uint16,
    "F16": np.float16,
    "F32": np.float32,
    "U8": np.uint8,
    "U32": np.uint32,
    "I64": np.int64,
}
_NGRAM = re.compile(
    r"language_model\.model\.layers\.(\d+)\.ple\.ple_embedding\."
    r"ngram_embedding\.shards\.(\d+)\.(weight|scales|biases)"
)
_ERGO_CHUNKED_TABLES = ("tok_embeddings.weight", "output.weight")


def _ergo_module():
    serve_dir = str(Path(__file__).resolve().parents[1] / "serve")
    if serve_dir not in sys.path:
        sys.path.insert(0, serve_dir)
    import mlx_omarchy_ergo

    mlx_omarchy_ergo.register()
    return importlib.import_module(mlx_omarchy_ergo.MODEL_NAME)


def _array(raw, dtype, shape):
    import mlx.core as mx

    x = mx.array(np.frombuffer(raw, dtype=_DTYPES[dtype]).reshape(shape))
    return x.view(mx.bfloat16) if dtype == "BF16" else x


def vram_array(raw, dtype, shape):
    """Stage just one owned tensor through Omarchy's inference-weight loader.

    mx.array(host_buffer) can land in system RAM on a discrete GPU. Only
    direct safetensors loads use the device-local upload route. Check the
    backend's allocation record, not device_info's cached weight counter:
    a failed card allocation otherwise silently returns a mapped buffer.
    Called only in the benchmark's dedicated, single-loader process.
    """
    import mlx.core as mx

    meta = {"tensor": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(raw)]}}
    header = json.dumps(meta).encode()
    header += b" " * (-len(header) % 8)
    with os.fdopen(os.memfd_create("expert-bank"), "wb") as f, tempfile.TemporaryFile() as log:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(raw)
        f.flush()
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            value = mx.load(f"/proc/self/fd/{f.fileno()}", format="safetensors")["tensor"]
            mx.eval(value)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            log.seek(0)
            trace = log.read()
            os.write(2, trace)
        match = re.search(rb"placement=device-local heap=\d+ bytes=(\d+) mapped=0", trace)
        if not match or int(match[1]) < len(raw) or b"falling back" in trace:
            raise RuntimeError("could not verify device-local expert allocation")
        return value


@dataclass(frozen=True)
class Span:
    file: Path
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]

    def read_rows(self, ids, fd=None):
        stride = self.size // self.shape[0]
        raw = bytearray(len(ids) * stride)
        mv = memoryview(raw)
        if fd is not None:
            for pos, row in enumerate(ids):
                if not 0 <= row < self.shape[0]:
                    raise ValueError("row outside checkpoint tensor")
                chunk = os.pread(fd, stride, self.offset + row * stride)
                if len(chunk) != stride:
                    raise EOFError("truncated checkpoint row")
                mv[pos * stride : (pos + 1) * stride] = chunk
            return raw
        with self.file.open("rb", buffering=0) as f:
            for pos, row in enumerate(ids):
                if not 0 <= row < self.shape[0]:
                    raise ValueError("row outside checkpoint tensor")
                f.seek(self.offset + row * stride)
                if f.readinto(mv[pos * stride : (pos + 1) * stride]) != stride:
                    raise EOFError("truncated checkpoint row")
        return raw


class _EmbeddingHead:
    """Qwen4-Exp PLE lookup without reassembling the 51B-entry table.

    MLX computes the hash as usual. Translate its single row ID to an equal-size
    checkpoint shard, then dequantize just that row on the selected GPU.
    """

    def __init__(self, shards, offset, size, quant, digest):
        self.shards, self.offset, self.size, self.quant = shards, offset, size, quant
        self.digest = digest

    def __call__(self, ids):
        import mlx.core as mx

        row = ids.item()
        if not 0 <= row < self.size:
            raise ValueError("invalid n-gram index")
        shard, row = divmod(self.offset + row, self.shards[0]["weight"].shape[0])
        data = {}
        for part, span in self.shards[shard].items():
            raw = span.read_rows([row])
            self.digest.update(raw)
            data[part] = _array(raw, span.dtype, (*ids.shape, span.shape[1]))
        if "scales" not in data:
            return data["weight"]
        return mx.dequantize(data["weight"], data["scales"], data["biases"], **self.quant[shard])


class Checkpoint:
    """Compute the two read plans from headers before touching any weight data."""

    def __init__(self, root: Path, split: int | None = None):
        self.materialize = _array
        self.config = json.loads((root / "config.json").read_text())
        model_type = self.config.get("model_type")
        self.qwen4 = model_type == "qwen4_exp"
        self.ergo = model_type == "ergo"
        if not (self.qwen4 or self.ergo or model_type == "qwen3_5_moe"):
            raise ValueError("expected a converted qwen3_5_moe, qwen4_exp or ergo checkpoint")
        self.ngrams = {}
        text = self.config if self.ergo else self.config["text_config"]
        self.experts = text["num_experts"]
        self.top_k = text["num_experts_per_tok"]
        self.layers = text["num_hidden_layers"]
        self.dense_blocks = int(text.get("num_dense_blocks", 0)) if self.ergo else 0
        self.moe_layers = self.layers - self.dense_blocks
        self.width = text["hidden_size"]
        self.vocab_size = text["vocab_size"]
        self.split = self.experts // 2 if split is None else split
        if not (
            0 < self.split < self.experts
            and 0 < self.top_k < self.experts
            and self.moe_layers > 0
        ):
            raise ValueError("need a sparse router and two non-empty expert ranges")
        if self.ergo:
            qmethod = self.config.get("quantization_config", {}).get("quant_method")
            self.bits = 4 if qmethod == "mxfp4" else (8 if qmethod == "mxfp8" else None)
        else:
            self.bits = self.config.get("quantization", {}).get("bits")

        self.spans = [{}, {}]
        self.parameters = 0
        headers = {}
        manifest = {}
        for name, filename in sorted(_load_weight_map(root).items()):
            if name.startswith(("vision_tower.", "mtp.")):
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
            if self.ergo and dtype == "U8":
                if not name.endswith("_scale"):
                    # MXFP4 packs two 4-bit weights per U8 byte; MXFP8 is 1 byte/weight.
                    self.parameters += math.prod(shape) * (2 if self.bits == 4 else 1)
            elif dtype == "U32":
                # Count logical weights, not packed words or affine metadata.
                q = self.config.get("quantization", {})
                bits = q.get(name.removesuffix(".weight"), q).get("bits")
                if not bits or not name.endswith(".weight") or shape[-1] * 32 % bits:
                    raise ValueError(f"invalid packed weight or missing bit width: {name}")
                self.parameters += math.prod(shape) * 32 // bits
            elif dtype != "I64" and not name.endswith((".scales", ".biases", "_scale")):
                self.parameters += math.prod(shape)
            if self.qwen4 and (match := _NGRAM.fullmatch(name)):
                layer, shard, part = match.groups()
                table = self.ngrams.setdefault(int(layer), {})
                table.setdefault(int(shard), {})[part] = Span(
                    path, base + start, end - start, dtype, shape
                )
            elif self.ergo and (match := _ERGO_BANK.fullmatch(name)):
                layer, part = match.groups()
                layer_i = int(layer)
                if len(shape) != 3 or shape[0] != self.experts or not (
                    self.dense_blocks <= layer_i < self.layers
                ):
                    raise ValueError(f"invalid stacked expert axis: {name}")
                row = (end - start) // self.experts
                cut = start + row * self.split
                self.spans[0][name] = Span(
                    path, base + start, cut - start, dtype, (self.split, *shape[1:])
                )
                self.spans[1][f"banks.{layer}.{part}"] = Span(
                    path, base + cut, end - cut, dtype, (self.experts - self.split, *shape[1:])
                )
            elif not self.ergo and (match := _BANK.fullmatch(name)):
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

        if self.ergo:
            for layer in range(self.dense_blocks, self.layers):
                for proj in ("up_proj", "down_proj"):
                    key = f"banks.{layer}.{proj}"
                    if key not in self.spans[1]:
                        raise ValueError(f"missing expert bank: {key}")
        else:
            for layer in range(self.layers):
                for proj in ("gate", "up", "down"):
                    key = f"banks.{layer}.{proj}_proj.weight"
                    if key not in self.spans[1]:
                        raise ValueError(f"missing expert bank: {key}")
        self.sizes = [sum(s.size for s in spans.values()) for spans in self.spans]
        self.peer_layers = [{} for _ in range(self.layers)]
        for key, span in self.spans[1].items():
            _, layer, part = key.split(".", 2)
            self.peer_layers[int(layer)][part] = span
        self.peer_row_bytes = [
            sum(span.size // span.shape[0] for span in layer.values()) for layer in self.peer_layers
        ]
        self.expert_bytes = [
            sum(self.peer_row_bytes) * count for count in (self.split, self.experts - self.split)
        ]
        self.ngram_bytes = sum(
            span.size
            for table in self.ngrams.values()
            for shard in table.values()
            for span in shard.values()
        )
        self.identity = hashlib.sha256(
            json.dumps([self.config, manifest, self.split], sort_keys=True).encode()
        ).hexdigest()

    def _bind_embeddings(self, model):
        self.ngram_digest = hashlib.sha256()
        q = self.config.get("quantization", {})
        for index, shards in self.ngrams.items():
            table = model.layers[index].ple.ple_embedding
            if set(shards) != set(range(len(shards))) or "weight" not in shards[0]:
                raise ValueError("incomplete n-gram table")
            rows = shards[0]["weight"].shape[0]
            quant = []
            dim = self.config["text_config"]["ple_embed_dim"] // len(table.head_vocab_sizes)
            for i in range(len(shards)):
                prefix = f"language_model.model.layers.{index}.ple.ple_embedding.ngram_embedding.shards.{i}"
                spec = q.get(prefix, q)
                packed = shards[i]["weight"].dtype == "U32"
                expected = {"weight": dim}
                if packed:
                    bits, group = spec["bits"], spec["group_size"]
                    if dim * bits % 32 or dim % group or spec.get("mode", "affine") != "affine":
                        raise ValueError("unsupported packed n-gram format")
                    expected = {
                        "weight": dim * bits // 32,
                        "scales": dim // group,
                        "biases": dim // group,
                    }
                    quant.append({"bits": bits, "group_size": group})
                else:
                    quant.append(None)
                if {k: s.shape for k, s in shards[i].items()} != {
                    k: (rows, n) for k, n in expected.items()
                }:
                    raise ValueError("inconsistent n-gram shard layout")
            if sum(table.head_vocab_sizes) > rows * len(shards):
                raise ValueError("truncated n-gram table")
            offset = 0
            heads = []
            for size in table.head_vocab_sizes:
                heads.append(_EmbeddingHead(shards, offset, size, quant, self.ngram_digest))
                offset += size
            table.ngram_embedding = heads

    def working_set(self, page_peer=False):
        if not page_peer:
            return self.sizes
        rows = min(self.top_k, self.experts - self.split)
        return [self.sizes[0], rows * max(self.peer_row_bytes)]

    def load_peer(self, budget, page_peer=False, *, hash_all=True):
        if not page_peer:
            model, digest = self.load(1, budget)
            return model.banks, digest
        if self.working_set(True)[1] > budget:
            raise MemoryError("peer budget cannot hold one layer's top-k rows")
        if not hash_all:
            # On network storage do not stream the whole file before token 1.
            # The receipt hashes the exact pages transferred instead.
            return PagedBanks(self), None
        # Hash the same owned bytes in the same order as the resident loader.
        # Never materialize a whole bank, even for the pre-decode hash.
        digest = hashlib.sha256()
        for span in self.spans[1].values():
            with span.file.open("rb", buffering=0) as f:
                f.seek(span.offset)
                remaining = span.size
                while remaining:
                    chunk = f.read(min(remaining, budget, 8 << 20))
                    if not chunk:
                        raise EOFError("truncated peer bank")
                    digest.update(chunk)
                    remaining -= len(chunk)
        return PagedBanks(self), digest.hexdigest()

    def _materialize_peer_span(self, raw, span, rows, part, layer_spans):
        # Pack Ergo MXFP4/MXFP8 U8 expert weights directly as U32 words so discrete
        # GPU uploads land straight in device-local VRAM without a .view() copy.
        if (
            self.ergo
            and span.dtype == "U8"
            and part in ("up_proj", "down_proj")
            and f"{part}_scale" in layer_spans
            and span.shape[-1] % 4 == 0
        ):
            return self.materialize(raw, "U32", (rows, *span.shape[1:-1], span.shape[-1] // 4))
        return self.materialize(raw, span.dtype, (rows, *span.shape[1:]))

    def _load_chunked_span(self, span, digest, max_bytes):
        import mlx.core as mx

        row_bytes = max(1, span.size // span.shape[0])
        chunk_rows = max(1, (max_bytes // 2) // row_bytes)
        slices = []
        with span.file.open("rb", buffering=0) as f:
            f.seek(span.offset)
            for lo in range(0, span.shape[0], chunk_rows):
                rows = min(chunk_rows, span.shape[0] - lo)
                size = rows * row_bytes
                raw = f.read(size)
                if len(raw) != size:
                    raise EOFError("truncated chunked checkpoint tensor")
                digest.update(raw)
                chunk = self.materialize(raw, span.dtype, (rows, *span.shape[1:]))
                mx.eval(chunk)
                slices.append(chunk)
                del raw
        return chunk_rows, slices

    def load(self, rank: int, budget: int):
        """Read only owned bytes, preserving packed weights, scales and biases."""
        if rank not in (0, 1):
            raise ValueError("rank must be 0 or 1")
        if self.sizes[rank] > budget:
            raise MemoryError(f"rank {rank} needs {self.sizes[rank]} bytes for weights alone")
        import mlx.core as mx

        max_binding = _ergo_module()._max_binding_bytes() if (self.ergo and rank == 0) else 0
        digest = hashlib.sha256()
        weights = {}
        chunked = {}
        for key, span in self.spans[rank].items():
            if (
                self.ergo
                and rank == 0
                and key in _ERGO_CHUNKED_TABLES
                and span.size > max_binding
            ):
                chunked[key] = self._load_chunked_span(span, digest, max_binding)
                continue
            with span.file.open("rb", buffering=0) as f:
                f.seek(span.offset)
                raw = f.read(span.size)
            if len(raw) != span.size:
                raise EOFError(f"truncated checkpoint tensor: {key}")
            digest.update(raw)
            if self.ergo and rank == 1:
                _, layer_s, part = key.split(".", 2)
                value = self._materialize_peer_span(
                    raw, span, span.shape[0], part, self.peer_layers[int(layer_s)]
                )
            else:
                value = self.materialize(raw, span.dtype, span.shape)
            mx.eval(value)
            weights[key] = value
            del raw
        model = self._bind(rank, weights, chunked_tables=chunked)
        mx.eval(model.parameters())
        return model, digest.hexdigest()

    def _bind_ergo(self, rank, weights, *, peer_layer=None, chunked_tables=None):
        import mlx.core as mx
        from mlx import nn
        from mlx_lm.models.switch_layers import SwitchLinear, SwitchMLP

        ergo_mod = _ergo_module()
        if rank == 0:
            model = ergo_mod.Model(ergo_mod.ModelArgs.from_dict(self.config))
            for i in range(self.dense_blocks, self.layers):
                model.model.layers[i].mlp.switch_mlp = SwitchMLP(
                    self.width,
                    self.config["moe_intermediate_size"],
                    self.split,
                    activation=ergo_mod._relu2,
                )
            chunked_tables = chunked_tables or {}
            if "tok_embeddings.weight" in chunked_tables:
                model.model.embed_tokens = nn.Module()
            if "output.weight" in chunked_tables:
                model.lm_head = nn.Module()
            weights = model.sanitize(weights)
            model.load_weights(list(weights.items()), strict=True)
            if "tok_embeddings.weight" in chunked_tables:
                chunk_rows, slices = chunked_tables["tok_embeddings.weight"]
                emb = ergo_mod._ChunkedEmbedding.__new__(ergo_mod._ChunkedEmbedding)
                nn.Module.__init__(emb)
                emb.dtype = slices[0].dtype
                emb.chunk_rows = chunk_rows
                emb.slices = slices
                model.model.embed_tokens = emb
            if "output.weight" in chunked_tables:
                _, slices = chunked_tables["output.weight"]
                head = ergo_mod._ChunkedLinear.__new__(ergo_mod._ChunkedLinear)
                nn.Module.__init__(head)
                head.dtype = slices[0].dtype
                head.slices = slices
                model.lm_head = head
            model.eval()
            return model

        model = nn.Module()
        slots = [0] if peer_layer is not None else list(range(self.dense_blocks, self.layers))
        count = (
            self.experts - self.split
            if peer_layer is None
            else weights["banks.0.up_proj"].shape[0]
        )
        if peer_layer is not None:
            model.banks = [
                SwitchMLP(
                    self.width,
                    self.config["moe_intermediate_size"],
                    count,
                    activation=ergo_mod._relu2,
                )
            ]
        else:
            model.banks = [
                None
                if i < self.dense_blocks
                else SwitchMLP(
                    self.width,
                    self.config["moe_intermediate_size"],
                    count,
                    activation=ergo_mod._relu2,
                )
                for i in range(self.layers)
            ]
        mapped = {}
        packed = set()
        for slot in slots:
            for src, dst in (("up_proj", "fc1"), ("down_proj", "fc2")):
                w_key = f"banks.{slot}.{src}"
                s_key = f"{w_key}_scale"
                target = f"banks.{slot}.{dst}"
                if s_key in weights:
                    w = weights[w_key]
                    mapped[f"{target}.weight"] = (
                        w if w.dtype == mx.uint32 else w.view(mx.uint8).view(mx.uint32)
                    )
                    mapped[f"{target}.scales"] = weights[s_key]
                    packed.add(target)
                else:
                    mapped[f"{target}.weight"] = weights[w_key].swapaxes(1, 2)
        if packed:
            def _mx_params(path, module):
                if path not in packed or not isinstance(module, SwitchLinear):
                    return False
                bits = mapped[f"{path}.weight"].shape[-1] // mapped[f"{path}.scales"].shape[-1]
                return {"group_size": 32, "bits": bits, "mode": "mxfp4" if bits == 4 else "mxfp8"}

            nn.quantize(model, class_predicate=_mx_params)
        model.load_weights(list(mapped.items()), strict=True)
        model.eval()
        return model

    def _bind(self, rank, weights, *, peer_layer=None, chunked_tables=None):
        if self.ergo:
            return self._bind_ergo(
                rank, weights, peer_layer=peer_layer, chunked_tables=chunked_tables
            )
        from mlx import nn
        from mlx_lm.models.switch_layers import SwitchGLU

        text = self.config["text_config"]
        if rank == 0:
            if self.qwen4:
                from mlx_lm.models.qwen4_exp import Model, ModelArgs
            else:
                from mlx_lm.models.qwen3_5_moe import Model, ModelArgs

            # Construct *local* banks even before quantization. Restore the global
            # gate, not the full SwitchGLU, before strict weight shape checking.
            local = dict(text, num_experts=self.split)
            model = Model(ModelArgs.from_dict(dict(self.config, text_config=local)))
            for layer in model.layers:
                layer.mlp.num_experts = self.experts
                layer.mlp.gate = nn.Linear(self.width, self.experts, bias=False)
        else:
            model = nn.Module()
            count = (
                self.experts - self.split
                if peer_layer is None
                else weights["banks.0.up_proj.weight"].shape[0]
            )
            model.banks = [
                SwitchGLU(self.width, text["moe_intermediate_size"], count)
                for _ in range(self.layers if peer_layer is None else 1)
            ]

        # The Omarchy mlx-lm series splits fused Q/gate rows here. Quantize
        # after sanitization so both projections see their scales.
        if rank == 0:
            if self.ngrams:
                self._bind_embeddings(model)
                for layer in self.ngrams:
                    key = f"language_model.model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight_scale"
                    if key in weights and weights.pop(key).item() != 1.0:
                        raise ValueError("unsupported non-unit PLE weight scale")
            weights = model.sanitize(weights)
            if self.ngrams:
                # The vendored sanitizer detects mlx-vlm's unfused norms by
                # the presence of the (file-backed) n-gram shard keys.
                from mlx_lm.models.qwen4_exp.checkpoint import _FOLD_ONE

                for key in weights:
                    if key.endswith(_FOLD_ONE):
                        weights[key] = 1.0 + weights[key]
        if q := self.config.get("quantization"):

            def quantized(key, module):
                if not hasattr(module, "to_quantized") or key + ".scales" not in weights:
                    return False
                if rank:
                    _, layer, proj = key.split(".")
                    if peer_layer is not None:
                        layer = peer_layer
                    key = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}"
                elif self.qwen4:
                    key = "language_model." + key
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


class PagedBanks:
    """File-backed peer. Only the selected rows of the current layer enter MLX."""

    def __init__(self, plan, readers: int = 4):
        self.plan = plan
        self.read_bytes = 0
        self.digest = hashlib.sha256()
        self.peak_expert_bytes = 0
        self.peak_rows = 0
        self._fds: dict[Path, int] = {}
        self._pool = ThreadPoolExecutor(max_workers=readers) if readers > 1 else None

    def _fd(self, path: Path) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def run(self, layer, x, ids):
        import mlx.core as mx

        layer_spans = self.plan.peer_layers[layer]
        items = sorted(layer_spans.items())
        fds = [self._fd(span.file) for _, span in items]
        if self._pool is not None and len(items) > 1:
            raws = list(
                self._pool.map(lambda pair: pair[0].read_rows(ids, pair[1]), zip((s for _, s in items), fds))
            )
        else:
            raws = [span.read_rows(ids, fd) for (_, span), fd in zip(items, fds)]
        weights = {}
        for (part, span), raw in zip(items, raws):
            self.read_bytes += len(raw)
            self.digest.update(raw)
            weights["banks.0." + part] = self.plan._materialize_peer_span(
                raw, span, len(ids), part, layer_spans
            )
        mx.eval(weights)
        self.peak_expert_bytes = max(
            self.peak_expert_bytes, sum(w.nbytes for w in weights.values())
        )
        self.peak_rows = max(self.peak_rows, len(ids))
        # All projections were compacted in pick order. Preserve the original
        # layer number for per-projection quantization overrides.
        bank = self.plan._bind(1, weights, peer_layer=layer).banks[0]
        indices = mx.arange(len(ids), dtype=mx.uint32).reshape(1, 1, -1)
        return bank(x, indices)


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


def serve_banks(plan, banks, reader, writer, dispatch_count=None):
    """Run the expert-only side on a buffered, ordered duplex stream."""
    import mlx.core as mx

    count = 0
    start_dispatches = None
    try:
        while True:
            request = read_message(reader)
            if request == "begin-decode":
                mx.synchronize()
                start_dispatches = dispatch_count() if dispatch_count else None
                send_message(writer, "ready")
                continue
            if request == "stop":
                mx.synchronize()
                send_message(
                    writer,
                    {
                        "routes": count,
                        "decode_vk_dispatches": (
                            dispatch_count() - start_dispatches
                            if start_dispatches is not None
                            else None
                        ),
                        "peak_bytes": mx.get_peak_memory(),
                        "routed_read_bytes": getattr(banks, "read_bytes", 0),
                        **(
                            {
                                "peak_paged_expert_bytes": banks.peak_expert_bytes,
                                "peak_paged_rows": banks.peak_rows,
                                "routed_sha256": banks.digest.hexdigest(),
                            }
                            if isinstance(banks, PagedBanks)
                            else {}
                        ),
                    },
                )
                return
            layer, ids, dtype = request
            if (
                type(layer) is not int
                or not 0 <= layer < plan.layers
                or (hasattr(plan, "peer_layers") and not plan.peer_layers[layer])
                or not 0 < len(ids) <= plan.top_k
                or any(type(i) is not int or not 0 <= i < plan.experts - plan.split for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("invalid peer expert request")
            x = _receive(reader, dtype, (1, 1, plan.width))
            if isinstance(banks, PagedBanks):
                y = banks.run(layer, x, ids)
            else:
                y = banks[layer](x, mx.array([[ids]], dtype=mx.uint32))
            mx.eval(y)
            if y.dtype != x.dtype or y.shape != (1, 1, len(ids), plan.width):
                raise ValueError("unexpected expert result shape or dtype")
            writer.write(memoryview(y).cast("B"))
            writer.flush()
            count += len(ids)
    finally:
        if isinstance(banks, PagedBanks):
            banks.close()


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
            if hasattr(layer.mlp, "switch_mlp"):
                layer.mlp.switch_mlp = RoutedSwitch(self, index, layer.mlp.switch_mlp)

    def dispatch(self, layer, x, ids):
        import mlx.core as mx

        dtype = {mx.bfloat16: "BF16", mx.float16: "F16", mx.float32: "F32"}[x.dtype]
        send_message(self.writer, [layer, ids, dtype])
        self.writer.write(memoryview(x).cast("B"))
        self.writer.flush()
        return _receive(self.reader, dtype, (1, 1, len(ids), self.plan.width))

    def begin_decode(self):
        send_message(self.writer, "begin-decode")
        if read_message(self.reader) != "ready":
            raise ValueError("peer did not confirm decode boundary")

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
