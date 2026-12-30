"""ESPA/LUMI hierarchical expert cache and overlapped wave prefill (arXiv:2612.29160).

Implements the verified lossless mechanisms from LUMI (Section 3.2, Appendices A.2-A.4, H)
for out-of-RAM native FP8 and MXFP4/MXFP8 Mixture-of-Experts checkpoints:

1. 4 KiB-aligned contiguous expert-row storage (`AlignedExpertPack` + `SafetensorsExpertSource`):
   preserves native packed weight and scale bytes verbatim with zero re-quantization, aligns every
   expert row and bank boundary to 4 KiB for O_DIRECT / io_uring reads, and verifies per-row
   SHA-256 checksums before atomically publishing the pack index.
2. Inclusive GPU <= Host <= SSD three-tier expert cache (`InclusiveExpertCache`):
   enforces `gpu_slots <= host_slots`, keeps every GPU-resident expert backed by Host RAM so GPU
   eviction is a metadata update and non-inclusive deadlocks cannot occur, and refcounts host slots
   feeding in-flight H2D transfers so SSD reads never overwrite active DMA source bytes. On
   unified-memory hosts (`unified_memory=True`), the two copies share a physical budget.
3. 1-anchor-slot-per-layer + LRU eviction:
   reserves one anchor slot per layer for that layer's hottest resident expert so a multi-layer
   token sweep cannot thrash hot experts across layers, while evicting remaining slots by LRU.
   Draft-directed host reads are opt-in. No LFU replacement or CPU expert computation.
4. Storage-aware overlapped decode and double-buffered wave prefill (`WavePrefillScheduler`):
   during decode, overlaps host-only hit H2D copies (`h2`) with SSD miss reads (`m`) per Eq. 2;
   during prefill, routes each chunk into waves sized to half the GPU pool and overlaps next-wave
   SSD/H2D loads into alternating slot group B while the GPU computes wave A, reproducing resident
   outputs bit-for-bit.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import mflashkv_io
from .expert_pressure import ExpertPressure

try:
    import mlx.core as mx
except ImportError:  # host/CI unit tests run without mlx installed
    mx = None

ALIGN = 4096
PACK_VERSION = 1
PACK_MAGIC = b"LUMIEX01"
INDEX_FILENAME = "lumi_index.json"
DEFAULT_SHARD_MAX_BYTES = 4 << 30

# Native packed expert dtypes preserved verbatim without re-quantization.
NATIVE_EXPERT_DTYPES = frozenset({"U8", "F8_E4M3", "F8_E5M2", "BF16", "F16", "F32", "U32"})
_NP_DTYPE_FOR_SAFETENSORS = {
    "U8": np.uint8,
    "F8_E4M3": np.uint8,
    "F8_E5M2": np.uint8,
    "BF16": np.uint16,
    "F16": np.float16,
    "F32": np.float32,
    "U32": np.uint32,
}


def align_up(n: int, align: int = ALIGN) -> int:
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {align}")
    return (n + align - 1) & ~(align - 1)


def align_down(n: int, align: int = ALIGN) -> int:
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {align}")
    return n & ~(align - 1)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


@dataclass(frozen=True)
class BankSpec:
    """One tensor bank inside a 4 KiB-aligned expert row."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset_in_row: int
    nbytes: int
    view_uint32: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "offset_in_row": self.offset_in_row,
            "nbytes": self.nbytes,
            "view_uint32": self.view_uint32,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BankSpec:
        return cls(
            name=str(d["name"]),
            dtype=str(d["dtype"]),
            shape=tuple(int(x) for x in d["shape"]),
            offset_in_row=int(d["offset_in_row"]),
            nbytes=int(d["nbytes"]),
            view_uint32=bool(d.get("view_uint32", False)),
        )


@dataclass(frozen=True)
class ExpertRowEntry:
    """Descriptor for one contiguous, 4 KiB-aligned routed expert row on SSD."""

    layer: int
    expert: int
    shard: str
    row_offset: int
    row_nbytes: int
    payload_nbytes: int
    sha256: str
    banks: tuple[BankSpec, ...]

    def validate(self) -> None:
        if self.row_offset < 0 or self.row_offset % ALIGN != 0:
            raise ValueError(f"expert ({self.layer}, {self.expert}) row_offset {self.row_offset} not {ALIGN}-byte aligned")
        if self.row_nbytes <= 0 or self.row_nbytes % ALIGN != 0:
            raise ValueError(f"expert ({self.layer}, {self.expert}) row_nbytes {self.row_nbytes} not {ALIGN}-byte aligned")
        if self.payload_nbytes <= 0 or self.payload_nbytes > self.row_nbytes:
            raise ValueError(f"expert ({self.layer}, {self.expert}) payload_nbytes {self.payload_nbytes} invalid")
        for b in self.banks:
            if b.dtype not in NATIVE_EXPERT_DTYPES:
                raise ValueError(f"unsupported native expert dtype {b.dtype!r} in bank {b.name!r}")
            if b.offset_in_row < 0 or b.offset_in_row % ALIGN != 0:
                raise ValueError(f"bank {b.name!r} offset_in_row {b.offset_in_row} not {ALIGN}-byte aligned")
            if b.offset_in_row + b.nbytes > self.row_nbytes:
                raise ValueError(f"bank {b.name!r} exceeds row_nbytes {self.row_nbytes}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "expert": self.expert,
            "shard": self.shard,
            "row_offset": self.row_offset,
            "row_nbytes": self.row_nbytes,
            "payload_nbytes": self.payload_nbytes,
            "sha256": self.sha256,
            "banks": [b.to_dict() for b in self.banks],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ExpertRowEntry:
        entry = cls(
            layer=int(d["layer"]),
            expert=int(d["expert"]),
            shard=str(d["shard"]),
            row_offset=int(d["row_offset"]),
            row_nbytes=int(d["row_nbytes"]),
            payload_nbytes=int(d["payload_nbytes"]),
            sha256=str(d["sha256"]),
            banks=tuple(BankSpec.from_dict(b) for b in d["banks"]),
        )
        entry.validate()
        return entry


@dataclass(frozen=True)
class HostExpertPayload:
    """Host-resident expert banks unpacked from a single contiguous 4 KiB-aligned row."""

    layer: int
    expert: int
    banks: Mapping[str, np.ndarray]
    nbytes: int


def unpack_expert_row(entry: ExpertRowEntry, raw: bytes | bytearray | memoryview) -> HostExpertPayload:
    """Zero-copy view of one 4 KiB-aligned expert row into named numpy bank arrays."""
    if len(raw) < entry.row_nbytes:
        raise OSError(f"short expert row read for ({entry.layer}, {entry.expert}): {len(raw)} < {entry.row_nbytes}")
    mv = memoryview(raw)
    banks: dict[str, np.ndarray] = {}
    for spec in entry.banks:
        span = mv[spec.offset_in_row : spec.offset_in_row + spec.nbytes]
        np_dt = _NP_DTYPE_FOR_SAFETENSORS[spec.dtype]
        arr = np.frombuffer(span, dtype=np_dt).reshape(spec.shape)
        if spec.view_uint32:
            arr = arr.view(np.uint32)
        banks[spec.name] = arr
    return HostExpertPayload(layer=entry.layer, expert=entry.expert, banks=banks, nbytes=entry.row_nbytes)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    fd = os.open(path, os.O_RDONLY)
    try:
        hdr_len_bytes = os.pread(fd, 8, 0)
        if len(hdr_len_bytes) != 8:
            raise OSError(f"truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = os.pread(fd, hdr_len, 8)
        if len(hdr_raw) != hdr_len:
            raise OSError(f"truncated safetensors header in {path}")
        return 8 + hdr_len, json.loads(hdr_raw.decode("utf-8"))
    finally:
        os.close(fd)


def _load_weight_map(checkpoint_dir: Path) -> dict[str, str]:
    idx_path = checkpoint_dir / "model.safetensors.index.json"
    if idx_path.exists():
        return dict(json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"])
    single = checkpoint_dir / "model.safetensors"
    if single.exists():
        _, hdr = _read_safetensors_header(single)
        return {k: single.name for k in hdr if k != "__metadata__"}
    raise FileNotFoundError(f"no safetensors index or model.safetensors under {checkpoint_dir}")


@dataclass(frozen=True)
class ExpertTensorBinding:
    """Maps a logical bank name (e.g. 'fc1.weight') to a safetensors tensor and slice."""

    bank_name: str
    tensor_name: str
    stacked_axis0: bool  # True if tensor shape is [num_experts, ...], False if per-expert tensor
    view_uint32: bool = False


class AlignedExpertPack:
    """4 KiB-aligned contiguous on-disk expert-row pack (LUMI FTW layout, Appendix A.2)."""

    def __init__(self, root: str | Path, entries: Mapping[tuple[int, int], ExpertRowEntry], metadata: Mapping[str, Any]):
        self.root = Path(root)
        self.entries: dict[tuple[int, int], ExpertRowEntry] = dict(entries)
        self.metadata = dict(metadata)
        self.row_bytes = max((e.row_nbytes for e in self.entries.values()), default=0)
        first = next(iter(self.entries.values()), None)
        self.bank_names: tuple[str, ...] = tuple(b.name for b in first.banks) if first is not None else ()

    @classmethod
    def open(cls, pack_dir: str | Path) -> AlignedExpertPack:
        root = Path(pack_dir)
        idx = json.loads((root / INDEX_FILENAME).read_text(encoding="utf-8"))
        if idx.get("magic") != PACK_MAGIC.decode("ascii") or idx.get("version") != PACK_VERSION:
            raise ValueError(f"unsupported LUMI pack format in {root}")
        if int(idx.get("alignment", 0)) != ALIGN:
            raise ValueError(f"LUMI pack alignment must be {ALIGN}, got {idx.get('alignment')}")
        entries: dict[tuple[int, int], ExpertRowEntry] = {}
        for raw_entry in idx["experts"]:
            entry = ExpertRowEntry.from_dict(raw_entry)
            entries[(entry.layer, entry.expert)] = entry
        return cls(root, entries, idx.get("metadata", {}))

    def entry_for(self, layer: int, expert: int) -> ExpertRowEntry:
        return self.entries[(layer, expert)]

    def read_size(self, key: tuple[int, int]) -> int:
        return self.entries[key].row_nbytes

    def read_slices_for(self, keys: Sequence[tuple[int, int]]) -> list[tuple[str, int, int]]:
        wants = []
        for layer, expert in keys:
            entry = self.entries[(layer, expert)]
            wants.append((str(self.root / entry.shard), entry.row_offset, entry.row_nbytes))
        return wants

    def decode_row(self, key: tuple[int, int], raw: bytes | bytearray | memoryview, *, verify: bool = False) -> HostExpertPayload:
        entry = self.entries[key]
        if verify:
            digest = hashlib.sha256(memoryview(raw)[: entry.row_nbytes]).hexdigest()
            if digest != entry.sha256:
                raise OSError(f"checksum mismatch on expert {key}: {digest} != {entry.sha256}")
        return unpack_expert_row(entry, raw)

    @classmethod
    def build_from_safetensors(
        cls,
        src_dir: str | Path,
        dst_dir: str | Path,
        bindings_by_expert: Mapping[tuple[int, int], Sequence[ExpertTensorBinding]],
        *,
        shard_max_bytes: int = DEFAULT_SHARD_MAX_BYTES,
        verify_checksum: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> AlignedExpertPack:
        """Convert native FP8/MXFP4/MXFP8 safetensors routed experts into 4 KiB-aligned rows.

        Preserves packed weight and scale bytes verbatim with zero re-quantization. Every bank
        start, expert row offset, and shard boundary is aligned to 4 KiB, and every written row is
        SHA-256 verified before atomically publishing `lumi_index.json`.
        """
        src = Path(src_dir)
        dst = Path(dst_dir)
        dst.mkdir(parents=True, exist_ok=True)
        weight_map = _load_weight_map(src)
        shard_headers: dict[str, tuple[int, dict[str, Any]]] = {}
        open_fds: dict[str, int] = {}

        def _tensor_meta(tname: str) -> tuple[int, int, str, tuple[int, ...], int]:
            shard_name = weight_map[tname]
            if shard_name not in shard_headers:
                shard_path = src / shard_name
                shard_headers[shard_name] = _read_safetensors_header(shard_path)
                open_fds[shard_name] = os.open(shard_path, os.O_RDONLY)
            base, hdr = shard_headers[shard_name]
            info = hdr[tname]
            dtype = str(info["dtype"])
            if dtype not in NATIVE_EXPERT_DTYPES:
                raise ValueError(f"tensor {tname!r} dtype {dtype!r} is not a supported native packed expert dtype")
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            shape = tuple(int(x) for x in info["shape"])
            return open_fds[shard_name], base + start, dtype, shape, end - start

        entries: dict[tuple[int, int], ExpertRowEntry] = {}
        shard_idx = 0
        shard_name = f"experts-{shard_idx:05d}.lumi"
        shard_fd = os.open(dst / shard_name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        shard_off = ALIGN  # reserve first 4 KiB page for magic header so every row starts >= 4096 aligned
        header_page = PACK_MAGIC + struct.pack("<II", PACK_VERSION, ALIGN)
        header_page = header_page.ljust(ALIGN, b"\x00")
        os.pwrite(shard_fd, header_page, 0)
        written_shards = [shard_name]

        try:
            for (layer, expert) in sorted(bindings_by_expert):
                bindings = bindings_by_expert[(layer, expert)]
                if not bindings:
                    raise ValueError(f"expert ({layer}, {expert}) has no tensor bindings")
                bank_specs: list[BankSpec] = []
                row_buf = bytearray()
                payload_nbytes = 0
                for bind in bindings:
                    fd, abs_off, dtype, shape, total_bytes = _tensor_meta(bind.tensor_name)
                    if bind.stacked_axis0:
                        if not shape or expert < 0 or expert >= shape[0]:
                            raise IndexError(f"expert {expert} out of bounds for {bind.tensor_name} shape {shape}")
                        slice_bytes = total_bytes // shape[0]
                        slice_off = abs_off + expert * slice_bytes
                        slice_shape = shape[1:]
                    else:
                        slice_bytes = total_bytes
                        slice_off = abs_off
                        slice_shape = shape
                    raw = os.pread(fd, slice_bytes, slice_off)
                    if len(raw) != slice_bytes:
                        raise OSError(f"short read on {bind.tensor_name}: {len(raw)} != {slice_bytes}")
                    bank_off = align_up(len(row_buf), ALIGN)
                    if bank_off > len(row_buf):
                        row_buf.extend(b"\x00" * (bank_off - len(row_buf)))
                    row_buf.extend(raw)
                    payload_nbytes += slice_bytes
                    bank_specs.append(
                        BankSpec(
                            name=bind.bank_name,
                            dtype=dtype,
                            shape=slice_shape,
                            offset_in_row=bank_off,
                            nbytes=slice_bytes,
                            view_uint32=bind.view_uint32,
                        )
                    )
                row_nbytes = align_up(len(row_buf), ALIGN)
                if row_nbytes > len(row_buf):
                    row_buf.extend(b"\x00" * (row_nbytes - len(row_buf)))
                if shard_off > ALIGN and shard_off + row_nbytes > shard_max_bytes:
                    os.fsync(shard_fd)
                    os.close(shard_fd)
                    shard_idx += 1
                    shard_name = f"experts-{shard_idx:05d}.lumi"
                    shard_fd = os.open(dst / shard_name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    os.pwrite(shard_fd, header_page, 0)
                    shard_off = ALIGN
                    written_shards.append(shard_name)
                os.pwrite(shard_fd, row_buf, shard_off)
                digest = hashlib.sha256(row_buf).hexdigest()
                entry = ExpertRowEntry(
                    layer=layer,
                    expert=expert,
                    shard=shard_name,
                    row_offset=shard_off,
                    row_nbytes=row_nbytes,
                    payload_nbytes=payload_nbytes,
                    sha256=digest,
                    banks=tuple(bank_specs),
                )
                entry.validate()
                entries[(layer, expert)] = entry
                shard_off += row_nbytes
            os.fsync(shard_fd)
        finally:
            os.close(shard_fd)
            for fd in open_fds.values():
                os.close(fd)

        if verify_checksum:
            for (layer, expert), entry in entries.items():
                fd = os.open(dst / entry.shard, os.O_RDONLY)
                try:
                    check = os.pread(fd, entry.row_nbytes, entry.row_offset)
                finally:
                    os.close(fd)
                if len(check) != entry.row_nbytes or hashlib.sha256(check).hexdigest() != entry.sha256:
                    raise OSError(f"post-write checksum verification failed for expert ({layer}, {expert})")

        index_payload = {
            "magic": PACK_MAGIC.decode("ascii"),
            "version": PACK_VERSION,
            "alignment": ALIGN,
            "shards": written_shards,
            "metadata": dict(metadata or {}),
            "experts": [entries[k].to_dict() for k in sorted(entries)],
        }
        _atomic_write_json(dst / INDEX_FILENAME, index_payload)
        return cls(dst, entries, index_payload["metadata"])


class SafetensorsExpertSource:
    """Direct 4 KiB-aligned reader for unpacked native FP8/MXFP4 safetensors checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        bindings_by_expert: Mapping[tuple[int, int], Sequence[ExpertTensorBinding]],
    ):
        self.root = Path(checkpoint_dir)
        self.weight_map = _load_weight_map(self.root)
        self.bindings = {k: tuple(v) for k, v in bindings_by_expert.items()}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self.row_bytes = self.read_size(next(iter(self.bindings))) if self.bindings else 0
        first_binds = next(iter(self.bindings.values()), ())
        self.bank_names: tuple[str, ...] = tuple(b.bank_name for b in first_binds)

    def _header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        with self._lock:
            got = self._headers.get(shard_name)
            if got is None:
                got = _read_safetensors_header(self.root / shard_name)
                self._headers[shard_name] = got
            return got

    def _slice_spec(self, expert: int, bind: ExpertTensorBinding) -> tuple[str, int, int, str, tuple[int, ...]]:
        shard_name = self.weight_map[bind.tensor_name]
        base, hdr = self._header(shard_name)
        info = hdr[bind.tensor_name]
        dtype = str(info["dtype"])
        if dtype not in NATIVE_EXPERT_DTYPES:
            raise ValueError(f"tensor {bind.tensor_name!r} dtype {dtype!r} unsupported for native expert streaming")
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        shape = tuple(int(x) for x in info["shape"])
        if bind.stacked_axis0:
            # Discovery gets the expert count from one bank. A shorter bank
            # must not turn a routed expert into a read of the next tensor.
            if not shape or not 0 <= expert < shape[0]:
                raise ValueError(f"expert {expert} out of bounds for {bind.tensor_name} shape {shape}")
            slice_bytes = (end - start) // shape[0]
            return str(self.root / shard_name), base + start + expert * slice_bytes, slice_bytes, dtype, shape[1:]
        return str(self.root / shard_name), base + start, end - start, dtype, shape

    def read_size(self, key: tuple[int, int]) -> int:
        return sum(self._slice_spec(key[1], b)[2] for b in self.bindings[key])

    def read_experts(self, keys: Sequence[tuple[int, int]], reader: mflashkv_io.ExpertReader) -> list[HostExpertPayload]:
        wants: list[tuple[str, int, int]] = []
        meta: list[tuple[tuple[int, int], list[tuple[ExpertTensorBinding, str, tuple[int, ...], int]]]] = []
        for layer, expert in keys:
            binds = self.bindings[(layer, expert)]
            per_expert = []
            for bind in binds:
                path, off, nbytes, dtype, shape = self._slice_spec(expert, bind)
                wants.append((path, off, nbytes))
                per_expert.append((bind, dtype, shape, nbytes))
            meta.append(((layer, expert), per_expert))
        raw_slices = reader.read_slices(wants)
        out: list[HostExpertPayload] = []
        cursor = 0
        for (layer, expert), per_expert in meta:
            banks: dict[str, np.ndarray] = {}
            total = 0
            for bind, dtype, shape, nbytes in per_expert:
                raw = raw_slices[cursor]
                cursor += 1
                arr = np.frombuffer(raw, dtype=_NP_DTYPE_FOR_SAFETENSORS[dtype]).reshape(shape)
                if bind.view_uint32:
                    arr = arr.view(np.uint32)
                banks[bind.bank_name] = arr
                total += nbytes
            out.append(HostExpertPayload(layer=layer, expert=expert, banks=banks, nbytes=total))
        return out


def discover_ergo_bindings(checkpoint_dir: str | Path, layers: Sequence[int]) -> dict[tuple[int, int], tuple[ExpertTensorBinding, ...]]:
    """Build native MXFP4/MXFP8 bindings for Ergo 2-bank SwitchMLP checkpoints."""
    wmap = _load_weight_map(Path(checkpoint_dir))
    headers: dict[str, dict[str, Any]] = {}
    out: dict[tuple[int, int], tuple[ExpertTensorBinding, ...]] = {}
    for layer in layers:
        up_name = f"layers.{layer}.feed_forward.up_proj"
        if up_name not in wmap:
            continue
        shard = wmap[up_name]
        if shard not in headers:
            headers[shard] = _read_safetensors_header(Path(checkpoint_dir) / shard)[1]
        num_experts = int(headers[shard][up_name]["shape"][0])
        binds = (
            ExpertTensorBinding("fc1.weight", up_name, stacked_axis0=True, view_uint32=True),
            ExpertTensorBinding("fc1.scales", up_name + "_scale", stacked_axis0=True, view_uint32=False),
            ExpertTensorBinding("fc2.weight", f"layers.{layer}.feed_forward.down_proj", stacked_axis0=True, view_uint32=True),
            ExpertTensorBinding("fc2.scales", f"layers.{layer}.feed_forward.down_proj_scale", stacked_axis0=True, view_uint32=False),
        )
        for e in range(num_experts):
            out[(layer, e)] = binds
    return out


def discover_moe_3bank_bindings(
    checkpoint_dir: str | Path,
    layers: Sequence[int],
    *,
    num_experts: int | None = None,
    prefix_template: str = "model.layers.{layer}.mlp.experts.{expert}",
    scale_suffix: str = "weight_scale_inv",
    view_uint32: bool = False,
) -> dict[tuple[int, int], tuple[ExpertTensorBinding, ...]]:
    """Build native FP8/MXFP4 bindings for 3-bank gate/up/down MoE checkpoints (DeepSeek/Qwen layout)."""
    root = Path(checkpoint_dir)
    wmap = _load_weight_map(root)
    headers: dict[str, dict[str, Any]] = {}
    out: dict[tuple[int, int], tuple[ExpertTensorBinding, ...]] = {}
    scale_candidates = (scale_suffix,) if scale_suffix == "scales" else (scale_suffix, "scales")
    for layer in layers:
        # 1) Stacked axis-0 3-bank tensors (e.g. model.layers.L.mlp.{experts,switch_mlp}.gate_proj.weight)
        stacked_found = False
        for container in ("experts", "switch_mlp"):
            gate_w = f"model.layers.{layer}.mlp.{container}.gate_proj.weight"
            if gate_w not in wmap:
                continue
            shard = wmap[gate_w]
            if shard not in headers:
                headers[shard] = _read_safetensors_header(root / shard)[1]
            shape = headers[shard][gate_w]["shape"]
            if len(shape) != 3:
                continue
            detected = int(shape[0])
            binds: list[ExpertTensorBinding] = []
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w_name = f"model.layers.{layer}.mlp.{container}.{proj}.weight"
                if w_name not in wmap:
                    binds = []
                    break
                binds.append(ExpertTensorBinding(f"{proj}.weight", w_name, stacked_axis0=True, view_uint32=view_uint32))
                for suf in scale_candidates:
                    s_name = f"model.layers.{layer}.mlp.{container}.{proj}.{suf}"
                    if s_name in wmap:
                        binds.append(ExpertTensorBinding(f"{proj}.scales", s_name, stacked_axis0=True, view_uint32=False))
                        break
            if binds:
                count = detected if num_experts is None else min(detected, num_experts)
                for e in range(count):
                    out[(layer, e)] = tuple(binds)
                stacked_found = True
                break
        if stacked_found:
            continue

        # 2) Per-expert tensors (e.g. model.layers.L.mlp.experts.E.gate_proj.weight)
        e = 0
        while num_experts is None or e < num_experts:
            stem = prefix_template.format(layer=layer, expert=e)
            binds = []
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w_name = f"{stem}.{proj}.weight"
                if w_name not in wmap:
                    binds = []
                    break
                binds.append(ExpertTensorBinding(f"{proj}.weight", w_name, stacked_axis0=False, view_uint32=view_uint32))
                for suf in scale_candidates:
                    s_name = f"{stem}.{proj}.{suf}"
                    if s_name in wmap:
                        binds.append(ExpertTensorBinding(f"{proj}.scales", s_name, stacked_axis0=False, view_uint32=False))
                        break
            if binds:
                out[(layer, e)] = tuple(binds)
            elif num_experts is None:
                break
            e += 1
    return out


@dataclass
class _HostSlot:
    key: tuple[int, int]
    payload: HostExpertPayload
    nbytes: int
    gpu_resident: bool = False
    inflight_h2d_refs: int = 0
    step_pins: int = 0


@dataclass
class _GpuSlot:
    slot_id: int
    key: tuple[int, int]
    device_banks: Mapping[str, Any]
    nbytes: int
    step_pins: int = 0


class ExpertWaveTooLarge(MemoryError):
    """A pre-allocation refusal. The switch may retry with fewer routes."""


@dataclass
class CacheStats:
    gpu_hits: int = 0  # h1
    host_hits: int = 0  # h2
    ssd_misses: int = 0  # m
    gpu_evictions: int = 0
    host_evictions: int = 0
    pressure_checks: int = 0
    pressure_events: int = 0
    pressure_gpu_evictions: int = 0
    pressure_host_evictions: int = 0
    wave_reductions: int = 0
    anchor_protections: int = 0
    overlapped_steps: int = 0
    ssd_read_bytes: int = 0
    h2d_bytes: int = 0
    wave_count: int = 0
    wave_prefetches: int = 0
    prefetch_failures: int = 0


def _default_h2d_upload(payload: HostExpertPayload) -> dict[str, Any]:
    """Upload host banks into MLX GPU arrays without executing any tensor op on CPU."""
    if mx is None:
        raise RuntimeError("mlx.core is required for default GPU H2D upload; provide a custom h2d_upload hook in host tests")
    out = {name: mx.array(arr) for name, arr in payload.banks.items()}
    mx.eval(*out.values())
    return out


class InclusiveExpertCache:
    """Inclusive GPU <= Host <= SSD expert cache with 1-anchor-slot/layer + overlapped H2D/SSD.

    Design invariants (arXiv:2612.29160 Section 3.2, Appendices A.3 & H):
    - Inclusion: `gpu_slots <= host_slots` (enforced at init) and `set(gpu_resident) <= set(host_resident)`.
    - Pin safety: a host slot cannot be evicted while `gpu_resident`, `inflight_h2d_refs > 0`, or
      `step_pins > 0`, eliminating non-inclusive deadlocks and DMA source overwrite races.
    - Anchor protection: reserves 1 anchor slot per layer (the layer's hottest resident expert)
      against cross-layer LRU thrashing; all non-anchor slots evict strictly by LRU (no LFU).
    - Overlap (Eq. 2): host-only hits (`h2`) launch H2D transfers immediately while SSD misses
      (`m`) read in parallel via `mflashkv_io.ExpertReader`.
    - Draft hints share the serialized SSD reader. Only demand can upload or pin an expert.
    """

    def __init__(
        self,
        source: AlignedExpertPack | SafetensorsExpertSource,
        *,
        gpu_slots: int,
        host_slots: int,
        anchor_per_layer: int = 1,
        unified_memory: bool = False,
        h2d_upload: Callable[[HostExpertPayload], Mapping[str, Any]] | None = None,
        reader: mflashkv_io.ExpertReader | None = None,
        direct_io: bool = True,
        force_pread: bool = False,
        h2d_workers: int = 2,
        verify_checksum: bool = False,
        pressure: ExpertPressure | None = None,
    ):
        if gpu_slots <= 0 or host_slots <= 0:
            raise ValueError(f"gpu_slots ({gpu_slots}) and host_slots ({host_slots}) must be positive")
        if anchor_per_layer < 0 or anchor_per_layer > 1:
            raise ValueError(f"anchor_per_layer must be 0 or 1, got {anchor_per_layer}")
        # Appendix A.3: load-time planning caps the GPU pool at the size of the host pool.
        self.pressure = pressure
        self.unified_memory = pressure.unified_memory if pressure else bool(unified_memory)
        # Keep another fetch from spending the same headroom during DMA.
        self._demand_lock = threading.Lock() if pressure else nullcontext()
        self.host_slots = int(host_slots)
        self.gpu_slots = min(int(gpu_slots), self.host_slots)
        self.anchor_per_layer = int(anchor_per_layer)
        self.source = source
        self.verify_checksum = bool(verify_checksum)
        self._h2d_upload = h2d_upload or _default_h2d_upload
        self._owns_reader = reader is None
        # Ring reads also keep a pool of registered staging buffers; use
        # direct-to-payload preads when each incoming row is budgeted once.
        self._reader = reader or mflashkv_io.ExpertReader(
            direct=direct_io, force_pread=force_pread or pressure is not None
        )
        self._h2d_pool = ThreadPoolExecutor(max_workers=max(1, int(h2d_workers)), thread_name_prefix="lumi-h2d")
        self._io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumi-ssd")
        self._prefetch: Future[None] | None = None

        self._lock = threading.RLock()
        self._host: OrderedDict[tuple[int, int], _HostSlot] = OrderedDict()
        self._gpu: OrderedDict[tuple[int, int], _GpuSlot] = OrderedDict()
        self._free_gpu_slot_ids: list[int] = list(range(self.gpu_slots - 1, -1, -1))
        self._freq: dict[int, dict[int, int]] = {}
        self._recency_seq = 0
        self._recency: dict[tuple[int, int], int] = {}
        # Per-tier layer -> ((freq, recency) score, anchor key) maps, kept live on
        # every membership/score change so eviction never rescans the tables.
        self._host_anchors: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
        self._gpu_anchors: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
        self.stats = CacheStats()

    def close(self) -> None:
        self._h2d_pool.shutdown(wait=True)
        self._io_pool.shutdown(wait=True)
        if self._owns_reader and self._reader is not None:
            self._reader.close()

    def _record_access_locked(self, key: tuple[int, int]) -> None:
        layer, expert = key
        layer_freq = self._freq.get(layer)
        first_access = not layer_freq
        if layer_freq is None:
            layer_freq = self._freq[layer] = {}
        layer_freq[expert] = layer_freq.get(expert, 0) + 1
        self._recency_seq += 1
        self._recency[key] = self._recency_seq
        if first_access:
            # Prefetched members of this layer were never anchor-eligible —
            # _note_anchor_locked skips keys with no recorded access. One rescan
            # at the layer's first access gives them the protection the
            # per-eviction rescan this replaces would have computed.
            for anchors, table in (
                (self._host_anchors, self._host),
                (self._gpu_anchors, self._gpu),
            ):
                best = self._scan_layer_anchor_locked(layer, table)
                if best is not None:
                    anchors[layer] = (self._anchor_score_locked(best), best)
        else:
            self._note_anchor_locked(self._host_anchors, self._host, key)
            self._note_anchor_locked(self._gpu_anchors, self._gpu, key)

    def _anchor_score_locked(self, key: tuple[int, int]) -> tuple[int, int]:
        return (
            self._freq.get(key[0], {}).get(key[1], 0),
            self._recency.get(key, 0),
        )

    def _note_anchor_locked(
        self,
        anchors: dict[int, tuple[tuple[int, int], tuple[int, int]]],
        table: OrderedDict[tuple[int, int], Any],
        key: tuple[int, int],
    ) -> None:
        """Update anchors[layer] for a membership/score change on key. Scores only
        grow (freq and recency are monotonic), so the incumbent loses only to a
        strictly better score. A layer with no recorded access has no anchor —
        matching the rescan this replaces."""
        if (
            self.anchor_per_layer <= 0
            or key not in table
            or not self._freq.get(key[0])
        ):
            return
        score = self._anchor_score_locked(key)
        incumbent = anchors.get(key[0])
        if incumbent is None or score > incumbent[0]:
            anchors[key[0]] = (score, key)

    def _drop_anchor_locked(
        self,
        anchors: dict[int, tuple[tuple[int, int], tuple[int, int]]],
        table: OrderedDict[tuple[int, int], Any],
        key: tuple[int, int],
    ) -> None:
        """Repair anchors[layer] after key left table — only reached when the
        evicted key was itself the anchor, which the LRU victim scan never picks."""
        incumbent = anchors.get(key[0])
        if incumbent is None or incumbent[1] != key:
            return
        best = None
        for cand in table:
            if cand[0] != key[0]:
                continue
            score = self._anchor_score_locked(cand)
            if best is None or score > best[0]:
                best = (score, cand)
        if best is None:
            del anchors[key[0]]
        else:
            anchors[key[0]] = best

    def layer_anchor(self, layer: int, tier: str = "gpu") -> tuple[int, int] | None:
        """Return the current protected anchor key for `layer` in the chosen tier, if any."""
        with self._lock:
            return self._layer_anchor_locked(layer, self._gpu if tier == "gpu" else self._host)

    def _layer_anchor_locked(self, layer: int, table: OrderedDict[tuple[int, int], Any]) -> tuple[int, int] | None:
        anchors = self._gpu_anchors if table is self._gpu else self._host_anchors
        incumbent = anchors.get(layer)
        return incumbent[1] if incumbent is not None else None

    def _scan_layer_anchor_locked(self, layer: int, table: OrderedDict[tuple[int, int], Any]) -> tuple[int, int] | None:
        """Reference per-eviction rescan, kept as the assert_invariants oracle."""
        if self.anchor_per_layer <= 0:
            return None
        layer_freq = self._freq.get(layer)
        if not layer_freq:
            return None
        best_key: tuple[int, int] | None = None
        best_score = (-1, -1)
        for key in table:
            if key[0] != layer:
                continue
            score = (layer_freq.get(key[1], 0), self._recency.get(key, 0))
            if score > best_score:
                best_score = score
                best_key = key
        return best_key

    def _protected_anchors_locked(self, table: OrderedDict[tuple[int, int], Any]) -> set[tuple[int, int]]:
        anchors = self._gpu_anchors if table is self._gpu else self._host_anchors
        return {pair[1] for pair in anchors.values()}

    def _evict_one_gpu_locked(self, *, required: bool = True) -> int:
        anchors = self._protected_anchors_locked(self._gpu)
        victim: tuple[int, int] | None = None
        skipped_anchor = False
        for key, slot in self._gpu.items():
            if slot.step_pins > 0:
                continue
            if key in anchors:
                skipped_anchor = True
                continue
            victim = key
            break
        if victim is None:
            # All unpinned slots are layer anchors (tiny cache <= active layers): fall back to LRU unpinned.
            for key, slot in self._gpu.items():
                if slot.step_pins == 0:
                    victim = key
                    break
        if victim is None:
            if not required:
                return 0
            raise RuntimeError("GPU expert pool exhausted: all GPU slots are pinned by active step")
        if skipped_anchor:
            self.stats.anchor_protections += 1
        gslot = self._gpu.pop(victim)
        self._drop_anchor_locked(self._gpu_anchors, self._gpu, victim)
        self._free_gpu_slot_ids.append(gslot.slot_id)
        hslot = self._host.get(victim)
        if hslot is not None:
            hslot.gpu_resident = False
        self.stats.gpu_evictions += 1
        return gslot.nbytes

    def _evict_one_host_locked(self, *, required: bool = True) -> int:
        anchors = self._protected_anchors_locked(self._host)
        victim: tuple[int, int] | None = None
        skipped_anchor = False
        for key, slot in self._host.items():
            if slot.gpu_resident or slot.inflight_h2d_refs > 0 or slot.step_pins > 0:
                continue
            if key in anchors:
                skipped_anchor = True
                continue
            victim = key
            break
        if victim is None:
            for key, slot in self._host.items():
                if not slot.gpu_resident and slot.inflight_h2d_refs == 0 and slot.step_pins == 0:
                    victim = key
                    break
        if victim is None:
            if not required:
                return 0
            # Make room by evicting one unpinned GPU entry (metadata-only), then reclaiming its host slot if unpinned.
            if self._gpu:
                self._evict_one_gpu_locked()
                for key, slot in self._host.items():
                    if not slot.gpu_resident and slot.inflight_h2d_refs == 0 and slot.step_pins == 0:
                        victim = key
                        break
        if victim is None:
            raise RuntimeError("Host expert pool exhausted: all host slots are pinned or in-flight H2D")
        if skipped_anchor:
            self.stats.anchor_protections += 1
        freed = self._host[victim].nbytes
        self._host.pop(victim)
        self._drop_anchor_locked(self._host_anchors, self._host, victim)
        self.stats.host_evictions += 1
        return freed

    def _reserve_locked(self, hits, uploads, misses) -> None:
        """Trim *before* SSD reads or H2D allocations, with this step's hits already pinned."""
        policy = self.pressure
        if policy is None:
            return
        # Make space for incoming rows first. Normal LRU replacements don't
        # count towards the pressure-eviction benchmark.
        while len(self._gpu) + len(uploads) + len(misses) > self.gpu_slots:
            self._evict_one_gpu_locked()
        while len(self._host) + len(misses) > self.host_slots:
            self._evict_one_host_locked()

        host = sum(self.source.read_size(key) for key in misses)
        upload = host + sum(slot.nbytes for slot in uploads)
        # The switch binds a fresh stack even for an all-hit decode step.
        stack = upload + sum(self._gpu[key].nbytes for key in hits)
        gpu = upload + stack
        self.stats.pressure_checks += 1
        gpu_need, ram_need = policy.targets(gpu, host)
        if not (gpu_need or ram_need):
            return
        self.stats.pressure_events += 1
        before = self.stats.gpu_evictions
        while gpu_need > 0 or ram_need > 0:
            if gpu_need <= 0:
                # Prefer a host-only victim to dropping a live device copy.
                freed = self._evict_one_host_locked(required=False)
                if freed:
                    self.stats.pressure_host_evictions += 1
                    ram_need -= freed
                    continue
            freed = self._evict_one_gpu_locked(required=False)
            if not freed:
                if gpu_need > 0:
                    gpu_need = 0  # still try the host-only tier
                    continue
                break
            gpu_need -= freed
            if self.unified_memory:
                # The numpy source and MLX upload are distinct allocations
                # even on a shared heap.
                ram_need -= freed
        dropped = self.stats.gpu_evictions - before
        self.stats.pressure_gpu_evictions += dropped
        if dropped and policy.clear_cache:
            policy.clear_cache()  # return released MLX buffers to the OS
        # A reserve is best effort. Never evict an active route to reach it,
        # but refuse a batch that would not fit even without the reserve.
        free = policy.probe()
        if free.gpu < gpu or free.ram < host + (gpu if self.unified_memory else 0):
            raise ExpertWaveTooLarge("insufficient headroom for the active expert wave")

    def _prefetch_slots_locked(self) -> int:
        # On unified memory an unpinned GPU eviction releases the same host row.
        reserved = sum(
            bool(s.step_pins or s.inflight_h2d_refs or (s.gpu_resident and not self.unified_memory))
            for s in self._host.values()
        )
        return self.host_slots - reserved

    def prefetch(self, keys: Sequence[tuple[int, int]]) -> Future[None] | None:
        """Warm at most one host batch. Drop stale hints rather than queue them ahead of demand."""
        with self._lock:
            # Speculative reads have no demand reservation.
            if self.pressure or (self._prefetch is not None and not self._prefetch.done()):
                return None
            cold = [k for k in dict.fromkeys(keys) if k not in self._host]
            if not cold:
                return None
            slots = self._prefetch_slots_locked()
            if not slots:
                return None
            self._prefetch = self._io_pool.submit(self._warm_host, cold[:slots])
            return self._prefetch

    def _warm_host(self, keys: Sequence[tuple[int, int]]) -> None:
        try:
            payloads = self._read_ssd_batch(keys)
        except (OSError, ValueError, KeyError):
            # A hint is optional. Demand retries through the normal, checked read path.
            with self._lock:
                self.stats.prefetch_failures += 1
            return
        with self._lock:
            for payload in payloads[:self._prefetch_slots_locked()]:
                self._insert_host_locked(payload, pin_step=False, pin_h2d=False)

    def _read_demand(self, keys: Sequence[tuple[int, int]]) -> list[HostExpertPayload]:
        if self._prefetch is None:
            return self._read_ssd_batch(keys)
        # A draft read may have finished between miss classification and this SSD queue turn.
        with self._lock:
            warm = [self._host[k].payload for k in keys if k in self._host]
            missing = [k for k in keys if k not in self._host]
        return warm + self._read_ssd_batch(missing)

    def _read_ssd_batch(self, keys: Sequence[tuple[int, int]]) -> list[HostExpertPayload]:
        if not keys:
            return []
        if isinstance(self.source, AlignedExpertPack):
            wants = self.source.read_slices_for(keys)
            raws = self._reader.read_slices(wants)
            payloads = [self.source.decode_row(k, raw, verify=self.verify_checksum) for k, raw in zip(keys, raws)]
        else:
            payloads = self.source.read_experts(keys, self._reader)
        # The serialized SSD worker accounts for each actual read, not demand joins.
        self.stats.ssd_read_bytes += sum(p.nbytes for p in payloads)
        return payloads

    def _insert_host_locked(self, payload: HostExpertPayload, *, pin_step: bool, pin_h2d: bool) -> _HostSlot:
        key = (payload.layer, payload.expert)
        existing = self._host.get(key)
        if existing is not None:
            self._host.move_to_end(key)
            if pin_step:
                existing.step_pins += 1
            if pin_h2d:
                existing.inflight_h2d_refs += 1
            return existing
        while len(self._host) >= self.host_slots:
            self._evict_one_host_locked()
        slot = _HostSlot(
            key=key,
            payload=payload,
            nbytes=payload.nbytes,
            gpu_resident=False,
            inflight_h2d_refs=1 if pin_h2d else 0,
            step_pins=1 if pin_step else 0,
        )
        self._host[key] = slot
        self._note_anchor_locked(self._host_anchors, self._host, key)
        return slot

    def _install_gpu_locked(self, key: tuple[int, int], device_banks: Mapping[str, Any], nbytes: int) -> _GpuSlot:
        existing = self._gpu.get(key)
        if existing is not None:
            self._gpu.move_to_end(key)
            existing.step_pins += 1
            self._host[key].gpu_resident = True
            return existing
        while len(self._gpu) >= self.gpu_slots:
            self._evict_one_gpu_locked()
        slot_id = self._free_gpu_slot_ids.pop()
        gslot = _GpuSlot(slot_id=slot_id, key=key, device_banks=device_banks, nbytes=nbytes, step_pins=1)
        self._gpu[key] = gslot
        self._note_anchor_locked(self._gpu_anchors, self._gpu, key)
        self._host[key].gpu_resident = True
        return gslot

    def fetch_experts(
        self,
        layer: int,
        experts: Sequence[int],
        *,
        keep_pinned: bool = False,
    ) -> dict[int, Mapping[str, Any]]:
        """Fetch routed experts for `layer` using LUMI overlapped H2D/SSD transfer (Eq. 2).

        Returns `{expert_id: {bank_name: device_array}}` for every unique expert in `experts`,
        preserving resident bit-exactness. When `keep_pinned=True`, the caller must invoke
        `release_experts(layer, experts)` after GPU compute completes (used by WavePrefillScheduler
        to guarantee active wave slots cannot be evicted while computing).
        """
        with self._demand_lock:
            return self._fetch_experts(layer, experts, keep_pinned)

    def _fetch_experts(self, layer, experts, keep_pinned):
        picked = sorted({int(e) for e in experts})
        if not picked:
            return {}
        if len(picked) > self.gpu_slots:
            raise ValueError(
                f"requested {len(picked)} unique experts in one fetch, exceeding gpu_slots={self.gpu_slots}; "
                "use WavePrefillScheduler to split multi-token chunks into GPU-sized waves"
            )

        keys = [(layer, e) for e in picked]
        h1_keys: list[tuple[int, int]] = []
        h2_slots: list[_HostSlot] = []
        m_keys: list[tuple[int, int]] = []
        pinned_host_keys: list[tuple[int, int]] = []
        pinned_gpu_keys: list[tuple[int, int]] = []
        h2d_ref_slots: list[_HostSlot] = []
        succeeded = False

        try:
            with self._lock:
                for key in keys:
                    self._record_access_locked(key)
                    if key in self._gpu:
                        self._gpu.move_to_end(key)
                        self._gpu[key].step_pins += 1
                        self._host.move_to_end(key)
                        self._host[key].step_pins += 1
                        h1_keys.append(key)
                        pinned_gpu_keys.append(key)
                        pinned_host_keys.append(key)
                    elif key in self._host:
                        hslot = self._host[key]
                        self._host.move_to_end(key)
                        hslot.step_pins += 1
                        hslot.inflight_h2d_refs += 1
                        h2_slots.append(hslot)
                        pinned_host_keys.append(key)
                        h2d_ref_slots.append(hslot)
                    else:
                        m_keys.append(key)

                self._reserve_locked(h1_keys, h2_slots, m_keys)
                self.stats.gpu_hits += len(h1_keys)
                self.stats.host_hits += len(h2_slots)
                self.stats.ssd_misses += len(m_keys)
                if h2_slots and m_keys:
                    self.stats.overlapped_steps += 1

            # Eq. 2 overlap: launch H2D copies for host-only hits (h2) BEFORE waiting on SSD reads (m).
            h2_futures: dict[tuple[int, int], tuple[_HostSlot, Future[Mapping[str, Any]]]] = {}
            for hslot in h2_slots:
                fut = self._h2d_pool.submit(self._h2d_upload, hslot.payload)
                h2_futures[hslot.key] = (hslot, fut)

            ssd_future: Future[list[HostExpertPayload]] | None = None
            if m_keys:
                ssd_future = self._io_pool.submit(self._read_demand, m_keys)

            # Collect SSD misses, insert into Host L2 with active DMA refcount, then issue their H2D copies.
            m_futures: dict[tuple[int, int], tuple[_HostSlot, Future[Mapping[str, Any]]]] = {}
            if ssd_future is not None:
                payloads = ssd_future.result()
                with self._lock:
                    for payload in payloads:
                        hslot = self._insert_host_locked(payload, pin_step=True, pin_h2d=True)
                        pinned_host_keys.append(hslot.key)
                        h2d_ref_slots.append(hslot)
                        fut = self._h2d_pool.submit(self._h2d_upload, hslot.payload)
                        m_futures[hslot.key] = (hslot, fut)

            # Reap all H2D futures and commit GPU slots.
            result: dict[int, Mapping[str, Any]] = {}
            with self._lock:
                for key in h1_keys:
                    result[key[1]] = self._gpu[key].device_banks

            for fut_map in (h2_futures, m_futures):
                for key, (hslot, fut) in fut_map.items():
                    dev_banks = fut.result()
                    with self._lock:
                        hslot.inflight_h2d_refs -= 1
                        h2d_ref_slots.remove(hslot)
                        if not self.unified_memory:
                            self.stats.h2d_bytes += hslot.nbytes
                        gslot = self._install_gpu_locked(key, dev_banks, hslot.nbytes)
                        pinned_gpu_keys.append(key)
                        result[key[1]] = gslot.device_banks

            succeeded = True
            return result
        finally:
            # Drain any unawaited H2D futures on error before dropping DMA refcounts.
            if not succeeded:
                for fut_map in (locals().get("h2_futures") or {}, locals().get("m_futures") or {}):
                    for _, (_, fut) in fut_map.items():
                        try:
                            fut.result()
                        except Exception:
                            pass
            with self._lock:
                for hslot in h2d_ref_slots:
                    if hslot.inflight_h2d_refs > 0:
                        hslot.inflight_h2d_refs -= 1
                if not (keep_pinned and succeeded):
                    for key in pinned_gpu_keys:
                        gslot = self._gpu.get(key)
                        if gslot is not None and gslot.step_pins > 0:
                            gslot.step_pins -= 1
                    for key in pinned_host_keys:
                        hslot = self._host.get(key)
                        if hslot is not None and hslot.step_pins > 0:
                            hslot.step_pins -= 1

    def release_experts(self, layer: int, experts: Sequence[int]) -> None:
        """Release step pins held by `fetch_experts(..., keep_pinned=True)`."""
        with self._lock:
            for e in sorted({int(x) for x in experts}):
                key = (layer, e)
                gslot = self._gpu.get(key)
                if gslot is not None and gslot.step_pins > 0:
                    gslot.step_pins -= 1
                hslot = self._host.get(key)
                if hslot is not None and hslot.step_pins > 0:
                    hslot.step_pins -= 1

    def resident_gpu_keys(self) -> list[tuple[int, int]]:
        with self._lock:
            return list(self._gpu.keys())

    def resident_host_keys(self) -> list[tuple[int, int]]:
        with self._lock:
            return list(self._host.keys())

    def assert_invariants(self) -> None:
        """Verify LUMI inclusion, capacity, and DMA-pin invariants (Appendix A.3)."""
        with self._lock:
            assert self.gpu_slots <= self.host_slots, f"gpu_slots {self.gpu_slots} > host_slots {self.host_slots}"
            assert len(self._gpu) <= self.gpu_slots, f"gpu count {len(self._gpu)} > {self.gpu_slots}"
            assert len(self._host) <= self.host_slots, f"host count {len(self._host)} > {self.host_slots}"
            for key in self._gpu:
                assert key in self._host, f"inclusion violated: {key} in GPU but missing from Host"
                assert self._host[key].gpu_resident, f"host slot {key} missing gpu_resident flag"
            for key, hslot in self._host.items():
                assert hslot.inflight_h2d_refs >= 0 and hslot.step_pins >= 0
                if hslot.gpu_resident:
                    assert key in self._gpu, f"stale gpu_resident flag on host slot {key}"
            for anchors, table in ((self._host_anchors, self._host), (self._gpu_anchors, self._gpu)):
                for layer, (score, key) in anchors.items():
                    assert key in table and key[0] == layer, f"stale anchor {key} for layer {layer}"
                    assert score == self._anchor_score_locked(key), f"stale anchor score for {key}"
                for layer in {k[0] for k in table}:
                    live = anchors.get(layer)
                    rescan = self._scan_layer_anchor_locked(layer, table)
                    assert (live[1] if live is not None else None) == rescan, (
                        f"anchor map drifted for layer {layer}: {live} != {rescan}")


class DraftExpertPlanner:
    """Request-local policy for a partial-residency cache and predicted token -> expert routes.

    bytes_per_token is the SSD transfer affordable in one saved target step.
    max_bytes caps speculative reads per round. Neither hints nor scores decide acceptance.
    Pass the planner as expert_io to the greedy generator. Use the target store's cache
    and predicted (layer, expert) pairs, not IDs from a different draft model's router.
    """

    def __init__(
        self,
        cache: InclusiveExpertCache,
        routes: Mapping[int, Sequence[tuple[int, int]]],
        *,
        bytes_per_token: int,
        max_bytes: int,
    ):
        if bytes_per_token <= 0 or max_bytes < 0:
            raise ValueError("bytes_per_token must be positive and max_bytes nonnegative")
        self.cache = cache
        self.routes = {token: frozenset(keys) for token, keys in routes.items()}
        # Resolve shard metadata once at setup, never on the verifier thread between rounds.
        keys = {key for route in self.routes.values() for key in route}
        self._sizes = {key: cache.source.read_size(key) for key in keys}
        self.bytes_per_token = bytes_per_token
        self.max_bytes = max_bytes
        self._tried: dict[int, int] = {}
        self._hits: dict[int, int] = {}

    def record(self, drafted: int, accepted: int) -> None:
        """After a mismatch, later proposals were never tested."""
        if not 0 <= accepted <= drafted:
            raise ValueError("accepted must be between zero and drafted")
        for i in range(min(drafted, accepted + 1)):
            self._tried[i] = self._tried.get(i, 0) + 1
            self._hits[i] = self._hits.get(i, 0) + int(i < accepted)

    def prefix(self, tokens: Sequence[int]) -> int:
        """DFlash2 and MTP verify a chain: stop pricing descendants at the first rejection."""
        known = set(self.cache.resident_host_keys())
        reads = []
        remaining = self.max_bytes
        reach = 1.0
        picked = 0
        for i, token in enumerate(tokens):
            reach *= (1 + self._hits.get(i, 0)) / (2 + self._tried.get(i, 0))
            cold = self.routes.get(token, frozenset()) - known
            cost = sum(self._sizes[key] for key in cold)
            if reach - cost / self.bytes_per_token <= 0 or cost > remaining:
                break
            picked = i + 1
            remaining -= cost
            known.update(cold)
            reads.extend(sorted(cold))
        self.cache.prefetch(reads)
        return picked

    @staticmethod
    def _children(probabilities: Mapping[tuple[int, ...], float]):
        children: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for path, p in probabilities.items():
            parent = path[:-1]
            if not path or (parent and parent not in probabilities):
                raise ValueError("expected nonempty prefixes with every ancestor present")
            if not 0 <= p <= (probabilities[parent] if parent else 1.0):
                raise ValueError("expected nonincreasing joint probabilities in [0, 1]")
            children.setdefault(parent, []).append(path)
        return children

    def plan_tree(
        self, probabilities: Mapping[tuple[int, ...], float], *, max_nodes: int
    ) -> list[tuple[int, ...]]:
        """Select a prefix-closed tree by joint acceptance probability minus marginal I/O."""
        if max_nodes < 0:
            raise ValueError("max_nodes must be nonnegative")
        children = self._children(probabilities)
        known = set(self.cache.resident_host_keys())
        selected = []
        reads = []
        frontier = children.get((), [])
        remaining = self.max_bytes
        while frontier and len(selected) < max_nodes:
            # Reprice siblings after every pick: shared reads are paid only once.
            best = None
            best_gain = 0.0
            for path in frontier:
                cold = self.routes.get(path[-1], frozenset()) - known
                cost = sum(self._sizes[key] for key in cold)
                gain = probabilities[path] - cost / self.bytes_per_token
                if gain > best_gain and cost <= remaining:
                    best_gain = gain
                    best = path, cold, cost
            if best is None:
                break
            path, cold, cost = best
            selected.append(path)
            frontier.remove(path)
            frontier.extend(children.get(path, ()))
            remaining -= cost
            known.update(cold)
            reads.extend(sorted(cold))
        self.cache.prefetch(reads)
        return selected


class WavePrefillScheduler:
    """Pipelined double-buffered wave prefill over routed experts (Section 3.2 & Appendix A.4).

    Groups prompt-chunk routes by expert, splits ONLY the routed experts into waves sized to at
    most `wave_size <= max(1, gpu_slots // 2)` (never whole-layer prefill), and overlaps loading
    wave `w + 1` into alternating slot group B while the GPU computes wave `w` on group A.
    An explicit per-group completion event prevents wave `w + 2` from overwriting group A before
    wave `w`'s compute finishes.
    """

    def __init__(
        self,
        cache: InclusiveExpertCache,
        *,
        wave_size: int | None = None,
        sync_fn: Callable[[Any], None] | None = None,
    ):
        self.cache = cache
        max_half = max(1, cache.gpu_slots // 2)
        self.wave_size = max(1, min(int(wave_size), cache.gpu_slots)) if wave_size is not None else max_half
        self._sync_fn = sync_fn or self._default_sync
        self._prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumi-wave")

    @staticmethod
    def _default_sync(out: Any) -> None:
        if mx is not None and out is not None and isinstance(mx.array, type) and isinstance(out, mx.array):
            mx.eval(out)

    def close(self) -> None:
        self._prefetch_pool.shutdown(wait=True)

    def plan_waves(self, indices: np.ndarray) -> list[list[int]]:
        """Partition only the unique experts routed by `indices` into deterministic waves."""
        return self._plan_waves_with_positions(indices)[0]

    def _plan_waves_with_positions(
        self, indices: np.ndarray
    ) -> tuple[list[list[int]], list[np.ndarray]]:
        """Group routed experts into waves and their flat route positions in
        one pass.

        One stable argsort replaces the unique() + per-wave isin() pair:
        equal expert ids land adjacently, so the unique ids, their counts
        and every wave's flat route positions fall out of a single sort.
        Same waves (ascending ids, `wave_size` per wave) and the same
        ascending flat positions as the old two-pass grouping (pinned by
        the parity test), without the O(routes x unique) mask scans that
        dominated the old path at realistic route counts.
        """
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        order = np.argsort(idx, kind="stable")
        sorted_ids = idx[order]
        if sorted_ids.size == 0:
            return [], []
        boundary = np.empty(sorted_ids.shape, dtype=bool)
        boundary[0] = True
        boundary[1:] = sorted_ids[1:] != sorted_ids[:-1]
        starts = np.nonzero(boundary)[0]
        unique_ids = sorted_ids[starts]
        total = sorted_ids.size
        waves: list[list[int]] = []
        positions: list[np.ndarray] = []
        first = 0
        while first < unique_ids.size:
            last = min(first + self.wave_size, unique_ids.size)
            stop = starts[last] if last < starts.size else total
            waves.append([int(x) for x in unique_ids[first:last]])
            positions.append(np.sort(order[starts[first]:stop]))
            first = last
        return waves, positions

    def run_layer(
        self,
        layer: int,
        indices: np.ndarray,
        compute_wave: Callable[[list[int], dict[int, Mapping[str, Any]], np.ndarray], Any],
    ) -> list[tuple[list[int], np.ndarray, Any]]:
        """Execute all waves for `layer` with alternating A/B double-buffered overlap.

        `compute_wave(wave_experts, expert_banks, flat_positions)` receives the sorted expert IDs
        in this wave, their GPU-resident banks from `cache`, and the flat route positions belonging
        to this wave. Returns `[(wave_experts, flat_positions, wave_output)]` in deterministic wave
        order so callers scatter into the output tensor bit-identically to resident execution.
        """
        idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        waves, wave_positions = self._plan_waves_with_positions(idx_arr)
        if not waves:
            return []

        can_overlap = len(waves) > 1 and (2 * self.wave_size <= self.cache.gpu_slots)
        # With live budgets the next wave must see the previous stack retired.
        if not can_overlap or self.cache.pressure:
            results: list[tuple[list[int], np.ndarray, Any]] = []
            for w, wave_experts in enumerate(waves):
                banks = self.cache.fetch_experts(layer, wave_experts, keep_pinned=True)
                try:
                    out = compute_wave(wave_experts, banks, wave_positions[w])
                    self._sync_fn(out)
                finally:
                    self.cache.release_experts(layer, wave_experts)
                    del banks
                self.cache.stats.wave_count += 1
                results.append((wave_experts, wave_positions[w], out))
            return results

        # Two alternating slot groups (A=0, B=1). Initially both groups are idle/ready to fill.
        group_ready = [threading.Event(), threading.Event()]
        group_ready[0].set()
        group_ready[1].set()

        def _load_wave(group_id: int, wave_experts: list[int]) -> dict[int, Mapping[str, Any]]:
            # Wait until prior compute on this alternating slot group finishes (Figure 3b fence).
            group_ready[group_id].wait()
            group_ready[group_id].clear()
            try:
                return self.cache.fetch_experts(layer, wave_experts, keep_pinned=True)
            except BaseException:
                group_ready[group_id].set()
                raise

        next_fut: Future[dict[int, Mapping[str, Any]]] | None = self._prefetch_pool.submit(_load_wave, 0, waves[0])
        next_experts: list[int] | None = waves[0]
        results = []

        try:
            for w, wave_experts in enumerate(waves):
                group_id = w % 2
                assert next_fut is not None
                banks = next_fut.result()
                next_fut = None
                next_experts = None

                # Immediately prefetch wave w+1 into the alternating slot group while wave w computes.
                if w + 1 < len(waves):
                    next_group = (w + 1) % 2
                    next_experts = waves[w + 1]
                    next_fut = self._prefetch_pool.submit(_load_wave, next_group, next_experts)
                    self.cache.stats.wave_prefetches += 1

                try:
                    out = compute_wave(wave_experts, banks, wave_positions[w])
                    self._sync_fn(out)
                finally:
                    self.cache.release_experts(layer, wave_experts)
                    # Signal that this slot group's GPU compute has finished so wave w+2 may reuse it.
                    group_ready[group_id].set()

                self.cache.stats.wave_count += 1
                results.append((wave_experts, wave_positions[w], out))
        finally:
            if next_fut is not None:
                try:
                    next_fut.result()
                except Exception:
                    pass
                if next_experts is not None:
                    self.cache.release_experts(layer, next_experts)

        return results
