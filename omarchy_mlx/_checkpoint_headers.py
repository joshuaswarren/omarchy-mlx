"""Read safetensors metadata without initializing an MLX device."""

import json
import os
import struct
from pathlib import Path
from typing import Any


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
