"""Per-token dispatch / barrier census for a decode run on the omarchy Vulkan backend.

Reads the backend's process-wide trace counters (C ABI) across steady-state
decode tokens. Full (ALL_COMMANDS) barriers = barriers_emitted -
barriers_compute_scoped. Also prints a digest of the generated token ids so any
change in output is visible.

    MODEL_DIR=/path/to/Qwen3.8-9B-mlx-4Bit python barrier_census.py
"""
import ctypes
import hashlib
import os

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.utils import load

FIELDS = (
    "gpu_primitive_dispatches", "vk_submissions", "vk_buffer_copies",
    "vk_buffer_fills", "vk_compute_dispatches", "omarchy_finalize_calls",
    "commit_calls_with_work", "commit_calls_noop", "barriers_emitted",
    "barriers_skipped", "barriers_compute_scoped",
)


class Snap(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in FIELDS]


lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(mx.__file__)), "lib", "libmlx.so"))
lib.mlx_omarchy_trace_snapshot_abi_size.restype = ctypes.c_uint64
assert lib.mlx_omarchy_trace_snapshot_abi_size() == ctypes.sizeof(Snap), "trace ABI drift"
lib.mlx_omarchy_trace_snapshot.argtypes = [ctypes.POINTER(Snap)]


def snap():
    s = Snap()
    lib.mlx_omarchy_trace_snapshot(ctypes.byref(s))
    return {n: getattr(s, n) for n in FIELDS}


PROMPT = ("The quick brown fox jumps over the lazy dog. Machine learning systems "
          "rely on fast decode paths; every millisecond counts.")
WARM, TOTAL = 8, 56
model, tok = load(os.environ.get("MODEL_DIR", "Qwen3.8-9B-mlx-4Bit"))
before, ids, last = None, [], None
for n, resp in enumerate(stream_generate(model, tok, prompt=PROMPT, max_tokens=TOTAL), 1):
    ids.append(resp.token)
    if n == WARM:
        before = snap()
    last = resp
after = snap()
steps = len(ids) - WARM
d = {k: after[k] - before[k] for k in FIELDS}
digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]
print(f"device={mx.device_info().get('device_name')} decode_tps={last.generation_tps:.2f} "
      f"steps={steps} ids16={digest}")
for k in ("vk_compute_dispatches", "barriers_emitted", "barriers_skipped", "barriers_compute_scoped"):
    print(f"  {k:26s} per_token={d[k] / steps:7.1f}")
full = d["barriers_emitted"] - d["barriers_compute_scoped"]
print(f"  full barriers per token: {full / steps:.1f}   "
      f"compute-scoped share of emitted: {d['barriers_compute_scoped'] / max(1, d['barriers_emitted']):.1%}")
