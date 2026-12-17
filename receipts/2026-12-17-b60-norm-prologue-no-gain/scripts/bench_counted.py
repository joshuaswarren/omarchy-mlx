"""Run scripts/bench_decode.py unchanged, then print total backend dispatch counters at exit."""
import atexit
import ctypes
import os
import runpy
import sys

import mlx.core as mx

FIELDS = (
    "gpu_primitive_dispatches", "vk_submissions", "vk_buffer_copies",
    "vk_buffer_fills", "vk_compute_dispatches", "omarchy_finalize_calls",
    "commit_calls_with_work", "commit_calls_noop", "barriers_emitted",
    "barriers_skipped", "barriers_compute_scoped",
)


class Snap(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in FIELDS]


lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(mx.__file__)), "lib", "libmlx.so"))
lib.mlx_omarchy_trace_snapshot.argtypes = [ctypes.POINTER(Snap)]


def report():
    s = Snap()
    lib.mlx_omarchy_trace_snapshot(ctypes.byref(s))
    print(f"COUNTERS vk_compute_dispatches={s.vk_compute_dispatches} "
          f"barriers_emitted={s.barriers_emitted}", flush=True)


atexit.register(report)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
