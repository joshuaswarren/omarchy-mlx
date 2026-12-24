"""Dispatch census for the in-process A/B benches.

An in-process A/B flips an environment switch between two arms. If the switch
does not take effect (a device that fails the kernel's gate, another switch
exported in the shell, a value read before it was set) both arms run the same
kernel: the bit comparison passes and the delta is noise that reads as a
result. Each bench therefore counts the compute dispatches of every arm and
fails when an arm did not run what it claims.

Stdlib only, so the rules can be tested without an MLX build.
"""

import ctypes
import os

# vk_compute_dispatches is the fifth uint64 of MlxOmarchyTraceSnapshot
# (overlay/mlx/backend/omarchy/trace.h). New fields are appended, so the index
# is stable; the buffer is sized from the library, not from a mirror here.
_COMPUTE_DISPATCHES_INDEX = 4

KSLAB_AUTO_TRIGGER_MIB = 600
KSLAB_AUTO_TARGET_MIB = 512
KSLAB_MAX_MIB = 1 << 20


class ArmNotEngaged(SystemExit):
    """An arm of an A/B dispatched something other than what it claims."""


def make_dispatch_reader():
    """Return a function that reads the process-wide compute dispatch count."""
    import mlx.core  # loads libmlx into this process

    path = os.environ.get("MLX_OMARCHY_LIBMLX") or os.path.join(
        os.path.dirname(mlx.core.__file__), "lib", "libmlx.so"
    )
    lib = ctypes.CDLL(path)
    lib.mlx_omarchy_trace_snapshot_abi_size.argtypes = []
    lib.mlx_omarchy_trace_snapshot_abi_size.restype = ctypes.c_uint64
    fields = int(lib.mlx_omarchy_trace_snapshot_abi_size()) // 8
    if fields <= _COMPUTE_DISPATCHES_INDEX:
        raise SystemExit(f"{path}: trace snapshot has {fields} fields, no dispatch count")
    snapshot = (ctypes.c_uint64 * fields)()
    lib.mlx_omarchy_trace_snapshot.argtypes = [ctypes.c_void_p]
    lib.mlx_omarchy_trace_snapshot.restype = None

    def read():
        lib.mlx_omarchy_trace_snapshot(snapshot)
        return int(snapshot[_COMPUTE_DISPATCHES_INDEX])

    return read


def kslab_trigger_mib(slab_mb):
    """Trigger of MLX_OMARCHY_EXL3_KSLAB_MB in MiB, or None for a single pass.

    Same reading as exl3_kslab_plan_from_env (exl3_kslab.h): "auto", or a
    decimal size from 1 to 2**20 with no sign, space or leading zero.
    """
    if slab_mb == "auto":
        return KSLAB_AUTO_TRIGGER_MIB
    if not slab_mb or len(slab_mb) > len(str(KSLAB_MAX_MIB)):
        return None
    if slab_mb.isascii() and slab_mb.isdigit() and slab_mb[0] != "0":
        size = int(slab_mb)
        if size <= KSLAB_MAX_MIB:
            return size
    return None


def kslab_expected_dispatches(trellis_bytes, in_blocks, slab_mb):
    """Predict the exact dispatch count of exl3_kslab_plan (one per slab)."""
    trigger = kslab_trigger_mib(slab_mb)
    if trigger is None or in_blocks < 2 or trellis_bytes <= (trigger << 20):
        return 1
    target = KSLAB_AUTO_TARGET_MIB if slab_mb == "auto" else trigger
    block_bytes = (trellis_bytes + in_blocks - 1) // in_blocks
    max_blocks = max(1, (target << 20) // block_bytes)
    return (in_blocks + max_blocks - 1) // max_blocks


def check_kslab_arm(arm, per_call, expected_dispatches, what):
    """Fail unless a K-slab bench arm dispatched exactly the planned slabs."""
    if per_call != expected_dispatches:
        want = (
            f"exactly {expected_dispatches} (one per slab)"
            if expected_dispatches > 1
            else "exactly one (the single pass)"
        )
        raise ArmNotEngaged(
            f"FAIL: {what} arm {arm} made {per_call:g} compute dispatches per call, "
            f"expected {want}. The arms would compare a kernel with itself or with "
            "a third path; check MLX_OMARCHY_EXL3_MR_KSPLIT and the device's "
            "32-lane subgroup gate."
        )
    return int(per_call)


def check_sandwich_arm(arm, per_graph, chain, what):
    """Fail unless a sandwich bench arm ran the dispatch count it claims.

    Arm B, the fused kernel, is one dispatch per boundary. Arm A, the separate
    ops, is at least two norms and an add per boundary. per_graph is a float:
    the dispatches of a block over its graphs.
    """
    if arm == "B":
        ok = per_graph == chain
        want = f"exactly {chain} (one per boundary)"
        hint = (
            "The sandwich kernel did not run; check MLX_OMARCHY_ROW_REDUCE and the "
            "device gate (16-bit storage, 256-lane workgroup, 1028 bytes of shared "
            "memory)."
        )
    else:
        ok = per_graph > chain
        want = f"more than {chain} (the separate ops)"
        hint = "The separate ops did not run."
    if not ok:
        raise ArmNotEngaged(
            f"FAIL: {what} arm {arm} made {per_graph:g} compute dispatches for "
            f"{chain} boundaries, expected {want}. {hint}"
        )
    return per_graph
