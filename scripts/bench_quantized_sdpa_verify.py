"""Same-wheel Vulkan A/B: 8-row versus wide Q4/Q8 speculative verification.

On a quiescent GPU, using the wheel built from this checkout:
  timeout 180s python scripts/bench_quantized_sdpa_verify.py --expected-rev <short7>
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from tempfile import TemporaryFile

import numpy as np

import mlx_provenance
from sdpa16_ab_bench import kernel_id_by_name

WIDE_FLAG = "MLX_OMARCHY_SDPA_WIDE_VERIFY"
TRACE_FLAG = "MLX_OMARCHY_TRACE_DISPATCH"
DISPATCH = re.compile(r"\[rtmod\] DISPATCH kernel=(\d+) count=\d+ gx=(\d+) gy=(\d+) gz=(\d+)")


@dataclass(frozen=True)
class Cell:
    bits: int
    rows: int
    keys: int
    heads: int = 32
    kv_heads: int = 8
    dim: int = 128
    group: int = 64
    mask: str = "broadcast"
    sinks: str = "rows"


@contextmanager
def overrides(**values):
    saved = {key: os.getenv(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def tree_mask(cell, rng):
    """Every node sees the shared prefix and its own path, not its siblings."""
    mask_heads = cell.heads if cell.mask == "heads" else 1
    prefix = cell.keys - cell.rows
    mask = rng.uniform(-0.2, 0.2, (1, mask_heads, cell.rows, cell.keys)).astype(np.float32)
    for row in range(cell.rows):
        path = {row}
        node = row
        while node:
            node = (node - 1) // 2
            path.add(node)
        hidden = prefix + np.array([i for i in range(cell.rows) if i not in path], dtype=np.intp)
        mask[:, :, row, hidden] = -np.inf
    if cell.rows > 8:
        mask[:, -1, 8, :] = -np.inf
    return mask


def fixture(mx, cell):
    rng = np.random.default_rng(732)

    def tensor(shape):
        return mx.array(rng.normal(0, 0.5, shape).astype(np.float32)).astype(mx.bfloat16)

    q = tensor((1, cell.heads, cell.rows, cell.dim))
    shape = (1, cell.kv_heads, cell.keys, cell.dim)
    kwargs = {"group_size": cell.group, "bits": cell.bits, "mode": "affine"}
    k = mx.quantize(tensor(shape), **kwargs)
    v = mx.quantize(tensor(shape), **kwargs)
    mask = None if cell.mask == "none" else mx.array(tree_mask(cell, rng)).astype(mx.bfloat16)
    sinks = None
    if cell.sinks == "heads":
        sinks = tensor((cell.heads,))
    elif cell.sinks == "rows":
        sinks = tensor((cell.rows, cell.heads))
    mx.eval(q, *k, *v, *[opt for opt in (mask, sinks) if opt is not None])
    mx.synchronize()

    def run():
        return mx.fast.quantized_sdpa_decode(
            q, *k, *v, scale=cell.dim ** -0.5, group_size=cell.group,
            bits=cell.bits, mask=mask, sinks=sinks,
        )

    return run


def capture(mx, run):
    """Capture the encoder's native stderr for one fully synchronized call."""
    with TemporaryFile() as log, overrides(**{TRACE_FLAG: "1"}):
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            out = run()
            mx.eval(out)
            mx.synchronize()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        log.seek(0)
        trace = log.read().decode(errors="replace")
    return np.array(out.view(mx.uint16)), [tuple(map(int, m)) for m in DISPATCH.findall(trace)]


def expected_grids(cell, wide, max_range):
    blocks = (cell.keys + 127) // 128
    row_bytes = cell.heads * blocks * (cell.dim + 4) * 4
    legacy = min(8, cell.rows)
    capacity = min(cell.rows, max(legacy, min(max_range, 32 << 20) // row_bytes)) if wide else legacy
    legacy_batches = (cell.rows + legacy - 1) // legacy
    batches = (cell.rows + capacity - 1) // capacity
    batch = (cell.rows + batches - 1) // batches if batches < legacy_batches else legacy
    p1_name = f"SdpaDecodeSplitQ{cell.bits}MsP1R{cell.heads // cell.kv_heads}BF16Hd{cell.dim}"
    p1 = [kernel_id_by_name(p1_name)]
    if (cell.bits, cell.dim, cell.heads // cell.kv_heads) == (8, 256, 8):
        p1.append(kernel_id_by_name("SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256"))
    p2 = kernel_id_by_name(f"SdpaDecodeSplitMsP2BF16Hd{cell.dim}")
    grids = []
    for row in range(0, cell.rows, batch):
        rows = min(batch, cell.rows - row)
        grids.extend(((p1, blocks, cell.kv_heads, rows), ([p2], cell.heads, rows, 1)))
    return grids


def checked_trace(trace, grids):
    # Ignore non-attention dispatches such as materializing a strided mask.
    selected = {kid for kids, *_ in grids for kid in kids}
    actual = [entry for entry in trace if entry[0] in selected]
    if len(actual) != len(grids) or any(
        kid not in ids or xyz != planned for (kid, *xyz), (ids, *planned) in zip(actual, grids)
    ):
        raise AssertionError(f"unexpected P1/P2 dispatch grid: actual={actual}, expected={grids}")
    return actual


def prove_parity(mx, cell, run, max_range):
    outputs, traces = {}, {}
    for arm, wide in (("A", False), ("B", True)):
        with overrides(**{WIDE_FLAG: str(int(wide)), f"MLX_OMARCHY_SDPA_SPLIT_Q{cell.bits}": "1"}):
            outputs[arm], trace = capture(mx, run)
        assert outputs[arm].shape == (1, cell.heads, cell.rows, cell.dim)
        traces[arm] = checked_trace(trace, expected_grids(cell, wide, max_range))
    np.testing.assert_array_equal(outputs["A"], outputs["B"])
    return hashlib.sha256(outputs["A"].tobytes()).hexdigest(), traces


def measure(mx, cell, run, calls, pairs):
    samples, ratios = {"A": [], "B": []}, []
    for _ in range(pairs):
        block = []
        for arm in "ABBA":
            with overrides(**{WIDE_FLAG: str(int(arm == "B")), TRACE_FLAG: None,
                              f"MLX_OMARCHY_SDPA_SPLIT_Q{cell.bits}": "1"}):
                for _ in range(4):
                    mx.eval(run())
                mx.synchronize()
                start = time.perf_counter_ns()
                for _ in range(calls):
                    mx.eval(run())
                    mx.synchronize()
                elapsed = (time.perf_counter_ns() - start) / calls / 1000
            samples[arm].append(elapsed)
            block.append(elapsed)
        ratios.append((block[0] + block[3]) / (block[1] + block[2]))
    return {"us_by_arm": samples, "median_us": {k: statistics.median(v) for k, v in samples.items()},
            "abba_speedups": ratios, "median_speedup": statistics.median(ratios)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-rev", required=True)
    parser.add_argument("--rows", type=int, choices=range(9, 65), default=32, metavar="9..64")
    parser.add_argument("--keys", type=int, choices=range(128, 32769), default=2048, metavar="128..32768")
    parser.add_argument("--pairs", type=int, choices=range(1, 11), default=4, metavar="1..10")
    parser.add_argument("--calls", type=int, choices=range(1, 65), default=12, metavar="1..64")
    args = parser.parse_args()
    import mlx.core as mx

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    stamp = str(prov.get("mx_version")).rsplit("+", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{7}", args.expected_rev) or prov["verified"] != "match" or stamp != args.expected_rev:
        parser.error(f"need a verified wheel stamped +{args.expected_rev}; loaded +{stamp}")
    mx.set_default_device(mx.gpu)
    info = mx.device_info(mx.gpu)
    device = {k: info.get(k) for k in ("device_name", "driver", "driver_info", "driver_sha", "api_version")}
    if not device["device_name"] or any(s in str(device).lower() for s in ("llvmpipe", "lavapipe", "swiftshader")):
        parser.error(f"hardware Vulkan GPU required for timing, found {device}")
    for bits in (4, 8):
        cell = Cell(bits, args.rows, args.keys)
        run = fixture(mx, cell)
        digest, traces = prove_parity(mx, cell, run, int(info["max_storage_buffer_range"]))
        if len(traces["B"]) >= len(traces["A"]):
            parser.error(f"scratch cap leaves no dispatch reduction for {cell}")
        print(json.dumps({"cell": asdict(cell), "seed": 732, "device": device,
                          "kernel_release": os.uname().release, "wheel": prov["mx_version"],
                          "bf16_sha256": digest, "dispatch": traces,
                          **measure(mx, cell, run, args.calls, args.pairs)}), flush=True)


if __name__ == "__main__":
    main()
