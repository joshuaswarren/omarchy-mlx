#!/usr/bin/env python3
"""GPU against CPU LAPACK timing for the native linalg kernels.

For every op and shape in the matrix: build a well-conditioned float32 input,
run the op on the default stream (the Omarchy Vulkan kernels) and on the CPU
stream (the pinned LAPACK path in the same build), and report the medians.
The matrix is the one upstream used for its Metal Cholesky (#5190), QR
(#5195) and SVD (#5197) pull requests, so a receipt can quote the same rows.

Rules this runner enforces:
  - A leg is "measured" only when both sides evaluated without error. A GPU
    refusal (a dtype or size gate) is "gpu-refused" with the named message;
    it is never a timing.
  - The GPU arm needs a GPU. When the default device is not a GPU (a
    CPU-only MLX: upstream mlx with mlx-cpu) or Metal reports no device,
    every leg is "gpu-refused" with that message, no gpu_ms or speedup is
    written, and the run exits 3.
  - Timing is wall time around the op, mx.eval of its result and
    mx.synchronize, warm-up excluded, median of --repeats, GPU and CPU
    interleaved per repeat so a busy host slows both sides alike. Linalg
    results are lazy: a sample that only built the result would time
    dispatch alone, with synchronize returning before any work ran.
  - Output carries no hostname, user name, serial or absolute home paths.
    Binary provenance comes from scripts/mlx_provenance.py through the
    resolver its prepare_probe step uses: native_provenance (the dyld image
    list) on macOS, installed_provenance (/proc/self/maps against the
    installed wheel's RECORD) elsewhere.

Exit codes: 0 ok (at least one measured leg), 1 bad invocation, 3 zero
measured legs, 4 provenance mismatch under --require-provenance.

Self-test (no GPU, no mlx): python3 scripts/bench_linalg.py --self-test
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

# (op, shape). Batched rows carry the batch as the leading dimension.
MATRIX = (
    ("cholesky", (64, 64)),
    ("cholesky", (128, 128)),
    ("cholesky", (256, 256)),
    ("cholesky", (512, 512)),
    ("cholesky", (1024, 1024)),
    ("cholesky", (4, 256, 256)),
    ("qr", (64, 64)),
    ("qr", (128, 128)),
    ("qr", (512, 512)),
    ("qr", (1024, 1024)),
    ("qr", (2048, 512)),
    ("qr", (16384, 512)),
    ("qr", (512, 2048)),
    ("qr", (4, 512, 512)),
    ("svd", (3, 3)),
    ("svd", (4096, 3, 3)),
    ("svd", (256, 256)),
    ("svd", (512, 512)),
    ("svd", (8, 512, 512)),
    ("svd", (1024, 1024)),
    ("svd", (1024, 4096)),
)
WARMUP = 2


def leg_id(op, shape):
    return "%s:%s" % (op, "x".join(str(d) for d in shape))


def select_legs(select, quick):
    """The matrix rows a run covers: --select picks ops or op:shape ids,
    --quick keeps every row whose largest dimension is at most 512."""
    legs = []
    for op, shape in MATRIX:
        if select and not any(s in (op, leg_id(op, shape)) for s in select):
            continue
        if quick and max(shape) > 512:
            continue
        legs.append((op, shape))
    return legs


def build_input(mx, op, shape):
    key = mx.random.key(0)
    if op == "cholesky":
        # Symmetric positive definite: G G^T + n I.
        rows, cols = shape[-2], shape[-1]
        g = mx.random.uniform(shape=shape, key=key, dtype=mx.float32)
        gt = mx.swapaxes(g, -2, -1)
        eye = mx.broadcast_to(mx.eye(cols, dtype=mx.float32), shape)
        return g @ gt + cols * eye
    return mx.random.uniform(shape=shape, key=key, dtype=mx.float32)


def run_op(mx, op, a, stream):
    linalg = mx.linalg
    if op == "cholesky":
        return linalg.cholesky(a, stream=stream)
    if op == "qr":
        return linalg.qr(a, stream=stream)
    if op == "svd":
        return linalg.svd(a, stream=stream)
    raise ValueError(op)


def evaluate(mx, op, a, stream):
    """Run the op and make it happen: linalg results are lazy, so a sample
    that only built the result measured dispatch alone, and synchronize
    returned at once because nothing had been queued."""
    out = run_op(mx, op, a, stream)
    mx.eval(out)
    mx.synchronize(stream)


def timed(mx, op, a, stream, repeats, clock=time.perf_counter):
    for _ in range(WARMUP):
        evaluate(mx, op, a, stream)
    samples = []
    for _ in range(repeats):
        t0 = clock()
        evaluate(mx, op, a, stream)
        samples.append(clock() - t0)
    return statistics.median(samples)


def leg_record(op, shape):
    """The record every leg starts from; nothing is a timing until measured."""
    return {"id": leg_id(op, shape), "op": op, "shape": list(shape),
            "dtype": "float32", "status": None, "gpu_ms": None,
            "cpu_ms": None, "speedup": None, "gpu_error": None}


def gpu_refusal(mx):
    """None when the GPU arm may run; else the message every leg reports.

    The GPU arm is the default stream. On a CPU-only MLX (upstream mlx with
    mlx-cpu on Linux) the default device is the CPU: both arms would run
    the same CPU kernels and the "speedup" would be noise around 1. A
    Metal build also reports availability through mx.metal.is_available().
    """
    device = mx.default_device()
    # mx.default_device().type == mx.gpu's type when both expose it; the
    # printed device ("Device(gpu, 0)") otherwise.
    gpu_type = getattr(getattr(mx, "gpu", None), "type", None)
    device_type = getattr(device, "type", None)
    on_gpu = (device_type == gpu_type if gpu_type is not None and device_type is not None
              else "gpu" in str(device).lower())
    if not on_gpu:
        return "no GPU device: the default device is %s" % device
    # wBM: mx.metal exists on Linux builds too and reports False even when
    # the default GPU (Vulkan) works — Metal availability is only decisive
    # on Darwin.
    if platform.system() == "Darwin":
        metal = getattr(mx, "metal", None)
        if metal is not None and not metal.is_available():
            return "Metal reports no available device (default device %s)" % device
    return None


def refusal_records(legs, reason):
    records = []
    for op, shape in legs:
        record = leg_record(op, shape)
        record["status"] = "gpu-refused"
        record["gpu_error"] = reason
        records.append(record)
    return records


def measure_leg(mx, op, shape, repeats, cpu_stream):
    record = leg_record(op, shape)
    a = build_input(mx, op, shape)
    try:
        mx.eval(a)
        evaluate(mx, op, a, None)
    except Exception as caught:  # a named backend gate is a result, not a crash
        record["status"] = "gpu-refused"
        record["gpu_error"] = str(caught).split("\n")[0][:200]
        return record
    gpu, cpu = [], []
    for _ in range(repeats):
        gpu.append(timed(mx, op, a, None, 1))
        cpu.append(timed(mx, op, a, cpu_stream, 1))
    record["gpu_ms"] = round(1000 * statistics.median(gpu), 3)
    record["cpu_ms"] = round(1000 * statistics.median(cpu), 3)
    record["speedup"] = round(record["cpu_ms"] / record["gpu_ms"], 3)
    record["status"] = "measured"
    return record


def emit(record):
    sys.stdout.write(json.dumps(record, sort_keys=True) + "\n")
    sys.stdout.flush()


def write_out(path, records):
    """Rewrite --out from scratch on every path that got past the header, so
    a file from an earlier run never survives as if it were this run's."""
    if not path:
        return
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def provenance_resolver(module, system):
    """The mlx_provenance resolver for this platform.

    native_provenance() reads the dyld image list, which exists on macOS
    only; on Linux it raises before resolving anything. installed_provenance()
    resolves mlx.core and libmlx.so from /proc/self/maps against the
    installed wheel's RECORD, the same choice mlx_provenance.prepare_probe
    makes off macOS.
    """
    return module.native_provenance if system == "Darwin" else module.installed_provenance


def self_test():
    """Shape matrix and record rules without mlx or a device."""
    legs = select_legs(None, False)
    assert legs == list(MATRIX), legs
    ids = [leg_id(op, shape) for op, shape in legs]
    assert len(ids) == len(set(ids)), "duplicate leg ids"
    assert all(min(shape) > 0 for _, shape in legs), "non-positive dimension"
    assert [s for op, s in select_legs(["qr"], False)] == [
        s for op, s in MATRIX if op == "qr"], "op select"
    assert select_legs(["qr:2048x512"], False) == [("qr", (2048, 512))], "id select"
    assert all(max(shape) <= 512 for _, shape in select_legs(None, True)), "quick"
    # A fake clock: warm-up runs are untimed, every repeat is one run of the
    # op followed by its evaluation. FakeArray has no eval() method, as in
    # mlx since 0.32.4: a sample that relied on it would fail here.
    calls = []
    ticks = iter(range(1000))

    class FakeArray:
        pass

    class FakeLinalg:
        @staticmethod
        def cholesky(a, stream=None):
            calls.append(("cholesky", stream))
            return FakeArray()

    class FakeMx:
        linalg = FakeLinalg

        @staticmethod
        def eval(*arrays):
            assert all(isinstance(x, FakeArray) for x in arrays), arrays
            calls.append(("eval", len(arrays)))

        @staticmethod
        def synchronize(stream=None):
            calls.append(("sync", stream))

    seconds = timed(FakeMx, "cholesky", FakeArray(), None, 3,
                    clock=lambda: next(ticks))
    assert seconds == 1.0, seconds
    # Every run, warm-up or timed, is op -> eval(result) -> sync: the result
    # is evaluated inside the timed region or the sample measured dispatch.
    unit = [("cholesky", None), ("eval", 1), ("sync", None)]
    assert calls == unit * (WARMUP + 3), calls
    # The provenance resolver is per platform: dyld on macOS, /proc on Linux.
    class FakeProvenance:
        @staticmethod
        def native_provenance():
            return "dyld"

        @staticmethod
        def installed_provenance():
            return "maps"

    assert provenance_resolver(FakeProvenance, "Darwin")() == "dyld"
    assert provenance_resolver(FakeProvenance, "Linux")() == "maps"
    record = {"id": leg_id("cholesky", (64, 64)), "status": "measured"}
    assert json.loads(json.dumps(record))["id"] == "cholesky:64x64"
    # No path, user or host information may reach the output.
    text = json.dumps({"id": leg_id("svd", (4096, 3, 3)), "gpu_ms": 1.5})
    assert os.path.expanduser("~") not in text and os.getcwd() not in text
    print("bench_linalg self-test ok: %d legs" % len(legs))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--select", action="append", default=[],
                    help="an op (cholesky, qr, svd) or an op:shape leg id; repeatable")
    ap.add_argument("--quick", action="store_true",
                    help="keep only rows whose largest dimension is at most 512")
    ap.add_argument("--require-provenance", action="store_true",
                    help="exit 4 when the loaded binaries do not match their wheel")
    ap.add_argument("--out", default=None, help="also write the JSON lines here")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")

    legs = select_legs(args.select, args.quick)
    if not legs:
        sys.stderr.write("bench_linalg: no legs selected\n")
        return 1
    import mlx.core as mx
    import mlx_provenance

    system = platform.system()
    provenance = {"kind": "provenance", "mlx": getattr(mx, "__version__", None),
                  "platform": system,
                  "default_device": str(mx.default_device()),
                  "repeats": args.repeats, "warmup": WARMUP,
                  "timing": "mx.eval(result) + mx.synchronize(stream) per sample",
                  "binaries": provenance_resolver(mlx_provenance, system)()}
    emit(provenance)
    if args.require_provenance and provenance["binaries"]["verified"] != "match":
        sys.stderr.write("bench_linalg: provenance %s: %s\n" % (
            provenance["binaries"]["verified"], provenance["binaries"]["mismatch"]))
        write_out(args.out, [provenance])
        return 4
    reason = gpu_refusal(mx)
    if reason is not None:
        # No GPU arm, so no leg is a timing: each one reports the refusal.
        # wBM: refusal rows go through the same --out path as measured runs
        # so a stale file from an earlier run is never left in place.
        refused = refusal_records(legs, reason)
        for record in refused:
            emit(record)
        write_out(args.out, [provenance] + refused)
        sys.stderr.write("bench_linalg: %s; refusing to time the CPU arm as the GPU\n" % reason)
        return 3
    cpu_stream = mx.cpu
    measured = 0
    records = []
    for op, shape in legs:
        record = measure_leg(mx, op, shape, args.repeats, cpu_stream)
        records.append(record)
        emit(record)
        measured += record["status"] == "measured"
    write_out(args.out, [provenance] + records)
    if not measured:
        sys.stderr.write("bench_linalg: zero measured legs\n")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
