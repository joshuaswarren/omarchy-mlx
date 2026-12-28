# SPDX-License-Identifier: MIT
"""Measure admission overhead or a resident FP16 projection, not model tokens/s.

    python tools/ane_prefill_bench.py --host
    python tools/ane_prefill_bench.py --worker PATH --libane PATH --bundle DIR \
        --weight fc.npy --pin approved.json --tile-rows 128

Use a qualified single-input, single-output bundle with the same frozen
[out, in] weights as fc.npy. Supply the approved SHA-256 maps as JSON:
{"weights": {"fc.npy": "..."}, "bundles": {"DIR": {"file": "..."}},
 "libane": {"libane.so": "..."}}. The worker checks every consumed file.
The active and split arms both request another ANE tile during single-row
GPU work. Only the split arm closes admission. Device timing includes IPC.
"""

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omarchy_mlx.ane_prefill import AnePrefill, PhaseGate  # noqa: E402

PROMPTS = (2048, 4096, 8192)
CHUNK = 512


def host_run(tokens, rounds):
    gate = PhaseGate()
    chunks = len(range(0, tokens - 1, CHUNK))
    cycles = 1000
    samples = []
    leaked = 0
    for _ in range(rounds + 1):
        admitted = 0
        start = perf_counter_ns()
        for _ in range(cycles):
            for _ in range(chunks):
                with gate.prefill(tokens) as allowed:
                    admitted += allowed
            with gate.decode(), gate.prefill(tokens) as allowed:
                leaked += allowed
        samples.append((perf_counter_ns() - start) / cycles)
        if admitted != cycles * chunks or leaked:
            raise RuntimeError(f"invalid admission: {admitted=} {leaked=}")
    return {"mode": "host-scheduler", "tokens": tokens, "chunks": chunks,
            "median_ns_per_cycle": median(samples[1:]), "decode_admissions": leaked}


@contextmanager
def competing_prefill(split, payload, tokens):
    stop, started = Event(), Event()

    def compete():
        try:
            while not stop.is_set():
                with split.gate.prefill(tokens) as admitted:
                    if not admitted:
                        return
                    split.worker.submit(split.bundle, "control", {split.input_name: payload}, [split.output_name])
                started.set()
        finally:
            started.set()

    with ThreadPoolExecutor(1) as pool:
        producer = pool.submit(compete)
        try:
            started.wait()
            if producer.done():
                producer.result()
            yield
        finally:
            stop.set()
            producer.result()


def measure_rows(split, tokens, arm, payload, row, steps):
    import mlx.core as mx

    control = nullcontext() if arm == "gpu" else competing_prefill(split, payload, tokens)
    fence = split.gate.decode() if arm == "split" else nullcontext()
    prior = split.worker.submissions
    with fence, control:
        before = split.worker.submissions
        start = perf_counter_ns()
        result = split.linear(row)
        mx.eval(result)
        for _ in range(steps - 1):
            result = split.linear(row)
            mx.eval(result)
        elapsed = perf_counter_ns() - start
        concurrent = split.worker.submissions - before
    if arm == "active" and not concurrent:
        raise RuntimeError("no competing ANE completion during GPU work; increase --steps")
    if arm != "active" and split.worker.submissions != prior:
        raise RuntimeError(f"unexpected ANE activity in {arm} decode")
    return result, elapsed / steps / 1e3, concurrent


def device_run(split, tokens, rounds, steps):
    import mlx.core as mx
    import numpy as np

    linear = split.linear
    x = mx.random.uniform(-1, 1, (1, tokens, linear.weight.shape[1]), dtype=mx.float16)
    chunks = [x[:, i:min(i + CHUNK, tokens - 1)] for i in range(0, tokens - 1, CHUNK)]
    row = x[:, -1:]
    reference = [linear(chunk) for chunk in chunks]
    expected = linear(row)
    mx.eval(reference, expected)
    payload = memoryview(np.asarray(mx.contiguous(x[0, :split.tile_rows])))
    samples = {arm: [] for arm in ("gpu", "active", "split")}
    for repeat in range(rounds + 1):
        for arm in (reversed(samples) if repeat % 2 else samples):
            before = split.worker.submissions
            start = perf_counter_ns()
            outputs = []
            for chunk in chunks:
                y = linear(chunk) if arm == "gpu" else split.project(linear, chunk, tokens)
                mx.eval(y)
                outputs.append(y)
            prefill_ns = perf_counter_ns() - start
            submits = split.worker.submissions - before
            if submits != (0 if arm == "gpu" else len(chunks)):
                raise RuntimeError(f"unexpected {arm} prefill submits: {submits}")
            for actual, want in zip(outputs, reference):
                if not mx.allclose(actual, want, atol=1e-2, rtol=1e-2).item():
                    raise ValueError(f"{arm} prefill differs from GPU")
            result, row_us, concurrent = measure_rows(split, tokens, arm, payload, row, steps)
            if not mx.array_equal(result, expected).item():
                raise ValueError(f"{arm} decode differs from GPU")
            if repeat:
                samples[arm].append({"prefill_ms": prefill_ns / 1e6, "projection_us_per_row": row_us,
                                     "prefill_submits": submits, "decode_completions": concurrent})
    return {"mode": "resident-projection", "tokens": tokens, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", action="store_true", help="measure gate decisions only; no devices")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--input-name", default="x")
    parser.add_argument("--output-name", default="y")
    for name in ("worker", "libane", "bundle", "weight", "pin"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.steps) < 1 or not 0 < args.tile_rows < CHUNK - 1:
        parser.error("positive rounds and steps required; tile must leave a GPU suffix in each chunk")
    paths = (args.worker, args.libane, args.bundle, args.weight, args.pin)
    if args.host and not any(paths):
        for tokens in PROMPTS:
            print(json.dumps(host_run(tokens, args.rounds)))
        return
    if args.host or not all(paths):
        parser.error("choose --host or provide --worker, --libane, --bundle, --weight and --pin")

    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "overlay/tools")]
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_provenance
    from coreml.ane_resident import ResidentAneWorker

    print(mlx_provenance.require_match(), file=sys.stderr)
    pin = json.loads(args.pin.read_text())
    files = pin["bundles"].get(args.bundle.name)
    library = pin["libane"].get(args.libane.name)
    if not files or not library or pin["weights"].get(args.weight.name) != mlx_provenance.sha256_file(args.weight):
        parser.error("the pin must cover the bundle, libane and matching projection weights")
    if mx.default_device() != mx.gpu:
        parser.error("device mode requires the MLX GPU backend")
    weight = mx.load(str(args.weight))
    if weight.ndim != 2 or weight.dtype != mx.float16:
        parser.error("--weight must be a 2-D FP16 .npy array")
    linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    linear.weight = weight
    mx.random.seed(27)
    with tempfile.TemporaryDirectory() as scratch, ResidentAneWorker(
        args.worker, args.libane, {"fc": args.bundle}, Path(scratch),
        seal_expects={"fc": files}, seal_libane_sha=library, daemon_socket="",
    ) as worker:
        split = AnePrefill(linear, worker, "fc", args.tile_rows, args.input_name, args.output_name)
        for tokens in PROMPTS:
            print(json.dumps(device_run(split, tokens, args.rounds, args.steps)), flush=True)


if __name__ == "__main__":
    main()
