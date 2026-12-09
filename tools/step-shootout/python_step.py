#!/usr/bin/env python3
"""Stock-Python reference leg + .mlxfn step exporter for step-shootout.

Modes:
  smoke-export <out.mlxfn>          trivial step fn for build/bring-up proof
  smoke-run <out.mlxfn> <n> <ndjson> stock-Python greedy loop over same fn
  export <model_dir> <out.mlxfn>    real plan-Qwen decode step (M2)
  run <model_dir> <n> <ndjson>      stock-Python decode leg, the A side (M2)
"""
import json, sys, time
import mlx.core as mx


def smoke_export(path):
    """Step(token, pos) -> logits. Deterministic argmax: id = (tok+pos) % 8."""
    w = mx.zeros((8,), dtype=mx.float32)
    def step(tok, pos):
        return [mx.arange(8, dtype=mx.float32) * 0 +
                (tok.astype(mx.float32) + pos.astype(mx.float32))]
    mx.eval(w)
    mx.export_function(path, step, (mx.array(0, mx.int32), mx.array(0, mx.int64)))


def smoke_run(path, n, ndjson):
    n = int(n)
    fn = mx.import_function(path)
    tok = 0
    wall = host = 0.0
    with open(ndjson, "w") as f:
        for i in range(n):
            a = time.perf_counter()
            logits = fn(mx.array(tok, mx.int32), mx.array(i, mx.int64))[0]
            nxt = mx.argmax(logits, -1)
            b = time.perf_counter()
            mx.eval(nxt)
            tok = nxt.item()
            c = time.perf_counter()
            wall += c - a
            host += c - b
            f.write(json.dumps({"runner": "python", "i": i, "id": tok,
                                "wall_ms": (c - a) * 1e3,
                                "host_ms": (c - b) * 1e3}) + "\n")
    print(f"python: n={n} wall={wall * 1e3 / n:.3f}ms/tok "
          f"host={host * 1e3 / n:.3f}ms/tok tok/s={n / wall:.1f}",
          file=sys.stderr)


def export(model_dir, path):
    # M2: load plan's Qwen reference weights, wrap one-token decode step in
    # mx.compile, export with captured constants. KV state becomes explicit
    # input/output arrays so the imported graph is a pure per-token function.
    raise NotImplementedError("M2: real-model step export")


def run(model_dir, n, ndjson):
    raise NotImplementedError("M2: stock-Python decode leg")


if __name__ == "__main__":
    mode = sys.argv[1]
    getattr(sys.modules[__name__], mode.replace("-", "_"))(*sys.argv[2:])
