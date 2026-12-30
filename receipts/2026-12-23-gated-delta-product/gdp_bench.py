"""ABBA of mx.fast.gated_delta_update on Gated DeltaProduct shapes: composed ops (A) against the fused kernel (B).

One wheel; the arm is MLX_GATED_DELTA_FALLBACK. Every leg is a fresh process. Usage: gdp_bench.py OUT.json [pairs]
No new pair starts after BUDGET_S, so the run ends inside its quiet window.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

BUDGET_S = 330

# name: T, R, H, Dk, Dv, repetitions
SHAPES = {
    "nemochonk_decode": (1, 3, 24, 128, 64, 40),
    "nemochonk_t32": (32, 3, 24, 128, 64, 5),
    "nemochonk_t256": (256, 3, 24, 128, 64, 2),
    "dory2_decode": (1, 3, 96, 64, 32, 40),
    "dory2_t256": (256, 3, 96, 64, 32, 2),
}
FUSED_ONLY = {"nemochonk_t2048": (2048, 3, 24, 128, 64, 2), "dory2_t2048": (2048, 3, 96, 64, 32, 2)}


def leg(arm):
    import mlx.core as mx
    import numpy as np

    result = {"arm": arm, "device": str(mx.device_info().get("device_name"))}
    shapes = dict(SHAPES, **(FUSED_ONLY if arm == "fused" else {}))
    for name, (T, R, H, Dk, Dv, reps) in shapes.items():
        rng = np.random.default_rng(7)
        unit = rng.standard_normal((2, 1, T * R, H, Dk)).astype(np.float32)
        unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
        q = mx.array(unit[0][:, :T] / Dk**0.5).astype(mx.bfloat16)
        k = mx.array(unit[1]).astype(mx.bfloat16)
        v = mx.array(rng.standard_normal((1, T * R, H, Dv)).astype(np.float32)).astype(mx.bfloat16)
        g = mx.array(rng.uniform(0.9, 1.0, (1, T, H)).astype(np.float32))
        beta = mx.array(rng.uniform(0.0, 1.0, (1, T * R, H)).astype(np.float32))
        h0 = mx.array(rng.standard_normal((1, H, Dv, Dk)).astype(np.float32) * 0.1)
        mx.eval(q, k, v, g, beta, h0)
        times = []
        for i in range(reps + 1):  # the first call builds pipelines and is dropped
            start = time.perf_counter()
            y, state = mx.fast.gated_delta_update(q, k, v, g, beta, h0)
            mx.eval(y, state)
            mx.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
        digest = hashlib.sha256(np.array(y.astype(mx.float32)).tobytes())
        digest.update(np.array(state).tobytes())
        result[name] = {"ms": statistics.median(times[1:]), "sha": digest.hexdigest()[:16]}
    print(json.dumps(result))


def main(out, pairs):
    legs = []
    began = time.monotonic()
    for i in range(pairs):
        if time.monotonic() - began > BUDGET_S:
            print(f"budget used after {i} of {pairs} pairs", flush=True)
            break
        for arm in (("composed", "fused") if i % 2 == 0 else ("fused", "composed")):
            env = dict(os.environ, MLX_GATED_DELTA_FALLBACK="1" if arm == "composed" else "0")
            run = subprocess.run([sys.executable, __file__, "--leg", arm], env=env, capture_output=True, text=True, timeout=600)
            if run.returncode:
                raise SystemExit(run.stderr[-3000:])
            legs.append(json.loads(run.stdout.splitlines()[-1]) | {"pair": i, "load1": os.getloadavg()[0]})
            print(json.dumps(legs[-1]), flush=True)
    with open(out, "w") as f:
        json.dump(legs, f, indent=1)
    for name in list(SHAPES) + list(FUSED_ONLY):
        by = {arm: [l for l in legs if l["arm"] == arm and name in l] for arm in ("composed", "fused")}
        shas = {arm: sorted({l[name]["sha"] for l in rows}) for arm, rows in by.items()}
        med = {arm: statistics.median(l[name]["ms"] for l in rows) if rows else None for arm, rows in by.items()}
        line = f"{name}: fused {med['fused']:.3f} ms"
        if med["composed"]:
            ratios = [a[name]["ms"] / b[name]["ms"] for a, b in zip(by["composed"], by["fused"])]
            line += f", composed {med['composed']:.3f} ms, speedup {statistics.median(ratios):.2f}x (min {min(ratios):.2f}, max {max(ratios):.2f}, {len(ratios)} pairs)"
        print(line, "digests", shas)


if __name__ == "__main__":
    if sys.argv[1] == "--leg":
        leg(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
