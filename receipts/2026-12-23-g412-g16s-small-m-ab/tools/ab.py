#!/usr/bin/env python3
# Small-M prefill A/B on the M4 Pro (G16S): row padding off against the shipped
# default. Runs off, default, default, off, one process each, and prints PASS,
# FAIL or VOID. env: MODEL, TG (prompt lengths in tokens), REPS.
import json
import os
import statistics
import subprocess
import sys
import time

ORDER = ("off", "default", "default", "off")
CLEARED = ("MLX_OMARCHY_QMM_PAD_ROWS", "MLX_OMARCHY_QMM_FUSED_Q4", "MLX_OMARCHY_GPU_CORES")
# Runtime settings of receipts/2026-12-04-m4-pro-g16s-qmm-pad-rows, so rows compare.
RUNTIME = {"MLX_OMARCHY_WAVE_SCHED": "1", "MLX_OMARCHY_BATCH_WORK": "40000", "MLX_OMARCHY_CPU_UCLAMP": "0"}
SEED = "The quick brown fox jumps over the lazy dog near the river bank. "


def arm_env(arm):
    env = {k: v for k, v in os.environ.items() if k not in CLEARED} | RUNTIME
    return env | {"MLX_OMARCHY_QMM_PAD_ROWS": "0"} if arm == "off" else env


def verdict(runs):
    canary = {a: statistics.median(r["canary_ms"] for r in runs if r["arm"] == a) for a in ("off", "default")}
    ratio = canary["off"] / canary["default"]
    lines = [f"24-row product: off {canary['off']:.2f} ms, default {canary['default']:.2f} ms, {ratio:.2f}x"]
    if ratio < 1.2:  # 1.66x on record for this part
        return "VOID", lines + ["the padding switch had no effect: wrong part, wrong build, or a busy GPU"]
    failed = []
    for i, target in enumerate(runs[0]["prompts"]):
        rows = [(r["arm"], r["prompts"][target]) for r in runs]
        if any(ids != rows[0][1]["ids"][0] for _, p in rows for ids in p["ids"]):
            failed.append(f"{target} tokens: generated tokens differ")
        # The first repetition of every process is warm-up.
        off, on = (statistics.median(v for a, p in rows if a == arm for v in p["tps"][1:]) for arm in ("off", "default"))
        change = (on / off - 1) * 100
        lines.append(f"{target} tokens: off {off:.1f}, default {on:.1f}, {change:+.1f} %")
        if change < (5 if i == 0 else -5):
            failed.append(f"{target} tokens: {change:+.1f} % misses the bar")
    return ("FAIL" if failed else "PASS"), lines + failed


def measure(arm):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    w = mx.quantize(mx.random.normal((12288, 4096)).astype(mx.bfloat16), group_size=64, bits=4)
    x = mx.random.normal((24, 4096)).astype(mx.bfloat16)
    mx.eval(w, x)
    times = []
    for _ in range(25):
        start = time.perf_counter()
        mx.eval(mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=4))
        mx.synchronize()
        times.append((time.perf_counter() - start) * 1e3)

    model, tok = load(os.environ.get("MODEL", "mlx-community/Qwen3-8B-4bit"))
    text = [{"role": "user", "content": "Summarize the following text. " + SEED * 400}]
    prompt = tok.apply_chat_template(text, add_generation_prompt=True)
    prompts = {}
    for target in os.environ.get("TG", "23,25,101,521,2061").split(","):
        ids = prompt[:int(target)]
        assert len(ids) == int(target), f"prompt text too short for {target} tokens"
        tps, tokens = [], []
        for _ in range(int(os.environ.get("REPS", "5"))):
            out = list(stream_generate(model, tok, ids, max_tokens=32, sampler=make_sampler(temp=0.0)))
            tps.append(out[-1].prompt_tps)
            tokens.append([r.token for r in out])
        prompts[target] = {"tps": tps, "ids": tokens}
    return {"arm": arm, "canary_ms": statistics.median(times[5:]), "prompts": prompts,
            "device": mx.device_info(mx.gpu).get("device_name"), "mlx": mx.__version__}


def main():
    if sys.argv[1:2] == ["--arm"]:
        print("RUN " + json.dumps(measure(sys.argv[2])))
        return 0
    runs = []
    for arm in ORDER:
        print(f"arm {arm} ...", flush=True)
        out = subprocess.run([sys.executable, __file__, "--arm", arm], env=arm_env(arm),
                             stdout=subprocess.PIPE, text=True, check=True).stdout
        runs.append(json.loads(next(line for line in out.splitlines() if line.startswith("RUN "))[4:]))
    with open("g412-ab.json", "w", encoding="utf-8") as f:
        json.dump(runs, f)
    status, lines = verdict(runs)
    print(f"mlx {runs[0]['mlx']} on {runs[0]['device']}", *lines, status, sep="\n")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
