#!/usr/bin/env python3
"""BEY-05 r3 G13C env-matrix decode probe on jw16 (current main wheel).

One subprocess per leg (fresh env), bench_decode.py does the measurement.
--prompt takes literal text, so the prompt file is read here.
Arms are env overrides on top of shipped defaults; ship = no overrides.
Writes one JSON record per leg, appended to --out.
"""
import argparse, json, os, re, subprocess, sys, time

MODELS = {
    "4b": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "9b": "mlx-community/Qwen3.5-9B-4bit",
}
CELLS = {
    "4b2048": ("4b", "ctx2048", 64),
    "4b512": ("4b", "ctx512", 128),
    "9b2048": ("9b", "ctx2048", 64),
}
PROMPT_DIR = os.path.expanduser("~/scratch")
ARMS = {
    "ship": {},
    "blk6": {"MLX_OMARCHY_SDPA_G13C_BLK": "6"},
    "blk8": {"MLX_OMARCHY_SDPA_G13C_BLK": "8"},
    "lm16": {"MLX_OMARCHY_LM_R2S32": "0"},
}


def run_leg(venv_py, wt, wheel, model, prompt, tokens, extra_env, tag):
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",
        "MLX_DISABLE_COMPILE": "1",
        "MESA_SHADER_CACHE_DISABLE": "1",
    })
    env.update(extra_env)
    cmd = [venv_py, f"{wt}/scripts/bench_decode.py",
           "--model", model, "--prompt", prompt,
           "--tokens", str(tokens), "--raw-prompt",
           "--wheel", wheel]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True,
                       timeout=900, cwd=wt)
    out = p.stdout + p.stderr
    m = re.search(r"decode ([0-9.]+) tok/s over (\d+) tokens", out)
    ids = re.search(r'ids_sha256_16"?\s*:\s*"?([0-9a-f]{16})', out)
    pt = re.search(r"prompt_tokens[:= ]+(\d+)", out)
    rec = {"tag": tag, "rc": p.returncode, "wall_s": round(time.time() - t0, 1)}
    if m:
        rec.update(tps=float(m.group(1)), gen_tokens=int(m.group(2)))
    if ids:
        rec["ids"] = ids.group(1)
    if pt:
        rec["ptok"] = int(pt.group(1))
    if p.returncode != 0:
        rec["tail"] = out[-800:]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", required=True)
    ap.add_argument("--wt", required=True)
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mkey, prompt_name, tokens = CELLS[args.cell]
    model = MODELS[mkey]
    prompt_path = args.prompt_file or f"{PROMPT_DIR}/w7b-ab-prompt-{prompt_name}.txt"
    with open(prompt_path) as f:
        prompt = f.read()
    arms = args.arms.split(",")
    for a in arms:
        if a not in ARMS:
            sys.exit(f"unknown arm {a}")

    venv_py = os.path.join(args.venv, "bin", "python")
    for i in range(args.pairs):
        order = arms if i % 2 == 0 else list(reversed(arms))
        for a in order:
            rec = run_leg(venv_py, args.wt, args.wheel, model, prompt,
                          tokens, ARMS[a], f"{args.cell}-{a}-p{i}")
            print(json.dumps(rec), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    print("DONE", args.cell)


if __name__ == "__main__":
    main()
