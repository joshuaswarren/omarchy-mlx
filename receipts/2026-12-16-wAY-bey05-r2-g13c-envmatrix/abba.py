#!/usr/bin/env python3
"""BEY-05 G13C env-matrix decode probe on jw16.

One subprocess per leg (fresh env), bench_decode.py does the measurement.
Usage: abba.py --venv ~/venvs/wAY-bey05-r2 --wt ~/scratch/wAY-bey05-r2/wt \
         --cell 4b2048 --arms ship,blk6,blk8 --pairs 4
"""
import argparse, json, os, re, subprocess, sys, time

BENCH = "scripts/bench_decode.py"
MODELS = {
    "4b": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "9b": "mlx-community/Qwen3.5-9B-4bit",
}
CELLS = {
    "4b2048": ("4b", 2048, 64),
    "4b512": ("4b", 512, 128),
    "9b2048": ("9b", 2048, 64),
}
ARMS = {
    "ship": {},
    "blk2": {"MLX_OMARCHY_SDPA_G13C_BLK": "2"},
    "blk6": {"MLX_OMARCHY_SDPA_G13C_BLK": "6"},
    "blk8": {"MLX_OMARCHY_SDPA_G13C_BLK": "8"},
    "lm16": {"MLX_OMARCHY_LM_R2S32": "0"},
    "lm16raw": {"MLX_OMARCHY_LM_R2S32": "0", "MLX_OMARCHY_LM_R2S16": "1"},
    # ResNorm probes: G13C defaults keep D=2560/D=2048 on R2S8W2VecFast.
    # VEC4=1 opts into the Vec4 family (R2S16W2 at these widths);
    # +R2S32=1 picks the 1024-lane R2S32W2 tile.
    "rnvec4": {"MLX_OMARCHY_RESNORM_VEC4": "1"},
    "rn32": {"MLX_OMARCHY_RESNORM_VEC4": "1",
             "MLX_OMARCHY_RESNORM_R2S32": "1"},
    "blk6rn32": {"MLX_OMARCHY_SDPA_G13C_BLK": "6",
                 "MLX_OMARCHY_RESNORM_VEC4": "1",
                 "MLX_OMARCHY_RESNORM_R2S32": "1"},
    "blk8rn32": {"MLX_OMARCHY_SDPA_G13C_BLK": "8",
                 "MLX_OMARCHY_RESNORM_VEC4": "1",
                 "MLX_OMARCHY_RESNORM_R2S32": "1"},
}
PROMPT_DIR = os.path.expanduser("~/scratch")


def prompt_for(ptok):
    # w7b prompt files are pangram repeats sized for ctx; scale by bytes
    # (~4.2 bytes/token for this text) then let bench_decode report the
    # true prompt_tokens — caller verifies.
    base = open(f"{PROMPT_DIR}/w7b-ab-prompt-ctx2048.txt").read()
    n = max(1, round(len(base) * ptok / 2048))
    return (base * (n // len(base) + 1))[:n]


def run_leg(venv_py, wt, model, prompt, tokens, extra_env, tag):
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1",
        "MLX_DISABLE_COMPILE": "1",
        "MESA_SHADER_CACHE_DISABLE": "1",
    })
    env.update(extra_env)
    cmd = [venv_py, f"{wt}/{BENCH}", "--model", model, "--prompt", prompt,
           "--tokens", str(tokens), "--raw-prompt"]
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
    ap.add_argument("--cell", required=True, choices=sorted(CELLS))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    venv_py = os.path.join(args.venv, "bin", "python")
    mkey, ptok, tokens = CELLS[args.cell]
    model = MODELS[mkey]
    prompt = prompt_for(ptok)
    arms = args.arms.split(",")
    for a in arms:
        if a not in ARMS:
            sys.exit(f"unknown arm {a}")

    results = []
    # Interleaved: for pair i, run arms in order then reversed (ABBA-ish
    # across the arm list; ship arm alternates ends).
    for i in range(args.pairs):
        order = arms if i % 2 == 0 else list(reversed(arms))
        for a in order:
            rec = run_leg(venv_py, args.wt, model, prompt, tokens,
                          ARMS[a], f"{args.cell}-{a}-p{i}")
            results.append(rec)
            print(json.dumps(rec), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    print("DONE", args.cell)


if __name__ == "__main__":
    main()
