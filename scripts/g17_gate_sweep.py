#!/usr/bin/env python3
"""Sweep uncalibrated MLX_OMARCHY_* gates on the M5/G17 family.

Every gate row in device.h that lacks a G17 device string defaults its
fast path OFF on M5; each row reads an env override (getenv, set-nonzero
means on) so one wheel can measure every path. A few envs read outside
device.h ship ON or valued on M5 (e.g. MLX_OMARCHY_QMV_SMALL_T's cap,
MLX_OMARCHY_GDN_CONV_DELTA's fused op) — so this driver runs
defer_commit_abba.py once per knob with arm A UNSET (the shipped
default, whatever it is) and arm B pinning the candidate value, and
appends one TSV row per measurement. A knob that wins on hardware is a
candidate for a measured G17 default row; the receipts behind the
G14C/G13C/G18G rows came out of sweeps like this.

The ABBA asserts identical ids_sha256_16 across all legs. Most R2S/pure
variants are documented bit-identical, so a divergence means the knob
changed arithmetic on this board — recorded as DIVERGED, never accepted
silently.

Usage (on the M5, same checkout that produced the wheel):
    python3 scripts/g17_gate_sweep.py \
        --model /path/to/Qwen3.8-2B-mlx-4Bit \
        --tokens 64 --cycles 3 --out g17-sweep.tsv

    # subset / resume:
    python3 scripts/g17_gate_sweep.py --model ... --tiers decode,moe \
        --knobs MLX_OMARCHY_SDPA_G13C_FAST MLX_OMARCHY_G14C_FAST_ONLY
    python3 scripts/g17_gate_sweep.py --model ... --out g17-sweep.tsv \
        --resume   # skips env+value rows already present in --out

    python3 scripts/g17_gate_sweep.py --list

Knobs with multi-value settings repeat per value. Threshold knobs
(min/max keys, batch work) are out of scope: sweep those directly with
defer_commit_abba.py --arm-env/--a/--b once a value range is known.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ABBA = Path(__file__).with_name("defer_commit_abba.py")

# (tier, env, arm-B value, note). Ordered by expected decode impact:
# per-token matmul/attention paths first, vocab tail and norm/glue next,
# MoE gather and multi-value attention shapes last. Tier "nax" is w7Z's
# prefill lane, listed here so one sweep covers it if asked.
KNOBS = [
    # --- decode: qmm/gemm fast paths (largest per-token kernel family)
    ("decode", "MLX_OMARCHY_G14C_FAST_ONLY", "1",
     "G14C fast-only qmm set; M5 is the same Max class"),
    ("decode", "MLX_OMARCHY_QMM_FAST_ONLY", "1",
     "generic fast qmm, 2x8w2 parts"),
    ("decode", "MLX_OMARCHY_MULTI_R2S16", "1", "multi-gemm r2s16"),
    ("decode", "MLX_OMARCHY_MULTI_3M_R2S31", "1", "3m r2s31, total_n==6144"),
    ("decode", "MLX_OMARCHY_MULTI_3M_R2S32", "1", "3m r2s32"),
    ("decode", "MLX_OMARCHY_MULTI_4M_R2S15", "1", "4m r2s15"),
    ("decode", "MLX_OMARCHY_Q4_UPFRONT", "1", "upfront q4 dequant"),
    ("decode", "MLX_OMARCHY_QMM_EPILOGUE_GEMV", "1",
     "multi-weight epilogue gemv route"),
    ("decode", "MLX_OMARCHY_FUSED_GEMV", "1", "fused gemv groups"),
    ("decode", "MLX_OMARCHY_FUSED_TRIO", "1", "fused trio route"),
    # --- decode: attention
    ("decode", "MLX_OMARCHY_SDPA_G13C_FAST", "1",
     "fast sdpa decode; falsified on G13G, measure before believing"),
    ("decode", "MLX_OMARCHY_SDPA_HD256_FAST", "1", "hd256 fast sdpa"),
    ("decode", "MLX_OMARCHY_SDPA_OUTGATE", "1",
     "outgate sigmoid*mul fold into o_proj resnorm"),
    ("decode", "MLX_OMARCHY_SDPA_KV_COHERENT", "1", "kv-coherent path"),
    ("decode", "MLX_OMARCHY_SDPA_SPLIT_QROPE", "1", "split qrope"),
    ("decode", "MLX_OMARCHY_SDPA_BF16_FUSED_PART", "1",
     "forces the fused-part arm on"),
    ("decode", "MLX_OMARCHY_QMM_MMA_ROWS", "1",
     "diverts 4-16 row qmm to the coopmat tile (the verify/Batch8 path); "
     "accumulation order differs so DIVERGED is expected, judge by argmax"),
    ("decode", "MLX_OMARCHY_GEMV_BALANCED_QKV", "1",
     "balanced qkv gemv route, =1 enables on any part"),
    ("decode", "MLX_OMARCHY_QMV_SMALL_T", "8",
     "small-T GEMV cap 4->8 rows; measured negative above 4 on G13G"),
    ("decode", "MLX_OMARCHY_QMM_DUAL_OUT", "1",
     "dual-out grouped qmm route, opt-in"),
    # --- decode: norm/swiglu/word variants (documented bit-identical)
    ("decode", "MLX_OMARCHY_RESNORM_VEC", "1", "resnorm vec, 2x8w2 parts"),
    ("decode", "MLX_OMARCHY_RESNORM_VEC4", "1", "resnorm vec4"),
    ("decode", "MLX_OMARCHY_RESNORM_R2S32", "1", "resnorm r2s32"),
    ("decode", "MLX_OMARCHY_RESNORM_D2560_R2S10", "1", "resnorm d2560 r2s10"),
    ("decode", "MLX_OMARCHY_RESNORM_D2560_R2S19", "1", "resnorm d2560 r2s19"),
    ("decode", "MLX_OMARCHY_RESNORM_D2560_R2S20", "1", "resnorm d2560 r2s20"),
    ("decode", "MLX_OMARCHY_RESNORM_D4096_MIDSB", "1", "resnorm d4096 midsb"),
    ("decode", "MLX_OMARCHY_RESNORM_D4096_R2S31", "1", "resnorm d4096 r2s31"),
    ("decode", "MLX_OMARCHY_WORD_R2S4", "1", "word r2s4"),
    ("decode", "MLX_OMARCHY_SWIGLU_R1", "1", "swiglu r1"),
    ("decode", "MLX_OMARCHY_SWIGLU_R1S4", "1", "swiglu r1s4"),
    ("decode", "MLX_OMARCHY_SWIGLU_R2S16", "1", "swiglu r2s16, N%1024==0"),
    ("decode", "MLX_OMARCHY_SWIGLU_R2S19", "1", "swiglu r2s19"),
    ("decode", "MLX_OMARCHY_LM_R2S16_MIDSB", "1", "lm r2s16 midsb"),
    ("decode", "MLX_OMARCHY_LM_R2S32", "1", "lm r2s32"),
    ("decode", "MLX_OMARCHY_PROLOGUE_NORM", "1", "prologue norm fold"),
    ("decode", "MLX_OMARCHY_NORM_PAIR128", "1", "norm pair128"),
    ("decode", "MLX_OMARCHY_NORM_APPLE_128", "1", "norm apple128"),
    # --- decode: vocab tail / greedy head (once per token, wide)
    ("decode", "MLX_OMARCHY_GREEDY_WORD", "1", "greedy word-over-staged"),
    ("decode", "MLX_OMARCHY_GREEDY_FUSE", "1",
     "greedy head 8 stages -> 3 dispatches, opt-in"),
    # --- inkling-specific fusions (M5 target model)
    ("decode", "MLX_OMARCHY_INKLING_FUSE_MGNORM", "1",
     "1-dispatch msg-gate postnorm; measured worse on M1 Max, M5 unknown"),
    # --- moe/gather (Inkling MoE path; M5 coopmat16 + NAX candidates)
    ("moe", "MLX_OMARCHY_GATHER_QMM_TILE", "1", "gather qmm tile"),
    ("moe", "MLX_OMARCHY_GATHER_QMM_COOPMAT16", "1",
     "M5 native-32 fGeMM16x16x16 gather"),
    ("moe", "MLX_OMARCHY_GATHER_MM_COOPMAT16", "1", "M5 NAX gather mm"),
    ("moe", "MLX_OMARCHY_QMM_INTEL", "1", "intel-shaped coopmat prefill"),
    ("moe", "MLX_OMARCHY_QMM_BF16W", "1", "bf16w two-pass transposed qmm"),
    ("moe", "MLX_OMARCHY_QMM_VEC_TOKEN_MULTI", "1",
     "grouped GEMV token-multi planner opt-in"),
    ("moe", "MLX_OMARCHY_QMM_VEC_TOKEN_FOLD", "1",
     "grouped GEMV token-fold planner opt-in"),
    # --- attn-shape: multi-value or opt-in routes
    ("attn", "MLX_OMARCHY_SDPA_G13C_BLK", "2", "blocked-online blk=2"),
    ("attn", "MLX_OMARCHY_SDPA_G13C_BLK", "4", "blocked-online blk=4"),
    ("attn", "MLX_OMARCHY_SDPA_G13C_BLK", "8", "blocked-online blk=8"),
    ("attn", "MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT", "2", "online-rope split 2"),
    ("attn", "MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT", "4", "online-rope split 4"),
    ("attn", "MLX_OMARCHY_SDPA_SPLIT_P1KV", "64", "opt-in p1kv=64"),
    ("attn", "MLX_OMARCHY_SDPA_SPLIT_P1KV", "128", "opt-in p1kv=128"),
    ("attn", "MLX_OMARCHY_SDPA_F16_NO_COOPMAT", "1", "f16 non-coopmat arm"),
    # --- gdn decode (GDN models only, e.g. Qwen3.8-2B)
    ("gdn", "MLX_OMARCHY_GDN_SG32_FAST", "1", "gdn sg32 fast"),
    ("gdn", "MLX_OMARCHY_GDN_CONV_DELTA", "1", "gdn conv+delta fused"),
    ("gdn", "MLX_OMARCHY_GDN_CONV_DELTA", "2", "conv+delta+gated norm"),
    ("gdn", "MLX_OMARCHY_GDN_PF_GQA", "1", "gdn prefill gqa"),
    ("gdn", "MLX_OMARCHY_GDN_PF_WIDE", "1", "gdn prefill wide"),
    ("gdn", "MLX_OMARCHY_GDN_BF16A_UNTILED", "1", "gdn bf16a untiled"),
    ("gdn", "MLX_OMARCHY_GDN_G18G_FUSED", "1", "gdn composed fused route"),
    # --- nax/prefill coverage (w7Z lane; sweep if asked)
    ("nax", "MLX_OMARCHY_QMM_NAX_BF16", "1", "M5 NAX qmm bf16"),
    ("nax", "MLX_OMARCHY_QMM_FP_NAX_BF16", "1", "M5 NAX qmm fp bf16"),
    ("nax", "MLX_OMARCHY_SDPA_FLASH_NAX_BF16", "1", "M5 NAX flash sdpa"),
    ("nax", "MLX_OMARCHY_GDN_PREFILL_NAX_BF16", "1", "M5 NAX gdn prefill"),
]


ARM_A = "unset"


def run_abba(env_name, value, args):
    cmd = [sys.executable, str(ABBA), "--arm-env", env_name,
           "--a", ARM_A, "--b", value, "--model", args.model,
           "--prompt", args.prompt, "--tokens", str(args.tokens),
           "--cycles", str(args.cycles)]
    if args.wheel:
        cmd += ["--wheel", args.wheel]
    cmd += list(args.extra)
    return subprocess.run(cmd, capture_output=True, text=True)


def parse_summary(stdout):
    for line in stdout.splitlines():
        if line.startswith("result: "):
            s = json.loads(line[8:])
            return (s["arms"].get("A", {}).get("median_decode_tps"),
                    s["arms"].get("B", {}).get("median_decode_tps"),
                    s.get("speedup"), s["identical"])
    return None, None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--prompt", default="What is the capital of France?")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--wheel")
    ap.add_argument("--tiers", default="decode,moe,attn",
                    help="comma-separated tiers to run (default decode,moe,attn)")
    ap.add_argument("--knobs", nargs="*", default=[],
                    help="env names to restrict to")
    ap.add_argument("--out", default="g17-gate-sweep.tsv")
    ap.add_argument("--resume", action="store_true",
                    help="skip env+value rows already in --out")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("extra", nargs="*", help="extra bench_decode.py args")
    args = ap.parse_args()

    tiers = set(args.tiers.split(","))
    rows = [(t, e, v, n) for t, e, v, n in KNOBS
            if t in tiers and (not args.knobs or e in args.knobs)]
    if args.list:
        for t, e, v, n in rows:
            print(f"{t:7s} {e:44s} ={v:4s} {n}")
        return 0
    if not args.model:
        print("--model is required", file=sys.stderr)
        return 2

    done = set()
    if args.resume and Path(args.out).exists():
        for line in Path(args.out).read_text().splitlines()[1:]:
            cols = line.split("\t")
            if len(cols) >= 3:
                done.add((cols[1], cols[2]))

    out_path = Path(args.out)
    new_file = not out_path.exists()
    with out_path.open("a") as out:
        if new_file:
            out.write("tier\tenv\tvalue\ta_median\tb_median\tspeedup\t"
                      "identical\tstatus\ta_arm\n")
        for tier, env_name, value, note in rows:
            if (env_name, value) in done:
                print(f"skip {env_name}={value} (already in {args.out})")
                continue
            print(f"== {tier} {env_name}={value}  # {note}", flush=True)
            proc = run_abba(env_name, value, args)
            if proc.returncode == 0:
                a_m, b_m, sp, ident = parse_summary(proc.stdout)
                status = "OK"
            else:
                a_m = b_m = sp = None
                ident = False
                tail = "\n".join((proc.stderr or proc.stdout)
                                 .splitlines()[-5:])
                status = ("DIVERGED" if "identical: False" in proc.stdout
                          else f"FAILED rc={proc.returncode}")
                print(tail, file=sys.stderr)
            out.write(f"{tier}\t{env_name}\t{value}\t"
                      f"{a_m or ''}\t{b_m or ''}\t{sp or ''}\t"
                      f"{ident}\t{status}\t{ARM_A}\n")
            out.flush()
            print(f"   -> speedup={sp} identical={ident} {status}",
                  flush=True)
    print(f"results -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
