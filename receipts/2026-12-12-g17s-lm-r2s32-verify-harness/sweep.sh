#!/usr/bin/env bash
# Env-gate screen: each arm vs base, warm interleaved ABBA (pairs from $PAIRS).
# Usage: PAIRS=2 MODEL=SiddhJagani/Qwen3.8-2B-mlx-4Bit bash sweep.sh [arm ...]
# Results land in $OUT/<arm>.json; summary printed per arm.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-SiddhJagani/Qwen3.8-2B-mlx-4Bit}"
OUT="${OUT:-$HERE/../screen}"
PAIRS="${PAIRS:-2}"
PY="${PY:-python3}"
mkdir -p "$OUT"

# Canonical knob set (from the G17P/G16S audits) - name:env-spec
ARMS=(
  "gw:MLX_OMARCHY_GREEDY_WORD=1"
  "gdn-bf16a:MLX_OMARCHY_GDN_BF16A_UNTILED=1"
  "rn-vec4:MLX_OMARCHY_RESNORM_VEC4=1"
  "sw-r1:MLX_OMARCHY_SWIGLU_R1=1"
  "mult32:MLX_OMARCHY_MULTI_R2S32=1"
  "sw-16:MLX_OMARCHY_SWIGLU_R2S16=1"
  "sw-r1s4:MLX_OMARCHY_SWIGLU_R1S4=1"
  "gdn-recur32:MLX_OMARCHY_GDN_RECUR32=1"
  "mult4m:MLX_OMARCHY_MULTI_4M_R2S15=1"
  "mult3m-r4:MLX_OMARCHY_MULTI_3M_R4S8=1"
  "mult16:MLX_OMARCHY_MULTI_R2S16=1"
  "rn-vec:MLX_OMARCHY_RESNORM_VEC=1"
  "q4-top1:MLX_OMARCHY_Q4_TOP1_GEMV=1"
  "lm-32:MLX_OMARCHY_LM_R2S32=1"
  "qmm-fq4:MLX_OMARCHY_QMM_FUSED_Q4=1"
  "sw-19:MLX_OMARCHY_SWIGLU_R2S19=1"
  "mult3m-s31:MLX_OMARCHY_MULTI_3M_R2S31=1"
  "rn-32:MLX_OMARCHY_RESNORM_R2S32=1"
  "lm-midsb:MLX_OMARCHY_LM_R2S16_MIDSB=1"
  "sw-32:MLX_OMARCHY_SWIGLU_R2S32=1"
  "mult3m-s32:MLX_OMARCHY_MULTI_3M_R2S32=1"
  "fused-gemv:MLX_OMARCHY_FUSED_GEMV=1"
  "mult3w:MLX_OMARCHY_MULTI_3W_R2S19=1"
  "gdn-coal:MLX_OMARCHY_GDN_COALESCED=1"
  "gdn-pf-wide:MLX_OMARCHY_GDN_PF_WIDE=1"
  "gdn-sg32:MLX_OMARCHY_GDN_SG32_FAST=1"
  "qmm-epi:MLX_OMARCHY_QMM_EPILOGUE_GEMV=1"
  "gdn-cd2:MLX_OMARCHY_GDN_CONV_DELTA=2"
  "gdn-pf-gqa:MLX_OMARCHY_GDN_PF_GQA=1"
  "fused-trio:MLX_OMARCHY_FUSED_TRIO=1"
  "q4-up:MLX_OMARCHY_Q4_UPFRONT=1"
  "gdn-pf-nax:MLX_OMARCHY_GDN_PREFILL_NAX_BF16=1"
  "rn-spec:MLX_OMARCHY_RESNORM_SPEC=1"
  "gdn-coal-dv:MLX_OMARCHY_GDN_COALESCED=1,MLX_OMARCHY_GDN_DVSPLIT=1"
  "gdn-cd1:MLX_OMARCHY_GDN_CONV_DELTA=1"
  "rope-norm:MLX_OMARCHY_ROPE_NORM_PAIR=1"
  "rope-norm-128:MLX_OMARCHY_ROPE_NORM_PAIR_SG128=1"
  "norm-pair-128:MLX_OMARCHY_NORM_PAIR128=1"
  "sub-fp:MLX_OMARCHY_GATHER_QMM_SUB_FP=1"
  "sub-aff:MLX_OMARCHY_GATHER_QMM_SUB=1"
  "defer-tok0:MLX_OMARCHY_DEFER_TOKENS=0"
)
if [ "$#" -gt 0 ]; then ARMS=("$@"); fi

for spec in "${ARMS[@]}"; do
  name="${spec%%:*}"; envs="${spec#*:}"
  tag="${name}"
  d="$OUT/$tag"
  mkdir -p "$d"
  if [ -f "$d/summary.json" ]; then echo "== $tag: done already"; continue; fi
  echo "== $tag ($envs) starting $(date +%H:%M:%S)"
  "$PY" "$HERE/abba.py" --model "$MODEL" --prompts "$HERE/prompts.jsonl" \
      --outdir "$d" --pairs "$PAIRS" \
      --arm "arm:$envs" --arm "base:" \
      > "$d/run.log" 2>&1
  rc=$?
  python3 - "$d" "$tag" "$rc" <<'EOF'
import json,sys,os
d,tag,rc=sys.argv[1],sys.argv[2],int(sys.argv[3])
p=os.path.join(d,"summary.json")
if not os.path.exists(p):
    print(f"   (no summary; rc={rc})"); sys.exit(0)
s=json.load(open(p))
s["rc"]=rc
json.dump(s,open(p,"w"),indent=1)
dl=s.get("delta",{})
print(f"   decode {dl.get('decode_pct')}%  prefill {dl.get('prefill_pct')}%  digest_match={dl.get('digest_match')}  pair_wins_B={dl.get('pair_wins_B')}")
EOF
done
echo "sweep done $(date +%H:%M:%S)"
