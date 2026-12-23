#!/bin/bash
# RTX 5060 Ti prefill-budget dose sweep on one binary (diag.4914025): MLX_OMARCHY_BATCH_WORK doses against the shipped row.
# The env override replaces every budget class; the metric here is prefill_tps (the single prefill of each leg), so only the
# prefill budget matters. Arms: N shipped row (no env); P10 env 10000 (control: equals the shipped prefill field, must match N);
# P3, P5, P7, P15 env doses (3000, 5000, 7500, 15000).
# Models: Qwen3-4B-4bit, Qwen3.8-9B-mlx-4Bit (raw prompt), Qwen3.5-2B-MLX-4bit, qwen35-0.8b-4bit (raw prompt); ctx512 and ctx2048
# prompts; per (model, ctx) one discarded warm leg then 3 rounds with the arm order rotated each round.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheels, venvs and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS_DIR=${MODELS_DIR:?set MODELS_DIR to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/${PF_OUT:?set PF_OUT}
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
WHL=$W/mlx_omarchy-0.32.4.dev202612160710+diag.4914025-cp314-cp314-linux_aarch64.whl
PY=$W/venv/bin/python
BD=$REPO/scripts/bench_decode.py
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS=${PF_MODELS:?set PF_MODELS}
ARMS=(N P10 P3 P5 P7 P15)
armenv() {
  case "$1" in
    N) echo "X=1" ;;
    P10) echo "MLX_OMARCHY_BATCH_WORK=10000" ;;
    P3) echo "MLX_OMARCHY_BATCH_WORK=3000" ;;
    P5) echo "MLX_OMARCHY_BATCH_WORK=5000" ;;
    P7) echo "MLX_OMARCHY_BATCH_WORK=7500" ;;
    P15) echo "MLX_OMARCHY_BATCH_WORK=15000" ;;
  esac
}
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
leg() { # model ctx tag arm
  local m=$1 ctx=$2 tag=$3 arm=$4 raw=""
  case "$m" in Qwen3.8-9B-mlx-4Bit|qwen35-0.8b-4bit) raw="--raw-prompt" ;; esac
  local P
  P=$(cat "$PROMPTS/prompt-ctx$ctx.txt")
  # shellcheck disable=SC2046
  flock "$GPU_LOCK" env $(armenv "$arm") MLX_OMARCHY_UCLAMP_MIN=1024 "$PY" "$BD" --model "$MODELS_DIR/$m" --prompt "$P" \
    --tokens 16 $raw --wheel "$WHL" > "$OUT/leg-$m-ctx$ctx-$tag-$arm.log" 2>&1
  echo "leg $m ctx$ctx $tag $arm rc=$? free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
}
for m in $MODELS; do
  for ctx in 512 2048; do
    leg "$m" "$ctx" warm N
    for r in 1 2 3; do
      n=${#ARMS[@]}
      for ((i = 0; i < n; i++)); do
        leg "$m" "$ctx" "r$r" "${ARMS[$(((i + r - 1) % n))]}"
      done
    done
  done
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
