#!/bin/bash
# RTX 5060 Ti dense-decode batch-work dose sweep, second pass, one binary (diag.4914025): higher MLX_OMARCHY_BATCH_WORK doses against the shipped row.
# Arms: N shipped row (no env); D20, D30, D35, D40, D50 env doses.
# Models Qwen3-4B-4bit, Qwen3.8-9B-mlx-4Bit (raw prompt, no chat template) and Qwen3.5-2B-MLX-4bit, ctx512 prompt, 128 greedy tokens,
# one discarded warm leg per model, then 3 rounds with the arm order rotated each round.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheel, venv and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS=${MODELS:?set MODELS to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/dose2
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
WHL=$W/mlx_omarchy-0.32.4.dev202612160710+diag.4914025-cp314-cp314-linux_aarch64.whl
PY=$W/venv/bin/python
BD=$REPO/scripts/bench_decode.py
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS="Qwen3-4B-4bit Qwen3.8-9B-mlx-4Bit Qwen3.5-2B-MLX-4bit"
ARMS=(N D20 D30 D35 D40 D50)
armenv() {
  case "$1" in
    N) echo "X=1" ;;
    D20) echo "MLX_OMARCHY_BATCH_WORK=20000" ;;
    D30) echo "MLX_OMARCHY_BATCH_WORK=30000" ;;
    D35) echo "MLX_OMARCHY_BATCH_WORK=35000" ;;
    D40) echo "MLX_OMARCHY_BATCH_WORK=40000" ;;
    D50) echo "MLX_OMARCHY_BATCH_WORK=50000" ;;
  esac
}
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
P=$(cat "$PROMPTS/prompt-ctx512.txt")
leg() { # model tag arm
  local m=$1 tag=$2 arm=$3 raw=""
  [ "$m" = "Qwen3.8-9B-mlx-4Bit" ] && raw="--raw-prompt"
  # shellcheck disable=SC2046
  flock "$GPU_LOCK" env $(armenv "$arm") MLX_OMARCHY_UCLAMP_MIN=1024 "$PY" "$BD" --model "$MODELS/$m" --prompt "$P" \
    --tokens 128 $raw --wheel "$WHL" > "$OUT/leg-$m-$tag-$arm.log" 2>&1
  echo "leg $m $tag $arm rc=$? $(grep -a -o 'decode [0-9.]* tok/s over [0-9]* tokens' "$OUT/leg-$m-$tag-$arm.log" | head -1) $(grep -a -o 'generated_ids sha256:[0-9a-f]\{12\}' "$OUT/leg-$m-$tag-$arm.log" | head -1) free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
}
for m in $MODELS; do
  leg "$m" warm N
  for r in 1 2 3; do
    n=${#ARMS[@]}
    for ((i = 0; i < n; i++)); do
      arm=${ARMS[$(((i + r - 1) % n))]}
      leg "$m" "r$r" "$arm"
    done
  done
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
