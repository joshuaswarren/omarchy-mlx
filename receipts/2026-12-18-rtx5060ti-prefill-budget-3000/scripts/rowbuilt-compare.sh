#!/bin/bash
# Row-built comparison of four release wheels that differ only in the RTX 5060 Ti kBatchWorkCalibration row (no env override):
#   N  base  : main as it stands (dense 30000, prefill 10000)
#   O  old   : dense 15000, prefill 10000 (the row before the dense-budget change)
#   A3 p3000 : dense 30000, prefill 3000
#   A5 p5000 : dense 30000, prefill 5000
# One venv per wheel (hardlink clone of the base venv, then the wheel reinstalled), per (model, ctx) one discarded warm leg and
# 3 rounds with the arm order rotated each round; 64 greedy tokens per leg so prefill_tps and decode_tps come from the same legs.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheels, venvs and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS_DIR=${MODELS_DIR:?set MODELS_DIR to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/${PF_OUT:?set PF_OUT}
BD=$REPO/scripts/bench_decode.py
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS=${PF_MODELS:?set PF_MODELS}
declare -A TAGOF=([N]=base [O]=old15k [A3]=p3000 [A5]=p5000 [B2]=base2)
read -r -a ARMS <<< "${PF_ARMS:-N O A3 A5}"
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
for arm in "${ARMS[@]}"; do
  tag=${TAGOF[$arm]}
  V=$W/venv-$tag
  if [ ! -d "$V" ]; then
    cp -al "$W/venv" "$V" || { echo "venv clone $tag failed"; exit 3; }
    "$V/bin/python" -m pip install -q --no-deps --force-reinstall "$W"/dist-"$tag"/*.whl > "$OUT/pip-$tag.log" 2>&1 || { echo "pip install $tag failed"; exit 3; }
  fi
  echo "venv $tag: $("$V/bin/python" -c 'import mlx_omarchy,sys; print(getattr(mlx_omarchy, "__version__", "?"))' 2>&1 | tail -1) free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
done
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
leg() { # model ctx tag arm
  local m=$1 ctx=$2 tag=$3 arm=$4 raw="" vt=${TAGOF[$4]}
  case "$m" in Qwen3.8-9B-mlx-4Bit|qwen35-0.8b-4bit) raw="--raw-prompt" ;; esac
  local P WHL
  P=$(cat "$PROMPTS/prompt-ctx$ctx.txt")
  WHL=$(ls "$W"/dist-"$vt"/mlx_omarchy-*.whl | head -1)
  flock "$GPU_LOCK" env MLX_OMARCHY_UCLAMP_MIN=1024 "$W/venv-$vt/bin/python" "$BD" --model "$MODELS_DIR/$m" --prompt "$P" \
    --tokens "${PF_TOKENS:-64}" $raw --wheel "$WHL" > "$OUT/leg-$m-ctx$ctx-$tag-$arm.log" 2>&1
  echo "leg $m ctx$ctx $tag $arm rc=$? free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
}
for m in $MODELS; do
  for ctx in 512 2048; do
    leg "$m" "$ctx" warm N
    for r in $(seq "${PF_ROUNDS:-3}"); do
      n=${#ARMS[@]}
      for ((i = 0; i < n; i++)); do
        leg "$m" "$ctx" "r$r" "${ARMS[$(((i + r - 1) % n))]}"
      done
    done
  done
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
