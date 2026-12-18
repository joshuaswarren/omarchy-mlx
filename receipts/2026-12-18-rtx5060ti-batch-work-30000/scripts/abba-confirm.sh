#!/bin/bash
# Confirmatory RTX 5060 Ti dense-decode batch-work A/B, one binary (diag.4914025), four models, ctx 512 and 2048.
# Arm A = shipped row (no env); arm B = MLX_OMARCHY_BATCH_WORK=30000 (scheduling only).
# Part 1: per-step full-logprob bit parity A vs B. Part 2: per cell one discarded warm leg then 12 interleaved legs A B B A B A A B A B B A.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheel, venv and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS=${MODELS:?set MODELS to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/abba3
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
WHL=$W/mlx_omarchy-0.32.4.dev202612160710+diag.4914025-cp314-cp314-linux_aarch64.whl
PY=$W/venv/bin/python
BD=$REPO/scripts/bench_decode.py
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS="Qwen3-4B-4bit Qwen3.8-9B-mlx-4Bit Qwen3.5-2B-MLX-4bit qwen35-0.8b-4bit"
rawflag() { case "$1" in Qwen3.8-9B-mlx-4Bit|qwen35-0.8b-4bit) echo "--raw-prompt" ;; esac; }
armenv() { case "$1" in A) echo "X=1" ;; B) echo "MLX_OMARCHY_BATCH_WORK=30000" ;; esac; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
for m in $MODELS; do
  for ctx in 512 2048; do
    for arm in A B; do
      # shellcheck disable=SC2046
      flock "$GPU_LOCK" env $(armenv $arm) "$PY" "$W/parity.py" --model "$MODELS/$m" \
        --prompt-file "$PROMPTS/prompt-ctx$ctx.txt" --tokens 128 $(rawflag "$m") --out "$OUT/parity-$m-ctx$ctx-$arm.json" \
        > "$OUT/parity-$m-ctx$ctx-$arm.log" 2>&1
      echo "parity $m ctx$ctx $arm rc=$?"
    done
  done
done
for m in $MODELS; do
  for ctx in 512 2048; do
    P=$(cat "$PROMPTS/prompt-ctx$ctx.txt")
    n=0
    for arm in A A B B A B A A B A B B A; do
      n=$((n+1))
      tag=$([ $n -eq 1 ] && echo warm || echo $((n-1)))
      # shellcheck disable=SC2046
      flock "$GPU_LOCK" env $(armenv $arm) MLX_OMARCHY_UCLAMP_MIN=1024 "$PY" "$BD" --model "$MODELS/$m" --prompt "$P" \
        --tokens 128 $(rawflag "$m") --wheel "$WHL" > "$OUT/abba-$m-ctx$ctx-leg$tag-$arm.log" 2>&1
      echo "abba $m ctx$ctx leg$tag $arm rc=$? free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
    done
  done
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
