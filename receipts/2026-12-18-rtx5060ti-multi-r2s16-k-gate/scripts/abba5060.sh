#!/bin/bash
# Environment (all required, no defaults): WORK run directory holding venv/ and the wheel; PROMPTS dir with prompt-ctx512.txt and
# prompt-ctx2048.txt (receipt prompts/); MODELS dir holding the three model dirs; REPO checkout holding scripts/bench_decode.py and
# scripts/profile_generate.py; GPU_LOCK path of the lock file that serializes GPU runs.
# Isolated MLX_OMARCHY_MULTI_R2S16 A/B on the RTX 5060 Ti, one binary (diag.4914025), three models, ctx 512 and 2048.
# Arm A = shipped default (R2S16 admitted for this card); arm C = MLX_OMARCHY_MULTI_R2S16=0 (generic R2S8W2 3w tile).
# Part 1: per-step full-logprob bit parity A vs C. Part 2: per cell one discarded warm leg then 12 interleaved legs A C C A C A A C A C C A.
set -u
H=$HOME
W=${WORK:?set WORK to the run directory}
OUT=$W/abba1
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
WHL=$W/mlx_omarchy-0.32.4.dev202612160710+diag.4914025-cp314-cp314-linux_aarch64.whl
PY=$W/venv/bin/python
BD=$REPO/scripts/bench_decode.py
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS="Qwen3-4B-4bit Qwen3.8-9B-mlx-4Bit Qwen3.5-2B-MLX-4bit"
armenv() { case "$1" in A) echo "X=1" ;; C) echo "MLX_OMARCHY_MULTI_R2S16=0" ;; esac; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
for m in $MODELS; do
  for ctx in 512 2048; do
    for arm in A C; do
      # shellcheck disable=SC2046
      flock "$GPU_LOCK" env $(armenv $arm) "$PY" "$W/parity.py" --model "$MODELS/$m" \
        --prompt-file "$PROMPTS/prompt-ctx$ctx.txt" --tokens 128 --out "$OUT/parity-$m-ctx$ctx-$arm.json" \
        > "$OUT/parity-$m-ctx$ctx-$arm.log" 2>&1
      echo "parity $m ctx$ctx $arm rc=$?"
    done
  done
done
for m in $MODELS; do
  for ctx in 512 2048; do
    P=$(cat "$PROMPTS/prompt-ctx$ctx.txt")
    n=0
    for arm in A A C C A C A A C A C C A; do
      n=$((n+1))
      tag=$([ $n -eq 1 ] && echo warm || echo $((n-1)))
      # shellcheck disable=SC2046
      flock "$GPU_LOCK" env $(armenv $arm) MLX_OMARCHY_UCLAMP_MIN=1024 "$PY" "$BD" --model "$MODELS/$m" --prompt "$P" \
        --tokens 128 --wheel "$WHL" > "$OUT/abba-$m-ctx$ctx-leg$tag-$arm.log" 2>&1
      echo "abba $m ctx$ctx leg$tag $arm rc=$? free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
    done
  done
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
