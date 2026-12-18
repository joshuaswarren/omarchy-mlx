#!/bin/bash
# Per-step full float32 logprob parity between the base wheel (arm N) and the prefill-3000 wheel (arm A3), no env override.
# Per model and ctx: one parity.py run per arm in that arm's own venv; the comparison is done afterwards on the .json files.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheels, venvs and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS_DIR=${MODELS_DIR:?set MODELS_DIR to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/${PF_OUT:?set PF_OUT}
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
MODELS="Qwen3-4B-4bit Qwen3.8-9B-mlx-4Bit Qwen3.5-2B-MLX-4bit qwen35-0.8b-4bit"
declare -A TAGOF=([N]=base [A3]=p3000)
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
for m in $MODELS; do
  raw=""
  case "$m" in Qwen3.8-9B-mlx-4Bit|qwen35-0.8b-4bit) raw="--raw-prompt" ;; esac
  for ctx in 512 2048; do
    for arm in N A3; do
      flock "$GPU_LOCK" env MLX_OMARCHY_UCLAMP_MIN=1024 "$W/venv-${TAGOF[$arm]}/bin/python" "$W/parity.py" --model "$MODELS_DIR/$m" \
        --prompt-file "$PROMPTS/prompt-ctx$ctx.txt" --tokens 128 $raw --out "$OUT/parity-$m-ctx$ctx-$arm.json" \
        > "$OUT/parity-$m-ctx$ctx-$arm.log" 2>&1
      echo "parity $m ctx$ctx $arm rc=$? free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
    done
  done
done
echo "end $(date -u +%FT%TZ)"
