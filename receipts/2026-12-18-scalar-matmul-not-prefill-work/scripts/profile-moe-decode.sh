#!/bin/bash
# Arc Pro B60 dispatch profile of one MoE model (DeepSeek-Coder-V2-Lite 4-bit), ctx 512, 32 tokens, MLX_OMARCHY_GPU_PROFILE trace with
# decode markers, diagnostics-wheel venv. One process, flock around it. No source change, no env sweep.
set -u
H=${HOME}
W=${WORKDIR:?set WORKDIR to a working directory holding the wheels, venvs and parity.py}
REPO=${REPO:?set REPO to an omarchy-mlx checkout}
GPU_LOCK=${GPU_LOCK:?set GPU_LOCK to the lock file every run on this card takes}
MODELS_DIR=${MODELS_DIR:?set MODELS_DIR to the model directory}
PROMPTS=${PROMPTS:?set PROMPTS to the directory holding prompt-ctx512.txt and prompt-ctx2048.txt}
OUT=$W/${PF_OUT:?set PF_OUT}
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
ICD=/usr/share/vulkan/icd.d/intel_icd.json
export VK_ICD_FILENAMES=$ICD MLX_OMARCHY_FOREIGN_ICD=$ICD
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
P=$(cat "$PROMPTS/prompt-ctx512.txt")
flock "$GPU_LOCK" env MLX_OMARCHY_GPU_PROFILE="$OUT/prof-ctx512.ndjson" \
  "$W/venv/bin/python" "$REPO/scripts/profile_generate.py" \
  --model "$H/models/dsv2lite-4bit" --prompt "$P" --max-tokens 32 --markers "$OUT/markers-ctx512.jsonl" \
  > "$OUT/run-ctx512.log" 2>&1
echo "ctx512 rc=$? $(date -u +%FT%TZ) free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
echo "end $(date -u +%FT%TZ)"
