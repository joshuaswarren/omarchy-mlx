#!/bin/bash
# Environment (all required, no defaults): WORK run directory holding venv/ and the wheel; PROMPTS dir with prompt-ctx512.txt and
# prompt-ctx2048.txt (receipt prompts/); MODELS dir holding the three model dirs; REPO checkout holding scripts/bench_decode.py and
# scripts/profile_generate.py; GPU_LOCK path of the lock file that serializes GPU runs.
# RTX 5060 Ti QKV decode-kernel variant sweep on one binary (diag.4914025), Qwen3-4B-4bit, 128 tokens, greedy.
# Arms (env only, same binary): A default; B Q4_UPFRONT=1 + MULTI_3M=1 + MULTI_R2S16=0; C MULTI_R2S16=0.
# bench_decode legs: ctx 512 and 2048, order A B C C B A (interleaved). Then three profiled ctx512 legs (A B C) for per-kernel names.
set -u
H=$HOME
W=${WORK:?set WORK to the run directory}
OUT=$W/sweep1
mkdir "$OUT" || { echo "$OUT exists"; exit 2; }
WHL=$W/mlx_omarchy-0.32.4.dev202612160710+diag.4914025-cp314-cp314-linux_aarch64.whl
PY=$W/venv/bin/python
MODEL=$MODELS/Qwen3-4B-4bit
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1
armenv() {
  case "$1" in
    A) echo "X=1" ;;
    B) echo "MLX_OMARCHY_Q4_UPFRONT=1 MLX_OMARCHY_MULTI_3M=1 MLX_OMARCHY_MULTI_R2S16=0" ;;
    C) echo "MLX_OMARCHY_MULTI_R2S16=0" ;;
  esac
}
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,power.draw,memory.used --format=csv,noheader -lms 1000 > "$OUT/smi.csv" &
SMI=$!
echo "start $(date -u +%FT%TZ) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
n=0
for ctx in 512 2048; do
  P=$(cat "$PROMPTS/prompt-ctx$ctx.txt")
  for arm in A B C C B A; do
    n=$((n+1))
    # shellcheck disable=SC2046
    flock "$GPU_LOCK" env $(armenv $arm) MLX_OMARCHY_UCLAMP_MIN=1024 "$PY" "$REPO/scripts/bench_decode.py" \
      --model "$MODEL" --prompt "$P" --tokens 128 --wheel "$WHL" > "$OUT/leg$n-ctx$ctx-$arm.log" 2>&1
    echo "leg$n ctx$ctx $arm rc=$? $(grep -a -o 'decode [0-9.]* tok/s over [0-9]* tokens' "$OUT/leg$n-ctx$ctx-$arm.log" | head -1) $(grep -a -o 'generated_ids sha256:[0-9a-f]\{12\}' "$OUT/leg$n-ctx$ctx-$arm.log" | head -1) free=$(df -BG --output=avail /home | tail -1 | tr -d ' ')"
  done
done
P=$(cat "$PROMPTS/prompt-ctx512.txt")
for arm in A B C; do
  flock "$GPU_LOCK" env $(armenv $arm) MLX_OMARCHY_GPU_PROFILE="$OUT/prof-$arm.ndjson" "$PY" "$REPO/scripts/profile_generate.py" \
    --model "$MODEL" --prompt "$P" --max-tokens 128 --markers "$OUT/markers-$arm.jsonl" > "$OUT/run-prof-$arm.log" 2>&1
  echo "prof $arm rc=$?"
done
kill "$SMI" 2>/dev/null
echo "end $(date -u +%FT%TZ)"
