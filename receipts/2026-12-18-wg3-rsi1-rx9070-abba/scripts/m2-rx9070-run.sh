#!/bin/bash
# wG3: RX 9070 (gfx1201) matched benchmark + profiling capture on <lab-host>
set -euo pipefail
OUT="${RX9070_SCRATCH:-$HOME/scratch/wG3-rx9070}"
mkdir -p "$OUT/prof" "$OUT/logs"
cd "${OMARCHY_MLX_SRC:-$HOME/src/omarchy-mlx}" || { echo "missing omarchy-mlx checkout" >&2; exit 1; }

export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/radeon_icd.json
export MLX_OMARCHY_ALLOW_NON_APPLE=1
export MLX_DISABLE_COMPILE=1

MODEL=~/models/Qwen3.8-9B-mlx-4Bit
PROMPT="Describe the history of the violin in two sentences."
TOKENS=96
WARMUP=16
PY=~/venvs/rx9070-main/bin/python

echo "== gpu state before =="
cat /sys/class/drm/card0/device/gpu_busy_percent
cat /sys/class/drm/card0/device/pp_dpm_sclk
cat /sys/class/drm/card0/device/mem_info_vram_used
uptime

echo "== device =="
"$PY" -c "import mlx.core as mx; print(mx.device_info())" 2>&1 | tail -5

echo "== profiled leg (coreglass input: radv.log + gpu.ndjson) =="
RADV_DEBUG=shaderstats \
MLX_OMARCHY_GPU_PROFILE="$OUT/prof/gpu.ndjson" \
MLX_OMARCHY_GPU_PROFILE_LABEL=wG3-base \
MLX_OMARCHY_GPU_PROFILE_DISPATCH=0 \
  "$PY" bench_decode.py --model "$MODEL" --tokens "$TOKENS" \
    --warmup-tokens "$WARMUP" --prompt "$PROMPT" --raw-prompt > "$OUT/logs/prof.log" 2> "$OUT/prof/radv.log"
echo "prof exit=$?"
tail -5 "$OUT/logs/prof.log"
ls -l "$OUT/prof"

run_leg() {
  "$PY" bench_decode.py --model "$MODEL" --tokens "$TOKENS" \
      --warmup-tokens "$WARMUP" --prompt "$PROMPT" --raw-prompt > "$2" 2>&1
  echo "leg $1 exit=$? :: $(grep -E '^decode ' "$2" | tail -1) :: $(grep -E 'generated_ids' "$2" | tail -1)"
}

echo "== matched BABA (process-per-leg): base vs MLX_OMARCHY_QMM_FAST_ONLY=1 =="
for leg in b1 a1 b2 a2 b3 a3 b4 a4; do
  case $leg in
    a*) export MLX_OMARCHY_QMM_FAST_ONLY=1 ;;
    *) unset MLX_OMARCHY_QMM_FAST_ONLY ;;
  esac
  run_leg "$leg" "$OUT/logs/$leg.log"
done

echo "== gpu state after =="
cat /sys/class/drm/card0/device/gpu_busy_percent
cat /sys/class/drm/card0/device/pp_dpm_sclk
uptime

echo "== summary =="
for f in "$OUT"/logs/b1.log "$OUT"/logs/a1.log "$OUT"/logs/b2.log "$OUT"/logs/a2.log "$OUT"/logs/b3.log "$OUT"/logs/a3.log "$OUT"/logs/b4.log "$OUT"/logs/a4.log; do
  [ -f "$f" ] || continue
  tps=$(grep -E '^decode ' "$f" | tail -1 | awk '{print $2}')
  dig=$(grep -E 'generated_ids' "$f" | tail -1 | sed 's/.*sha256:\([^ ]*\).*/\1/')
  dev=$(grep -o '"device": "[^"]*"' "$f" | tail -1)
  echo "$(basename "$f" .log) tps=$tps digest=$dig $dev"
done
echo "ABBA-DONE"
