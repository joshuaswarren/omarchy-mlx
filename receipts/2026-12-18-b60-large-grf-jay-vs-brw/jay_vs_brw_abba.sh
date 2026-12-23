#!/usr/bin/env bash
# Strict ABBA, Jay (A, default compiler) vs brw (B, INTEL_DEBUG=no-jay), Qwen3-4B prefill, B60.
# Each arm has its own on-disk Mesa shader cache: the first run showed a shared cache lets one arm
# load the other arm's binaries (bimodal A legs), so the arms must not share a cache directory.
# Layout: 1 warmup per arm, then B A A B x3 per N.
set -u
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1
VENV=${VENV:-/path/to/venv}
MODEL=${MODEL:-$HOME/models/Qwen3-4B-4bit}
BENCH=${BENCH:-/path/to/prefill_bench.py}
GUARD_DIR=${GUARD_DIR:-/path/to/bench-scripts}
LOG=${LOG:-./jay-brw-abba.log}
CACHE_A=${CACHE_A:-/tmp/mesa-cache-jay}
CACHE_B=${CACHE_B:-/tmp/mesa-cache-brw}
NS=${NS:-"2048"}
: > "$LOG"
run_leg() {  # $1 = arm, $2 = N
  (
    flock -x 9
    cd "$GUARD_DIR" || exit 1
    if [ "$1" = B ]; then
      env MESA_SHADER_CACHE_DIR="$CACHE_B" INTEL_DEBUG=no-jay "$VENV/bin/python" "$BENCH" --model "$MODEL" --n "$2" --step 0 2>&1 | grep '^{"n"'
    else
      env MESA_SHADER_CACHE_DIR="$CACHE_A" "$VENV/bin/python" "$BENCH" --model "$MODEL" --n "$2" --step 0 2>&1 | grep '^{"n"'
    fi
  ) 9>>/tmp/b60-gpu.lock
}
for n in $NS; do
  printf 'N=%s warm A %s\n' "$n" "$(run_leg A "$n")" >> "$LOG"
  printf 'N=%s warm B %s\n' "$n" "$(run_leg B "$n")" >> "$LOG"
  i=0
  for arm in B A A B B A A B B A A B; do
    i=$((i+1))
    printf 'N=%s leg%d %s %s\n' "$n" "$i" "$arm" "$(run_leg "$arm" "$n")" >> "$LOG"
  done
done
echo done > "${LOG%.log}.flag"
