#!/usr/bin/env bash
# Prefill chunk-size ladder on the Arc Pro B60: one process per (rep, N, step).
# usage: ladder.sh "<N list>" "<step list>" <reps>
# Required environment: VENV, MODEL, BENCH (prefill_bench.py), GUARD_DIR (holds defer_tokens_guard.py)
# Optional: LOG (default ./pf-ladder.log), LOCK (default /tmp/b60-gpu.lock);
#   MLX_OMARCHY_PREFILL_ALIGN=0 turns the tail alignment off for the "unaligned" ladder.
set -u
: "${VENV:?}" "${MODEL:?}" "${BENCH:?}" "${GUARD_DIR:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1
LOG="${LOG:-./pf-ladder.log}"
LOCK="${LOCK:-/tmp/b60-gpu.lock}"
for rep in $(seq 1 "$3"); do
  for n in $1; do
    for step in $2; do
      (
        flock -x 9
        cd "$GUARD_DIR" || exit 1
        out=$("$VENV/bin/python" "$BENCH" --model "$MODEL" --n "$n" --step "$step" 2>&1 | grep '^{"n"')
        echo "rep$rep $out" >> "$LOG"
      ) 9>>"$LOCK"
    done
  done
done
