#!/usr/bin/env bash
# Engagement check on a RELEASE wheel: total Vulkan compute dispatches and emitted
# barriers for a short decode, per arm. A fold that did not engage leaves the
# dispatch total unchanged. Each arm's ids_sha256_16 must match.
#
# Required environment: VENV, MODEL, BENCH (see abba12.sh), COUNTED (bench_counted.py
# next to this script).
# Usage: engage_counts.sh "<label>" [ENV=VALUE ...] ; repeat per arm, e.g.
#   engage_counts.sh base MLX_OMARCHY_NORM_PROLOGUE=0
#   engage_counts.sh mlp  MLX_OMARCHY_NORM_PROLOGUE_CONS_MASK=0x4 MLX_OMARCHY_NORM_PROLOGUE_GRID=40
set -u
: "${VENV:?}" "${MODEL:?}" "${BENCH:?}" "${COUNTED:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
LOCK="${LOCK:-/tmp/b60-gpu.lock}"
PROMPT="The quick brown fox jumps over the lazy dog. Machine learning systems rely on fast decode paths; every millisecond counts when serving tokens to users around the world."
label="$1"; shift
(
  flock -x 9
  echo "== $label =="
  env "$@" "$VENV/bin/python" "$COUNTED" "$BENCH" --model "$MODEL" --raw-prompt \
    --prompt "$PROMPT" --tokens 24 --warmup-tokens 8 --seed 0 2>&1 \
    | grep -E '^\{"decode|COUNTERS|rror|Traceback' \
    | sed -E 's/"ids_first.*"ids_sha256_16"/ ids/; s/, "mtp.*//'
) 9>>"$LOCK"
