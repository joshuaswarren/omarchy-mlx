#!/usr/bin/env bash
# Recur8 (A) vs Recur8R2 (B) GDN prefill on the M2 Max. Run while holding the GPU lock.
#   DIAG=<python with a diagnostics wheel> REL=<python with a release wheel> OUT=<dir> run.sh MODEL...
# The first MODEL is also profiled, one process per arm, to prove which kernel each arm runs.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${DIAG:?}" "${REL:?}" "${OUT:?}"
mkdir -p "$OUT"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1

echo "start $(date -u +%FT%TZ) $(uname -r) load $(cut -d' ' -f1-3 /proc/loadavg)"
rc=0
for arm in A B; do
  rm -f "$OUT/profile-$arm.jsonl"   # the profiler appends
  MLX_OMARCHY_GPU_PROFILE=$OUT/profile-$arm.jsonl MLX_OMARCHY_GPU_PROFILE_LABEL=$arm \
    timeout 240 "$DIAG" "$here/prefill_abba.py" "$1" --tokens 2048 --arm "$arm" || rc=1
  echo "profile $arm: $(grep -o 'GatedDeltaPrefill[A-Za-z0-9]*' "$OUT/profile-$arm.jsonl" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
done
for model in "$@"; do
  timeout 420 "$REL" "$here/prefill_abba.py" "$model" --tokens 512 2048 --pairs 6 || rc=1
done
echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) rc=$rc"
exit $rc
