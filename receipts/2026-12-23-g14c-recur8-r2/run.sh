#!/usr/bin/env bash
# Recur8, Recur8Staged and Recur8R2 GDN prefill on the M2 Max. Run while holding the GPU lock.
#   PY=<python with a release wheel>     run.sh abba  MODEL...      speed; needs a quiet host
#   PY=<python with a diagnostics wheel> run.sh exact OUT MODEL...  bit-exactness and kernel route
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${PY:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1

mode=$1; shift
echo "start $(date -u +%FT%TZ) $(uname -r) load $(cut -d' ' -f1-3 /proc/loadavg)"
rc=0
case $mode in
  exact) "$PY" "$here/bit_exact.py" "$@" || rc=$? ;;
  abba) for model in "$@"; do
          timeout 420 "$PY" "$here/prefill_abba.py" "$model" --tokens 512 2048 --rounds 6 || rc=$?
        done ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) rc=$rc"
exit $rc
