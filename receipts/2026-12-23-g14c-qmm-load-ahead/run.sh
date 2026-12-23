#!/usr/bin/env bash
# Load-ahead prefill tiles on the M2 Max. Run while holding the GPU lock.
#   TESTS=<omarchy_matmul_family_tests>  run.sh test             selection and bit-equality doctests
#   PY=<python with this branch's build> run.sh abba MODEL...    whole-prompt speed; needs a quiet host
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1
mode=$1; shift
echo "start $(date -u +%FT%TZ) $(uname -r) load $(cut -d' ' -f1-3 /proc/loadavg)"
rc=0
case $mode in
  test) "${TESTS:?}" -tc='*load-ahead*,*QmmPrefillCoopmat*,*coopmat*' || rc=$? ;;
  abba) for model in "$@"; do
          timeout 420 "${PY:?}" "$here/prefill_abba.py" "$model" --tokens 137 512 2048 --rounds 6 || rc=$?
        done ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) rc=$rc"
exit $rc
