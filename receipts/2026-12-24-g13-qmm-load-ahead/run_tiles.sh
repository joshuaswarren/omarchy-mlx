#!/usr/bin/env bash
# Load-ahead prefill tiles on the M1 family. Run while holding the GPU lock.
#   DEVICE="Apple M1 (G13G" bash run_tiles.sh        base M1: 128-row, N1 and SwiGLU tiles
#   DEVICE="Apple M1 Max"  T64=1 bash run_tiles.sh   M1 Max: also the 64-row K64 tile
#   CONFIRM_T128=1 ROUNDS=24 ... bash run_tiles.sh   the 128-row tile again, longer
# Exit 0 only if every compared output is bit-identical and every broken control is caught.
set -uo pipefail
cd "$(dirname "$0")"
exec 2>&1
# The driver must match the kernel's GPU module.
drv=aurora; [ -e /usr/share/vulkan/icd.d/aurora_icd.aarch64.json ] || drv=asahi
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/${drv}_icd.aarch64.json
DEVICE=${DEVICE:?device name substring}
ROUNDS=${ROUNDS:-8}
echo "start $(date -u +%FT%TZ) $(uname -r) $drv driver $(sha256sum /usr/lib/libvulkan_$drv.so | cut -c1-16) load $(cut -d' ' -f1-3 /proc/loadavg)"
sha256sum tile_bench qmm_coopmat.comp | cut -c1-16,65-
rc=0
# plain KIND GM ROWS M N K: shipped, shipped again (noise floor), load-ahead twin
plain() {
  timeout 120 ./tile_bench "$4" "$5" "$6" "$ROUNDS" "$DEVICE" \
    "spv/$1.spv:$3:32:$2" "spv/$1.spv:$3:32:$2" "spv/$1_ahead.spv:$3:32:$2" || { echo "FAIL rc=$?"; rc=1; }
}
# swiglu fm|fms M N K: shipped, shipped again, v1, v2, v3
swiglu() {
  timeout 120 ./tile_bench "$2" "$3" "$4" "$ROUNDS" "$DEVICE" "spv/sw_$1.spv:128:32:4" "spv/sw_$1.spv:128:32:4" \
    "spv/sw_$1_v1.spv:128:32:4" "spv/sw_$1_v2.spv:128:32:4" "spv/sw_$1_v3.spv:128:32:4" || { echo "FAIL rc=$?"; rc=1; }
}
if [ -n "${CONFIRM_T128:-}" ]; then
  # 128-row tile only, more rounds: the first run was disturbed in pass 2 at 512 and 511 rows.
  for pass in 1 2; do
    echo "== pass $pass"
    for m in 2048 512; do plain t128_fm 4 128 $m 4096 2560; done
    for m in 2047 511; do plain t128_fms 4 128 $m 4096 2560; done
  done
  echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) rc=$rc"
  exit $rc
fi
echo "== pilot"
ROUNDS=1 plain n1_fm 1 128 128 256 1024
ROUNDS=1 swiglu fm 128 256 1024
[ $rc = 0 ] || { echo "pilot failed, stopping"; exit 1; }
for pass in 1 2; do
  echo "== pass $pass"
  for m in 2048 512; do
    plain t128_fm 4 128 $m 4096 2560
    plain n1_fm 1 128 $m 2560 9728
    swiglu fm $m 9728 2560
  done
  for m in 2047 511; do
    plain t128_fms 4 128 $m 4096 2560
    plain n1_fms 1 128 $m 2560 9728
    swiglu fms $m 9728 2560
  done
  # Qwen3.5/3.8-9B shapes
  plain t128_fm 4 128 1024 4096 4096
  plain n1_fms 1 128 1023 4096 12288
  swiglu fms 1023 12288 4096
  if [ -n "${T64:-}" ]; then
    for m in 512 192; do plain t64_fm 4 64 $m 4096 2560; done
    for m in 511 127; do plain t64_fms 4 64 $m 4096 2560; done
  fi
done
echo "== controls: each must report MISMATCH"
for spec in "n1_fm 1" "n1_fms 1" "sw_fm 4" "sw_fms 4"; do
  set -- $spec
  m=256; [[ $1 == *fms ]] && m=200
  out=$(timeout 60 ./tile_bench $m 256 1024 1 "$DEVICE" "spv/$1.spv:128:32:$2" "spv/$1_broken.spv:128:32:$2")
  echo "$out" | tail -1
  grep -q MISMATCH <<<"$out" || { echo "FAIL control $1 not caught"; rc=1; }
done
echo "end $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg) rc=$rc"
exit $rc
