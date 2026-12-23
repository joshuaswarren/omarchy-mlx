#!/usr/bin/env bash
# As run. ll2 = lane split, chunk2 = chunked ArgMax with plain loads (not
# shipped). Copy the shaders next to it first: logsumexp_lanes.comp as
# logsumexp_lanes2.comp, the stock kernels and their SPIR-V as in arms.sh.
# usage: time.sh ICD_JSON TAG
set -euo pipefail
exec 2>&1
cd "$(dirname "$0")"
. ./arms.sh
export VK_ICD_FILENAMES=$1
tag=$2
b() { glslc -O --target-env=vulkan1.3 "${@:3}" "$2" -o "$1"; spirv-val --target-env vulkan1.3 "$1"; }
for d in bf16 f16 f32; do
  case $d in bf16) D=-DUSE_BF16=1 ;; f16) D=-DUSE_FP16=1 ;; f32) D=-DUSE_F32=1 ;; esac
  b arg2_chunk_$d.spv arg_chunk2.comp $D
  for L in 2 4 8; do for P in MAX SUM; do
    b ll2_${P}_L${L}_$d.spv logsumexp_lanes2.comp $D -DLSE_LANES_$P=1 -DLANES_PER_SUBGROUP=${L}u
  done; done
done
sha256sum logsumexp_lanes2.comp arg_chunk2.comp
ll2() { local g=$((64 / $2)); echo "lse:$1=c@ll2_MAX_L$2_$3.spv@$g,c@ll2_SUM_L$2_$3.spv@$g,m@ll_merge_$3.spv@1"; }
cand() { echo "$(lse_base $1) $(ll2 ll2_L2 2 $1) $(ll2 ll2_L4 4 $1) $(ll2 ll2_L8 8 $1) arg:base=s@arg_base_$1.spv@1 arg:chunk2=c@arg2_chunk_$1.spv@$2,m@arg_comb.spv@1"; }
echo "utc: $(date -u +%FT%TZ) kernel: $(uname -r) boot: $(cat /proc/sys/kernel/random/boot_id)"
echo "load: $(cat /proc/loadavg) temp: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo not-captured)"
echo "== compiler stats (bf16)"
for s in ll2_MAX_L2 ll2_SUM_L2 ll2_SUM_L4 arg2_chunk; do
  echo "-- $s $(TB_SEEDS=0 MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb timeout 60 ./tail_bench bf16 8192 1 0 "lse:x=c@${s}_bf16.spv@1" 2>&1 | grep -i instr | head -1 | cut -c1-150)"
done
t() {
  echo "== $1 V=$2"
  # shellcheck disable=SC2046
  TB_SEEDS=1 TB_REPS=20 TB_JSON="timing-$tag-$1.json" timeout 120 ./tail_bench bf16 "$2" 1 "$3" \
    $(cand bf16 $((($2 + 4095) / 4096))) "$(lse_chunk bf16 $((($2 + 4095) / 4096)))" "arg:chunk=c@arg_chunk_bf16.spv@$((($2 + 4095) / 4096)),m@arg_comb.spv@1" > t.log || true
  grep -E '^(BITS.*mismatches [1-9]|TIME)' t.log
}
t v248320-run1 248320 40
t v248320-run2 248320 40
for V in 8192 16384 32000 65536 128256 151936; do t v$V $V 20; done
echo "== bits"
fail=0
for d in bf16 f16 f32; do for V in 8192 8193 32000 151936 248320; do for R in 1 3; do
  # shellcheck disable=SC2046
  TB_SEEDS=6 timeout 200 ./tail_bench $d $V $R 0 $(cand $d $(((V + 4095) / 4096))) > bits2.log || fail=1
  grep '^BITS' bits2.log >> bits2-all.log
  grep '^  diff' bits2.log || true
done; done; done
echo "load-after: $(cat /proc/loadavg) temp-after: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo not-captured)"
echo "TIMING-COMPLETE bits-fail=$fail utc: $(date -u +%FT%TZ)"
exit $fail
