#!/usr/bin/env bash
# Parity + ABBA timing driver for the tiled GDN decode shader. Place
# stock.comp / new.comp (the shader source before and after the change) and
# gdn_decode_bench.c in the current directory, then run this script on a
# quiet Apple-M Linux host with glslc, spirv-val and cc -lvulkan.
set -euo pipefail
W="$(mktemp -d "${TMPDIR:-/tmp}/gdn-dec-bench.XXXXXX")"
echo "workdir: $W"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json
echo "kernel: $(uname -r)"
echo "mesa: $(pacman -Q vulkan-aurora 2>/dev/null || true)"
echo "battery-temp: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo n/a)"
sha256sum stock.comp new.comp gdn_decode_bench.c
for v in bf16 statebf16 gqa composed; do
  case $v in
    bf16)      D="-DQKV_BF16=1";;
    statebf16) D="-DQKV_BF16=1 -DSTATE_BF16=1";;
    gqa)       D="-DQKV_BF16=1 -DGDN_NATIVE_GQA_INDEX=1";;
    composed)  D="-DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1";;
  esac
  glslc -O --target-env=vulkan1.3 $D stock.comp -o "$W/stock-$v.spv"
  glslc -O --target-env=vulkan1.3 $D new.comp -o "$W/new-$v.spv"
  spirv-val --target-env vulkan1.3 "$W/stock-$v.spv"
  spirv-val --target-env vulkan1.3 "$W/new-$v.spv"
done
echo "== spv sha256 =="
sha256sum "$W"/stock-*.spv "$W"/new-*.spv
cmp -s "$W/stock-composed.spv" "$W/new-composed.spv" && echo "COMPOSED BYTE-IDENTICAL"
cc -O2 gdn_decode_bench.c -lvulkan -o "$W/bench"
echo "== driver-compiled stats (shaderdb) =="
MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb "$W/bench" 16 16 8 "$W/stock-bf16.spv" "$W/new-bf16.spv" 2>&1 | grep -Ei "CS shader|instr|gpr|mismatch|identical|device" || true
echo "== parity + timing: bf16 build (AB/BA arg order, 6 blocks) =="
for fl in 8 0; do
  for hd in 16 64; do
    echo "-- heads=$hd model_hv=16 flags=$fl"
    for i in 1 2 3 4 5 6; do
      "$W/bench" $hd 16 $fl "$W/stock-bf16.spv" "$W/new-bf16.spv" | tail -3
      "$W/bench" $hd 16 $fl "$W/new-bf16.spv" "$W/stock-bf16.spv" | tail -3
    done
  done
done
echo "== statebf16: heads=16 flags=8 =="
GDN_STATE16=1 "$W/bench" 16 16 8 "$W/stock-statebf16.spv" "$W/new-statebf16.spv"
echo "== gqa: heads=64 model_hv=16 flags=8 =="
"$W/bench" 64 16 8 "$W/stock-gqa.spv" "$W/new-gqa.spv"
echo "== composed+raw: heads=16 flags=520 (raw | f32 A_log) =="
"$W/bench" 16 16 520 "$W/stock-composed.spv" "$W/new-composed.spv"
echo "battery-temp-after: $(cat /sys/class/power_supply/macsmc-battery/temp 2>/dev/null || echo n/a)"
echo "DONE"
