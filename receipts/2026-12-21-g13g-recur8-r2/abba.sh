#!/usr/bin/env bash
set -euo pipefail
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json
unset GDN_SG GDN_CAP_DIR
cc -O2 bench.c -lvulkan -o bench
for k in r8 r2; do
  glslc -O --target-env=vulkan1.3 "$k.comp" -o "$k.spv"
  spirv-val --target-env vulkan1.3 "$k.spv"
done
sha256sum bench.c r8.comp r2.comp r8.spv r2.spv
if cmp -s r8.spv r2.spv; then exit 1; fi
cat /sys/class/thermal/thermal_zone0/temp
for i in 0 1 2 3 4 5 6; do
  for t in 128 512 2048; do
    echo "block=$i T=$t"
    GDN_C=$t ./bench "$t" 32 4 r8.spv r2.spv r2.spv r8.spv
  done
done
cat /sys/class/thermal/thermal_zone0/temp
for h in 16 32 48; do
  for f in 0 4 16 20; do
    for t in 128 137 512; do
      echo "parity H=$h T=$t flags=$f"
      GDN_C=$t ./bench "$t" "$h" "$f" r8.spv r2.spv
    done
  done
done
