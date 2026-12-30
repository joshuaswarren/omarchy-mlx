#!/usr/bin/env bash
set -euo pipefail
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json
unset BF PRE QB_GRID_DIV
cc -Wall -O2 bench.c -lvulkan -o bench
flags=(-O --target-env=vulkan1.3)
q2=(-DUSE_SUBGROUP=1 -DQMM_VEC_Q2_WORD=1)
glslc "${flags[@]}" "${q2[@]}" qmm_vec.comp -o base.spv
glslc "${flags[@]}" "${q2[@]}" candidate.comp -o control.spv
cmp base.spv control.spv
glslc "${flags[@]}" -DSOURCE_FP16=1 cast.comp -o castF16.spv
glslc "${flags[@]}" -DSOURCE_BF16=1 cast.comp -o castBF16.spv
for d in F16 BF16; do
  glslc "${flags[@]}" "${q2[@]}" "-DQMM_CONST_$d=1" candidate.comp -o "mixed$d.spv"
  if cmp -s base.spv "mixed$d.spv"; then exit 1; fi
done
for shader in base mixedF16 mixedBF16 castF16 castBF16; do
  spirv-val --target-env vulkan1.3 "$shader.spv"
done
sha256sum bench.c qmm_vec.comp candidate.comp cast.comp base.spv mixed*.spv cast*.spv
cat /sys/class/thermal/thermal_zone0/temp
for d in F16 BF16; do
  if [[ $d == BF16 ]]; then export BF=1; fi
  for pair in 9:64 4099:512 513:1088 8192:8192; do
    echo "tail $d $pair"
    ./bench 1 "${pair%:*}" "${pair#*:}" base.spv 1 8 "mixed$d.spv" 1 8
  done
  for mode in casts prewidened; do
    unset PRE
    if [[ $mode == prewidened ]]; then export PRE=1; fi
    for n in 4096 12288 32768; do
      echo "abba $d $mode $n"
      for pass in 0 1 2; do
        echo "pass $pass"
        ./bench 1 "$n" 4096 base.spv 1 8 "mixed$d.spv" 1 8 "mixed$d.spv" 1 8 base.spv 1 8
      done
    done
  done
done
cat /sys/class/thermal/thermal_zone0/temp
unset BF PRE
echo reopen
./bench 1 4096 4096 base.spv 1 8 mixedF16.spv 1 8
