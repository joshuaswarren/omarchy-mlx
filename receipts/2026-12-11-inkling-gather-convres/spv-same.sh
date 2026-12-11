#!/usr/bin/env bash
# The SPIR-V of every gather_qmm_nvfp4_lanes.comp variant that main builds, from main (BASE) and from the working tree
# of the checkout T (default: the current directory), with both compilers of the omarchy_shader build rule (glslc -O
# and glslangValidator -V -Os, Vulkan 1.3). Prints one line per variant and compiler with both hashes and "same" or
# "DIFFERENT". Exit 1 when a pair differs or a compile fails.
set -uo pipefail
T=${T:-$PWD}
BASE=${1:?usage: spv-same.sh BASE}
O=$(mktemp -d)
git -C "$T" show "$BASE:overlay/mlx/backend/omarchy/shaders/gather_qmm_nvfp4_lanes.comp" > "$O/base.comp" || exit 1
cp "$T/overlay/mlx/backend/omarchy/shaders/gather_qmm_nvfp4_lanes.comp" "$O/head.comp" || exit 1
rc_all=0
for defs in "-DLANES_PER_ROW=8 -DSUBGROUPS=8" "-DLANES_PER_ROW=16 -DSUBGROUPS=8" \
  "-DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2"; do
  read -r -a d <<< "$defs"
  for side in base head; do
    glslc -O --target-env=vulkan1.3 "${d[@]}" "$O/$side.comp" -o "$O/$side.glslc.spv" || rc_all=1
    glslangValidator -V -Os --target-env vulkan1.3 "${d[@]}" "$O/$side.comp" -o "$O/$side.glslang.spv" \
      > /dev/null || rc_all=1
  done
  for tool in glslc glslang; do
    a=$(sha256sum < "$O/base.$tool.spv" | cut -c1-16)
    b=$(sha256sum < "$O/head.$tool.spv" | cut -c1-16)
    if cmp -s "$O/base.$tool.spv" "$O/head.$tool.spv"; then v=same; else v=DIFFERENT; rc_all=1; fi
    echo "$defs $tool: base $a head $b $v"
  done
done
exit "$rc_all"
