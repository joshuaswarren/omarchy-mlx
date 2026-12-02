#!/usr/bin/env bash
# naxcmat run kit for the M5 Max (G17C). One command per step, no writes
# outside the directory it is invoked from.
#
#   ./run-m5.sh build      # compile shaders + harness (needs glslc, g++)
#   ./run-m5.sh props      # print advertised cooperative-matrix types
#   ./run-m5.sh i8         # run the SINT8 16x16x16 bit-exact proof
#   ./run-m5.sh bf16       # run the BF16 16x16x16 bit-exact proof
#   ./run-m5.sh fp8        # run the E4M3 16x16x16 bit-exact proof
#   ICD=/path/icd.json ./run-m5.sh i8    # side-load a staged ICD
#
# nax_fp8.spv is committed prebuilt: local glslc (<17) has no
# GL_EXT_shader_explicit_arithmetic_types_float8; nax_fp8.comp is the
# equivalent source for reference only.
set -euo pipefail
cd "$(dirname "$0")"
export VK_ICD_FILENAMES=${ICD:-${VK_ICD_FILENAMES:-}}

step=${1:?usage: run-m5.sh build|props|i8|bf16|fp8}
case "$step" in
   build)
      glslc --target-env=vulkan1.3 nax_i8.comp -o nax_i8.spv
      glslc --target-env=vulkan1.3 nax_bf16.comp -o nax_bf16.spv
      g++ -O2 -o naxcmat naxcmat.cpp -lvulkan
      echo "built: nax_i8.spv nax_bf16.spv naxcmat (nax_fp8.spv prebuilt)"
      ;;
   props)
      ./naxcmat --props
      ;;
   i8)    exec ./naxcmat nax_i8.spv i8 ;;
   bf16)  exec ./naxcmat nax_bf16.spv bf16 ;;
   fp8)   exec ./naxcmat nax_fp8.spv fp8 ;;
   *)     echo "unknown step: $step" >&2; exit 2 ;;
esac
