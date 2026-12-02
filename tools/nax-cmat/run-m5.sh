#!/usr/bin/env bash
# naxcmat run kit for the M5 Max (G17C). One command per step, no writes
# outside the directory it is invoked from.
#
#   ./run-m5.sh build      # compile shaders + harness (needs glslc, g++)
#   ./run-m5.sh props      # print advertised cooperative-matrix types
#   ./run-m5.sh i8         # run the SINT8 16x16x16 bit-exact proof
#   ./run-m5.sh u8         # run the UINT8xUINT8->SINT32 proof
#   ./run-m5.sh u8u        # run the UINT8xUINT8->UINT32 proof
#   ./run-m5.sh s8u8       # run the SINT8xUINT8->SINT32 proof
#   ./run-m5.sh u8s8       # run the UINT8xSINT8->SINT32 proof
#   ./run-m5.sh bf16       # run the BF16 16x16x16 bit-exact proof
#   ./run-m5.sh f16        # run the F16 16x16x16 bit-exact proof
#   ./run-m5.sh f32        # run the F32 16x16x16 bit-exact proof
#   ./run-m5.sh fp8        # run the E4M3 16x16x16 bit-exact proof
#   ./run-m5.sh e5m2       # run the E5M2 16x16x16 bit-exact proof
#   ICD=/path/icd.json ./run-m5.sh i8    # side-load a staged ICD
#
# nax_fp8.spv and nax_e5m2.spv are committed prebuilt: local glslc (<17)
# has no GL_EXT_shader_explicit_arithmetic_types_float8; the .comp files
# are the equivalent sources for reference only.
set -euo pipefail
cd "$(dirname "$0")"
export VK_ICD_FILENAMES=${ICD:-${VK_ICD_FILENAMES:-}}

step=${1:?usage: run-m5.sh build|props|i8|u8|u8u|s8u8|u8s8|bf16|f16|f32|fp8|e5m2}
case "$step" in
   build)
      glslc --target-env=vulkan1.3 nax_i8.comp -o nax_i8.spv
      glslc --target-env=vulkan1.3 nax_bf16.comp -o nax_bf16.spv
      glslc --target-env=vulkan1.3 nax_f16.comp -o nax_f16.spv
      glslc --target-env=vulkan1.3 nax_f32.comp -o nax_f32.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_u8.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=uint32_t nax_mix.comp -o nax_u8u.spv
      glslc --target-env=vulkan1.3 -DATYPE=int8_t  -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_s8u8.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=int8_t  -DCTYPE=int32_t  nax_mix.comp -o nax_u8s8.spv
      g++ -O2 -o naxcmat naxcmat.cpp -lvulkan
      echo "built: nax_i8.spv nax_{bf16,f16,f32}.spv nax_{u8,u8u,s8u8,u8s8}.spv naxcmat (nax_fp8.spv nax_e5m2.spv prebuilt)"
      ;;
   props)
      ./naxcmat --props
      ;;
   i8)    exec ./naxcmat nax_i8.spv i8 ;;
   u8)    exec ./naxcmat nax_u8.spv u8 ;;
   u8u)   exec ./naxcmat nax_u8u.spv u8u ;;
   s8u8)  exec ./naxcmat nax_s8u8.spv s8u8 ;;
   u8s8)  exec ./naxcmat nax_u8s8.spv u8s8 ;;
   bf16)  exec ./naxcmat nax_bf16.spv bf16 ;;
   f16)   exec ./naxcmat nax_f16.spv f16 ;;
   f32)   exec ./naxcmat nax_f32.spv f32 ;;
   fp8)   exec ./naxcmat nax_fp8.spv fp8 ;;
   e5m2)  exec ./naxcmat nax_e5m2.spv e5m2 ;;
   *)     echo "unknown step: $step" >&2; exit 2 ;;
esac
