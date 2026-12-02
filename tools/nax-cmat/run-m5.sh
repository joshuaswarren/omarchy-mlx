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
#   ./run-m5.sh f32x8      # run the F32 8x8x8 bit-exact proof
#                          # (the second tile geometry the driver lists)
#   ./run-m5.sh fp8        # run the E4M3 16x16x16 bit-exact proof
#   ./run-m5.sh e5m2       # run the E5M2 16x16x16 bit-exact proof
#   ./run-m5.sh i8 k4      # run any proof with K chained over 4 tiles
#                          # (16x64x16, or 8x32x8 for f32x8)
#   ICD=/path/icd.json ./run-m5.sh i8    # side-load a staged ICD
#
# nax_fp8.spv and nax_e5m2.spv are committed prebuilt: local glslc (<17)
# has no GL_EXT_shader_explicit_arithmetic_types_float8; the .comp files
# are the equivalent sources for reference only. The k4 fp8 variants are
# regenerated at build time by mk-fp8-spv.py (bf16 module retargeted to
# the Float8 component type, same recipe as the committed e5m2 leg).
set -euo pipefail
cd "$(dirname "$0")"
# Default to the system asahi ICD: the packaged honeykrisp ICD does not
# enumerate a device on the M5 (silent empty list from the raw binary).
# Side-load another driver only through an explicit ICD= override.
SYSTEM_ICD=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
DEFAULT_ICD=""
[ -f "$SYSTEM_ICD" ] && DEFAULT_ICD=$SYSTEM_ICD
export VK_ICD_FILENAMES=${ICD:-${VK_ICD_FILENAMES:-$DEFAULT_ICD}}

step=${1:?usage: run-m5.sh build|props|sweep|receipt|gen|selftest|i8|u8|u8u|s8u8|u8s8|bf16|f16|f32|f32x8|fp8|e5m2 [k4]}
case "$step" in
   build)
      glslc --target-env=vulkan1.3 nax_i8.comp -o nax_i8.spv
      glslc --target-env=vulkan1.3 nax_bf16.comp -o nax_bf16.spv
      glslc --target-env=vulkan1.3 nax_f16.comp -o nax_f16.spv
      glslc --target-env=vulkan1.3 nax_f32.comp -o nax_f32.spv
      glslc --target-env=vulkan1.3 nax_f32x8.comp -o nax_f32x8.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_u8.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=uint32_t nax_mix.comp -o nax_u8u.spv
      glslc --target-env=vulkan1.3 -DATYPE=int8_t  -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_s8u8.spv
      glslc --target-env=vulkan1.3 -DATYPE=uint8_t -DBTYPE=int8_t  -DCTYPE=int32_t  nax_mix.comp -o nax_u8s8.spv
      # K-chained variants: same sources at -DKT=4 (16x64x16).
      glslc --target-env=vulkan1.3 -DKT=4 nax_i8.comp  -o nax_i8_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 nax_bf16.comp -o nax_bf16_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 nax_f16.comp  -o nax_f16_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 nax_f32.comp  -o nax_f32_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 nax_f32x8.comp -o nax_f32x8_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_u8_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 -DATYPE=uint8_t -DBTYPE=uint8_t -DCTYPE=uint32_t nax_mix.comp -o nax_u8u_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 -DATYPE=int8_t  -DBTYPE=uint8_t -DCTYPE=int32_t  nax_mix.comp -o nax_s8u8_k4.spv
      glslc --target-env=vulkan1.3 -DKT=4 -DATYPE=uint8_t -DBTYPE=int8_t  -DCTYPE=int32_t  nax_mix.comp -o nax_u8s8_k4.spv
      python3 mk-fp8-spv.py nax_bf16_k4.spv nax_fp8_k4.spv e4m3
      python3 mk-fp8-spv.py nax_bf16_k4.spv nax_e5m2_k4.spv e5m2
      g++ -O2 -o naxcmat naxcmat.cpp -lvulkan
      echo "built: nax_i8.spv nax_{bf16,f16,f32}.spv nax_{u8,u8u,s8u8,u8s8}.spv + _k4 variants naxcmat (nax_fp8.spv nax_e5m2.spv prebuilt)"
      ;;
   props)
      ./naxcmat --props
      ;;
   sweep)
      exec python3 sweep.py "${@:2}"
      ;;
   receipt)
      exec python3 mk-receipt.py "${2:-/dev/stdin}"
      ;;
   selftest)
      exec python3 selftest.py
      ;;
   gen)
      # ./run-m5.sh gen <spv> MxNxK aenc benc cenc [kt] — one arbitrary leg,
      # for reproducing a sweep row by hand
      shift
      exec ./naxcmat "$1" gen "${@:2}"
      ;;
   i8|u8|u8u|s8u8|u8s8|bf16|f16|f32|f32x8|fp8|e5m2)
      kt=${2:-1}
      kt=${kt#k}
      if [ "$kt" = "1" ]; then
         exec ./naxcmat nax_${step}.spv "$step" 1
      else
         exec ./naxcmat "nax_${step}_k${kt}.spv" "$step" "$kt"
      fi
      ;;
   *)     echo "unknown step: $step" >&2; exit 2 ;;
esac
