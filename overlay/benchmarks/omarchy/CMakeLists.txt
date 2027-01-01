# Standalone build for the U2 Omarchy matmul/attention spike.
#
# The spike builds OUTSIDE the main mlx CMake tree so the U2 gate never depends
# on root CMake edits:
#
# cmake -S benchmarks/omarchy -B build-omarchy/spike \ -DMLX_ROOT=$ROOT
# -DMLX_BUILD_DIR=$ROOT/build-omarchy cmake --build build-omarchy/spike
#
# It compiles glsl/*.comp to SPIR-V at build time with glslc (or
# glslangValidator) and links the already-built mlx static library, so the spike
# measures kernels through the same driver stack and reuses the same device
# classification policy as the backend.
cmake_minimum_required(VERSION 3.25)
project(omarchy_matmul_attention_spike CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# MLX_ROOT/MLX_BUILD_DIR are needed only for the mlx-linked spike binary; the
# oqh_decode parity harness is Vulkan-only and builds without them.
if(NOT MLX_ROOT OR NOT MLX_BUILD_DIR)
  message(
    STATUS
      "MLX_ROOT/MLX_BUILD_DIR unset: building the Vulkan-only oqh_decode_parity "
      "target and skipping the mlx-linked omarchy_matmul_attention spike. "
      "Set both to build it (tools/ci/run-omarchy-runtime.sh creates a build dir).")
endif()

find_package(Vulkan REQUIRED)

# Kernel compiler: glslc first, glslangValidator as the fallback. Both ship with
# the Omarchy Vulkan toolchain.
find_program(OMARCHY_GLSLC glslc)
find_program(OMARCHY_GLSLANG glslangValidator)
if(NOT OMARCHY_GLSLC AND NOT OMARCHY_GLSLANG)
  message(
    FATAL_ERROR
      "Neither glslc nor glslangValidator was found. Install the Vulkan "
      "shader compiler (Omarchy: sudo pacman -S vulkan-devel) so the spike "
      "kernels in glsl/*.comp can be compiled.")
endif()

function(omarchy_spike_shader out_name src_file)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${out_name}.spv")
  if(OMARCHY_GLSLC)
    add_custom_command(
      OUTPUT "${out}"
      COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 ${ARGN}
              "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" -o "${out}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}"
      VERBATIM)
  else()
    add_custom_command(
      OUTPUT "${out}"
      COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 ${ARGN}
              "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}" -o "${out}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src_file}"
      VERBATIM)
  endif()
  set_property(GLOBAL APPEND PROPERTY OMARCHY_SPIKE_SHADER_OUTPUTS "${out}")
endfunction()

omarchy_spike_shader(gemm_f16 glsl/gemm.comp -DFP16=1)
omarchy_spike_shader(gemm_f32 glsl/gemm.comp)
omarchy_spike_shader(gemv_f32 glsl/gemv_f32.comp)
omarchy_spike_shader(gemv_q4k glsl/gemv_q4k.comp)
omarchy_spike_shader(fv5_verify glsl/fv5_verify.comp)
omarchy_spike_shader(sdpa_prefill_f16 glsl/sdpa_prefill.comp -DFP16=1)
omarchy_spike_shader(sdpa_prefill_f32 glsl/sdpa_prefill.comp)
omarchy_spike_shader(sdpa_decode_split glsl/sdpa_decode_split.comp)
omarchy_spike_shader(sdpa_decode_merge glsl/sdpa_decode_merge.comp)
omarchy_spike_shader(oqh_decode glsl/oqh_decode.comp)
omarchy_spike_shader(oqh_act glsl/oqh_act.comp)
omarchy_spike_shader(oqh_decode_affine glsl/oqh_decode_affine.comp)

get_property(OMARCHY_SPIKE_SHADER_OUTPUTS GLOBAL
             PROPERTY OMARCHY_SPIKE_SHADER_OUTPUTS)

add_custom_target(omarchy_spike_shaders DEPENDS ${OMARCHY_SPIKE_SHADER_OUTPUTS})

# HINT8-oQh decode GEMV: bit-exact parity vs the float32 oracle + GPU timing.
# Vulkan-only; the SPIR-V lands beside the binary.
execute_process(
  COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=12 HEAD
  OUTPUT_VARIABLE OQH_BUILD_ID
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET
  RESULT_VARIABLE OQH_GIT_RC)
if(NOT OQH_GIT_RC EQUAL 0 OR OQH_BUILD_ID STREQUAL "")
  set(OQH_BUILD_ID "unknown")
endif()

add_executable(oqh_decode_parity oqh_decode_parity.cpp)
add_dependencies(oqh_decode_parity omarchy_spike_shaders)
target_link_libraries(oqh_decode_parity PRIVATE Vulkan::Vulkan)
target_compile_options(oqh_decode_parity PRIVATE -ffp-contract=off)
target_compile_definitions(
  oqh_decode_parity
  PRIVATE OQH_DECODE_SPIRV="${CMAKE_CURRENT_BINARY_DIR}/oqh_decode.spv"
          OQH_BUILD_ID="${OQH_BUILD_ID}")

# oqh_act (MODE 3 activation rotation): bit-exact parity vs the same oracle.
add_executable(oqh_act_parity oqh_act_parity.cpp)
add_dependencies(oqh_act_parity omarchy_spike_shaders)
target_link_libraries(oqh_act_parity PRIVATE Vulkan::Vulkan)
target_compile_options(oqh_act_parity PRIVATE -ffp-contract=off)
target_compile_definitions(
  oqh_act_parity
  PRIVATE OQH_ACT_SPIRV="${CMAKE_CURRENT_BINARY_DIR}/oqh_act.spv"
          OQH_BUILD_ID="${OQH_BUILD_ID}")

# HINT4-oQh affine decode GEMV (oqh_scales/oqh_biases group layout, bits 2/4/8):
# bit-exact parity vs the float32 oracle + GPU timing.
add_executable(oqh_decode_affine_parity oqh_decode_affine_parity.cpp)
add_dependencies(oqh_decode_affine_parity omarchy_spike_shaders)
target_link_libraries(oqh_decode_affine_parity PRIVATE Vulkan::Vulkan)
target_compile_options(oqh_decode_affine_parity PRIVATE -ffp-contract=off)
target_compile_definitions(
  oqh_decode_affine_parity
  PRIVATE OQH_DECODE_AFFINE_SPIRV="${CMAKE_CURRENT_BINARY_DIR}/oqh_decode_affine.spv"
          OQH_BUILD_ID="${OQH_BUILD_ID}")

# Prefill GEMM (gemm.comp, f32 + f16 builds): host-oracle parity, bit-exact
# cross-build compare, and matched ABBA timing. Vulkan-only; pass any two
# SPIR-V files via --spv-a/--spv-b.
add_executable(gemm_prefill_abba gemm_prefill_abba.cpp)
add_dependencies(gemm_prefill_abba omarchy_spike_shaders)
target_link_libraries(gemm_prefill_abba PRIVATE Vulkan::Vulkan)
target_compile_options(gemm_prefill_abba PRIVATE -ffp-contract=off)

if(MLX_ROOT AND MLX_BUILD_DIR)
  find_library(
    MLX_LIBRARY mlx
    PATHS "${MLX_BUILD_DIR}"
    NO_DEFAULT_PATH REQUIRED)

  add_executable(omarchy_matmul_attention matmul_attention.cpp)
  add_dependencies(omarchy_matmul_attention omarchy_spike_shaders)
  target_include_directories(omarchy_matmul_attention PRIVATE "${MLX_ROOT}")
  target_link_libraries(omarchy_matmul_attention
                        PRIVATE "${MLX_LIBRARY}" Vulkan::Vulkan dl pthread)
  target_compile_definitions(
    omarchy_matmul_attention
    PRIVATE OMARCHY_SPIKE_SPIRV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
endif()
