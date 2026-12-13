# Env-gated GPU profiling harness (gpu_profiler.h). Compiled OUT by
# default: release builds carry zero profiling code. Turn on only for
# diagnostic builds (MLX_OMARCHY_GPU_PROFILE env var selects the output).
option(MLX_OMARCHY_GPU_PROFILING
       "Compile in the env-gated GPU profiling harness" OFF)
if(MLX_OMARCHY_GPU_PROFILING)
  target_compile_definitions(mlx PRIVATE MLX_OMARCHY_GPU_PROFILING)
  # Wheel version + source stamp reach the profiler through compile
  # definitions so every profile self-identifies its binary.
  if(NOT DEFINED MLX_OMARCHY_PROFILE_TAG OR MLX_OMARCHY_PROFILE_TAG STREQUAL "")
    set(MLX_OMARCHY_PROFILE_TAG "$ENV{MLX_OMARCHY_LOCAL_VERSION}")
  endif()
  target_compile_definitions(mlx PRIVATE
    MLX_OMARCHY_PROFILE_VERSION="${MLX_VERSION}"
    MLX_OMARCHY_PROFILE_TAG="${MLX_OMARCHY_PROFILE_TAG}")
endif()
target_compile_definitions(mlx PRIVATE MLX_OMARCHY_BACKEND)
# System prefix holding the packaged Honeykrisp ICD JSON and Mesa git SHA
# file (v0.7.7 recipe). OMARCHY_MLX_SYSTEM_PREFIX env var overrides at
# runtime so tests and hardware rehearsals can stage a fake tree.
set(OMARCHY_MLX_SYSTEM_PREFIX "/usr/lib/omarchy-mlx" CACHE STRING
    "System prefix for packaged Omarchy MLX Vulkan identity files")
target_compile_definitions(
  mlx PRIVATE OMARCHY_MLX_SYSTEM_PREFIX="${OMARCHY_MLX_SYSTEM_PREFIX}")
set(MLX_OMARCHY_ANE_SOURCE_DIR "" CACHE PATH
    "Qualified joshuaswarren/omarchy-ane checkout for the private ANE runtime")
if(MLX_OMARCHY_ANE_SOURCE_DIR)
  if(NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR
            "MLX_OMARCHY_ANE_SOURCE_DIR requires BUILD_SHARED_LIBS=ON")
  endif()
  execute_process(
    COMMAND git -C "${MLX_OMARCHY_ANE_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE MLX_OMARCHY_ANE_SOURCE_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE MLX_OMARCHY_ANE_GIT_RESULT)
  execute_process(
    COMMAND git -C "${MLX_OMARCHY_ANE_SOURCE_DIR}" status --porcelain
            --untracked-files=no
    OUTPUT_VARIABLE MLX_OMARCHY_ANE_SOURCE_DIRTY
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE MLX_OMARCHY_ANE_DIRTY_RESULT)
  if(NOT MLX_OMARCHY_ANE_GIT_RESULT EQUAL 0 OR
     NOT MLX_OMARCHY_ANE_DIRTY_RESULT EQUAL 0 OR
     MLX_OMARCHY_ANE_SOURCE_DIRTY OR
     NOT MLX_OMARCHY_ANE_SOURCE_COMMIT STREQUAL
         "6fa243ac7241119a9eb229abbf8cb4dd8949f915")
    message(FATAL_ERROR
            "MLX_OMARCHY_ANE_SOURCE_DIR must be canonical omarchy-ane "
            "6fa243ac7241119a9eb229abbf8cb4dd8949f915")
  endif()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(OMARCHY_ANE_LIBDRM REQUIRED IMPORTED_TARGET libdrm)
  add_library(mlx_omarchy_libane STATIC
              "${MLX_OMARCHY_ANE_SOURCE_DIR}/libane/ane.c")
  # STRICT_BIND: libane refuses a positional channel map at load, the
  # same contract the bundle validator enforces (bundle.cpp strict
  # schema-4 checks).
  target_compile_definitions(mlx_omarchy_libane PRIVATE
                             LIBANE_CONFIG_STRICT_BIND)
  target_include_directories(
    mlx_omarchy_libane
    PUBLIC "${MLX_OMARCHY_ANE_SOURCE_DIR}/libane"
    PRIVATE "${MLX_OMARCHY_ANE_SOURCE_DIR}/ane/src/uapi/drm")
  target_link_libraries(mlx_omarchy_libane PRIVATE PkgConfig::OMARCHY_ANE_LIBDRM)
endif()

find_program(OMARCHY_GLSLC glslc)
find_program(OMARCHY_GLSLANG glslangValidator)
if(NOT OMARCHY_GLSLC AND NOT OMARCHY_GLSLANG)
  message(
    FATAL_ERROR
      "Neither glslc nor glslangValidator was found. Install a Vulkan "
      "shader compiler (Omarchy: sudo pacman -S shaderc glslang).")
endif()

function(omarchy_shader name source)
  set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
  set(spirv "${output_dir}/${name}.spv")
  set(header "${output_dir}/${name}.h")
  if(OMARCHY_GLSLC)
    add_custom_command(
      OUTPUT "${spirv}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
      COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 ${ARGN}
              "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${spirv}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/omarchy_trig.h"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/omarchy_half.h"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inkling_sum_sq.h"
      VERBATIM)
  else()
    add_custom_command(
      OUTPUT "${spirv}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
      COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 ${ARGN}
              "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${spirv}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/omarchy_trig.h"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/omarchy_half.h"
              "${CMAKE_CURRENT_SOURCE_DIR}/shaders/inkling_sum_sq.h"
      VERBATIM)
  endif()
  add_custom_command(
    OUTPUT "${header}"
    COMMAND
      "${CMAKE_COMMAND}" -DINPUT=${spirv} -DOUTPUT=${header}
      -DNAME=${name} -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    DEPENDS "${spirv}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    VERBATIM)
  set(OMARCHY_SHADER_HEADERS
      ${OMARCHY_SHADER_HEADERS} "${header}"
      PARENT_SCOPE)
endfunction()

# The bf16 direct GEMM builds need GL_EXT_bfloat16 (shaderc 2026.3 has it;
# glslang 12 does not). Without it the build leaves them out and bf16
# keeps the staged MatmulBF16Coopmat route on every driver.
set(OMARCHY_BF16_DIRECT_PROBE "${CMAKE_CURRENT_BINARY_DIR}/bf16_direct_probe.spv")
if(OMARCHY_GLSLC)
  execute_process(
    COMMAND "${OMARCHY_GLSLC}" --target-env=vulkan1.3 -DUSE_BF16=1
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul_coopmat_direct.comp"
            -o "${OMARCHY_BF16_DIRECT_PROBE}"
    RESULT_VARIABLE omarchy_bf16_probe_rc OUTPUT_QUIET ERROR_QUIET)
else()
  execute_process(
    COMMAND "${OMARCHY_GLSLANG}" -V --target-env vulkan1.3 -DUSE_BF16=1
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/matmul_coopmat_direct.comp"
            -o "${OMARCHY_BF16_DIRECT_PROBE}"
    RESULT_VARIABLE omarchy_bf16_probe_rc OUTPUT_QUIET ERROR_QUIET)
endif()
if(omarchy_bf16_probe_rc EQUAL 0)
  set(OMARCHY_BF16_DIRECT ON)
  message(STATUS "omarchy: bf16 direct GEMM shaders enabled (GL_EXT_bfloat16)")
else()
  set(OMARCHY_BF16_DIRECT OFF)
  message(STATUS "omarchy: shader compiler lacks GL_EXT_bfloat16; bf16 direct GEMM disabled")
endif()

omarchy_shader(elementwise_f32 shaders/elementwise.comp)
omarchy_shader(elementwise_f16 shaders/elementwise.comp -DUSE_FP16=1)
omarchy_shader(elementwise_bf16 shaders/elementwise.comp -DUSE_BF16=1)
omarchy_shader(elementwise_power_f32 shaders/elementwise.comp -DLOWERED_POWER=1)
omarchy_shader(elementwise_power_f16 shaders/elementwise.comp -DLOWERED_POWER=1 -DUSE_FP16=1)
omarchy_shader(elementwise_power_bf16 shaders/elementwise.comp -DLOWERED_POWER=1 -DUSE_BF16=1)
omarchy_shader(elementwise_lite_f32 shaders/elementwise.comp -DLITE=1)
omarchy_shader(elementwise_lite_f16 shaders/elementwise.comp -DUSE_FP16=1 -DLITE=1)
omarchy_shader(elementwise_lite_bf16 shaders/elementwise.comp -DUSE_BF16=1 -DLITE=1)
omarchy_shader(cast_bool_f32 shaders/cast.comp -DSOURCE_BOOL=1)
omarchy_shader(cast_bool_i32 shaders/cast.comp -DSOURCE_BOOL=1 -DDEST_I32=1)
omarchy_shader(cast_bool_f16 shaders/cast.comp -DSOURCE_BOOL=1 -DDEST_FP16=1)
omarchy_shader(cast_bool_bf16 shaders/cast.comp -DSOURCE_BOOL=1 -DDEST_BF16=1)
omarchy_shader(cast_f16_f32 shaders/cast.comp -DSOURCE_FP16=1)
omarchy_shader(cast_f32_f16 shaders/cast.comp -DDEST_FP16=1)
omarchy_shader(cast_bf16_f32 shaders/cast.comp -DSOURCE_BF16=1)
omarchy_shader(cast_f32_bf16 shaders/cast.comp -DDEST_BF16=1)
omarchy_shader(cast_bf16_f16 shaders/cast.comp -DSOURCE_BF16=1 -DDEST_FP16=1)
omarchy_shader(cast_f16_bf16 shaders/cast.comp -DSOURCE_FP16=1 -DDEST_BF16=1)
omarchy_shader(cast_i32_f32 shaders/cast.comp -DSOURCE_I32=1)
omarchy_shader(cast_f32_i32 shaders/cast.comp -DDEST_I32=1)
omarchy_shader(cast_i32_f16 shaders/cast.comp -DSOURCE_I32=1 -DDEST_FP16=1)
omarchy_shader(cast_f16_i32 shaders/cast.comp -DSOURCE_FP16=1 -DDEST_I32=1)
omarchy_shader(cast_i32_bf16 shaders/cast.comp -DSOURCE_I32=1 -DDEST_BF16=1)
omarchy_shader(cast_bf16_i32 shaders/cast.comp -DSOURCE_BF16=1 -DDEST_I32=1)
omarchy_shader(cast_u32_f32 shaders/cast.comp -DSOURCE_U32=1)
omarchy_shader(reduce_f32 shaders/reduce_suffix.comp)
omarchy_shader(reduce_f16 shaders/reduce_suffix.comp -DUSE_FP16=1)
omarchy_shader(reduce_bf16 shaders/reduce_suffix.comp -DUSE_BF16=1)
omarchy_shader(reduce_row_f32 shaders/reduce_row.comp)
omarchy_shader(reduce_row_f16 shaders/reduce_row.comp -DUSE_FP16=1)
omarchy_shader(reduce_row_bf16 shaders/reduce_row.comp -DUSE_BF16=1)
omarchy_shader(argreduce_chunk_f32 shaders/argreduce_chunk.comp)
omarchy_shader(argreduce_chunk_f16 shaders/argreduce_chunk.comp -DUSE_FP16=1)
omarchy_shader(argreduce_chunk_bf16 shaders/argreduce_chunk.comp -DUSE_BF16=1)
omarchy_shader(argreduce_chunk_i32 shaders/argreduce_chunk.comp -DUSE_I32=1)
omarchy_shader(argreduce_chunk_u32 shaders/argreduce_chunk.comp -DUSE_U32=1)
omarchy_shader(argreduce_chunk_i64 shaders/argreduce_chunk.comp -DUSE_I64=1)
omarchy_shader(argreduce_chunk_u64 shaders/argreduce_chunk.comp -DUSE_U64=1)
omarchy_shader(argreduce_combine shaders/argreduce_combine.comp)
omarchy_shader(argreduce_combine_i32 shaders/argreduce_combine.comp -DUSE_I32=1)
omarchy_shader(argreduce_combine_u32 shaders/argreduce_combine.comp -DUSE_U32=1)
omarchy_shader(argreduce_combine_i64 shaders/argreduce_combine.comp -DUSE_I64=1)
omarchy_shader(argreduce_combine_u64 shaders/argreduce_combine.comp -DUSE_U64=1)
omarchy_shader(categorical_gumbel_chunk_f32 shaders/categorical_gumbel_chunk.comp)
omarchy_shader(categorical_gumbel_chunk_f16 shaders/categorical_gumbel_chunk.comp -DUSE_FP16=1)
omarchy_shader(categorical_gumbel_chunk_bf16 shaders/categorical_gumbel_chunk.comp -DUSE_BF16=1)
omarchy_shader(logsumexp_chunk_f32 shaders/logsumexp_chunk.comp)
omarchy_shader(logsumexp_chunk_f16 shaders/logsumexp_chunk.comp -DUSE_FP16=1)
omarchy_shader(logsumexp_chunk_bf16 shaders/logsumexp_chunk.comp -DUSE_BF16=1)
omarchy_shader(logsumexp_combine_f32 shaders/logsumexp_combine.comp)
omarchy_shader(logsumexp_combine_f16 shaders/logsumexp_combine.comp -DUSE_FP16=1)
omarchy_shader(logsumexp_combine_bf16 shaders/logsumexp_combine.comp -DUSE_BF16=1)
omarchy_shader(matmul_f32 shaders/matmul.comp)
omarchy_shader(matmul_f32_coopmat shaders/matmul_coopmat.comp)
omarchy_shader(matmul_f32_coopmat_bf16 shaders/matmul_coopmat_bf16.comp)
# f32-score SDPA composition builds: bf16 q/k staged exactly (q scaled by alpha), bf16 v, bf16 output.
omarchy_shader(matmul_f32_coopmat_qk shaders/matmul_coopmat.comp -DA_BF16=1 -DB_BF16=1 -DA_SCALE=1)
omarchy_shader(matmul_f32_coopmat_pv shaders/matmul_coopmat.comp -DB_BF16=1 -DOUT_BF16=1)
omarchy_shader(matmul_f16 shaders/matmul.comp -DUSE_FP16=1)
omarchy_shader(matmul_bf16 shaders/matmul.comp -DUSE_BF16=1)
omarchy_shader(matmul_complex64 shaders/matmul.comp -DUSE_COMPLEX64=1)
omarchy_shader(matmul_vec_f32 shaders/matmul_vec.comp)
omarchy_shader(matmul_vec_f16 shaders/matmul_vec.comp -DUSE_FP16=1)
omarchy_shader(matmul_vec_bf16 shaders/matmul_vec.comp -DUSE_BF16=1)
omarchy_shader(matmul_vec_wide_bf16 shaders/matmul_vec.comp -DUSE_BF16=1 -DMATMUL_VEC_SLOTS=8)
omarchy_shader(matmul_vec_batch1_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=1)
omarchy_shader(matmul_vec_batch2_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=2)
omarchy_shader(matmul_vec_batch3_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=3)
omarchy_shader(matmul_vec_batch4_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=4)
omarchy_shader(matmul_vec_batch5_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=5)
omarchy_shader(matmul_vec_batch6_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=6)
omarchy_shader(matmul_vec_batch7_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=7)
omarchy_shader(matmul_vec_batch8_bf16 shaders/matmul_vec_batch_bf16.comp -DBATCH_ROWS=8)
omarchy_shader(matmul_vec_batch1_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=1)
omarchy_shader(matmul_vec_batch2_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=2)
omarchy_shader(matmul_vec_batch3_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=3)
omarchy_shader(matmul_vec_batch4_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=4)
omarchy_shader(matmul_vec_batch5_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=5)
omarchy_shader(matmul_vec_batch6_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=6)
omarchy_shader(matmul_vec_batch7_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=7)
omarchy_shader(matmul_vec_batch8_f16 shaders/matmul_vec_batch_f16.comp -DBATCH_ROWS=8)
omarchy_shader(matmul_vec_multi_bf16 shaders/matmul_vec_multi_bf16.comp)
omarchy_shader(matmul_splitk_f32 shaders/matmul_splitk_f32.comp)
omarchy_shader(matmul_splitk_vec4_f32 shaders/matmul_splitk_vec4_f32.comp)
omarchy_shader(matmul_vec_batch1_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=1)
omarchy_shader(matmul_vec_batch2_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=2)
omarchy_shader(matmul_vec_batch3_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=3)
omarchy_shader(matmul_vec_batch4_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=4)
omarchy_shader(matmul_vec_batch5_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=5)
omarchy_shader(matmul_vec_batch6_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=6)
omarchy_shader(matmul_vec_batch7_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=7)
omarchy_shader(matmul_vec_batch8_f32 shaders/matmul_vec_batch_f32.comp -DBATCH_ROWS=8)
omarchy_shader(fill_f32 shaders/fill.comp)
omarchy_shader(fill_f16 shaders/fill.comp -DUSE_FP16=1)
omarchy_shader(fill_bf16 shaders/fill.comp -DUSE_BF16=1)
omarchy_shader(softmax_f32 shaders/softmax_suffix.comp)
omarchy_shader(softmax_f16 shaders/softmax_suffix.comp -DUSE_FP16=1)
omarchy_shader(softmax_bf16 shaders/softmax_suffix.comp -DUSE_BF16=1)
omarchy_shader(softmax_normalize_f32 shaders/softmax_normalize.comp)
omarchy_shader(softmax_normalize_f16 shaders/softmax_normalize.comp -DUSE_FP16=1)
omarchy_shader(softmax_normalize_bf16 shaders/softmax_normalize.comp -DUSE_BF16=1)
omarchy_shader(softmax_mscombine_f32 shaders/softmax_mscombine.comp)
omarchy_shader(fast_softmax_f32_sg shaders/fast_softmax_sg.comp)
omarchy_shader(fast_softmax_f16_sg shaders/fast_softmax_sg.comp -DUSE_FP16=1)
omarchy_shader(fast_softmax_bf16_sg shaders/fast_softmax_sg.comp -DUSE_BF16=1)
omarchy_shader(logsumexp_f32 shaders/logsumexp_suffix.comp)
omarchy_shader(logsumexp_f16 shaders/logsumexp_suffix.comp -DUSE_FP16=1)
omarchy_shader(logsumexp_bf16 shaders/logsumexp_suffix.comp -DUSE_BF16=1)
omarchy_shader(select_f32 shaders/select.comp)
omarchy_shader(select_f16 shaders/select.comp -DUSE_FP16=1)
omarchy_shader(select_bf16 shaders/select.comp -DUSE_BF16=1)
omarchy_shader(select_i32 shaders/select.comp -DUSE_I32=1)
omarchy_shader(select_bool shaders/select.comp -DUSE_BOOL=1)
omarchy_shader(select_complex64 shaders/select.comp -DUSE_U2=1)
omarchy_shader(compare_f32 shaders/compare.comp)
omarchy_shader(compare_f16 shaders/compare.comp -DUSE_FP16=1)
omarchy_shader(compare_bf16 shaders/compare.comp -DUSE_BF16=1)
omarchy_shader(compare_i32 shaders/compare.comp -DUSE_I32=1)
omarchy_shader(compare_u32 shaders/compare.comp -DUSE_U32=1)
omarchy_shader(compare_i64 shaders/compare.comp -DUSE_I64=1)
omarchy_shader(compare_i8 shaders/compare.comp -DUSE_I8=1)
omarchy_shader(compare_u8 shaders/compare.comp -DUSE_U8=1)
omarchy_shader(compare_i16 shaders/compare.comp -DUSE_I16=1)
omarchy_shader(compare_u16 shaders/compare.comp -DUSE_U16=1)
omarchy_shader(compare_u64 shaders/compare.comp -DUSE_U64=1)
omarchy_shader(compare_complex shaders/compare_complex.comp)
omarchy_shader(logical_or_bool shaders/logical_or.comp)
omarchy_shader(compare_bool shaders/compare_bool.comp)
omarchy_shader(take_f32 shaders/gather_take.comp)
omarchy_shader(take_f16 shaders/gather_take.comp -DUSE_FP16=1)
omarchy_shader(take_bf16 shaders/gather_take.comp -DUSE_BF16=1)
omarchy_shader(take_row_vec4 shaders/gather_take_row_vec4.comp)
omarchy_shader(take_u32 shaders/gather_take.comp -DUSE_U32=1)
omarchy_shader(take_u16 shaders/gather_take.comp -DUSE_U16=1)
omarchy_shader(take_i64 shaders/gather_take.comp -DUSE_I64=1)
omarchy_shader(take_bool shaders/gather_take.comp -DUSE_BOOL=1)
omarchy_shader(take_u8 shaders/gather_take.comp -DUSE_U8=1)
omarchy_shader(take_c64 shaders/gather_take.comp -DUSE_COMPLEX=1)
omarchy_shader(take_multi_f32 shaders/gather_take.comp -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_f16 shaders/gather_take.comp -DUSE_FP16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_bf16 shaders/gather_take.comp -DUSE_BF16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_u32 shaders/gather_take.comp -DUSE_U32=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_u16 shaders/gather_take.comp -DUSE_U16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_i64 shaders/gather_take.comp -DUSE_I64=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_bool shaders/gather_take.comp -DUSE_BOOL=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_u8 shaders/gather_take.comp -DUSE_U8=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(take_multi_c64 shaders/gather_take.comp -DUSE_COMPLEX=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(slice_update_reduce_f32 shaders/slice_update_reduce.comp)
omarchy_shader(slice_update_reduce_f16 shaders/slice_update_reduce.comp -DUSE_FP16=1)
omarchy_shader(slice_update_reduce_bf16 shaders/slice_update_reduce.comp -DUSE_BF16=1)
omarchy_shader(slice_update_reduce_u32 shaders/slice_update_reduce.comp -DUSE_U32=1)
omarchy_shader(slice_update_pair_f16 shaders/slice_update_pair.comp)
omarchy_shader(slice_update_pair_bf16 shaders/slice_update_pair.comp -DUSE_BF16=1)
omarchy_shader(slice_update_pair_u128 shaders/slice_update_pair.comp -DUSE_U128=1)
omarchy_shader(scatter_triple_u32 shaders/scatter.comp -DUSE_U32=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_triple_f16 shaders/scatter.comp -DUSE_FP16=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_triple_bf16 shaders/scatter.comp -DUSE_BF16=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_bool_triple shaders/scatter.comp -DUSE_BOOL=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_general_u32 shaders/scatter.comp -DUSE_U32=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_f16 shaders/scatter.comp -DUSE_FP16=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_bf16 shaders/scatter.comp -DUSE_BF16=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_bool shaders/scatter.comp -DUSE_BOOL=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_u8 shaders/scatter.comp -DUSE_U8=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_i8 shaders/scatter.comp -DUSE_I8=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_u16 shaders/scatter.comp -DUSE_U16=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_general_i16 shaders/scatter.comp -DUSE_I16=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_triple_u8 shaders/scatter.comp -DUSE_U8=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_triple_i8 shaders/scatter.comp -DUSE_I8=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_triple_u16 shaders/scatter.comp -DUSE_U16=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_triple_i16 shaders/scatter.comp -DUSE_I16=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(copy_general_f32 shaders/copy_general.comp)
omarchy_shader(copy_general_f16 shaders/copy_general.comp -DUSE_FP16=1)
omarchy_shader(copy_general_bf16 shaders/copy_general.comp -DUSE_BF16=1)
omarchy_shader(copy_general_bool shaders/copy_general.comp -DUSE_BOOL=1)
omarchy_shader(copy_general_u32 shaders/copy_general.comp -DUSE_U32=1)
omarchy_shader(copy_general_u8 shaders/copy_general.comp -DUSE_U8=1)
omarchy_shader(copy_general_u16 shaders/copy_general.comp -DUSE_U16=1)
omarchy_shader(copy_general_u64 shaders/copy_general.comp -DUSE_U64=1)
omarchy_shader(copy_general_u128 shaders/copy_general.comp -DUSE_U128=1)
omarchy_shader(argreduce_f32 shaders/argreduce_suffix.comp)
omarchy_shader(argreduce_f16 shaders/argreduce_suffix.comp -DUSE_FP16=1)
omarchy_shader(argreduce_bf16 shaders/argreduce_suffix.comp -DUSE_BF16=1)
omarchy_shader(argreduce_i8 shaders/argreduce_suffix.comp -DUSE_I8=1)
omarchy_shader(argreduce_u8 shaders/argreduce_suffix.comp -DUSE_U8=1)
omarchy_shader(argreduce_i16 shaders/argreduce_suffix.comp -DUSE_I16=1)
omarchy_shader(argreduce_u16 shaders/argreduce_suffix.comp -DUSE_U16=1)
omarchy_shader(argreduce_i32 shaders/argreduce_suffix.comp -DUSE_I32=1)
omarchy_shader(argreduce_u32 shaders/argreduce_suffix.comp -DUSE_U32=1)
omarchy_shader(argreduce_i64 shaders/argreduce_suffix.comp -DUSE_I64=1)
omarchy_shader(argreduce_u64 shaders/argreduce_suffix.comp -DUSE_U64=1)
omarchy_shader(arange_f32 shaders/arange.comp)
omarchy_shader(arange_f16 shaders/arange.comp -DUSE_FP16=1)
omarchy_shader(arange_bf16 shaders/arange.comp -DUSE_BF16=1)
omarchy_shader(arange_i32 shaders/arange.comp -DUSE_I32=1)
omarchy_shader(arange_u32 shaders/arange.comp -DUSE_U32=1)
omarchy_shader(arange_i64 shaders/arange.comp -DUSE_I64=1)
omarchy_shader(arange_u64 shaders/arange.comp -DUSE_U64=1)
omarchy_shader(sort_f32 shaders/sort_suffix.comp)
omarchy_shader(sort_f16 shaders/sort_suffix.comp -DUSE_FP16=1)
omarchy_shader(sort_bf16 shaders/sort_suffix.comp -DUSE_BF16=1)
omarchy_shader(sort_c64 shaders/sort_suffix.comp -DUSE_C64=1)
omarchy_shader(argsort_f32 shaders/sort_suffix.comp -DARGSORT=1)
omarchy_shader(argsort_f16 shaders/sort_suffix.comp -DUSE_FP16=1 -DARGSORT=1)
omarchy_shader(argsort_bf16 shaders/sort_suffix.comp -DUSE_BF16=1 -DARGSORT=1)
omarchy_shader(argsort_c64 shaders/sort_suffix.comp -DUSE_C64=1 -DARGSORT=1)
omarchy_shader(sort_i32 shaders/sort_suffix.comp -DUSE_I32=1)
omarchy_shader(sort_u32 shaders/sort_suffix.comp -DUSE_U32=1)
omarchy_shader(argsort_i32 shaders/sort_suffix.comp -DUSE_I32=1 -DARGSORT=1)
omarchy_shader(argsort_u32 shaders/sort_suffix.comp -DUSE_U32=1 -DARGSORT=1)
omarchy_shader(sort_i8 shaders/sort_suffix.comp -DUSE_I8=1)
omarchy_shader(sort_u8 shaders/sort_suffix.comp -DUSE_U8=1)
omarchy_shader(sort_i16 shaders/sort_suffix.comp -DUSE_I16=1)
omarchy_shader(sort_u16 shaders/sort_suffix.comp -DUSE_U16=1)
omarchy_shader(argsort_i8 shaders/sort_suffix.comp -DUSE_I8=1 -DARGSORT=1)
omarchy_shader(argsort_u8 shaders/sort_suffix.comp -DUSE_U8=1 -DARGSORT=1)
omarchy_shader(argsort_i16 shaders/sort_suffix.comp -DUSE_I16=1 -DARGSORT=1)
omarchy_shader(argsort_u16 shaders/sort_suffix.comp -DUSE_U16=1 -DARGSORT=1)
omarchy_shader(sort_merge_f32 shaders/sort_merge.comp)
omarchy_shader(sort_merge_f16 shaders/sort_merge.comp -DUSE_FP16=1)
omarchy_shader(sort_merge_bf16 shaders/sort_merge.comp -DUSE_BF16=1)
omarchy_shader(sort_merge_i32 shaders/sort_merge.comp -DUSE_I32=1)
omarchy_shader(sort_merge_u32 shaders/sort_merge.comp -DUSE_U32=1)
omarchy_shader(argsort_merge_f32 shaders/sort_merge.comp -DARGSORT=1)
omarchy_shader(argsort_merge_f16 shaders/sort_merge.comp -DUSE_FP16=1 -DARGSORT=1)
omarchy_shader(argsort_merge_bf16 shaders/sort_merge.comp -DUSE_BF16=1 -DARGSORT=1)
omarchy_shader(argsort_merge_c64 shaders/sort_merge.comp -DUSE_C64=1 -DARGSORT=1)
omarchy_shader(argsort_merge_i32 shaders/sort_merge.comp -DUSE_I32=1 -DARGSORT=1)
omarchy_shader(argsort_merge_u32 shaders/sort_merge.comp -DUSE_U32=1 -DARGSORT=1)
omarchy_shader(argsort_radix_i32 shaders/argsort_radix.comp -DUSE_I32=1)
omarchy_shader(argsort_radix_u32 shaders/argsort_radix.comp -DUSE_U32=1)
omarchy_shader(argsort_radix_f32 shaders/argsort_radix.comp -DUSE_F32=1)
omarchy_shader(argsort_radix_f16 shaders/argsort_radix.comp -DUSE_FP16=1)
omarchy_shader(argsort_radix_bf16 shaders/argsort_radix.comp -DUSE_BF16=1)
omarchy_shader(argsort_radix_wide_f32 shaders/argsort_radix_wide.comp -DUSE_F32=1)
omarchy_shader(argsort_radix_wide_f16 shaders/argsort_radix_wide.comp -DUSE_FP16=1)
omarchy_shader(argsort_radix_wide_bf16 shaders/argsort_radix_wide.comp -DUSE_BF16=1)
omarchy_shader(argsort_radix_wide_i32 shaders/argsort_radix_wide.comp -DUSE_I32=1)
omarchy_shader(argsort_radix_wide_u32 shaders/argsort_radix_wide.comp -DUSE_U32=1)
omarchy_shader(sort_radix_i32 shaders/argsort_radix.comp -DUSE_I32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_u32 shaders/argsort_radix.comp -DUSE_U32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_f32 shaders/argsort_radix.comp -DUSE_F32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_f16 shaders/argsort_radix.comp -DUSE_FP16=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_bf16 shaders/argsort_radix.comp -DUSE_BF16=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_wide_i32 shaders/argsort_radix_wide.comp -DUSE_I32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_wide_u32 shaders/argsort_radix_wide.comp -DUSE_U32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_wide_f32 shaders/argsort_radix_wide.comp -DUSE_F32=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_wide_f16 shaders/argsort_radix_wide.comp -DUSE_FP16=1 -DSORT_VALUES=1)
omarchy_shader(sort_radix_wide_bf16 shaders/argsort_radix_wide.comp -DUSE_BF16=1 -DSORT_VALUES=1)
omarchy_shader(searchsorted_i64 shaders/searchsorted_suffix.comp -DUSE_I64=1)
omarchy_shader(elementwise_i32 shaders/int_elementwise.comp)
omarchy_shader(elementwise_u32 shaders/int_elementwise.comp -DUSE_U32=1)
omarchy_shader(elementwise_i8 shaders/int_elementwise.comp -DUSE_I8=1)
omarchy_shader(elementwise_u8 shaders/int_elementwise.comp -DUSE_U8=1)
omarchy_shader(elementwise_i16 shaders/int_elementwise.comp -DUSE_I16=1)
omarchy_shader(elementwise_u16 shaders/int_elementwise.comp -DUSE_U16=1)
omarchy_shader(elementwise_i64 shaders/int_elementwise.comp -DUSE_I64=1)
omarchy_shader(elementwise_u64 shaders/int_elementwise.comp -DUSE_U64=1)
# G18G fallback pipelines (aurora-silicon/mesa#739, omarchy-mlx#662): the
# AGX3 packer refuses the combined i64/u64 switch because it emits icmpsel
# on 16-bit register halves under register pressure. One single-op variant
# per operation keeps the packer under its limit; primitives.cpp engages
# them only after the combined pipeline's vkCreateComputePipelines fails.
foreach(op RANGE 0 18)
  omarchy_shader(elementwise_i64_g18_op${op} shaders/int_elementwise.comp
                 -DUSE_I64=1 -DG18_OP_ONLY=${op})
  omarchy_shader(elementwise_u64_g18_op${op} shaders/int_elementwise.comp
                 -DUSE_U64=1 -DG18_OP_ONLY=${op})
endforeach()
omarchy_shader(scan_f32 shaders/scan_suffix.comp)
omarchy_shader(scan_f16 shaders/scan_suffix.comp -DUSE_FP16=1)
omarchy_shader(scan_bf16 shaders/scan_suffix.comp -DUSE_BF16=1)
omarchy_shader(scan_rows_f32 shaders/scan_suffix_rows.comp)
omarchy_shader(scan_rows_f16 shaders/scan_suffix_rows.comp -DUSE_FP16=1)
omarchy_shader(scan_rows_bf16 shaders/scan_suffix_rows.comp -DUSE_BF16=1)
omarchy_shader(scan_rows_i32 shaders/scan_suffix_rows_ops.comp -DUSE_I32=1)
omarchy_shader(scan_rows_u32 shaders/scan_suffix_rows_ops.comp -DUSE_U32=1)
omarchy_shader(scan_rows_i64 shaders/scan_suffix_rows_ops.comp -DUSE_I64=1)
omarchy_shader(scan_rows_u64 shaders/scan_suffix_rows_ops.comp -DUSE_U64=1)
omarchy_shader(scan_rows_bool_sum shaders/scan_suffix_rows_ops.comp -DUSE_BOOL_SUM=1)
omarchy_shader(scan_rows_minmax_f32 shaders/scan_suffix_rows_ops.comp)
omarchy_shader(scan_rows_minmax_f16 shaders/scan_suffix_rows_ops.comp -DUSE_FP16=1)
omarchy_shader(scan_rows_minmax_bf16 shaders/scan_suffix_rows_ops.comp -DUSE_BF16=1)
omarchy_shader(searchsorted_f32 shaders/searchsorted_suffix.comp)
omarchy_shader(searchsorted_f16 shaders/searchsorted_suffix.comp -DUSE_FP16=1)
omarchy_shader(searchsorted_bf16 shaders/searchsorted_suffix.comp -DUSE_BF16=1)
omarchy_shader(searchsorted_i32 shaders/searchsorted_suffix.comp -DUSE_I32=1)
omarchy_shader(searchsorted_u32 shaders/searchsorted_suffix.comp -DUSE_U32=1)
omarchy_shader(random_bits_u32 shaders/random_bits.comp)
omarchy_shader(qmm_f32 shaders/qmm.comp)
omarchy_shader(qmm_f16 shaders/qmm.comp -DUSE_FP16=1)
omarchy_shader(qmm_bf16 shaders/qmm.comp -DUSE_BF16=1)
# FuseDecodeChains: interpreted elementwise-chain kernels (one dispatch
# per fusable compiled or eager chain).
omarchy_shader(fused_chain_f32 shaders/fused_chain.comp)
omarchy_shader(fused_chain_f16 shaders/fused_chain.comp -DUSE_FP16=1)
omarchy_shader(fused_chain_bf16 shaders/fused_chain.comp -DUSE_BF16=1)
omarchy_shader(fused_chain_f32_l128 shaders/fused_chain.comp -DLOCAL_SIZE_X=128)
omarchy_shader(fused_chain_f16_l128 shaders/fused_chain.comp -DUSE_FP16=1 -DLOCAL_SIZE_X=128)
omarchy_shader(fused_chain_bf16_l128 shaders/fused_chain.comp -DUSE_BF16=1 -DLOCAL_SIZE_X=128)
omarchy_shader(fused_chain_f32_to_bf16 shaders/fused_chain.comp -DUSE_BF16=1 -DF32_INTERMEDIATES=1)
omarchy_shader(fused_chain_f32_to_bf16_l128 shaders/fused_chain.comp -DUSE_BF16=1 -DF32_INTERMEDIATES=1 -DLOCAL_SIZE_X=128)
# DecodeGemv: dedicated matrix-vector kernels for the decode shape
# (lhs single row); qmm_vec fuses affine dequantization into the dot,
# the same shader compiled with USE_SUBGROUP=1 produces the
# subgroup-reduction variant of the per-column sum (see PROTOCOL in
# tools/subgroup-bench/ for the rationale).
omarchy_shader(qmm_vec_f32 shaders/qmm_vec.comp)
omarchy_shader(qmm_vec_f16 shaders/qmm_vec.comp -DUSE_FP16=1)
omarchy_shader(qmm_vec_bf16 shaders/qmm_vec.comp -DUSE_BF16=1)
omarchy_shader(qmm_vec_subgroup_f32 shaders/qmm_vec.comp -DUSE_SUBGROUP=1)
omarchy_shader(qmm_vec_subgroup_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1)
omarchy_shader(qmm_vec_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1)
# DecodeQ4Word: transposed affine 4-bit/group-64 GEMV with one packed word
# per lane load and one shared activation staging pass. It is opt-in until
# the M1 timing gate selects it.
# The packed-x subgroup variants run two rows per 32-lane slot (native
# qmv_fast keeps four rows per simdgroup): the x quads load once per block
# and feed both rows, the row loads sit independent in flight, and the
# per-row chain is unchanged, so the digests hold
# (private GPU-levers receipt, 2026-09-25, 16-inch M1 Max). Four slots keep 8 columns per
# workgroup, the dispatch contract (kGemvColumnsPerGroup).
omarchy_shader(qmm_vec_q4_word_f32 shaders/qmm_vec.comp -DQMM_VEC_Q4_WORD=1)
omarchy_shader(qmm_vec_q4_word_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DQMM_VEC_Q4_WORD=1)
omarchy_shader(qmm_vec_q4_word_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1)
omarchy_shader(qmm_vec_q4_word_subgroup_f32 shaders/qmm_vec.comp -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1)
omarchy_shader(qmm_vec_q4_word_subgroup_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4)
omarchy_shader(qmm_vec_q4_word_subgroup_f16_r2s4w2 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4)
# 4-bit group-128 variant of the bf16 word subgroup decode GEMV (scale/bias stride K/128).
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_g128 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQGROUP=128 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4)
# Decode column-geometry variants (MLX_OMARCHY_QMM_GEOM=<rows>x<slots>): same per-column chain, other columns per workgroup and threads per workgroup.
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_FAST_ONLY=1 -DQMM_Q4_MIDSB=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r1s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast_b1 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s16w2_fast_midsb_b1 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1 -DQMM_FAST_ONLY=1 -DQMM_Q4_MIDSB=1 -DQMM_WORD_BATCH1=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s4w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_convres_epi shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1 -DQMM_VEC_INKLING_CONVRES=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s32w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_W2_UPFRONT=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_b1 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_WORD_BATCH1=1)
# Decode column-geometry variants (MLX_OMARCHY_QMM_GEOM=<rows>x<slots>): same per-column chain, other columns per workgroup and threads per workgroup.
# Batch-shared decode GEMV (default on, MLX_OMARCHY_QMV_BATCH=0 disables): up to four x rows
# against one 2D weight, weight words read once per block.
omarchy_shader(qmm_vec_q4_word_subgroup_batch4_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=4 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch4_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=4 -DQMM_BATCH_1W_ONLY=1)
# f32 batch-shared GEMV builds (QMM_BATCH_F32: scalar f32 x loads, same
# per-row chain bit for bit as QmmVecQ4WordSubgroupF32). Mirror of the bf16
# batch family minus the separate-file W2S4/LowReg/xstage variants, which
# stay bf16-only.
omarchy_shader(qmm_vec_q4_word_subgroup_batch4_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=4 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch4_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=4 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=8 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=8 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch5_r2s8_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=5 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch5_r2s8_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=5 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch6_r2s8_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=6 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch6_r2s8_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=6 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch7_r2s8_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=7 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch7_r2s8_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=7 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_w1_f32 shaders/qmm_vec.comp -DQMM_BATCH_F32=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_batch2_w2_s4_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=2 -DSLOTS_PER_GROUP=4u)
omarchy_shader(qmm_vec_q4_batch3_w2_s4_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=3 -DSLOTS_PER_GROUP=4u)
omarchy_shader(qmm_vec_q4_batch4_w2_s4_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=4 -DSLOTS_PER_GROUP=4u)
# Small-row decode (default on, MLX_OMARCHY_QMM_ROWS=0 disables): up to eight
# rows of one [R, K] activation against one 2D weight, weight words read once
# per block; m in 9..16 runs as two host passes of <= 8.
omarchy_shader(qmm_vec_q4_word_subgroup_rows8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_ROWS=8)
# Per-member rope epilogue: the Rows8 single-weight column carrying the
# same fused RMSNorm+RoPE tail as the multi-token epilogue, one dispatch
# per group member so the member dot keeps the Rows8 kernel.
omarchy_shader(qmm_vec_q4_word_subgroup_rows8_rope_epi_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_ROWS=8 -DQMM_VEC_ROPE_EPI=1)
# Tensor/MMA row routing (default off, MLX_OMARCHY_QMM_MMA_ROWS=1 arms):
# a non-batched bf16 q4/g64 transposed call with 4..16 rows and
# K >= 512 % 128 == 0, N >= 512 % 16 == 0, N*K >= 2^21 skips this row
# chain (and the short-pass GEMV) for the cooperative-matrix tile, where
# the coopmat route is reachable. Not bit-identical to the row chain.
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=8 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_BATCH=8 -DQMM_BATCH_1W_ONLY=1)
# Wide 256-lane (R2S8, 16 cols/WG) exact-row batch-5..8 bf16 decode GEMV
# builds: zero inner-loop batch branches and exact accumulator count per row
# count, bit-identical to single-row QmmVecQ4WordSubgroupBF16.
omarchy_shader(qmm_vec_q8_g64_batch2_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q8_g64_batch3_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q8_g64_batch4_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q8_g64_batch5_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q8_g64_batch6_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q8_g64_batch7_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q8_g64_batch8_bf16 shaders/qmm_vec_q8_batch.comp -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q8_g32_batch2_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q8_g32_batch3_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q8_g32_batch4_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q8_g32_batch5_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q8_g32_batch6_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q8_g32_batch7_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q8_g32_batch8_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=32 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q8_g128_batch2_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q8_g128_batch3_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q8_g128_batch4_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q8_g128_batch5_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q8_g128_batch6_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q8_g128_batch7_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q8_g128_batch8_bf16 shaders/qmm_vec_q8_batch.comp -DQGROUP=128 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q8_g32_batch2_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q8_g32_batch3_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q8_g32_batch4_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q8_g32_batch5_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q8_g32_batch6_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q8_g32_batch7_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q8_g32_batch8_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q8_g64_batch2_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q8_g64_batch3_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q8_g64_batch4_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q8_g64_batch5_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q8_g64_batch6_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q8_g64_batch7_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q8_g64_batch8_f16 shaders/qmm_vec_q8_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=8)
# Exact-row pre-unpacked affine Q4 group-32 and group-128 bf16 batch-2..8 GEMV
# (0-ULP bit-identical per row to M=1 QmmVecWordSubgroupBF16Q4G32 / QmmVecQ4WordSubgroupBF16G128).
omarchy_shader(qmm_vec_q4_g32_batch2_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q4_g32_batch3_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q4_g32_batch4_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q4_g32_batch5_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q4_g32_batch6_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q4_g32_batch7_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q4_g32_batch8_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=32 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q4_g128_batch2_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q4_g128_batch3_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q4_g128_batch4_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q4_g128_batch5_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q4_g128_batch6_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q4_g128_batch7_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q4_g128_batch8_bf16 shaders/qmm_vec_q4_group_batch.comp -DQGROUP=128 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q4_g64_batch2_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q4_g64_batch3_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q4_g64_batch4_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q4_g64_batch5_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q4_g64_batch6_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q4_g64_batch7_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q4_g64_batch8_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=64 -DBATCH_ROWS=8)
# Exact-row pre-unpacked affine 2-bit and 3-bit (group 32/64/128) bf16
# batch-2..8 GEMV (0-ULP bit-identical to QmmVecQ{2,3}WordSubgroupBF16).
omarchy_shader(qmm_vec_q2_batch2_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q2_batch3_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q2_batch4_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q2_batch5_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q2_batch6_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q2_batch7_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q2_batch8_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=2 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q3_batch2_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q3_batch3_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q3_batch4_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q3_batch5_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q3_batch6_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q3_batch7_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q3_batch8_bf16 shaders/qmm_vec_q23_batch.comp -DQBITS=3 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q4_g32_batch2_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q4_g32_batch3_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q4_g32_batch4_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q4_g32_batch5_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q4_g32_batch6_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q4_g32_batch7_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q4_g32_batch8_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=32 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q4_g128_batch1_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=1)
omarchy_shader(qmm_vec_q4_g128_batch2_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_q4_g128_batch3_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_q4_g128_batch4_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_q4_g128_batch5_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_q4_g128_batch6_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_q4_g128_batch7_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_q4_g128_batch8_f16 shaders/qmm_vec_q4_group_batch.comp -DUSE_FP16=1 -DQGROUP=128 -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_q4_word_subgroup_batch5_r2s8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=5 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch5_r2s8_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=5 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch6_r2s8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=6 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch6_r2s8_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=6 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch7_r2s8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=7 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch7_r2s8_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=7 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_xs_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1 -DQMM_BATCH_XSTAGE=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_f16xs_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1 -DQMM_BATCH_F16XS=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch8_r2s8_w1_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_BATCH=8 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_1W_ONLY=1)
# Four-column exact batch for 2-3 rows (MLX_OMARCHY_QMV_BATCH_R4): the R2S8 per-row
# chain with four output columns per 32-lane slot.
omarchy_shader(qmm_vec_q4_word_subgroup_batch2_r4s4_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=4 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_VEC_BATCH=2 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1 -DQMM_BATCH_R4=1)
omarchy_shader(qmm_vec_q4_word_subgroup_batch3_r4s4_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=4 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_VEC_BATCH=3 -DQMM_BATCH_EXACT=1 -DQMM_BATCH_2W_ONLY=1 -DQMM_BATCH_R4=1)
# Multi-row word decode kernel for 4-bit group 32, 8-bit group 64 and
# 8-bit group 32 affine weights (QBITS/QGROUP in qmm_vec.comp); the
# 4-bit group-64 builds above are unchanged.
omarchy_shader(qmm_vec_word_subgroup_f16_q4g32 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQGROUP=32)
omarchy_shader(qmm_vec_word_subgroup_bf16_q4g32 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQGROUP=32)
omarchy_shader(qmm_vec_word_subgroup_f16_q8g64 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQBITS=8)
omarchy_shader(qmm_vec_word_subgroup_bf16_q8g64 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQBITS=8)
omarchy_shader(qmm_vec_word_subgroup_f16_q8g32 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_vec_word_subgroup_bf16_q8g32 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_vec_word_subgroup_bf16_q8g128 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQBITS=8 -DQGROUP=128 -DQMM_W2=1)
omarchy_shader(qmm_vec_word_subgroup_bf16_q8g64_r2s16w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQBITS=8 -DQGROUP=64 -DQMM_W2=1)
omarchy_shader(qmm_vec_word_subgroup_bf16_q8g32_r2s16w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQBITS=8 -DQGROUP=32 -DQMM_W2=1)
# Single-row word-decode columns for 2/3-bit affine weights
# (QMM_VEC_Q2_WORD / QMM_VEC_Q3_WORD): a word pair (q2) or triple (q3)
# per 32-element lane step replaces the scalar path's per-element word
# reads and byte extracts.
omarchy_shader(qmm_vec_q2_word_subgroup_f32 shaders/qmm_vec.comp -DUSE_SUBGROUP=1 -DQMM_VEC_Q2_WORD=1)
omarchy_shader(qmm_vec_q2_word_subgroup_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q2_WORD=1)
omarchy_shader(qmm_vec_q2_word_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q2_WORD=1)
omarchy_shader(qmm_vec_q3_word_subgroup_f32 shaders/qmm_vec.comp -DUSE_SUBGROUP=1 -DQMM_VEC_Q3_WORD=1)
omarchy_shader(qmm_vec_q3_word_subgroup_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q3_WORD=1)
omarchy_shader(qmm_vec_q3_word_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q3_WORD=1)
# DecodeFusion: the same Q4 word chain against up to three weights per
# dispatch with an optional fused Add epilogue (QMM_VEC_MULTI).
omarchy_shader(qmm_vec_q4_multi_f32 shaders/qmm_vec.comp -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1)
omarchy_shader(qmm_vec_q4_multi_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1)
omarchy_shader(qmm_vec_q4_multi_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_f32 shaders/qmm_vec.comp -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_f16 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4)
omarchy_shader(qmm_vec_q4_multi_subgroup_f16_r2s4w2 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_f16_r2s8w2 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16kcont shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_KCONT=1)
# 16-lane subgroup on the kcont multi column (PAR-40 B60 screen
# winner): pairs with a requiredSubgroupSize=16 pipeline on drivers
# whose size-control range admits 16.
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16kconts16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_KCONT=1 -DQMM_LANES=16)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s4w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m0 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_MULTI_MEMBER=0)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m1 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_MULTI_MEMBER=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_MULTI_MEMBER=2)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m3 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_MULTI_MEMBER=3)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_FAST_ONLY=1 -DQMM_W2_UPFIFO=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_3w shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_FAST_ONLY=1 -DQMM_W2_UPFIFO=1 -DQMM_MULTI_3W=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s19w2_fast_3w shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=19 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_FAST_ONLY=1 -DQMM_W2_UPFIFO=1 -DQMM_MULTI_3W=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast_3m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_3M_PLAIN=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast_3m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_3M_PLAIN=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast_3m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_3M_PLAIN=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r4s8w2_up_fast_3m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=4 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_3M_PLAIN=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s31w2_up_fast_3m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=31 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_3M_PLAIN=1)
omarchy_shader(qmm_vec_q4_multi_subgroup_bf16_r2s15w2_up_fast_4m shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=15 -DQMM_W2=1 -DQMM_VEC_NO_SWIGLU=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_MULTI_4M_PLAIN=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s8w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s16w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s19w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=19 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s32w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
# _p2 pipelines the non-UPFRONT W2 k-walk only: the serial build lacks
# QMM_W2_UPFRONT, so row-level Q4_ROWS loads are not double-buffered.
omarchy_shader(qmm_vec_q4_swiglu_bf16_r2s32w2_fast_p2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_W2=1 -DQMM_FAST_ONLY=1 -DQMM_W2_PIPE=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r1s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r1s8w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r1s4w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=4 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_swiglu_bf16_r1s4w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_SWIGLU=1 -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=4 -DQMM_W2=1 -DQMM_FAST_ONLY=1)
omarchy_shader(qmm_vec_q4_multi_outgate_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_OUTGATE=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_VEC_RESNORM=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_RESNORM=1 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_resnorm_f16_r2s8 shaders/qmm_vec.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_RESNORM=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s16w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d2048 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D2048=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d4096 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=16 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D4096=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d2048 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D2048=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D4096=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_W2_PIPE=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D4096=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s31w2_fast_d4096_t512 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=31 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D4096=1 -DQMM_RESNORM_D4096_512T=1)
omarchy_shader(qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096_midsb shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=32 -DQMM_VEC_RESNORM=1 -DQMM_RESNORM_VEC4=1 -DQMM_W2=1 -DQMM_Q4_MIDSB=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_EPI_HOIST=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_D4096=1 -DQMM_RESNORM_D4096_512T=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s8w2_vec shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_RESNORM_VEC=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s19w2_vec shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=19 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_RESNORM_VEC=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_RESNORM_VEC=1 -DQMM_FAST_ONLY=1 -DQMM_Q4_MIDSB=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_VEC_REG_V4=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=10 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_RESNORM_VEC=1 -DQMM_FAST_ONLY=1 -DQMM_Q4_MIDSB=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_VEC_REG_V4=1 -DQMM_RESNORM_D2560_S10=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s20w2_vec_up_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=20 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_RESNORM_VEC=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_VEC_REG_V4=1 -DQMM_RESNORM_D2560_S10=1)
omarchy_shader(qmm_vec_q4_resnorm_bf16_r2s19w2_vec_up_fast shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=19 -DQMM_VEC_RESNORM=1 -DQMM_W2=1 -DQMM_W2_UPFRONT=1 -DQMM_RESNORM_VEC=1 -DQMM_FAST_ONLY=1 -DQMM_RESNORM_PACK32=1 -DQMM_RESNORM_VEC_REG_V4=1 -DQMM_RESNORM_D2560_S10=1)
omarchy_shader(qmm_vec_q4_outgate_resnorm_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_OUTGATE=1 -DQMM_VEC_RESNORM=1)
omarchy_shader(qmm_vec_q4_outgate_resnorm_bf16_r2s8w2 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=8 -DQMM_VEC_OUTGATE=1 -DQMM_VEC_RESNORM=1 -DQMM_W2=1)
# Multi-token (verify / small-batch) variants: the multi column with the
# token dimension inside the k walk; params.matrix_m carries the live
# token count 1..M_TOKENS. Per-row bit-identical to the single-token
# column (same quad order, same reduction, same rounding).
omarchy_shader(qmm_vec_q4_multi_token4_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_TOKENS=1 -DM_TOKENS=4)
omarchy_shader(qmm_vec_q4_multi_token16_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_TOKENS=1 -DM_TOKENS=16)
# Plain (tree-reduction) twins of the token column: the same chain for
# devices without the arithmetic subgroup ops (software drivers); the dev
# box bit-identity gate runs on these.
omarchy_shader(qmm_vec_q4_multi_token4_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DQMM_VEC_TOKENS=1 -DM_TOKENS=4)
omarchy_shader(qmm_vec_q4_multi_token16_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DQMM_VEC_TOKENS=1 -DM_TOKENS=16)
# token8: the shipped multi-token geometry - rows 5..8 run one token8
# pass, rows 9..16 run two (the token16 unroll miscompiles on AGX).
omarchy_shader(qmm_vec_q4_multi_token8_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_TOKENS=1 -DM_TOKENS=8)
omarchy_shader(qmm_vec_q4_multi_token8_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DQMM_VEC_TOKENS=1 -DM_TOKENS=8)
# Token4 + residual-norm epilogue: the token column's single-member
# group carries sum0 materialized and the last finishing workgroup
# norms every live token row (bit-identical to the eager
# 256-thread-per-row Apple norm via a two-virtual-lane emulation on the
# 128-thread workgroup). Bindings 25..27 ride above the weight slots.
omarchy_shader(qmm_vec_q4_multi_token4_resnorm_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_TOKENS=1 -DM_TOKENS=4 -DQMM_VEC_RESNORM=1)
# Fused RMSNorm+RoPE epilogue on the same token4 multi column: the last
# finishing workgroup norms and rotates the Q/K member rows for the
# layer's two fused-norm ropes (bit-identical to the standalone
# FastRopeNormBF16 row math), storing queries into the rope's buffer
# and keys through the pair's KV window. Epilogue bindings ride the
# free weight slots 19..24 of a <=3-member group.
omarchy_shader(qmm_vec_q4_multi_token4_rope_epi_subgroup_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_MULTI=1 -DROWS_PER_SLOT=2 -DSLOTS_PER_GROUP=4 -DQMM_VEC_TOKENS=1 -DM_TOKENS=4 -DQMM_VEC_ROPE_EPI=1)
# Greedy-argmax decode head: bounds, survivors, and flagged full path
# around the same Q4 word subgroup column (QMM_VEC_GREEDY).
omarchy_shader(qmm_vec_greedy_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_GREEDY=1)
# Fused greedy head on the non-subgroup Q4 word column: per-chunk QMV +
# logsumexp partials + near-max candidates, one-workgroup final select
# (QMM_VEC_GREEDY_WORD, operations 0/1).
omarchy_shader(qmm_vec_greedy_word_bf16 shaders/qmm_vec.comp -DUSE_BF16=1 -DQMM_VEC_Q4_WORD=1 -DQMM_VEC_GREEDY_WORD=1)
# Bonsai 1-bit affine decode (M=1, decode), uint8 packed weights
# (8 values/byte). The Bonsai extension's qmv_fast kernel; omarchy's
# stock qmm_vec.comp q4 word path reads uint32 and cannot index into
# the 8/byte layout, so this is a separate shader. Subgroup reduction
# is the landed default (Honeykrisp gen-15+ reports subgroupSize==32);
# the tree fallback compiles for the capability-report gate (see
# BonsaiQ1QmvTree* in compute.h).
omarchy_shader(bonsai_q1_qmv_subgroup_f32 shaders/bonsai_qmv_q1.comp -DUSE_SUBGROUP=1)
omarchy_shader(bonsai_q1_qmv_subgroup_f16 shaders/bonsai_qmv_q1.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1)
omarchy_shader(bonsai_q1_qmv_subgroup_bf16 shaders/bonsai_qmv_q1.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1)
omarchy_shader(bonsai_q1_qmv_tree_f32 shaders/bonsai_qmv_q1.comp)
omarchy_shader(bonsai_q1_qmv_tree_f16 shaders/bonsai_qmv_q1.comp -DUSE_FP16=1)
omarchy_shader(bonsai_q1_qmv_tree_bf16 shaders/bonsai_qmv_q1.comp -DUSE_BF16=1)
# Bonsai 1-bit affine dequantize (uint8 -> dtype), Bonsai native pack.
omarchy_shader(bonsai_q1_dequant_f32 shaders/bonsai_dequant_q1.comp)
omarchy_shader(bonsai_q1_dequant_f16 shaders/bonsai_dequant_q1.comp -DUSE_FP16=1)
omarchy_shader(bonsai_q1_dequant_bf16 shaders/bonsai_dequant_q1.comp -DUSE_BF16=1)
# Bonsai small-batch decode (M=2..5). The bit-width rides in
# params.operation (1 or 2); pack factor derives from it. Subgroup
# reduction only; tree path compiles out as out-of-scope (decode is
# by-row and not the bottleneck at M=2..5).
omarchy_shader(bonsai_qmv_wide_subgroup_bf16_r2 shaders/bonsai_qmv_wide.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=2)
omarchy_shader(bonsai_qmv_wide_subgroup_bf16_r3 shaders/bonsai_qmv_wide.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=3)
omarchy_shader(bonsai_qmv_wide_subgroup_bf16_r4 shaders/bonsai_qmv_wide.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=4)
omarchy_shader(bonsai_qmv_wide_subgroup_bf16_r5 shaders/bonsai_qmv_wide.comp -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=5)
omarchy_shader(bonsai_qmv_wide_subgroup_f16_r2 shaders/bonsai_qmv_wide.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=2)
omarchy_shader(bonsai_qmv_wide_subgroup_f16_r3 shaders/bonsai_qmv_wide.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=3)
omarchy_shader(bonsai_qmv_wide_subgroup_f16_r4 shaders/bonsai_qmv_wide.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=4)
omarchy_shader(bonsai_qmv_wide_subgroup_f16_r5 shaders/bonsai_qmv_wide.comp -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DROWS_PER_SLOT=5)
omarchy_shader(sdpa_decode_native_f16 shaders/sdpa_decode_native.comp)
omarchy_shader(sdpa_decode_native_bf16 shaders/sdpa_decode_native.comp -DBF16_IO=1)
omarchy_shader(sdpa_decode_native_bf16_hd256 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=256)
# Attn128: the composition-exact bf16 arm compiles per query width; the f16
# arm compiles per 64-wide dim-pair count (PAIRS), so head_dim 128 has an
# f16 twin and every multiple of 32 up to 256 has a bf16 twin.
omarchy_shader(sdpa_decode_native_bf16_hd32 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=32)
omarchy_shader(sdpa_decode_native_bf16_hd96 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=96)
omarchy_shader(sdpa_decode_native_bf16_hd128 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=128)
omarchy_shader(sdpa_decode_masked_bf16_hd128 shaders/sdpa_decode_native.comp
               -DBF16_IO=1 -DSDPA_DIM=128 -DSDPA_MASK=1)
# Multi-token verify rows (q_len 2..16, causal, bf16): one workgroup per
# (head, row); each row runs the single-query arm over its visible key
# prefix, so every row is bit-identical to that row decoded alone.
omarchy_shader(sdpa_decode_rows_bf16_hd128 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=128 -DSDPA_ROWS=1)
# Attn128 long-L prefill: flash-style online-softmax bf16 SDPA
# (shaders/sdpa_prefill_flash.comp); hd128 first (H3 joint attention).
omarchy_shader(sdpa_prefill_flash_bf16_hd128 shaders/sdpa_prefill_flash.comp -DSDPA_HD=128)
omarchy_shader(sdpa_decode_native_bf16_hd160 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=160)
omarchy_shader(sdpa_decode_native_bf16_hd192 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=192)
omarchy_shader(sdpa_decode_native_bf16_hd224 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=224)
omarchy_shader(sdpa_decode_native_outgate_bf16 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd32 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=32 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd96 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=96 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd128 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=128 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd160 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=160 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd192 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=192 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd224 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=224 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_outgate_bf16_hd256 shaders/sdpa_decode_native.comp -DBF16_IO=1 -DSDPA_DIM=256 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_native_rope_outgate_bf16_hd256 shaders/sdpa_decode_native_rope.comp)
omarchy_shader(sdpa_decode_native_f16_hd128 shaders/sdpa_decode_native.comp -DSDPA_DIM=128)
omarchy_shader(sdpa_decode_native_p1_f16 shaders/sdpa_decode_native_p1.comp)
omarchy_shader(sdpa_decode_native_p2_f16 shaders/sdpa_decode_native_p2.comp)
omarchy_shader(sdpa_decode_native_p1_f16_hd128 shaders/sdpa_decode_native_p1.comp -DSDPA_DIM=128)
omarchy_shader(sdpa_decode_native_p2_f16_hd128 shaders/sdpa_decode_native_p2.comp -DSDPA_DIM=128)
omarchy_shader(sdpa_decode_split_p1_g1 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=1)
omarchy_shader(sdpa_decode_split_p1_g2 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=2)
omarchy_shader(sdpa_decode_split_p1_g4 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_p1_g8 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=8)
omarchy_shader(sdpa_decode_split_p1_g1_qrope shaders/sdpa_decode_split_p1.comp -DSPLIT_R=1 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1_g2_qrope shaders/sdpa_decode_split_p1.comp -DSPLIT_R=2 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1_g4_qrope shaders/sdpa_decode_split_p1.comp -DSPLIT_R=4 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1_g8_qrope shaders/sdpa_decode_split_p1.comp -DSPLIT_R=8 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1_g3 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=3)
omarchy_shader(sdpa_decode_split_p1_g5 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=5)
omarchy_shader(sdpa_decode_split_p1_g6 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=6)
omarchy_shader(sdpa_decode_split_p1_g7 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=7)
omarchy_shader(sdpa_decode_split_p1v_g1 shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=1)
omarchy_shader(sdpa_decode_split_p1v_g2 shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=2)
omarchy_shader(sdpa_decode_split_p1v_g4 shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_p1v_g8 shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=8)
omarchy_shader(sdpa_decode_split_p2 shaders/sdpa_decode_split_p2.comp)
omarchy_shader(sdpa_decode_split_p1v_bk64 shaders/sdpa_decode_split_p1v_bk64.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_p1v_bk64_qrope shaders/sdpa_decode_split_p1v_bk64.comp -DSPLIT_R=4 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1m_g4 shaders/sdpa_decode_split_p1m.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_p2_bk64 shaders/sdpa_decode_split_p2.comp -DBK_KEYS=64)
omarchy_shader(sdpa_decode_onedisp_bf16_hd128 shaders/sdpa_decode_onedisp.comp)
omarchy_shader(sdpa_decode_split_p1_hd256_g1 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=1 -DHD=256)
omarchy_shader(sdpa_decode_split_p1_hd256_g2 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=2 -DHD=256)
omarchy_shader(sdpa_decode_split_p1_hd256_g4 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=4 -DHD=256)
omarchy_shader(sdpa_decode_split_p1_hd256_g4_qrope shaders/sdpa_decode_split_p1.comp -DSPLIT_R=4 -DHD=256 -DSDPA_QROPE=1)
omarchy_shader(sdpa_decode_split_p1_hd256_g4_qrope_apple shaders/sdpa_decode_split_p1.comp -DSPLIT_R=4 -DHD=256 -DSDPA_QROPE=1 -DAPPLE_REDUCTION=1)
omarchy_shader(sdpa_decode_split_p1_hd256_g8 shaders/sdpa_decode_split_p1.comp -DSPLIT_R=8 -DHD=256)
omarchy_shader(sdpa_decode_split_p2_hd256 shaders/sdpa_decode_split_p2.comp -DHD=256)
omarchy_shader(sdpa_decode_split_p1v_hd256_g4 shaders/sdpa_decode_split_p1v.comp -DSPLIT_R=4 -DHD=256)
omarchy_shader(sdpa_decode_split_p1kv_bk32_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=128 -DBK_KEYS=32)
omarchy_shader(sdpa_decode_split_p1kv_bk64_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=128 -DBK_KEYS=64)
omarchy_shader(sdpa_decode_split_p1kv_bk128_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=128 -DBK_KEYS=128)
omarchy_shader(sdpa_decode_split_p2_bk32 shaders/sdpa_decode_split_p2.comp -DBK_KEYS=32)
omarchy_shader(sdpa_decode_split_p1kv_hd256_bk32_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=256 -DBK_KEYS=32)
omarchy_shader(sdpa_decode_split_p1kv_hd256_bk64_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=256 -DBK_KEYS=64)
omarchy_shader(sdpa_decode_split_p1kv_hd256_bk128_g4 shaders/sdpa_decode_split_p1kv.comp -DSPLIT_R=4 -DHD=256 -DBK_KEYS=128)
omarchy_shader(sdpa_decode_split_p2_hd256_bk32 shaders/sdpa_decode_split_p2.comp -DHD=256 -DBK_KEYS=32)
omarchy_shader(sdpa_decode_split_p2_hd256_bk64 shaders/sdpa_decode_split_p2.comp -DHD=256 -DBK_KEYS=64)
omarchy_shader(sdpa_decode_online_sg32_bf16_hd128 shaders/sdpa_decode_online.comp -DSUBGROUPS=32 -DHD=128)
omarchy_shader(sdpa_decode_online_mask_sinks_sg32_bf16_hd128 shaders/sdpa_decode_online.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_MASK_SINKS=1)
omarchy_shader(sdpa_decode_online_q8_mask_sinks_sg32_bf16_hd128 shaders/sdpa_decode_online_q8.comp -DSUBGROUPS=32)
omarchy_shader(sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128 shaders/sdpa_decode_online_q4.comp -DSUBGROUPS=32)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128_g13c shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_G13C_FAST=1 -DSDPA_G13C_BLK=2)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b4 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_G13C_FAST=1 -DSDPA_G13C_BLK=4)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b6 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_G13C_FAST=1 -DSDPA_G13C_BLK=6)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b8 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_G13C_FAST=1 -DSDPA_G13C_BLK=8)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd128 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd128_g13c shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_OUTGATE=1 -DSDPA_G13C_FAST=1)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd256 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd256_fast shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_HD256_FAST=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd256 shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd256_fast shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1 -DSDPA_HD256_FAST=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1 -DSDPA_SPLIT_K=1)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd128_coh shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_COHERENT_KV=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd128_coh shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_OUTGATE=1 -DSDPA_COHERENT_KV=1)
omarchy_shader(sdpa_decode_online_rope_sg32_bf16_hd256_coh shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_COHERENT_KV=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd256_coh shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1 -DSDPA_COHERENT_KV=1)
omarchy_shader(sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split_coh shaders/sdpa_decode_online_rope.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1 -DSDPA_SPLIT_K=1 -DSDPA_COHERENT_KV=1)
omarchy_shader(sdpa_decode_online_sg32_bf16_hd256 shaders/sdpa_decode_online.comp -DSUBGROUPS=32 -DHD=256)
omarchy_shader(sdpa_decode_indexed_sg32_bf16_hd256 shaders/sdpa_decode_indexed.comp -DSUBGROUPS=32 -DHD=256)
omarchy_shader(indexer_score_bf16 shaders/indexer_score.comp -DBK_BF16=1)
omarchy_shader(indexer_score_f32 shaders/indexer_score.comp)
omarchy_shader(indexer_expand shaders/indexer_expand.comp)
omarchy_shader(sdpa_decode_online_sg16_bf16_hd256 shaders/sdpa_decode_online.comp -DSUBGROUPS=16 -DHD=256)
omarchy_shader(sdpa_decode_online_outgate_sg32_bf16_hd128 shaders/sdpa_decode_online.comp -DSUBGROUPS=32 -DHD=128 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_online_outgate_sg32_bf16_hd256 shaders/sdpa_decode_online.comp -DSUBGROUPS=32 -DHD=256 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_online_outgate_sg16_bf16_hd256 shaders/sdpa_decode_online.comp -DSUBGROUPS=16 -DHD=256 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_split_p2_outgate_hd128 shaders/sdpa_decode_split_p2.comp -DHD=128 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_split_p2_outgate_hd256 shaders/sdpa_decode_split_p2.comp -DHD=256 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_split_p2_outgate_hd256_bk32 shaders/sdpa_decode_split_p2.comp -DHD=256 -DBK_KEYS=32 -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_split_p2_outgate_hd256_bk64 shaders/sdpa_decode_split_p2.comp -DHD=256 -DBK_KEYS=64 -DSDPA_OUTGATE=1)
# Attn128: one-dispatch small-k wide-row value Partition (the mx.topk route).
omarchy_shader(partition_smallk_f32 shaders/partition_smallk.comp)
omarchy_shader(partition_smallk_f16 shaders/partition_smallk.comp -DF16_IO=1)
omarchy_shader(partition_smallk_bf16 shaders/partition_smallk.comp -DBF16_IO=1)
omarchy_shader(partition_smallk_i32 shaders/partition_smallk.comp -DI32_IO=1)
omarchy_shader(partition_smallk_u32 shaders/partition_smallk.comp -DU32_IO=1)
omarchy_shader(partition_smallk_arg_f32 shaders/partition_smallk_arg.comp)
omarchy_shader(partition_smallk_arg_f16 shaders/partition_smallk_arg.comp -DF16_IO=1)
omarchy_shader(partition_smallk_arg_bf16 shaders/partition_smallk_arg.comp -DBF16_IO=1)
omarchy_shader(partition_smallk_arg_i32 shaders/partition_smallk_arg.comp -DI32_IO=1)
omarchy_shader(partition_smallk_arg_u32 shaders/partition_smallk_arg.comp -DU32_IO=1)
omarchy_shader(gated_delta_decode_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1)
omarchy_shader(gated_delta_decode_perrow_bf16 shaders/gated_delta_decode_perrow.comp -DQKV_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pf_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pfw_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_PF_WIDE=1)
# Fused GDN decode conv + gated-delta step (fast::gdn_conv_delta_update), default order, equal head counts.
omarchy_shader(gated_delta_decode_perrow_pf_conv_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_CONV_FUSED=1)
omarchy_shader(gated_delta_decode_perrow_pfw_conv_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_PF_WIDE=1 -DGDN_CONV_FUSED=1)
# ... and with the gated-norm (rms_norm_gated) epilogue folded in.
omarchy_shader(gated_delta_decode_perrow_pf_conv_norm_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_CONV_FUSED=1 -DGDN_NORM_FUSED=1)
omarchy_shader(gated_delta_decode_perrow_pfw_conv_norm_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_PF_WIDE=1 -DGDN_CONV_FUSED=1 -DGDN_NORM_FUSED=1)
# ... and for unequal key/value head counts (native GQA key-head index in the conv prologue).
omarchy_shader(gated_delta_decode_perrow_pf_conv_gqa_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_CONV_FUSED=1 -DGDN_NATIVE_GQA_INDEX=1)
omarchy_shader(gated_delta_decode_perrow_pf_conv_norm_gqa_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_CONV_FUSED=1 -DGDN_NORM_FUSED=1 -DGDN_NATIVE_GQA_INDEX=1)
# Coalesced-state fused GDN decode conv + gated-delta + gated-RMSNorm (1024 threads, 32 SGs, 4 rows/SG).
omarchy_shader(gated_delta_decode_conv_norm_bf16_sg32 shaders/gated_delta_decode_conv_coalesced.comp)
omarchy_shader(gated_delta_decode_conv_norm_bf16_sg32_fast shaders/gated_delta_decode_conv_coalesced.comp -DGDN_SG32_FAST=1 -DGDN_POW2_TRIM=1)
omarchy_shader(gated_delta_decode_conv_norm_split4_bf16_sg32_fast shaders/gated_delta_decode_conv_coalesced.comp -DGDN_SG32_FAST=1 -DGDN_POW2_TRIM=1 -DGDN_DVSPLIT4=1)
omarchy_shader(gdn_norm_apply_bf16_sg32 shaders/gdn_norm_apply_bf16_sg32.comp)
omarchy_shader(hc_mix_down_gate shaders/hc_mix_down_gate.comp)
omarchy_shader(hc_mix_down_gate_q4 shaders/hc_mix_down_gate_q4.comp)
omarchy_shader(hc_mix_up_combine shaders/hc_mix_up_combine.comp)
omarchy_shader(hc_mix_up_combine_q4 shaders/hc_mix_up_combine_q4.comp)
omarchy_shader(hc_inject shaders/hc_inject.comp)
omarchy_shader(moe_shared_residual shaders/moe_shared_residual.comp)
omarchy_shader(gated_delta_decode_conv_norm_ba_bf16_sg32 shaders/gated_delta_decode_conv_coalesced.comp -DGDN_INPROJ_BA_FUSED=1)
# Coalesced-state standalone GDN decode (Dk == Dv == 128, f32 state, bf16/f32 A_log, native GQA; 1024 threads, 32 SGs).
omarchy_shader(gated_delta_decode_bf16_sg32 shaders/gated_delta_decode_coalesced.comp)
omarchy_shader(gated_delta_decode_composed_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1)
omarchy_shader(gated_delta_decode_gqa_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1 -DGDN_NATIVE_GQA_INDEX=1)
omarchy_shader(gated_delta_decode_state_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_gqa_state_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1 -DGDN_NATIVE_GQA_INDEX=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_composed_state_bf16 shaders/gated_delta_decode.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_state_bf16 shaders/gated_delta_decode_perrow.comp -DQKV_BF16=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_composed_state_bf16 shaders/gated_delta_decode_perrow.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pf_state_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pfw_state_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_PF_WIDE=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pf_composed_state_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_pf_composed_gqa_state_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1 -DGDN_NATIVE_GQA_INDEX=1 -DSTATE_BF16=1)
omarchy_shader(gated_delta_decode_perrow_composed_bf16 shaders/gated_delta_decode_perrow.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1)
omarchy_shader(gated_delta_decode_perrow_pf_composed_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1)
omarchy_shader(gated_delta_decode_perrow_pf_composed_gqa_bf16 shaders/gated_delta_decode_perrow_pf.comp -DQKV_BF16=1 -DGDN_COMPOSED_ORDER=1 -DGDN_NATIVE_GQA_INDEX=1)
omarchy_shader(gated_delta_prefill_bf16 shaders/gated_delta_prefill.comp)
omarchy_shader(gated_delta_prefill_coopmat_bf16 shaders/gated_delta_prefill_coopmat.comp)
omarchy_shader(
    gated_delta_prefill_coopmat_batch_bf16
    shaders/gated_delta_prefill_coopmat_batch.comp)
# Two-dispatch split of the batch coopmat prefill kernel (default ON;
# kill switch MLX_OMARCHY_GDN_SPLIT=0). Pass A parallel state-independent
# precompute + pass B serial recurrence; bit-identical to the batch kernel.
omarchy_shader(
    gated_delta_prefill_coopmat_split_prep_bf16
    shaders/gated_delta_prefill_coopmat_split.comp -DSPLIT_PREP=1)
omarchy_shader(
    gated_delta_prefill_coopmat_split_walk_bf16
    shaders/gated_delta_prefill_coopmat_split.comp)
# GDN prefill kkt/qkt hoist (default ON for T >= 512; kill switch
# MLX_OMARCHY_GDN_HOIST=0). Pass A parallel precompute + pass B recurrence;
# see receipts/2026-10-05-gdn-prefill.
omarchy_shader(gated_delta_prefill_kktqkt shaders/gated_delta_prefill_kktqkt.comp)
omarchy_shader(gated_delta_prefill_coopmat_hoist_bf16 shaders/gated_delta_prefill_coopmat_hoist.comp)
# macOS-shape per-token recurrence (GdnRecur32). Default OFF until
# benched; MLX_OMARCHY_GDN_RECUR32=1 selects it.
omarchy_shader(gated_delta_prefill_recur32_bf16 shaders/gated_delta_prefill_recur32.comp)
omarchy_shader(gated_delta_prefill_recur32_masked_bf16 shaders/gated_delta_prefill_recur32.comp -DMASKED=1)
# 8-lane specialization of the recur32 route (llama.cpp#33645 lanes_8):
# four rows per subgroup, 16 f32 state elements per lane, 3-step XOR
# reductions. Default ON inside the recur32 route for maskless T >= 128;
# MLX_OMARCHY_GDN_RECUR8=0 A/Bs back to recur32.
omarchy_shader(gated_delta_prefill_recur8_bf16 shaders/gated_delta_prefill_recur8.comp)
omarchy_shader(gated_delta_prefill_recur8_r2_bf16 shaders/gated_delta_prefill_recur8_r2.comp)
omarchy_shader(gated_delta_prefill_recur8_staged_bf16 shaders/gated_delta_prefill_recur8_staged.comp)
# VjpKernels: fused backward kernels for SDPA (upstream #4563) and the
# gated delta update (upstream #4565). One gated_delta_vjp.comp source
# builds the state-recall pass (save) and the backward pass.
omarchy_shader(gdn_vjp_save_bf16 shaders/gated_delta_vjp.comp -DGDN_VJP_SAVE=1)
omarchy_shader(gdn_vjp_bf16 shaders/gated_delta_vjp.comp)
omarchy_shader(sdpa_vjp_odo_f32 shaders/sdpa_vjp_odo.comp)
omarchy_shader(sdpa_vjp_odo_f16 shaders/sdpa_vjp_odo.comp -DIN_F16=1)
omarchy_shader(sdpa_vjp_odo_bf16 shaders/sdpa_vjp_odo.comp -DIN_BF16=1)
omarchy_shader(sdpa_vjp_ds_f32 shaders/sdpa_vjp_ds.comp)
omarchy_shader(sdpa_vjp_lse_f32 shaders/sdpa_vjp_lse.comp)
omarchy_shader(sdpa_vjp_reduce_f32 shaders/sdpa_vjp_reduce.comp)
omarchy_shader(sdpa_vjp_reduce_f16 shaders/sdpa_vjp_reduce.comp -DOUT_F16=1)
omarchy_shader(sdpa_vjp_reduce_bf16 shaders/sdpa_vjp_reduce.comp -DOUT_BF16=1)
# PrefillQmmTile: m-tiled quantized matmul for prefill (matrix_m > 1);
# one workgroup dequantizes each 16 x 16 weight block into shared f32
# once and applies it to a 16-row tile of x, amortizing the inline
# unpack the per-element qmm kernel repeats per output row. Dispatch is
# env-gated in primitives.cpp (MLX_OMARCHY_QMM_TILE). The f16 affine
# 4-bit/group-64 transposed candidate uses MLX_OMARCHY_QMM_TILE_RB;
# set it to 0 to retain this 16x16 tile as the native A/B baseline.
omarchy_shader(qmm_tile_f32 shaders/qmm_tile.comp)
omarchy_shader(qmm_tile_f16 shaders/qmm_tile.comp -DUSE_FP16=1)
omarchy_shader(qmm_tile_rb_f16 shaders/qmm_tile.comp -DUSE_FP16=1 -DREGISTER_BLOCK=1)
omarchy_shader(qmm_tile_rb_precise_f16 shaders/qmm_tile.comp -DUSE_FP16=1 -DREGISTER_BLOCK=1 -DPRECISE_ACCUM=1)
# QmmPrefillCoopmat: the same f16 affine 4-bit/group-64 transposed
# prefill on the 8x8x8 fp32 subgroup cooperative matrix; gated on the
# device capability in primitives.cpp, MLX_OMARCHY_NO_COOPMAT=1 forces
# the register-blocked tile.
omarchy_shader(qmm_coopmat_f16 shaders/qmm_coopmat.comp)
# Finer-M twin of the same shader for a grid too small to fill a wide
# part (primitives.cpp picks by workgroups per GPU core; measured in
# receipts/2026-09-14-qmm-occupancy-tilem/). Same per-output k chain,
# so same output ids.
omarchy_shader(qmm_coopmat_m16_f16 shaders/qmm_coopmat.comp -DTILE_ROWS=16)
# bf16-activation twins of the same shader (pinned mlx-community Qwen3.8
# 4-bit snapshots are bf16-hybrid): identical fp32 coopmat math and k
# chain, bf16 widening of x and RNE bfloat16 drain. Same per-output
# accumulation order as the f16 kernels.
omarchy_shader(qmm_coopmat_bf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1)
omarchy_shader(qmm_coopmat_m16_bf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16)
# fp16-operand 16x16x16 twin for devices whose coopmat list has no fp32
# 8x8x8 shape (NVIDIA lists only 16-wide f16/bf16 entries): bf16 x is
# staged as fp16 and the dequantized B stores fp16; the accumulator
# stays fp32. Selected only when the fp32 8x8x8 shape is absent.
omarchy_shader(qmm_coopmat_c16_bf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1)
# DEC-20 staging variants of the CMAT16 build (primitives.cpp makes
# the 128-row SG8 STEP_K=32 tile the route default and falls back to
# the 32-row K16 kernel where the device cannot back it): STEP_K=32/64
# dequant staging and the 64-row SG4 / 128-row SG8 workgroup tiles.
# Same per-output ascending-k f32 chain as the shipped build, so all
# are bit-identical to it.
omarchy_shader(qmm_coopmat_c16_bf16_k32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_c16_bf16_k64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DSTEP_K_VAL=64)
omarchy_shader(qmm_coopmat_c16_bf16_m64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=64 -DSG4=1)
omarchy_shader(qmm_coopmat_c16_bf16_m64_k32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_c16_bf16_m64_k64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=64)
omarchy_shader(qmm_coopmat_c16_bf16_m128 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=128 -DSG8=1)
omarchy_shader(qmm_coopmat_c16_bf16_m128_k32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_c16_bf16_m128_k64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64)
omarchy_shader(qmm_coopmat_c16_bf16_m128_k32_n64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DCMAT16=1 -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=32 -DTILE_N_VAL=64)
# Direct-global-load A twins: the host widens bf16 x to f32 once (exact),
# so the shader coopMatLoads A tiles straight from the f32 buffer and the
# x_s staging disappears; same fp32 coopmat k chain, RNE bfloat16 drain.
omarchy_shader(qmm_coopmat_x32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1)
omarchy_shader(qmm_coopmat_m16_x32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16)
omarchy_shader(qmm_coopmat_x32_fn shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1)
omarchy_shader(qmm_coopmat_m16_x32_fn shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1)
# M16 LDS_PAD / CHUNK_DEQ twins (Main-ordered q16 verify lever): bank-conflict
# fix and whole-group dequant behind one fence; same per-output k chain.
omarchy_shader(qmm_coopmat_m16_x32_fn_ldspad shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DLDS_PAD=1)
omarchy_shader(qmm_coopmat_m16_x32_fn_chunk shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DCHUNK_DEQ=1)
omarchy_shader(qmm_coopmat_m16_x32_fn_chunk_pad shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DLDS_PAD=1 -DCHUNK_DEQ=1)
# Staged-x FullN twins (MLX_OMARCHY_QMM_XBF16): bf16 x stages into x_s as
# f32 (the bf16->f32 widening is exact), so the k chain and drain are
# bit-identical to the X_F32 direct-load builds while the host's
# CastBF16F32 pass never runs. The LdsPad 64/128-row staged twins are
# just below (x_s is TILE_M x STEP_K f32; SG4 fits at every STEP_K and
# SG8 at K32, while an SG8 K64 x_s alone would fill 32 KiB shared).
omarchy_shader(qmm_coopmat_xbf16_fn shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1)
omarchy_shader(qmm_coopmat_m16_xbf16_fn shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1)
omarchy_shader(qmm_coopmat_xbf16_fn_q4g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_xbf16_fn_q4g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQGROUP=32)
# Staged-x twins of the 64/128-row LdsPad FullN G4 family: bf16 x binds
# directly and the kernel widens into the x_s tile (exact widen, same
# bit-identical k chain as the X_F32 builds), so the CastBF16F32
# dispatch and its f32 buffer never happen. LDS_PAD pads only the w_s
# stride and composes unchanged. SG8 ships K32 only - x_s is
# TILE_M x STEP_K f32 and a 128x64 tile already fills a 32 KiB shared
# budget by itself; the 64/128-row staged picks are q4g64-only, so no
# Q4G32 twins exist here.
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=64 -DSG4=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k32_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k64_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=64)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad_k32_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=64 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k32_xbf16 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DLDS_PAD=1 -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=32)
# 8-bit staged-x twins (DEC-34): same X_BF16 contract as the 4-bit builds -
# bf16 x binds directly, widens into x_s, k chain bit-identical to the
# widened direct-load route, and no CastBF16F32 dispatch or f32 buffer.
omarchy_shader(qmm_coopmat_xbf16_fn_q8g64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_m16_xbf16_fn_q8g64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_xbf16_fn_q8g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_xbf16_fn_q8g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_xbf16_fn_q8g128 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_xbf16_fn_q8g128 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_xbf16_q8g64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_m16_xbf16_q8g64 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8)
omarchy_shader(qmm_coopmat_xbf16_q8g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_xbf16_q8g32 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_xbf16_q8g128 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_xbf16_q8g128 shaders/qmm_coopmat.comp -DX_BF16=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=128)
# Prefill-axes twins of the x32 FullN route (receipts/2026-10-03-prefill-axes):
# rasterization-order and issue-quality variants; same per-output ascending-k
# chain, so all are digest-identical to the shipped kernels by construction.
# Env-selected in primitives.cpp (MLX_OMARCHY_QMM_RASTER / _TWON / _PERSIST).
omarchy_shader(qmm_coopmat_x32_fn_rswap shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_SWAP=1)
omarchy_shader(qmm_coopmat_x32_fn_g2 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=2)
omarchy_shader(qmm_coopmat_x32_fn_g4 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4)
omarchy_shader(qmm_coopmat_x32_fn_g8 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=8)
omarchy_shader(qmm_coopmat_x32_fn_twon shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DTWO_N=1)
# QmmPeak twins of the g4 route (receipts/2026-10-04-qmm-roofline):
# CHUNK_DEQ dequantizes the whole 64-wide group behind one fence;
# LDS_PAD pads the shared B-tile row stride to kill the stride-32 LDS
# bank conflicts. Same values and per-output ascending-k chain.
omarchy_shader(qmm_coopmat_x32_fn_g4_chunk shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DCHUNK_DEQ=1)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1)
omarchy_shader(qmm_coopmat_x32_fn_g4_chunk_pad shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DCHUNK_DEQ=1 -DLDS_PAD=1)
# Other affine formats on the default coopmat prefill routes: 4-bit group 32,
# 8-bit group 64, 8-bit group 32, and 4-bit and 8-bit group 128
# (QBITS/QGROUP in the shader). Only the
# unpack and the scale index differ from the 4-bit group-64 builds above;
# the k chain, tiles and drain are shared. Env-selected twins stay 4-bit/64.
omarchy_shader(qmm_coopmat_f16_q4g32 shaders/qmm_coopmat.comp -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_f16_q4g32 shaders/qmm_coopmat.comp -DTILE_ROWS=16 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_q4g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_x32_q4g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_fn_q4g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_x32_fn_q4g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_q4g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DQGROUP=32)
omarchy_shader(qmm_coopmat_f16_q8g64 shaders/qmm_coopmat.comp -DQBITS=8)
omarchy_shader(qmm_coopmat_m16_f16_q8g64 shaders/qmm_coopmat.comp -DTILE_ROWS=16 -DQBITS=8)
omarchy_shader(qmm_coopmat_x32_q8g64 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_m16_x32_q8g64 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8)
omarchy_shader(qmm_coopmat_x32_fn_q8g64 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_m16_x32_fn_q8g64 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_q8g64 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DQBITS=8)
omarchy_shader(qmm_coopmat_f16_q8g32 shaders/qmm_coopmat.comp -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_f16_q8g32 shaders/qmm_coopmat.comp -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_q8g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_x32_q8g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_fn_q8g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_m16_x32_fn_q8g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_q8g32 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DQBITS=8 -DQGROUP=32)
omarchy_shader(qmm_coopmat_f16_q4g128 shaders/qmm_coopmat.comp -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_f16_q4g128 shaders/qmm_coopmat.comp -DTILE_ROWS=16 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_q4g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_x32_q4g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_fn_q4g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_x32_fn_q4g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_q4g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DQGROUP=128)
omarchy_shader(qmm_coopmat_f16_q8g128 shaders/qmm_coopmat.comp -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_f16_q8g128 shaders/qmm_coopmat.comp -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_q8g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_x32_q8g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_fn_q8g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_m16_x32_fn_q8g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DTILE_ROWS=16 -DFULL_N=1 -DQBITS=8 -DQGROUP=128)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_q8g128 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1 -DQBITS=8 -DQGROUP=128)
# Dequant:matmad ratio experiments (env-gated, default unchanged).
# STEP_K=32|64, TILE_ROWS=64, SG4 (128-lane 64-row), CHEAP_DEQ (bit-identical
# nibble->f32). All are X_F32 FullN G4+LdsPad twins of the landed default.
set(_QDQ_BASE shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=4 -DLDS_PAD=1)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_cheap ${_QDQ_BASE} -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_k32 ${_QDQ_BASE} -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_x32_fn_g4_pad_k32_cheap ${_QDQ_BASE} -DSTEP_K_VAL=32 -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad ${_QDQ_BASE} -DTILE_ROWS=64)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad_cheap ${_QDQ_BASE} -DTILE_ROWS=64 -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad_k32 ${_QDQ_BASE} -DTILE_ROWS=64 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_m64_x32_fn_g4_pad_k32_cheap ${_QDQ_BASE} -DTILE_ROWS=64 -DSTEP_K_VAL=32 -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_cheap ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k32 ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=32)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k32_cheap ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=32 -DCHEAP_DEQ=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k64 ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64 ${_QDQ_BASE} -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm ${_QDQ_BASE} -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu ${_QDQ_BASE}
  -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1 -DFUSED_SWIGLU=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms ${_QDQ_BASE}
  -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1 -DSHIFT_M=1 -DFUSED_SWIGLU=1)
omarchy_shader(qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms ${_QDQ_BASE} -DTILE_ROWS=64 -DSG4=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1 -DSHIFT_M=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms ${_QDQ_BASE} -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1 -DSHIFT_M=1)
# RASTER_GM=1 twins: consecutive flattened workgroups share one row band
# (n-fastest), shrinking the streamed A-panel live set 4x for deep-K
# prefill GEMMs. Same per-output k chain; only the raster order differs.
set(_QDQ_N1 shaders/qmm_coopmat.comp -DX_F32=1 -DOUT_BF16=1 -DFULL_N=1 -DRASTER_GM=1 -DLDS_PAD=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1 ${_QDQ_N1} -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1)
omarchy_shader(qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1 ${_QDQ_N1} -DTILE_ROWS=128 -DSG8=1 -DSTEP_K_VAL=64 -DCOALESCED_W=1 -DFULL_M=1 -DSHIFT_M=1)
omarchy_shader(qmm_fma_f16 shaders/qmm_fma.comp)
omarchy_shader(qmm_fma_precise_f16 shaders/qmm_fma.comp -DPRECISE_ACCUM=1)
omarchy_shader(qmm_fma_bf16 shaders/qmm_fma.comp -DUSE_BF16=1)
omarchy_shader(qmm_fma_precise_bf16 shaders/qmm_fma.comp -DUSE_BF16=1 -DPRECISE_ACCUM=1)
omarchy_shader(qmm_fma_bf16_rows8 shaders/qmm_fma.comp -DUSE_BF16=1 -DROWS=8)
omarchy_shader(qmm_fma_bf16_rows4 shaders/qmm_fma.comp -DUSE_BF16=1 -DROWS=4)
omarchy_shader(matmul_fma_bf16 shaders/matmul_fma_bf16.comp)
omarchy_shader(matmul_bm32_bf16 shaders/matmul_bm32_bf16.comp)
omarchy_shader(binary_vec_f16 shaders/binary_vec.comp -DUSE_FP16=1)
omarchy_shader(binary_vec_bf16 shaders/binary_vec.comp -DUSE_BF16=1)
omarchy_shader(binary_simple_f32 shaders/binary_simple.comp)
omarchy_shader(binary_simple_f16 shaders/binary_simple.comp -DUSE_FP16=1)
omarchy_shader(binary_simple_bf16 shaders/binary_simple.comp -DUSE_BF16=1)
omarchy_shader(unary_vec_f16 shaders/unary_vec.comp -DUSE_FP16=1)
omarchy_shader(unary_vec_bf16 shaders/unary_vec.comp -DUSE_BF16=1)
omarchy_shader(matmul_rb_f16 shaders/matmul_rb.comp)
omarchy_shader(matmul_rb_f32 shaders/matmul_rb.comp -DUSE_F32=1)
omarchy_shader(matmul_direct_f16_nn shaders/matmul_coopmat_direct.comp)
omarchy_shader(matmul_direct_f16_nt shaders/matmul_coopmat_direct.comp -DB_T=1)
omarchy_shader(matmul_direct_f16_tn shaders/matmul_coopmat_direct.comp -DA_T=1)
omarchy_shader(matmul_direct_f16_tt shaders/matmul_coopmat_direct.comp -DA_T=1 -DB_T=1)
omarchy_shader(matmul_direct_f32_nn shaders/matmul_coopmat_direct.comp -DUSE_F32=1)
omarchy_shader(matmul_direct_f32_nt shaders/matmul_coopmat_direct.comp -DUSE_F32=1 -DB_T=1)
omarchy_shader(matmul_direct_f32_tn shaders/matmul_coopmat_direct.comp -DUSE_F32=1 -DA_T=1)
omarchy_shader(matmul_direct_f32_tt shaders/matmul_coopmat_direct.comp -DUSE_F32=1 -DA_T=1 -DB_T=1)
omarchy_shader(matmul_direct_f16_tn_ws8 shaders/matmul_coopmat_direct.comp -DA_T=1 -DWIDE_N=1 -DSWIZZLE_ROWS=8)
omarchy_shader(matmul_direct_f16_nt_k4s8 shaders/matmul_coopmat_direct.comp -DB_T=1 -DK_UNROLL=4 -DSWIZZLE_ROWS=8)
omarchy_shader(matmul_direct_f16_nt_k2s8 shaders/matmul_coopmat_direct.comp -DB_T=1 -DK_UNROLL=2 -DSWIZZLE_ROWS=8)
omarchy_shader(matmul_direct_f32_nt_k4s8 shaders/matmul_coopmat_direct.comp -DUSE_F32=1 -DB_T=1 -DK_UNROLL=4 -DSWIZZLE_ROWS=8)
omarchy_shader(matmul_direct_f32_tn_ws8 shaders/matmul_coopmat_direct.comp -DUSE_F32=1 -DA_T=1 -DWIDE_N=1 -DSWIZZLE_ROWS=8)
omarchy_shader(matmul_direct_f16_c16_nn shaders/matmul_coopmat_direct.comp -DCMAT16=1)
omarchy_shader(matmul_direct_f16_c16_nt shaders/matmul_coopmat_direct.comp -DCMAT16=1 -DB_T=1)
omarchy_shader(matmul_direct_f16_c16_tn shaders/matmul_coopmat_direct.comp -DCMAT16=1 -DA_T=1)
omarchy_shader(matmul_direct_f16_c16_tt shaders/matmul_coopmat_direct.comp -DCMAT16=1 -DA_T=1 -DB_T=1)
omarchy_shader(sdpa_prefill_flash_coopmat16_nax_f16_hd64 shaders/sdpa_prefill_flash_coopmat16_nax_f16.comp -DSDPA_HD=64u)
omarchy_shader(sdpa_prefill_flash_coopmat16_nax_f16_hd128 shaders/sdpa_prefill_flash_coopmat16_nax_f16.comp -DSDPA_HD=128u)
omarchy_shader(matmul_coopmat16_nax_f16 shaders/matmul_coopmat16_nax_f16.comp)
omarchy_shader(qmm_prefill_coopmat16_nax_f16 shaders/qmm_prefill_coopmat16_nax_f16.comp)
if(OMARCHY_BF16_DIRECT)
  omarchy_shader(matmul_direct_bf16_nn shaders/matmul_coopmat_direct.comp -DUSE_BF16=1)
  omarchy_shader(matmul_direct_bf16_nt shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DB_T=1)
  omarchy_shader(matmul_direct_bf16_tn shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DA_T=1)
  omarchy_shader(matmul_direct_bf16_tt shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DA_T=1 -DB_T=1)
  omarchy_shader(matmul_direct_bf16_c16_nn shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DCMAT16=1)
  omarchy_shader(matmul_direct_bf16_c16_nt shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DCMAT16=1 -DB_T=1)
  omarchy_shader(matmul_direct_bf16_c16_tn shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DCMAT16=1 -DA_T=1)
  omarchy_shader(matmul_direct_bf16_c16_tt shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DCMAT16=1 -DA_T=1 -DB_T=1)
  omarchy_shader(matmul_direct_bf16_tn_ws8 shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DA_T=1 -DWIDE_N=1 -DSWIZZLE_ROWS=8)
  omarchy_shader(matmul_direct_bf16_nt_k4s8 shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DB_T=1 -DK_UNROLL=4 -DSWIZZLE_ROWS=8)
  omarchy_shader(matmul_direct_bf16_nn_k6s8 shaders/matmul_coopmat_direct.comp -DUSE_BF16=1 -DK_UNROLL=6 -DSWIZZLE_ROWS=8)
  omarchy_shader(qmm_direct_q4_bf16 shaders/qmm_coopmat_direct_q4.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16 shaders/sdpa_prefill_flash_causal_coopmat.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8 shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2 shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DKV_HEADS=2)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_tail shaders/sdpa_prefill_flash_causal_coopmat.comp -DTAIL_K=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DTAIL_K=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_tail shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DKV_HEADS=2 -DTAIL_K=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DREGSM=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DKV_HEADS=2 -DREGSM=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DREGSM=1 -DTAIL_K=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs_tail shaders/sdpa_prefill_flash_causal_coopmat.comp -DQ_CHUNK=8 -DKV_HEADS=2 -DREGSM=1 -DTAIL_K=1)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_steel shaders/sdpa_prefill_flash_steel.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat_bf16_steel_hd256 shaders/sdpa_prefill_flash_steel_hd256.comp)
  omarchy_shader(sdpa_prefill_flash_mask_coopmat_bf16_steel_hd256 shaders/sdpa_prefill_flash_steel_hd256_mask.comp)
  omarchy_shader(qmm_intel_bf16 shaders/qmm_intel_bf16.comp)
  omarchy_shader(qmm_intel_f16 shaders/qmm_intel_f16.comp)
  omarchy_shader(qmm_intel_f16_m32 shaders/qmm_intel_f16.comp -DQMM_INTEL_ROWS=32)
  omarchy_shader(matmul_bf16_coopmat_xe16 shaders/matmul_coopmat_xe16.comp)
  omarchy_shader(qmm_coopmat16_xe shaders/qmm_coopmat16_xe.comp)
  omarchy_shader(qmm_coopmat16_bf16 shaders/qmm_coopmat16_bf16.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat16_bf16 shaders/sdpa_prefill_flash_causal_coopmat16.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat16_nax_bf16 shaders/sdpa_prefill_flash_causal_coopmat16_nax.comp)
  omarchy_shader(sdpa_prefill_flash_causal_coopmat16_nax_hd256_bf16 shaders/sdpa_prefill_flash_causal_coopmat16_nax_hd256.comp)
  omarchy_shader(gather_qmm_tile_fp_coopmat16_bf16 shaders/gather_qmm_tile_fp_coopmat16_bf16.comp)
  omarchy_shader(gather_qmm_tile_fp_coopmat8_bf16 shaders/gather_qmm_tile_fp_coopmat8_bf16.comp)
  omarchy_shader(gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_bf16 shaders/gather_qmm_tile_fp_coopmat16_v2_bf16.comp -DFP_VARIANT=0 -DTILE_M=128 -DTILE_K=32)
  omarchy_shader(gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_bf16 shaders/gather_qmm_tile_fp_coopmat16_v2_bf16.comp -DFP_VARIANT=1 -DTILE_M=128 -DTILE_K=32)
  omarchy_shader(gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_bf16 shaders/gather_qmm_tile_fp_coopmat16_v2_bf16.comp -DFP_VARIANT=2 -DTILE_M=128 -DTILE_K=32)
  omarchy_shader(gather_qmm_tile_affine_coopmat16_bf16 shaders/gather_qmm_tile_affine_coopmat16_bf16.comp)
  omarchy_shader(gather_qmm_tile_affine_coopmat8_bf16 shaders/gather_qmm_tile_affine_coopmat8_bf16.comp)
  omarchy_shader(qmm_prefill_fp_coopmat16_nax_bf16 shaders/qmm_prefill_fp_coopmat16_nax_bf16.comp)
  omarchy_shader(gather_mm_tile_coopmat16_bf16 shaders/gather_mm_tile_coopmat16_bf16.comp)
  omarchy_shader(gated_delta_prefill_coopmat16_nax_bf16 shaders/gated_delta_prefill_coopmat16_nax.comp)
  omarchy_shader(qmm_prefill_coopmat16_nax_bf16 shaders/qmm_prefill_coopmat16_nax_bf16.comp)
  omarchy_shader(qmm_prefill_coopmat16_nax_m16_bf16 shaders/qmm_prefill_coopmat16_nax_m16_bf16.comp)
  omarchy_shader(qmm_prefill_q4_coopmat16_nax_v2_m128k32_bf16 shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp -DQMM_BITS=4 -DTILE_M=128 -DTILE_K=32)
  omarchy_shader(qmm_prefill_q8_coopmat16_nax_v2_m128k32_bf16 shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp -DQMM_BITS=8 -DTILE_M=128 -DTILE_K=32)
  omarchy_shader(inkling_rel_attention_prefill_coopmat16_bf16 shaders/inkling_rel_attention_prefill_coopmat16.comp)
  omarchy_shader(inkling_rel_attention_prefill_coopmat8_bf16 shaders/inkling_rel_attention_prefill_coopmat8.comp)
  omarchy_shader(sdpa_prefill_flash_coopmat16_nax_bf16_hd64 shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp -DSDPA_HD=64u)
  omarchy_shader(sdpa_prefill_flash_bidir_coopmat16_nax_bf16_hd128 shaders/sdpa_prefill_flash_coopmat16_nax_bf16.comp -DSDPA_HD=128u)
  omarchy_shader(matmul_coopmat16_nax_bf16 shaders/matmul_coopmat16_nax_bf16.comp)
endif()
omarchy_shader(qmm_prefill_fp_coopmat16_nax_f16 shaders/qmm_prefill_fp_coopmat16_nax_f16.comp)
omarchy_shader(gather_mm_tile_coopmat16_f16 shaders/gather_mm_tile_coopmat16_f16.comp)
omarchy_shader(gather_qmm_tile_fp_coopmat16_f16 shaders/gather_qmm_tile_fp_coopmat16_f16.comp)
omarchy_shader(gather_qmm_tile_affine_coopmat16_f16 shaders/gather_qmm_tile_affine_coopmat16_f16.comp)
omarchy_shader(swiglu_f16 shaders/swiglu.comp -DUSE_FP16=1)
omarchy_shader(swiglu_bf16 shaders/swiglu.comp -DUSE_BF16=1)
omarchy_shader(silu_f16 shaders/swiglu.comp -DUSE_FP16=1 -DSILU_ONLY=1)
omarchy_shader(silu_bf16 shaders/swiglu.comp -DUSE_BF16=1 -DSILU_ONLY=1)
omarchy_shader(fast_trio_norm_f16 shaders/fast_trio.comp -DUSE_FP16=1 -DTRIO_NORM=1)
omarchy_shader(fast_trio_rope_pair_f16 shaders/fast_trio.comp -DUSE_FP16=1 -DTRIO_ROPE_PAIR=1)
omarchy_shader(fast_trio_swiglu_f16 shaders/fast_trio.comp -DUSE_FP16=1 -DTRIO_SWIGLU=1)
omarchy_shader(qmm_tile_bf16 shaders/qmm_tile.comp -DUSE_BF16=1)
omarchy_shader(dequant_f32 shaders/dequant.comp)
omarchy_shader(dequant_f16 shaders/dequant.comp -DUSE_FP16=1)
omarchy_shader(quantize_f32 shaders/quantize.comp)
omarchy_shader(quantize_f16 shaders/quantize.comp -DUSE_FP16=1)
omarchy_shader(quantize_bf16 shaders/quantize.comp -DUSE_BF16=1)
omarchy_shader(dequant_bf16 shaders/dequant.comp -DUSE_BF16=1)
omarchy_shader(dequant_q4_bf16_v shaders/dequant_q4_bf16_v.comp)
omarchy_shader(dequant_q4_bf16_t shaders/dequant_q4_bf16_t.comp)
# Gather + affine dequantize fold for the quantized-embedding prologue:
# one dispatch reads the token-id row through an index buffer. Word
# packs only; byte-pack and fp modes keep the ordinary path.
omarchy_shader(gather_dequant_f32 shaders/gather_dequant.comp)
omarchy_shader(gather_dequant_f16 shaders/gather_dequant.comp -DUSE_FP16=1)
omarchy_shader(gather_dequant_bf16 shaders/gather_dequant.comp -DUSE_BF16=1)
omarchy_shader(gather_dequant_norm_bf16 shaders/gather_dequant_norm.comp)
# QuantizeMode: the non-affine quantization modes (mxfp4 / nvfp4 /
# mxfp8) reuse the affine shaders compiled with FP_MODE=1 - byte-packed
# fp4/fp8 element codes, byte scales through a uint word view, no bias.
omarchy_shader(quantize_fp_f32 shaders/quantize.comp -DFP_MODE=1)
omarchy_shader(quantize_fp_f16 shaders/quantize.comp -DFP_MODE=1 -DUSE_FP16=1)
omarchy_shader(quantize_fp_bf16 shaders/quantize.comp -DFP_MODE=1 -DUSE_BF16=1)
omarchy_shader(dequant_fp_f32 shaders/dequant.comp -DFP_MODE=1)
omarchy_shader(dequant_fp_f16 shaders/dequant.comp -DFP_MODE=1 -DUSE_FP16=1)
omarchy_shader(dequant_fp_bf16 shaders/dequant.comp -DFP_MODE=1 -DUSE_BF16=1)
omarchy_shader(int8_matmul shaders/int8_matmul.comp)
omarchy_shader(int8_matmul_naive shaders/int8_matmul_naive.comp)
omarchy_shader(int8_matmul_coop shaders/int8_matmul_coop.comp)
omarchy_shader(int8_matmul_coop_i8 shaders/int8_matmul_coop_i8.comp)
omarchy_shader(int8_matmul_coop_i8_v2 shaders/int8_matmul_coop_i8_v2.comp)
omarchy_shader(int8_matmul_gemv_i8 shaders/int8_matmul_gemv_i8.comp)
omarchy_shader(int8_matmul_f32fma shaders/int8_matmul_f32fma.comp)
omarchy_shader(int8_matmul_f32coop shaders/int8_matmul_f32coop.comp)
omarchy_shader(int8_swiglu_epilogue shaders/int8_swiglu_epilogue.comp)
omarchy_shader(quantize_int8_act_f32 shaders/quantize_int8_act.comp)
omarchy_shader(quantize_int8_act_f16 shaders/quantize_int8_act.comp -DUSE_FP16=1)
omarchy_shader(quantize_int8_act_bf16 shaders/quantize_int8_act.comp -DUSE_BF16=1)
omarchy_shader(quantize_int8_act_rht_f32 shaders/quantize_int8_act_rht.comp)
omarchy_shader(quantize_int8_act_rht_f16 shaders/quantize_int8_act_rht.comp -DUSE_FP16=1)
omarchy_shader(quantize_int8_act_rht_bf16 shaders/quantize_int8_act_rht.comp -DUSE_BF16=1)
omarchy_shader(int8_matmul_f32coop_direct shaders/int8_matmul_f32coop_direct.comp)
omarchy_shader(gather_int8_matmul_f32coop shaders/gather_int8_matmul_f32coop.comp)
omarchy_shader(gather_int8_matmul_tile shaders/gather_int8_matmul_tile.comp)
omarchy_shader(int8_matmul_s8coop16 shaders/int8_matmul_s8coop16.comp)
omarchy_shader(gather_int8_matmul_s8coop16 shaders/gather_int8_matmul_s8coop16.comp)
omarchy_shader(qmm_fp_f32 shaders/qmm.comp -DFP_MODE=1)
omarchy_shader(qmm_fp_f16 shaders/qmm.comp -DFP_MODE=1 -DUSE_FP16=1)
omarchy_shader(qmm_fp_bf16 shaders/qmm.comp -DFP_MODE=1 -DUSE_BF16=1)
omarchy_shader(qmm_vec_fp_f32 shaders/qmm_vec.comp -DFP_MODE=1)
omarchy_shader(qmm_vec_fp_f16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_FP16=1)
omarchy_shader(qmm_vec_fp_bf16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_BF16=1)
omarchy_shader(qmm_vec_subgroup_fp_f32 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_SUBGROUP=1)
omarchy_shader(qmm_vec_subgroup_fp_f16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_FP16=1 -DUSE_SUBGROUP=1)
omarchy_shader(qmm_vec_subgroup_fp_bf16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_BF16=1 -DUSE_SUBGROUP=1)
omarchy_shader(qmm_vec_fp4_word_subgroup_f32 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_SUBGROUP=1 -DQMM_VEC_FP_WORD=1)
omarchy_shader(qmm_vec_fp4_word_subgroup_f16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_FP16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_FP_WORD=1)
omarchy_shader(qmm_vec_fp4_word_subgroup_bf16 shaders/qmm_vec.comp -DFP_MODE=1 -DUSE_BF16=1 -DUSE_SUBGROUP=1 -DQMM_VEC_FP_WORD=1)
omarchy_shader(qmm_vec_mxfp4_batch2_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_mxfp4_batch3_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_mxfp4_batch4_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_mxfp4_batch5_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_mxfp4_batch6_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_mxfp4_batch7_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_mxfp4_batch8_bf16 shaders/qmm_vec_mxfp4_batch.comp -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_mxfp8_batch1_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=1)
omarchy_shader(qmm_vec_mxfp8_batch2_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_mxfp8_batch3_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_mxfp8_batch4_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_mxfp8_batch5_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_mxfp8_batch6_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_mxfp8_batch7_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_mxfp8_batch8_bf16 shaders/qmm_vec_mxfp8_batch.comp -DBATCH_ROWS=8)
omarchy_shader(qmm_vec_nvfp4_batch1_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=1)
omarchy_shader(qmm_vec_nvfp4_batch2_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=2)
omarchy_shader(qmm_vec_nvfp4_batch3_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=3)
omarchy_shader(qmm_vec_nvfp4_batch4_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=4)
omarchy_shader(qmm_vec_nvfp4_batch5_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=5)
omarchy_shader(qmm_vec_nvfp4_batch6_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=6)
omarchy_shader(qmm_vec_nvfp4_batch7_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=7)
omarchy_shader(qmm_vec_nvfp4_batch8_bf16 shaders/qmm_vec_nvfp4_batch.comp -DBATCH_ROWS=8)
omarchy_shader(qmm_tile_fp_f32 shaders/qmm_tile.comp -DFP_MODE=1)
omarchy_shader(qmm_tile_fp_f16 shaders/qmm_tile.comp -DFP_MODE=1 -DUSE_FP16=1)
omarchy_shader(qmm_tile_fp_bf16 shaders/qmm_tile.comp -DFP_MODE=1 -DUSE_BF16=1)
omarchy_shader(conv_f32 shaders/conv.comp)
omarchy_shader(conv_f16 shaders/conv.comp -DUSE_FP16=1)
omarchy_shader(conv_bf16 shaders/conv.comp -DUSE_BF16=1)
omarchy_shader(conv_dw1d_f32 shaders/conv_dw1d.comp)
omarchy_shader(conv_dw1d_f16 shaders/conv_dw1d.comp -DUSE_FP16=1)
omarchy_shader(conv_dw1d_bf16 shaders/conv_dw1d.comp -DUSE_BF16=1)
omarchy_shader(conv_dw2d_f32 shaders/conv_dw2d.comp)
omarchy_shader(conv_dw2d_f16 shaders/conv_dw2d.comp -DUSE_FP16=1)
omarchy_shader(conv_dw2d_bf16 shaders/conv_dw2d.comp -DUSE_BF16=1)
omarchy_shader(conv_transpose1d_ola_f32 shaders/conv_transpose1d_ola.comp)
omarchy_shader(conv_transpose1d_ola_f16 shaders/conv_transpose1d_ola.comp -DUSE_FP16=1)
omarchy_shader(conv_transpose1d_ola_bf16 shaders/conv_transpose1d_ola.comp -DUSE_BF16=1)
omarchy_shader(conv_transpose2d_ola_f16 shaders/conv_transpose2d_ola.comp -DUSE_FP16=1)

# Wave 5 (indexing and scatter). The u32 variants carry bitwise word
# storage, so float32, int32, and uint32 share them.
omarchy_shader(gather_axis_u32 shaders/gather_axis.comp -DUSE_U32=1)
omarchy_shader(gather_axis_i64 shaders/gather_axis.comp -DUSE_I64=1)
omarchy_shader(gather_axis_f16 shaders/gather_axis.comp -DUSE_FP16=1)
omarchy_shader(gather_axis_bf16 shaders/gather_axis.comp -DUSE_BF16=1)
omarchy_shader(gather_axis_bool shaders/gather_axis.comp -DUSE_BOOL=1)
omarchy_shader(gather_axis_c64 shaders/gather_axis.comp -DUSE_COMPLEX=1)
omarchy_shader(scatter_u32 shaders/scatter.comp -DUSE_U32=1)
omarchy_shader(scatter_f16 shaders/scatter.comp -DUSE_FP16=1)
omarchy_shader(scatter_u8 shaders/scatter.comp -DUSE_U8=1)
omarchy_shader(scatter_i8 shaders/scatter.comp -DUSE_I8=1)
omarchy_shader(scatter_u16 shaders/scatter.comp -DUSE_U16=1)
omarchy_shader(scatter_i16 shaders/scatter.comp -DUSE_I16=1)
omarchy_shader(scatter_bf16 shaders/scatter.comp -DUSE_BF16=1)
omarchy_shader(scatter_c64 shaders/scatter.comp -DUSE_COMPLEX=1)
omarchy_shader(scatter_multi_u32 shaders/scatter.comp -DUSE_U32=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_multi_f16 shaders/scatter.comp -DUSE_FP16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_multi_bf16 shaders/scatter.comp -DUSE_BF16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_axis_u32 shaders/scatter_axis.comp -DUSE_U32=1)
omarchy_shader(scatter_axis_f16 shaders/scatter_axis.comp -DUSE_FP16=1)
omarchy_shader(scatter_axis_bf16 shaders/scatter_axis.comp -DUSE_BF16=1)
omarchy_shader(scatter_axis_c64 shaders/scatter_axis.comp -DUSE_COMPLEX=1)
omarchy_shader(masked_scatter_u32 shaders/masked_scatter.comp -DUSE_U32=1)
omarchy_shader(masked_scatter_f16 shaders/masked_scatter.comp -DUSE_FP16=1)
omarchy_shader(masked_scatter_bf16 shaders/masked_scatter.comp -DUSE_BF16=1)
omarchy_shader(masked_scatter_bool shaders/masked_scatter_bool.comp)
omarchy_shader(scatter_fadd_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1)
omarchy_shader(scatter_fadd_f16 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_FP16=1)
omarchy_shader(scatter_fadd_bf16 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_BF16=1)
omarchy_shader(scatter_fadd_multi_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_fadd_triple_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_fadd_general_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_fcas_f32 shaders/scatter.comp -DUSE_FADD=1)
omarchy_shader(scatter_fcas_f16 shaders/scatter.comp -DUSE_FADD=1 -DUSE_FP16=1)
omarchy_shader(scatter_fcas_bf16 shaders/scatter.comp -DUSE_FADD=1 -DUSE_BF16=1)
omarchy_shader(scatter_fcas_multi_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_fcas_triple_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_TRIPLE_INDEX=1)
omarchy_shader(scatter_fcas_general_f32 shaders/scatter.comp -DUSE_FADD=1 -DUSE_GENERAL_INDEX=1)
omarchy_shader(scatter_bool shaders/scatter.comp -DUSE_BOOL=1)
omarchy_shader(scatter_bool_multi shaders/scatter.comp -DUSE_BOOL=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_axis_fadd_f32 shaders/scatter_axis.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1)
omarchy_shader(scatter_multi_u8 shaders/scatter.comp -DUSE_U8=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_multi_i8 shaders/scatter.comp -DUSE_I8=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_multi_u16 shaders/scatter.comp -DUSE_U16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_multi_i16 shaders/scatter.comp -DUSE_I16=1 -DUSE_MULTI_INDEX=1)
omarchy_shader(scatter_axis_fadd_f16 shaders/scatter_axis.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_FP16=1)
omarchy_shader(scatter_axis_fadd_bf16 shaders/scatter_axis.comp -DUSE_FADD=1 -DUSE_HW_ATOMIC=1 -DUSE_BF16=1)
omarchy_shader(scatter_axis_fcas_f32 shaders/scatter_axis.comp -DUSE_FADD=1)
omarchy_shader(scatter_axis_fcas_f16 shaders/scatter_axis.comp -DUSE_FADD=1 -DUSE_FP16=1)
omarchy_shader(scatter_axis_fcas_bf16 shaders/scatter_axis.comp -DUSE_FADD=1 -DUSE_BF16=1)
omarchy_shader(scatter_axis_bool shaders/scatter_axis.comp -DUSE_BOOL=1)
omarchy_shader(clear_u32 shaders/clear_uint.comp)
omarchy_shader(greedy_high_bits_u32 shaders/greedy_high_bits.comp)
omarchy_shader(reduce_general_f32 shaders/reduce_general.comp)
omarchy_shader(reduce_general_f16 shaders/reduce_general.comp -DUSE_FP16=1)
omarchy_shader(reduce_general_bf16 shaders/reduce_general.comp -DUSE_BF16=1)
omarchy_shader(reduce_general_i32 shaders/reduce_general.comp -DUSE_I32=1)
omarchy_shader(reduce_general_u32 shaders/reduce_general.comp -DUSE_U32=1)
omarchy_shader(reduce_general_bool shaders/reduce_general.comp -DUSE_BOOL_INPUT=1 -DUSE_I32=1)
omarchy_shader(reduce_general_i8 shaders/reduce_general.comp -DUSE_I8=1)
omarchy_shader(reduce_general_u8 shaders/reduce_general.comp -DUSE_U8=1)
omarchy_shader(reduce_general_i16 shaders/reduce_general.comp -DUSE_I16=1)
omarchy_shader(reduce_general_u16 shaders/reduce_general.comp -DUSE_U16=1)
omarchy_shader(reduce_general_i64 shaders/reduce_general.comp -DUSE_I64=1)
omarchy_shader(reduce_general_u64 shaders/reduce_general.comp -DUSE_U64=1)
omarchy_shader(reduce_general_complex shaders/reduce_general.comp -DUSE_COMPLEX=1)
omarchy_shader(anyall_f32 shaders/reduce_general.comp -DBOOL_OUT=1)
omarchy_shader(anyall_f16 shaders/reduce_general.comp -DBOOL_OUT=1 -DUSE_FP16=1)
omarchy_shader(anyall_bf16 shaders/reduce_general.comp -DBOOL_OUT=1 -DUSE_BF16=1)
omarchy_shader(anyall_i32 shaders/reduce_general.comp -DBOOL_OUT=1 -DUSE_I32=1)
omarchy_shader(anyall_u32 shaders/reduce_general.comp -DBOOL_OUT=1 -DUSE_U32=1)
omarchy_shader(anyall_bool shaders/reduce_general.comp -DBOOL_OUT=1 -DUSE_BOOL_INPUT=1)
omarchy_shader(scan_general_f32 shaders/scan_general.comp)
omarchy_shader(scan_general_f16 shaders/scan_general.comp -DUSE_FP16=1)
omarchy_shader(scan_general_bf16 shaders/scan_general.comp -DUSE_BF16=1)
omarchy_shader(scan_general_i32 shaders/scan_general.comp -DUSE_I32=1)
omarchy_shader(scan_general_u32 shaders/scan_general.comp -DUSE_U32=1)
omarchy_shader(scan_general_bool shaders/scan_general.comp -DUSE_BOOL=1)
omarchy_shader(scan_general_i8 shaders/scan_general.comp -DUSE_I8=1)
omarchy_shader(scan_general_u8 shaders/scan_general.comp -DUSE_U8=1)
omarchy_shader(scan_general_i16 shaders/scan_general.comp -DUSE_I16=1)
omarchy_shader(scan_general_u16 shaders/scan_general.comp -DUSE_U16=1)
omarchy_shader(scan_general_i64 shaders/scan_general.comp -DUSE_I64=1)
omarchy_shader(scan_general_u64 shaders/scan_general.comp -DUSE_U64=1)
omarchy_shader(scan_general_complex shaders/scan_general.comp -DUSE_COMPLEX=1)
omarchy_shader(hadamard_f32 shaders/hadamard.comp)
omarchy_shader(hadamard_f16 shaders/hadamard.comp -DUSE_FP16=1)
omarchy_shader(hadamard_bf16 shaders/hadamard.comp -DUSE_BF16=1)
omarchy_shader(exl3_decode_f32 shaders/exl3_decode.comp)
omarchy_shader(exl3_slc_plan shaders/exl3_slc_plan.comp)
omarchy_shader(exl3_slc_cold2d_compact shaders/exl3_slc_cold2d_compact.comp)
omarchy_shader(exl3_slc_gather_batch shaders/exl3_slc_gather_batch.comp)
omarchy_shader(exl3_slc_deq shaders/exl3_slc_deq.comp)
omarchy_shader(exl3_slc_hot_gemm shaders/exl3_slc_hot_gemm.comp)
omarchy_shader(exl3_slc_cold2d shaders/exl3_slc_cold2d.comp)
omarchy_shader(exl3_slc_cold_down shaders/exl3_slc_cold_down.comp)
omarchy_shader(exl3_slc_combine shaders/exl3_slc_combine.comp)
omarchy_shader(exl3_decode_f16 shaders/exl3_decode.comp -DEXL3_OUT_F16=1)
omarchy_shader(exl3_decode_bf16 shaders/exl3_decode.comp -DEXL3_OUT_BF16=1)
omarchy_shader(exl3_gemv_mr_f32 shaders/exl3_gemv_mr.comp)
omarchy_shader(exl3_gemv_mr_ksplit_f32 shaders/exl3_gemv_mr_ksplit.comp)
omarchy_shader(exl3_gemv_mr_ksplit_reduce_f32 shaders/exl3_gemv_mr_ksplit_reduce.comp)
omarchy_shader(block_mask_f32 shaders/block_mask.comp)
omarchy_shader(gather_mm_f32 shaders/gather_mm.comp)
omarchy_shader(gather_mm_f16 shaders/gather_mm.comp -DUSE_FP16=1)
omarchy_shader(gather_mm_bf16 shaders/gather_mm.comp -DUSE_BF16=1)
omarchy_shader(segmented_mm_f32 shaders/segmented_mm.comp)
omarchy_shader(segmented_mm_f16 shaders/segmented_mm.comp -DUSE_FP16=1)
omarchy_shader(segmented_mm_bf16 shaders/segmented_mm.comp -DUSE_BF16=1)
omarchy_shader(gather_qmm_f32 shaders/gather_qmm.comp)
omarchy_shader(gather_qmm_f16 shaders/gather_qmm.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_bf16 shaders/gather_qmm.comp -DUSE_BF16=1)
omarchy_shader(gather_qmm_nb_f32 shaders/gather_qmm.comp -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_f16 shaders/gather_qmm.comp -DUSE_FP16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_bf16 shaders/gather_qmm.comp -DUSE_BF16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_sub_f32 shaders/gather_qmm_sub.comp)
omarchy_shader(gather_qmm_sub_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_sub_bf16 shaders/gather_qmm_sub.comp -DUSE_BF16=1)
omarchy_shader(gather_qmm_sub_direct_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1 -DDIRECT=1)
omarchy_shader(gather_qmm_sub_direct_bf16 shaders/gather_qmm_sub.comp -DUSE_BF16=1 -DDIRECT=1)
# Multi-output decode form (ROWS_PER_WG consecutive outputs per workgroup, bit-identical per output).
omarchy_shader(gather_qmm_sub_direct_r4_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1 -DDIRECT=1 -DROWS_PER_WG=4)
omarchy_shader(gather_qmm_sub_direct_r4_bf16 shaders/gather_qmm_sub.comp -DUSE_BF16=1 -DDIRECT=1 -DROWS_PER_WG=4)
omarchy_shader(gather_qmm_sub_direct_r8_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1 -DDIRECT=1 -DROWS_PER_WG=8)
omarchy_shader(gather_qmm_sub_direct_r8_bf16 shaders/gather_qmm_sub.comp -DUSE_BF16=1 -DDIRECT=1 -DROWS_PER_WG=8)
omarchy_shader(gather_qmm_sub_direct_r8_q3_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1 -DDIRECT=1 -DROWS_PER_WG=8 -DBITS3=1)
omarchy_shader(qmm_vec6_c4r1_f16 shaders/qmm_vec6.comp -DUSE_FP16=1 -DCOLS=4 -DROWS=1)
omarchy_shader(qmm_vec6_c1r8_f16 shaders/qmm_vec6.comp -DUSE_FP16=1 -DCOLS=1 -DROWS=8)
omarchy_shader(qmm_vec6_c4r1_bf16 shaders/qmm_vec6.comp -DUSE_BF16=1 -DCOLS=4 -DROWS=1)
omarchy_shader(qmm_vec6_c1r8_bf16 shaders/qmm_vec6.comp -DUSE_BF16=1 -DCOLS=1 -DROWS=8)
omarchy_shader(gather_qmm_word_bf16 shaders/gather_qmm_word.comp)
omarchy_shader(gather_qmm_word_f16 shaders/gather_qmm_word.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_q4_w2_r4s8_bf16 shaders/gather_qmm_q4_w2.comp -DROWS_PER_SG=4 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_q4_w2_r4s8_f16 shaders/gather_qmm_q4_w2.comp -DROWS_PER_SG=4 -DSUBGROUPS=8 -DUSE_FP16=1)
omarchy_shader(gather_qmm_q4_w2_r2s8_swiglu_bf16 shaders/gather_qmm_q4_w2_swiglu.comp -DROWS_PER_SG=1 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_q4_w2_r2s8_swiglu_f16 shaders/gather_qmm_q4_w2_swiglu.comp -DROWS_PER_SG=1 -DSUBGROUPS=8 -DUSE_FP16=1)
omarchy_shader(gather_qmm_word2_bf16 shaders/gather_qmm_word.comp -DBITS2=1)
omarchy_shader(gather_qmm_word_q3_bf16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3)
omarchy_shader(gather_qmm_word_q3_f16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3 -DUSE_FP16=1)
omarchy_shader(gather_qmm_word_q3_fast_bf16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3 -DQ3_FAST_PTR=1)
omarchy_shader(gather_qmm_word_q3_fast_f16 shaders/gather_qmm_word.comp -DSTREAM_BITS=3 -DQ3_FAST_PTR=1 -DUSE_FP16=1)
omarchy_shader(gather_qmm_word_q5_bf16 shaders/gather_qmm_word.comp -DSTREAM_BITS=5)
omarchy_shader(gather_qmm_word_q5_f16 shaders/gather_qmm_word.comp -DSTREAM_BITS=5 -DUSE_FP16=1)
omarchy_shader(gather_qmm_nb_sub_f32 shaders/gather_qmm_sub.comp -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_sub_f16 shaders/gather_qmm_sub.comp -DUSE_FP16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_sub_bf16 shaders/gather_qmm_sub.comp -DUSE_BF16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_sub_fp_f32 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_sub_fp_f16 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DUSE_FP16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_sub_fp_bf16 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DUSE_BF16=1 -DNO_BIAS=1)
# nvfp4 routed experts (group 16, per-expert output global scale): the mxfp4
# subgroup route's HGS twin. mxfp8 (bits 8) and nvfp4 without the scale ride
# the three FP_MODE kernels above - the layout params select the decode.
omarchy_shader(gather_qmm_nb_sub_fp_hgs_f32 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
omarchy_shader(gather_qmm_nb_sub_fp_hgs_f16 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DUSE_FP16=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
omarchy_shader(gather_qmm_nb_sub_fp_hgs_bf16 shaders/gather_qmm_sub.comp -DFP_MODE=1 -DUSE_BF16=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
# Direct word-per-lane multi-row FP gather decode (nvfp4/mxfp4/mxfp8, optional
# out_global_scale): zero staging copy, 16 elements/lane step, 4 rows/subgroup.
omarchy_shader(gather_qmm_fp_word_f32 shaders/gather_qmm_fp_word.comp)
omarchy_shader(gather_qmm_fp_word_f16 shaders/gather_qmm_fp_word.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_fp_word_bf16 shaders/gather_qmm_fp_word.comp -DUSE_BF16=1)
# Dedicated 4-bit (nvfp4/mxfp4) bf16 word-per-lane FP gather decode with 2 KiB
# shared FP4/scale LUTs and bit-exact float32 FMA order.
omarchy_shader(gather_qmm_fp4_word_bf16 shaders/gather_qmm_fp4_word.comp)
omarchy_shader(gather_qmm_fp4_word2_bf16 shaders/gather_qmm_fp4_word.comp -DROWS_PER_SG=2u)
omarchy_shader(gather_qmm_fp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u)
omarchy_shader(gather_qmm_nvfp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u -DIS_NVFP4=1)
omarchy_shader(gather_qmm_mxfp4_w2_r4s8_bf16 shaders/gather_qmm_fp4_w2.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u -DIS_NVFP4=0)
omarchy_shader(gather_qmm_mxfp8_w4_r4s8_bf16 shaders/gather_qmm_mxfp8_w4.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u)
omarchy_shader(gather_qmm_mxfp8_w4_group4_bf16 shaders/gather_qmm_mxfp8_w4_group4.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u)
omarchy_shader(gather_qmm_expert_group4 shaders/gather_qmm_expert_group4.comp)
omarchy_shader(gather_qmm_nvfp4_w2_group4_bf16 shaders/gather_qmm_fp4_w2_group4.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u -DIS_NVFP4=1)
omarchy_shader(gather_qmm_mxfp4_w2_group4_bf16 shaders/gather_qmm_fp4_w2_group4.comp -DROWS_PER_SG=4u -DSUBGROUPS=8u -DIS_NVFP4=0)
omarchy_shader(depth_attention_f32 shaders/depth_attention.comp)
omarchy_shader(inkling_short_conv_bf16 shaders/inkling_short_conv.comp)
omarchy_shader(inkling_message_gate_pre_bf16 shaders/inkling_message_gate_pre.comp)
omarchy_shader(inkling_message_gate_post_f32 shaders/inkling_message_gate_post.comp)
omarchy_shader(inkling_l2_clip_bf16 shaders/inkling_l2_clip.comp)
omarchy_shader(inkling_gated_mul_bf16 shaders/inkling_gated_mul.comp)
omarchy_shader(inkling_swiglu_interleaved_bf16 shaders/inkling_swiglu_interleaved.comp)
omarchy_shader(inkling_moe_router_f32 shaders/inkling_moe_router.comp)
omarchy_shader(inkling_moe_combine_bf16 shaders/inkling_moe_combine.comp)
omarchy_shader(ergo_moe_inv_rms_bf16 shaders/ergo_moe_inv_rms.comp -DIN_BF16=1)
omarchy_shader(ergo_moe_inv_rms_f16 shaders/ergo_moe_inv_rms.comp -DIN_BF16=0)
omarchy_shader(ergo_moe_combine_bf16 shaders/ergo_moe_combine.comp -DIN_BF16=1)
omarchy_shader(ergo_moe_combine_f16 shaders/ergo_moe_combine.comp -DIN_BF16=0)
omarchy_shader(moe_weighted_sum_bf16 shaders/moe_weighted_sum_bf16.comp)
omarchy_shader(moe_softmax_topk_renorm_bf16 shaders/moe_softmax_topk_renorm_bf16.comp)
omarchy_shader(moe_reg_topk_renorm_bf16 shaders/moe_reg_topk_renorm_bf16.comp)
omarchy_shader(moe_reg_topk_renorm_f16 shaders/moe_reg_topk_renorm_bf16.comp -DUSE_FP16=1)
omarchy_shader(geglu_bf16 shaders/geglu_bf16.comp)
omarchy_shader(ergo_post_res_norm_bf16 shaders/ergo_post_res_norm.comp)
omarchy_shader(inkling_rel_mask_bf16 shaders/inkling_rel_mask.comp)
omarchy_shader(inkling_dyn_short_conv_bf16 shaders/inkling_dyn_short_conv.comp)
omarchy_shader(inkling_rms_norm_cast_bf16 shaders/inkling_rms_norm_cast.comp)
omarchy_shader(inkling_message_gate_post_norm_bf16 shaders/inkling_message_gate_post_norm.comp)
omarchy_shader(inkling_qkvr_norm_bf16 shaders/inkling_qkvr_norm.comp)
omarchy_shader(inkling_post_attn_conv_norm_bf16 shaders/inkling_post_attn_conv_norm.comp)
omarchy_shader(inkling_post_mlp_conv_res_bf16 shaders/inkling_post_mlp_conv_res.comp)
omarchy_shader(inkling_post_attn_conv_norm_split_sg32_bf16 shaders/inkling_post_attn_conv_norm.comp -DUSE_SG32=1 -DUSE_SPLIT=1)
omarchy_shader(inkling_post_attn_conv_norm_split_apply_sg32_bf16 shaders/inkling_post_attn_conv_norm.comp -DUSE_SG32=1 -DUSE_SPLIT=1 -DUSE_LASTWG_APPLY=1)
omarchy_shader(inkling_post_attn_conv_norm_split_sumsq_sg32_bf16 shaders/inkling_post_attn_conv_norm.comp -DUSE_SG32=1 -DUSE_SPLIT=1 -DSPLIT_SUMSQ=1)
omarchy_shader(inkling_post_mlp_conv_res_split_sg32_bf16 shaders/inkling_post_mlp_conv_res.comp -DUSE_SG32=1 -DUSE_SPLIT=1)
omarchy_shader(inkling_post_mlp_conv_res_split_apply_sg32_bf16 shaders/inkling_post_mlp_conv_res.comp -DUSE_SG32=1 -DUSE_SPLIT=1 -DUSE_LASTWG_APPLY=1)
omarchy_shader(inkling_post_mlp_conv_res_split_combine_sg32_bf16 shaders/inkling_post_mlp_conv_res.comp -DUSE_SG32=1 -DUSE_SPLIT=1 -DUSE_COMBINE=1)
omarchy_shader(inkling_post_mlp_conv_res_split_apply_combine_sg32_bf16 shaders/inkling_post_mlp_conv_res.comp -DUSE_SG32=1 -DUSE_SPLIT=1 -DUSE_LASTWG_APPLY=1 -DUSE_COMBINE=1)
omarchy_shader(inkling_norm_apply_f32 shaders/inkling_norm_apply_f32.comp)
omarchy_shader(inkling_l2_clip_sg32_bf16 shaders/inkling_l2_clip.comp -DUSE_SG32=1)
omarchy_shader(inkling_moe_router_sg32_f32 shaders/inkling_moe_router.comp -DUSE_SG32=1)
omarchy_shader(inkling_message_gate_post_sg32_f32 shaders/inkling_message_gate_post.comp -DUSE_SG32=1)
omarchy_shader(inkling_message_gate_post_batch_sg32_f32 shaders/inkling_message_gate_post_batch.comp)
omarchy_shader(qmm_vec_q4_top1_s8_bf16 shaders/qmm_vec_q4_top1.comp -DSLOTS_PER_GROUP=8u)
omarchy_shader(qmm_vec_q4_top1_s16_bf16 shaders/qmm_vec_q4_top1.comp -DSLOTS_PER_GROUP=16u)
omarchy_shader(qmm_vec_q4_top1_merge shaders/qmm_vec_q4_top1_merge.comp)
omarchy_shader(qmm_vec_q4_top1_logits_bf16 shaders/qmm_vec_q4_top1_logits.comp)
omarchy_shader(inkling_message_gate_post_tile_f32 shaders/inkling_message_gate_post_tile.comp)
omarchy_shader(inkling_message_gate_post_norm_sg32_bf16 shaders/inkling_message_gate_post_norm.comp -DUSE_SG32=1)
omarchy_shader(inkling_post_attn_conv_norm_sg32_bf16 shaders/inkling_post_attn_conv_norm.comp -DUSE_SG32=1)
omarchy_shader(inkling_post_mlp_conv_res_sg32_bf16 shaders/inkling_post_mlp_conv_res.comp -DUSE_SG32=1)
omarchy_shader(depth_attention_norm_bf16 shaders/depth_attention_norm.comp)
omarchy_shader(depth_attention_norm_sg32_bf16 shaders/depth_attention_norm.comp -DUSE_SG32=1)
omarchy_shader(inkling_rel_logits_mask_bf16 shaders/inkling_rel_logits_mask.comp)
omarchy_shader(inkling_message_gate_pre_down_bf16 shaders/inkling_message_gate_pre_down.comp)
omarchy_shader(inkling_message_gate_pre_down_token_bf16 shaders/inkling_message_gate_pre_down_token.comp)
omarchy_shader(inkling_message_gate_pre_down_tile_bf16 shaders/inkling_message_gate_pre_down_tile.comp)
omarchy_shader(inkling_message_gate_pre_down_pair_bf16 shaders/inkling_message_gate_pre_down_pair.comp)
omarchy_shader(inkling_message_gate_pre_down_batch_bf16 shaders/inkling_message_gate_pre_down_batch.comp)
omarchy_shader(inkling_message_gate_pre_down_batch_sg32_bf16 shaders/inkling_message_gate_pre_down_batch_sg32.comp)
omarchy_shader(inkling_moe_router_scores_sg32_f32 shaders/inkling_moe_router_scores.comp)
omarchy_shader(qwen4_router_scores_f32 shaders/qwen4_router_scores_f32.comp)
omarchy_shader(inkling_moe_router_scores_batch_sg32_f32 shaders/inkling_moe_router_scores_batch.comp)
omarchy_shader(inkling_moe_router_scores_tile_f32 shaders/inkling_moe_router_scores_tile.comp)
omarchy_shader(sdpa_decode_split_ms_p1_r1_bf16_hd128 shaders/sdpa_decode_split_ms_p1.comp -DSPLIT_R=1)
omarchy_shader(sdpa_decode_split_ms_p1_r2_bf16_hd128 shaders/sdpa_decode_split_ms_p1.comp -DSPLIT_R=2)
omarchy_shader(sdpa_decode_split_ms_p1_r3_bf16_hd128 shaders/sdpa_decode_split_ms_p1.comp -DSPLIT_R=3)
omarchy_shader(sdpa_decode_split_ms_p1_r4_bf16_hd128 shaders/sdpa_decode_split_ms_p1.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_ms_p1_r8_bf16_hd128 shaders/sdpa_decode_split_ms_p1.comp -DSPLIT_R=8)
omarchy_shader(sdpa_decode_split_ms_p2_bf16_hd128 shaders/sdpa_decode_split_ms_p2.comp)
omarchy_shader(sdpa_decode_split_q8_ms_p1_r1_bf16_hd128 shaders/sdpa_decode_split_q8_ms_p1.comp -DSPLIT_R=1)
omarchy_shader(sdpa_decode_split_q8_ms_p1_r2_bf16_hd128 shaders/sdpa_decode_split_q8_ms_p1.comp -DSPLIT_R=2)
omarchy_shader(sdpa_decode_split_q8_ms_p1_r3_bf16_hd128 shaders/sdpa_decode_split_q8_ms_p1.comp -DSPLIT_R=3)
omarchy_shader(sdpa_decode_split_q8_ms_p1_r4_bf16_hd128 shaders/sdpa_decode_split_q8_ms_p1.comp -DSPLIT_R=4)
omarchy_shader(sdpa_decode_split_q8_ms_p1_r8_bf16_hd128 shaders/sdpa_decode_split_q8_ms_p1.comp -DSPLIT_R=8)
omarchy_shader(inkling_moe_router_topk_f32 shaders/inkling_moe_router_topk.comp)
omarchy_shader(reduce_row_extreme_f32 shaders/reduce_row_extreme.comp)
omarchy_shader(reduce_row_extreme_f16 shaders/reduce_row_extreme.comp -DUSE_FP16=1)
omarchy_shader(reduce_row_extreme_bf16 shaders/reduce_row_extreme.comp -DUSE_BF16=1)
omarchy_shader(reduce_col_i32 shaders/reduce_col_int.comp -DUSE_I32=1)
omarchy_shader(reduce_col_u32 shaders/reduce_col_int.comp -DUSE_U32=1)
omarchy_shader(reduce_col_bool_sum shaders/reduce_col_int.comp -DUSE_BOOL_INPUT=1 -DUSE_I32=1)
omarchy_shader(reduce_col_anyall_bool shaders/reduce_col_int.comp -DUSE_BOOL_INPUT=1 -DBOOL_OUT=1)
omarchy_shader(reduce_col_anyall_u32 shaders/reduce_col_int.comp -DUSE_U32=1 -DBOOL_OUT=1)
omarchy_shader(reduce_row_chunk_f32 shaders/reduce_row_chunk.comp)
omarchy_shader(reduce_row_chunk_f16 shaders/reduce_row_chunk.comp -DUSE_FP16=1)
omarchy_shader(reduce_row_chunk_bf16 shaders/reduce_row_chunk.comp -DUSE_BF16=1)
omarchy_shader(reduce_row_combine_f32 shaders/reduce_row_combine.comp)
omarchy_shader(reduce_row_combine_f16 shaders/reduce_row_combine.comp -DUSE_FP16=1)
omarchy_shader(reduce_row_combine_bf16 shaders/reduce_row_combine.comp -DUSE_BF16=1)
omarchy_shader(reduce_row_prod_single_f32 shaders/reduce_row_prod.comp -DPASS_SINGLE=1)
omarchy_shader(reduce_row_prod_single_f16 shaders/reduce_row_prod.comp -DPASS_SINGLE=1 -DUSE_FP16=1)
omarchy_shader(reduce_row_prod_single_bf16 shaders/reduce_row_prod.comp -DPASS_SINGLE=1 -DUSE_BF16=1)
omarchy_shader(reduce_row_prod_chunk_f32 shaders/reduce_row_prod.comp -DPASS_CHUNK=1)
omarchy_shader(reduce_row_prod_chunk_f16 shaders/reduce_row_prod.comp -DPASS_CHUNK=1 -DUSE_FP16=1)
omarchy_shader(reduce_row_prod_chunk_bf16 shaders/reduce_row_prod.comp -DPASS_CHUNK=1 -DUSE_BF16=1)
omarchy_shader(reduce_row_prod_merge_f32 shaders/reduce_row_prod.comp -DPASS_COMBINE=1)
omarchy_shader(reduce_row_prod_merge_f16 shaders/reduce_row_prod.comp -DPASS_COMBINE=1 -DUSE_FP16=1)
omarchy_shader(reduce_row_prod_merge_bf16 shaders/reduce_row_prod.comp -DPASS_COMBINE=1 -DUSE_BF16=1)
omarchy_shader(reduce_row_i64_chunk shaders/reduce_row_i64.comp -DPASS_CHUNK=1 -DUSE_I64=1)
omarchy_shader(reduce_row_i64_merge shaders/reduce_row_i64.comp -DPASS_COMBINE=1 -DUSE_I64=1)
omarchy_shader(reduce_row_u64_chunk shaders/reduce_row_i64.comp -DPASS_CHUNK=1 -DUSE_U64=1)
omarchy_shader(reduce_row_u64_merge shaders/reduce_row_i64.comp -DPASS_COMBINE=1 -DUSE_U64=1)
omarchy_shader(reduce_col_chunk_f32 shaders/reduce_col_chunk.comp)
omarchy_shader(reduce_col_chunk_f16 shaders/reduce_col_chunk.comp -DUSE_FP16=1)
omarchy_shader(reduce_col_chunk_bf16 shaders/reduce_col_chunk.comp -DUSE_BF16=1)
omarchy_shader(reduce_col_combine_f32 shaders/reduce_col_combine.comp)
omarchy_shader(reduce_col_combine_f16 shaders/reduce_col_combine.comp -DUSE_FP16=1)
omarchy_shader(reduce_col_combine_bf16 shaders/reduce_col_combine.comp -DUSE_BF16=1)
omarchy_shader(reduce_row_chunk_bool shaders/reduce_row_int_bool_chunk.comp -DUSE_BOOL_INPUT=1)
omarchy_shader(reduce_row_chunk_i32 shaders/reduce_row_int_bool_chunk.comp -DUSE_I32=1)
omarchy_shader(reduce_row_chunk_u32 shaders/reduce_row_int_bool_chunk.comp -DUSE_U32=1)
omarchy_shader(reduce_row_chunk_anyall_f32 shaders/reduce_row_int_bool_chunk.comp -DUSE_F32_ANYALL=1)
omarchy_shader(reduce_row_chunk_anyall_f16 shaders/reduce_row_int_bool_chunk.comp -DUSE_F16_ANYALL=1)
omarchy_shader(reduce_row_chunk_anyall_bf16 shaders/reduce_row_int_bool_chunk.comp -DUSE_BF16_ANYALL=1)
omarchy_shader(reduce_row_combine_i32 shaders/reduce_row_int_bool_combine.comp -DUSE_I32=1)
omarchy_shader(reduce_row_combine_u32 shaders/reduce_row_int_bool_combine.comp -DUSE_U32=1)
omarchy_shader(depth_attention_sg32_f32 shaders/depth_attention.comp -DUSE_SG32=1)
omarchy_shader(depth_attention_vec4_sg32_f32 shaders/depth_attention_vec4.comp)
omarchy_shader(depth_attention_norm_vec4_sg32_bf16 shaders/depth_attention_norm_vec4.comp)
omarchy_shader(depth_attention_vec4_apply_fold_sg32_f32 shaders/depth_attention_vec4.comp -DAPPLY_FOLD=1)
omarchy_shader(depth_attention_norm_vec4_apply_fold_sg32_bf16 shaders/depth_attention_norm_vec4.comp -DAPPLY_FOLD=1)
omarchy_shader(depth_attention_vec4_apply_fold_recompute_sg32_f32 shaders/depth_attention_vec4.comp -DAPPLY_FOLD=1 -DAPPLY_FOLD_RECOMPUTE=1)
omarchy_shader(depth_attention_norm_vec4_apply_fold_recompute_sg32_bf16 shaders/depth_attention_norm_vec4.comp -DAPPLY_FOLD=1 -DAPPLY_FOLD_RECOMPUTE=1)
omarchy_shader(inkling_rms_norm_cast_vec4_sg32_bf16 shaders/inkling_rms_norm_cast_vec4.comp)
omarchy_shader(inkling_message_gate_pre_down_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=0)
omarchy_shader(inkling_message_gate_pre_down_batch4_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=1)
omarchy_shader(inkling_moe_router_scores_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=1)
omarchy_shader(inkling_moe_router_fused_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=1 -DUSE_SG32=1 -DFUSED_TOPK=1)
omarchy_shader(inkling_moe_router_scores_batch4_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=4)
omarchy_shader(inkling_moe_router_fused_batch4_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=4 -DUSE_SG32=1 -DFUSED_TOPK=1)
omarchy_shader(inkling_moe_router_scores_batch8_vec4_sg32_f32 shaders/inkling_moe_router_scores_vec4_sg32.comp -DBATCH_MAX=8)
omarchy_shader(inkling_norm_apply_vec4_f32 shaders/inkling_norm_apply_vec4_f32.comp)
omarchy_shader(inkling_qkvr_norm_sg32_bf16 shaders/inkling_qkvr_norm_sg32.comp)
omarchy_shader(inkling_qkvr_norm_sg32_kvconv_bf16 shaders/inkling_qkvr_norm_sg32.comp -DQKVR_KV_CONV=1)
omarchy_shader(inkling_rel_logits_mask_2d_bf16 shaders/inkling_rel_logits_mask_2d.comp)
omarchy_shader(inkling_rel_logits_mask_2d_norm_bf16 shaders/inkling_rel_logits_mask_2d.comp -DREL_NORM=1)
omarchy_shader(sdpa_decode_single_ms_bf16_hd128 shaders/sdpa_decode_single_ms_bf16_hd128.comp)
omarchy_shader(sdpa_decode_single_ms_outgate_bf16_hd128 shaders/sdpa_decode_single_ms_bf16_hd128.comp -DSDPA_OUTGATE=1)
omarchy_shader(sdpa_decode_single_ms_selfnorm_bf16_hd128 shaders/sdpa_decode_single_ms_bf16_hd128.comp -DSDPA_OUTGATE=1 -DSDPA_SELFNORM=1)
omarchy_shader(gather_qmm_nvfp4_w2_r2s8_bf16 shaders/gather_qmm_fp4_w2.comp -DROWS_PER_SG=2u -DSUBGROUPS=8u -DIS_NVFP4=1)
omarchy_shader(gather_qmm_nvfp4_l8s8_bf16 shaders/gather_qmm_nvfp4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_nvfp4_l16s8_bf16 shaders/gather_qmm_nvfp4_lanes.comp -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_nvfp4_l8s8r2_bf16 shaders/gather_qmm_nvfp4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2)
omarchy_shader(gather_qmm_nvfp4_l8s8r2_convres_epi_bf16 shaders/gather_qmm_nvfp4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2 -DCMB_CONVRES=1)
omarchy_shader(gather_qmm_nvfp4_combine_l8s8_bf16 shaders/gather_qmm_nvfp4_combine_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_nvfp4_combine_l16s8_bf16 shaders/gather_qmm_nvfp4_combine_lanes.comp -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_mxfp4_l8s8_bf16 shaders/gather_qmm_mxfp4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_mxfp4_l16s8_bf16 shaders/gather_qmm_mxfp4_lanes.comp -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_nvfp4_group4_l8s8_bf16 shaders/gather_qmm_nvfp4_group4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_nvfp4_group4_l8s8_r2_bf16 shaders/gather_qmm_nvfp4_group4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2)
omarchy_shader(gather_qmm_nvfp4_group4_l16s8_bf16 shaders/gather_qmm_nvfp4_group4_lanes.comp -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_mxfp4_group4_l8s8_bf16 shaders/gather_qmm_mxfp4_group4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(gather_qmm_mxfp4_group4_l8s8_r2_bf16 shaders/gather_qmm_mxfp4_group4_lanes.comp -DLANES_PER_ROW=8 -DSUBGROUPS=8 -DROWS_PER_LANE=2)
omarchy_shader(gather_qmm_mxfp4_group4_l16s8_bf16 shaders/gather_qmm_mxfp4_group4_lanes.comp -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch2_w2_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=2 -DSLOTS_PER_GROUP=8u)
omarchy_shader(qmm_vec_q4_batch3_w2_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=3 -DSLOTS_PER_GROUP=8u)
omarchy_shader(qmm_vec_q4_batch4_w2_inline_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=4 -DSLOTS_PER_GROUP=8u -DINLINE_B4=1)
omarchy_shader(qmm_vec_q4_batch5_w2_inline_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=5 -DSLOTS_PER_GROUP=8u -DINLINE_B4=1)
omarchy_shader(qmm_vec_q4_batch6_w2_inline_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=6 -DSLOTS_PER_GROUP=8u -DINLINE_B4=1)
omarchy_shader(qmm_vec_q4_batch7_w2_inline_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=7 -DSLOTS_PER_GROUP=8u -DINLINE_B4=1)
omarchy_shader(qmm_vec_q4_batch8_w2_inline_s8_bf16 shaders/qmm_vec_q4_batch_w2.comp -DBATCH_ROWS=8 -DSLOTS_PER_GROUP=8u -DINLINE_B4=1)
omarchy_shader(qmm_vec_q4_batch2_lowreg_l8s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=2 -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch3_lowreg_l8s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=3 -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch4_lowreg_l8s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=4 -DLANES_PER_ROW=8 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch2_lowreg_l16s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=2 -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch3_lowreg_l16s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=3 -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch4_lowreg_l16s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=4 -DLANES_PER_ROW=16 -DSUBGROUPS=8)
omarchy_shader(qmm_vec_q4_batch4_lowreg_l32s8_bf16 shaders/qmm_vec_q4_batch_lowreg.comp -DBATCH_ROWS=4 -DLANES_PER_ROW=32 -DSUBGROUPS=8)
omarchy_shader(inkling_message_gate_pre_down_r2_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=0 -DROWS_PER_WG=2)
omarchy_shader(inkling_message_gate_pre_down_batch4_r2_vec4_sg32_bf16 shaders/inkling_message_gate_pre_down_vec4_sg32.comp -DBATCH_MODE=1 -DROWS_PER_WG=2)
omarchy_shader(inkling_message_gate_post_r64_vec2_sg32_f32 shaders/inkling_message_gate_post_r64_vec2_sg32.comp -DBATCH_MODE=0)
omarchy_shader(inkling_message_gate_pre_down_x3_sg32_bf16 shaders/inkling_message_gate_pre_down_x3_sg32.comp)
omarchy_shader(inkling_message_gate_post_x3_sg32_f32 shaders/inkling_message_gate_post_x3_sg32.comp)
omarchy_shader(inkling_message_gate_post_batch4_r64_vec2_sg32_f32 shaders/inkling_message_gate_post_r64_vec2_sg32.comp -DBATCH_MODE=1)
omarchy_shader(inkling_message_gate_post_norm_r64_vec2_sg32_bf16 shaders/inkling_message_gate_post_norm_r64_vec2_sg32.comp -DBATCH_MODE=0)
omarchy_shader(inkling_message_gate_post_norm_batch4_r64_vec2_sg32_bf16 shaders/inkling_message_gate_post_norm_r64_vec2_sg32.comp -DBATCH_MODE=1)
omarchy_shader(depth_attention_scores_sg32_f32 shaders/depth_attention.comp -DUSE_SG32=1 -DINKLING_SPLIT_SCORES=1)
omarchy_shader(depth_attention_mix_f32 shaders/depth_attention.comp -DINKLING_SPLIT_MIX=1)
omarchy_shader(depth_attention_norm_mix_f32 shaders/depth_attention_norm.comp -DUSE_SPLIT=1)
omarchy_shader(depth_attention_norm_apply_sg32_bf16 shaders/depth_attention_norm_apply.comp)
omarchy_shader(inkling_rms_norm_cast_sg32_bf16 shaders/inkling_rms_norm_cast.comp -DUSE_SG32=1)
omarchy_shader(inkling_moe_router_topk_sg32_f32 shaders/inkling_moe_router_topk.comp -DUSE_SG32=1)
omarchy_shader(gather_qmm_tile_f16 shaders/gather_qmm_tile.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_tile_bf16 shaders/gather_qmm_tile.comp -DUSE_BF16=1)
omarchy_shader(gather_qmm_tile_fp_f16 shaders/gather_qmm_tile_fp.comp -DUSE_FP16=1)
omarchy_shader(gather_qmm_tile_fp_bf16 shaders/gather_qmm_tile_fp.comp -DUSE_BF16=1)
omarchy_shader(gather_qmm_nb_fp_f32 shaders/gather_qmm.comp -DFP_MODE=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_fp_f16 shaders/gather_qmm.comp -DFP_MODE=1 -DUSE_FP16=1 -DNO_BIAS=1)
omarchy_shader(gather_qmm_nb_fp_bf16 shaders/gather_qmm.comp -DFP_MODE=1 -DUSE_BF16=1 -DNO_BIAS=1)
# qqmm: the fp variants plus the nvfp4 output global-scale correction
# (binding 4 carries the float32 global_scale_w word).
omarchy_shader(gather_qmm_nb_fp_hgs_f32 shaders/gather_qmm.comp -DFP_MODE=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
omarchy_shader(gather_qmm_nb_fp_hgs_f16 shaders/gather_qmm.comp -DFP_MODE=1 -DUSE_FP16=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
omarchy_shader(gather_qmm_nb_fp_hgs_bf16 shaders/gather_qmm.comp -DFP_MODE=1 -DUSE_BF16=1 -DNO_BIAS=1 -DUSE_OUT_GLOBAL_SCALE=1)
omarchy_shader(fft_f32 shaders/fft_c2c.comp)
omarchy_shader(fft_real_f32 shaders/fft_real_extract.comp)
omarchy_shader(fft_stage_f32 shaders/fft_stage.comp)
# Wave 7 (linear algebra). One workgroup per batch matrix, float32 only,
# matching the upstream CPU dtype contract.
omarchy_shader(linalg_cholesky_f32 shaders/linalg_cholesky.comp)
omarchy_shader(linalg_inverse_f32 shaders/linalg_inverse.comp)
omarchy_shader(linalg_lu_f32 shaders/linalg_lu.comp)
omarchy_shader(linalg_qr_f32 shaders/linalg_qr.comp)
omarchy_shader(linalg_eigh_f32 shaders/linalg_eigh.comp)
omarchy_shader(linalg_eig_f32 shaders/linalg_eig.comp)
omarchy_shader(linalg_svd_f32 shaders/linalg_svd.comp)
omarchy_shader(linalg_svd_finalize_f32 shaders/linalg_svd_finalize.comp)
# G18G runs the latency-bound float linalg workgroups at 128 lanes (M6X-08);
# the 256-lane blobs above stay the default on every other part.
omarchy_shader(linalg_inverse_f32_g18 shaders/linalg_inverse.comp -DLINALG_WG=128)
omarchy_shader(linalg_qr_f32_g18 shaders/linalg_qr.comp -DLINALG_WG=128)
omarchy_shader(linalg_eig_f32_g18 shaders/linalg_eig.comp -DLINALG_WG=128)
omarchy_shader(fast_rms_norm_f32 shaders/fast_norm.comp)
omarchy_shader(fast_rms_norm_f32_sg shaders/fast_rms_norm_f32_sg.comp)
omarchy_shader(fast_add_rms_norm_f32_sg shaders/fast_add_rms_norm_f32_sg.comp)
omarchy_shader(fast_add_layer_norm_f32_sg shaders/fast_add_layer_norm_f32_sg.comp)
omarchy_shader(fast_rms_norm_f32_vec4 shaders/fast_rms_norm_f32_vec4.comp)
omarchy_shader(fast_rms_norm_bf16in_f32_vec4 shaders/fast_rms_norm_f32_vec4.comp -DBF16_IN=1)
omarchy_shader(fast_rms_norm_f32_sg128 shaders/fast_rms_norm_f32_vec4.comp -DROW128_SG=1)
omarchy_shader(fast_add_rms_norm_bf16_vec4 shaders/fast_add_rms_norm_bf16_vec4.comp)
omarchy_shader(fast_rms_norm_bf16_vec4 shaders/fast_rms_norm_bf16_vec4.comp)
omarchy_shader(fast_rms_norm_f16 shaders/fast_norm.comp -DUSE_FP16=1)
omarchy_shader(fast_rms_norm_bf16 shaders/fast_norm.comp -DUSE_BF16=1)
omarchy_shader(fast_rms_norm_bf16_sg shaders/fast_rms_norm_bf16_sg.comp)
omarchy_shader(fast_rms_norm_f16_sg shaders/fast_rms_norm_f16_sg.comp)
omarchy_shader(fast_add_rms_norm_f16_sg shaders/fast_add_rms_norm_f16_sg.comp)
omarchy_shader(fast_add_rms_norm_bf16_sg shaders/fast_add_rms_norm_bf16_sg.comp)
omarchy_shader(fast_rms_norm_apple_bf16 shaders/fast_norm_apple.comp -DUSE_BF16=1)
omarchy_shader(fast_rms_norm_pair128_bf16 shaders/fast_rms_norm_pair128.comp)
omarchy_shader(fast_rms_norm_apple_bf16_wg128 shaders/fast_norm_apple.comp -DUSE_BF16=1 -DNORM_WG=128)
omarchy_shader(fast_add_norm_apple_bf16 shaders/fast_add_norm_apple.comp -DUSE_BF16=1)
omarchy_shader(fast_norm_gated_bf16 shaders/fast_norm_gated.comp -DUSE_BF16=1)
omarchy_shader(fast_norm_gated_only_bf16 shaders/fast_norm_gated.comp -DUSE_BF16=1 -DGATED_ONLY=1)
omarchy_shader(gdn_conv_decode_bf16 shaders/gdn_conv_decode.comp -DUSE_BF16=1)
omarchy_shader(fast_norm_gated_apple_bf16 shaders/fast_norm_gated.comp -DUSE_BF16=1 -DAPPLE_REDUCTION=1)
omarchy_shader(fast_norm_gated_only_apple_bf16 shaders/fast_norm_gated.comp -DUSE_BF16=1 -DGATED_ONLY=1 -DAPPLE_REDUCTION=1)
omarchy_shader(fast_norm_gated_sg128_bf16 shaders/fast_norm_gated_sg128.comp)
omarchy_shader(fast_norm_gated_only_sg128_bf16 shaders/fast_norm_gated_sg128.comp -DGATED_ONLY=1)
omarchy_shader(gdn_conv_decode_apple_bf16 shaders/gdn_conv_decode.comp -DUSE_BF16=1 -DAPPLE_REDUCTION=1)
omarchy_shader(fast_layer_norm_f32 shaders/fast_norm.comp -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_f16 shaders/fast_norm.comp -DUSE_FP16=1 -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_bf16 shaders/fast_norm.comp -DUSE_BF16=1 -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_f32_sg shaders/fast_layer_norm_sg.comp)
omarchy_shader(fast_layer_norm_f16_sg shaders/fast_layer_norm_sg.comp -DUSE_FP16=1 -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_bf16_sg shaders/fast_layer_norm_sg.comp -DUSE_BF16=1 -DLAYER_NORM=1)
omarchy_shader(fast_rms_norm_vjp_dx_f32 shaders/fast_norm_vjp_dx.comp)
omarchy_shader(fast_rms_norm_vjp_dx_f16 shaders/fast_norm_vjp_dx.comp -DUSE_FP16=1)
omarchy_shader(fast_rms_norm_vjp_dx_bf16 shaders/fast_norm_vjp_dx.comp -DUSE_BF16=1)
omarchy_shader(fast_layer_norm_vjp_dx_f32 shaders/fast_norm_vjp_dx.comp -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_vjp_dx_f16 shaders/fast_norm_vjp_dx.comp -DUSE_FP16=1 -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_vjp_dx_bf16 shaders/fast_norm_vjp_dx.comp -DUSE_BF16=1 -DLAYER_NORM=1)
omarchy_shader(fast_rms_norm_vjp_dw_f32 shaders/fast_norm_vjp_dw.comp)
omarchy_shader(fast_rms_norm_vjp_dw_f16 shaders/fast_norm_vjp_dw.comp -DUSE_FP16=1)
omarchy_shader(fast_rms_norm_vjp_dw_bf16 shaders/fast_norm_vjp_dw.comp -DUSE_BF16=1)
omarchy_shader(fast_layer_norm_vjp_dw_f32 shaders/fast_norm_vjp_dw.comp -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_vjp_dw_f16 shaders/fast_norm_vjp_dw.comp -DUSE_FP16=1 -DLAYER_NORM=1)
omarchy_shader(fast_layer_norm_vjp_dw_bf16 shaders/fast_norm_vjp_dw.comp -DUSE_BF16=1 -DLAYER_NORM=1)
omarchy_shader(fast_rms_norm_vjp_dw_reduce_f32 shaders/fast_norm_vjp_dw_reduce.comp)
omarchy_shader(fast_rms_norm_vjp_dw_reduce_f16 shaders/fast_norm_vjp_dw_reduce.comp -DUSE_FP16=1)
omarchy_shader(fast_rms_norm_vjp_dw_reduce_bf16 shaders/fast_norm_vjp_dw_reduce.comp -DUSE_BF16=1)
omarchy_shader(fast_cross_entropy_vjp_f32 shaders/fast_cross_entropy_vjp.comp)
omarchy_shader(fast_cross_entropy_vjp_f16 shaders/fast_cross_entropy_vjp.comp -DUSE_FP16=1)
omarchy_shader(fast_cross_entropy_vjp_bf16 shaders/fast_cross_entropy_vjp.comp -DUSE_BF16=1)
omarchy_shader(fast_cross_entropy_f32 shaders/fast_cross_entropy.comp)
omarchy_shader(fast_cross_entropy_f16 shaders/fast_cross_entropy.comp -DUSE_FP16=1)
omarchy_shader(fast_cross_entropy_bf16 shaders/fast_cross_entropy.comp -DUSE_BF16=1)
omarchy_shader(fast_rope_f32 shaders/fast_rope.comp)
omarchy_shader(fast_rope_f16 shaders/fast_rope.comp -DUSE_FP16=1)
omarchy_shader(fast_rope_bf16 shaders/fast_rope.comp -DUSE_BF16=1)
omarchy_shader(fast_rope_halfsplit_bf16 shaders/fast_rope.comp -DUSE_BF16=1 -DROPE_HALF_SPLIT_ONLY=1)
omarchy_shader(fast_rope_halfsplit_f16 shaders/fast_rope.comp -DUSE_FP16=1 -DROPE_HALF_SPLIT_ONLY=1)
omarchy_shader(fast_rope_freqs_halfsplit_f16 shaders/fast_rope.comp -DUSE_FREQS=1 -DUSE_FP16=1 -DROPE_HALF_SPLIT_ONLY=1)
omarchy_shader(fast_rope_freqs_halfsplit_bf16 shaders/fast_rope.comp -DUSE_FREQS=1 -DUSE_BF16=1 -DROPE_HALF_SPLIT_ONLY=1)
omarchy_shader(fast_rope_freqs_f32 shaders/fast_rope.comp -DUSE_FREQS=1)
omarchy_shader(fast_rope_freqs_f16 shaders/fast_rope.comp -DUSE_FREQS=1 -DUSE_FP16=1)
omarchy_shader(fast_rope_freqs_bf16 shaders/fast_rope.comp -DUSE_FREQS=1 -DUSE_BF16=1)
omarchy_shader(fast_rope_norm_bf16 shaders/fast_rope_norm.comp -DUSE_BF16=1)
omarchy_shader(fast_rope_norm_apple_bf16 shaders/fast_rope_norm.comp -DUSE_BF16=1 -DAPPLE_REDUCTION=1)
omarchy_shader(fast_rope_norm_pair_bf16 shaders/fast_rope_norm_pair.comp)
omarchy_shader(fast_rope_norm_pair_apple_bf16 shaders/fast_rope_norm_pair.comp -DAPPLE_REDUCTION=1)
omarchy_shader(fast_rope_norm_pair_bf16_w64 shaders/fast_rope_norm_pair.comp -DROPE_NORM_THREADS=64)
omarchy_shader(fast_rope_norm_pair_sg128_bf16 shaders/fast_rope_norm_pair_sg128_bf16.comp)
omarchy_shader(fast_rope_norm_sg128_bf16 shaders/fast_rope_norm_sg128_bf16.comp)
omarchy_shader(fast_rope_norm_bf16_w128 shaders/fast_rope_norm.comp -DUSE_BF16=1 -DROPE_NORM_THREADS=128)
omarchy_shader(fast_rope_norm_apple_bf16_w128 shaders/fast_rope_norm.comp -DUSE_BF16=1 -DAPPLE_REDUCTION=1 -DROPE_NORM_THREADS=128)

omarchy_shader(fp8_to_f32 shaders/fp8.comp -DFP8_TO_FLOAT=1)
omarchy_shader(fp8_to_f16 shaders/fp8.comp -DFP8_TO_FLOAT=1 -DUSE_FP16=1)
omarchy_shader(fp8_to_bf16 shaders/fp8.comp -DFP8_TO_FLOAT=1 -DUSE_BF16=1)
omarchy_shader(fp8_from_f32 shaders/fp8.comp)
omarchy_shader(fp8_from_f16 shaders/fp8.comp -DUSE_FP16=1)
omarchy_shader(fp8_from_bf16 shaders/fp8.comp -DUSE_BF16=1)
# Complex64 transport (Complex64Transport). One element is a vec2
# (re, im) pair of float32 words; no 16-bit storage features are
# involved. The cast matrix mirrors the upstream static_cast rules:
# any real source promotes to (x, 0), and a complex64 source reads
# real() for a real destination.
omarchy_shader(complex_elementwise shaders/complex_elementwise.comp)
omarchy_shader(complex_real shaders/complex_extract.comp)
omarchy_shader(complex_imag shaders/complex_extract.comp -DSELECT_IMAG=1)
omarchy_shader(complex_abs shaders/complex_extract.comp -DABS_OP=1)
omarchy_shader(complex_abs_as_complex shaders/complex_extract.comp -DABS_OP=1 -DABS_AS_COMPLEX=1)
omarchy_shader(cast_f32_c64 shaders/cast.comp -DDEST_C64=1)
omarchy_shader(cast_i32_c64 shaders/cast.comp -DSOURCE_I32=1 -DDEST_C64=1)
omarchy_shader(cast_u32_c64 shaders/cast.comp -DSOURCE_U32=1 -DDEST_C64=1)
omarchy_shader(cast_bool_c64 shaders/cast.comp -DSOURCE_BOOL=1 -DDEST_C64=1)
omarchy_shader(cast_f16_c64 shaders/cast.comp -DSOURCE_FP16=1 -DDEST_C64=1)
omarchy_shader(cast_bf16_c64 shaders/cast.comp -DSOURCE_BF16=1 -DDEST_C64=1)
omarchy_shader(cast_c64_f32 shaders/cast.comp -DSOURCE_C64=1)
# Numeric casts: one blob per source/destination storage-width pair.
# Runtime dtype codes preserve integer signedness, floating conversion,
# and complex real-part projection without a per-dtype kernel matrix.
omarchy_shader(cast_int_w1_w1 shaders/cast_int.comp -DSRC_W=1 -DDST_W=1)
omarchy_shader(cast_int_w1_w2 shaders/cast_int.comp -DSRC_W=1 -DDST_W=2)
omarchy_shader(cast_int_w1_w4 shaders/cast_int.comp -DSRC_W=1 -DDST_W=4)
omarchy_shader(cast_int_w1_w8 shaders/cast_int.comp -DSRC_W=1 -DDST_W=8)
omarchy_shader(cast_int_w2_w1 shaders/cast_int.comp -DSRC_W=2 -DDST_W=1)
omarchy_shader(cast_int_w2_w2 shaders/cast_int.comp -DSRC_W=2 -DDST_W=2)
omarchy_shader(cast_int_w2_w4 shaders/cast_int.comp -DSRC_W=2 -DDST_W=4)
omarchy_shader(cast_int_w2_w8 shaders/cast_int.comp -DSRC_W=2 -DDST_W=8)
omarchy_shader(cast_int_w4_w1 shaders/cast_int.comp -DSRC_W=4 -DDST_W=1)
omarchy_shader(cast_int_w4_w2 shaders/cast_int.comp -DSRC_W=4 -DDST_W=2)
omarchy_shader(cast_int_w4_w4 shaders/cast_int.comp -DSRC_W=4 -DDST_W=4)
omarchy_shader(cast_int_w4_w8 shaders/cast_int.comp -DSRC_W=4 -DDST_W=8)
omarchy_shader(cast_int_w8_w1 shaders/cast_int.comp -DSRC_W=8 -DDST_W=1)
omarchy_shader(cast_int_w8_w2 shaders/cast_int.comp -DSRC_W=8 -DDST_W=2)
omarchy_shader(cast_int_w8_w4 shaders/cast_int.comp -DSRC_W=8 -DDST_W=4)
omarchy_shader(cast_int_w8_w8 shaders/cast_int.comp -DSRC_W=8 -DDST_W=8)
omarchy_shader(fill_c64 shaders/fill.comp -DUSE_COMPLEX64=1)
omarchy_shader(copy_general_c64 shaders/copy_general.comp -DUSE_COMPLEX64=1)
omarchy_shader(fill_u64 shaders/fill.comp -DUSE_U64=1)
omarchy_shader(fill_u16 shaders/fill.comp -DUSE_U16=1)
# Kernel-name table: the profiler records kernel names from the loaded
# library at dispatch time, not an enum index mapped against a possibly
# different compute.h later. Regenerates whenever compute.h changes.
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/kernel_names.h"
  COMMAND
    "${CMAKE_COMMAND}"
    -DCOMPUTE_H=${CMAKE_CURRENT_SOURCE_DIR}/compute.h
    -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/shaders/kernel_names.h
    -P "${CMAKE_CURRENT_SOURCE_DIR}/gen_kernel_names.cmake"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/compute.h"
          "${CMAKE_CURRENT_SOURCE_DIR}/gen_kernel_names.cmake"
  VERBATIM)
list(APPEND OMARCHY_SHADER_HEADERS
     "${CMAKE_CURRENT_BINARY_DIR}/shaders/kernel_names.h")

add_custom_target(omarchy_shaders DEPENDS ${OMARCHY_SHADER_HEADERS})
add_dependencies(mlx omarchy_shaders)

# The ahead-of-time metal2vk module cache ships next to libmlx.so; the
# route resolves it as <library dir>/m2v_aot (MLX_OMARCHY_M2V_AOT_DIR
# overrides). tools/fill_m2v_aot.py refreshes it where the toolchain lives.
install(
  DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/m2v_aot
  DESTINATION lib
  FILES_MATCHING
  PATTERN "*.spv"
  PATTERN "*.json")

target_sources(
  mlx
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/allocator.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/compiled.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/compute.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/custom_kernel.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/m2v_route.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/coopmat_select.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/device.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/device_exts.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/capability_sim.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/device_info.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/encoder.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/eval.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/event.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/fence.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/copy.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/cpu_pd_hold.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/primitives.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/slicing.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/fused_chain.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/stream.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/ane/manifest.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/ane/bundle.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/ane/worker.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/ane/worker_libane.cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/vulkan.cpp)
target_include_directories(mlx PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/shaders")
if(OMARCHY_BF16_DIRECT)
  target_compile_definitions(mlx PRIVATE MLX_OMARCHY_BF16_DIRECT=1)
endif()

# The custom-kernel translation cache keys on the translator's own source
# hash: a rebuilt binary with changed translation logic must never serve
# cached GLSL from the previous binary. Generated into the same shaders/
# include dir as the embedded SPIR-V headers.
set(MLX_OMARCHY_TRANSLATOR_SOURCE_HASH "")
foreach(source custom_kernel.cpp custom_kernel_cbq.h cbq_msl.inc custom_kernel_bm32.h bm32_msl.inc custom_kernel_ssm.h ssm_msl.inc)
  set(path "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(SHA256 "${path}" hash)
  string(APPEND MLX_OMARCHY_TRANSLATOR_SOURCE_HASH "${hash}")
endforeach()
string(SHA256 MLX_OMARCHY_TRANSLATOR_SOURCE_HASH
       "${MLX_OMARCHY_TRANSLATOR_SOURCE_HASH}")
file(GENERATE
     OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/translation_version.h"
     CONTENT "// Generated by CMake; do not edit.\n#define MLX_OMARCHY_TRANSLATOR_SOURCE_SHA \"${MLX_OMARCHY_TRANSLATOR_SOURCE_HASH}\"\n")
if(MLX_OMARCHY_ANE_SOURCE_DIR)
  target_sources(mlx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ane/runtime.cpp)
  add_executable(
    mlx-omarchy-ane-worker
    ${CMAKE_CURRENT_SOURCE_DIR}/ane/worker_main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ane/runtime_worker.cpp)
  target_link_libraries(mlx-omarchy-ane-worker PRIVATE mlx mlx_omarchy_libane)
  set_target_properties(mlx-omarchy-ane-worker PROPERTIES
                        INSTALL_RPATH "$ORIGIN/../lib")
  target_compile_definitions(
    mlx PRIVATE
    MLX_OMARCHY_ANE_LIBRARY_BUILD_PATH="$<TARGET_FILE:mlx>"
    MLX_OMARCHY_ANE_WORKER_BUILD_PATH="$<TARGET_FILE:mlx-omarchy-ane-worker>")
  install(TARGETS mlx-omarchy-ane-worker
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/ane/mlx-omarchy-ane.conf
          DESTINATION lib/tmpfiles.d)
endif()


# The backend dlopens libvulkan at runtime; only headers are needed at compile
# time.
if(TARGET Vulkan::Headers)
  target_link_libraries(mlx PUBLIC Vulkan::Headers)
else()
  target_include_directories(mlx PUBLIC ${Vulkan_INCLUDE_DIRS})
endif()
