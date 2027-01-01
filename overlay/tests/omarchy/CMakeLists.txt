if(MLX_BUILD_GGUF AND TARGET gguflib)
  FetchContent_GetProperties(gguflib SOURCE_DIR gguf_source_dir)
  add_executable(omarchy_gguf_q4_k_tests test_gguf_q4_k.c)
  target_include_directories(omarchy_gguf_q4_k_tests PRIVATE "${gguf_source_dir}")
  target_link_libraries(omarchy_gguf_q4_k_tests PRIVATE gguflib m)
  add_test(NAME omarchy_gguf_q4_k_tests COMMAND omarchy_gguf_q4_k_tests)
endif()

add_executable(omarchy_exl3_slc_route_order_tests test_exl3_slc_route_order.cpp)
target_link_libraries(omarchy_exl3_slc_route_order_tests PRIVATE mlx doctest)
target_include_directories(omarchy_exl3_slc_route_order_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_exl3_slc_route_order_tests COMMAND omarchy_exl3_slc_route_order_tests)

add_executable(omarchy_exl3_slc_deq_lavapipe_tests test_exl3_slc_deq_lavapipe.cpp)
target_link_libraries(omarchy_exl3_slc_deq_lavapipe_tests PRIVATE mlx doctest)
if(TARGET Vulkan::Vulkan)
  target_link_libraries(omarchy_exl3_slc_deq_lavapipe_tests PRIVATE Vulkan::Vulkan)
endif()
target_include_directories(omarchy_exl3_slc_deq_lavapipe_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_include_directories(omarchy_exl3_slc_deq_lavapipe_tests PRIVATE
                           ${CMAKE_BINARY_DIR}/mlx/backend/omarchy/shaders)
if(TARGET omarchy_shaders)
  add_dependencies(omarchy_exl3_slc_deq_lavapipe_tests omarchy_shaders)
endif()
add_test(NAME omarchy_exl3_slc_deq_lavapipe_tests COMMAND omarchy_exl3_slc_deq_lavapipe_tests)
set_tests_properties(omarchy_exl3_slc_deq_lavapipe_tests PROPERTIES TIMEOUT 300)

add_executable(omarchy_qtip325_deq_lavapipe_tests test_qtip325_deq_lavapipe.cpp)
target_link_libraries(omarchy_qtip325_deq_lavapipe_tests PRIVATE mlx doctest)
if(TARGET Vulkan::Vulkan)
  target_link_libraries(omarchy_qtip325_deq_lavapipe_tests PRIVATE Vulkan::Vulkan)
endif()
target_include_directories(omarchy_qtip325_deq_lavapipe_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_include_directories(omarchy_qtip325_deq_lavapipe_tests PRIVATE
                           ${CMAKE_BINARY_DIR}/mlx/backend/omarchy/shaders)
# The qtip325 decode arm is a dispatch-level prototype with no ComputeKernel
# row yet — the shader is built test-locally so the backend omarchy_shader()
# table stays fully wired (check_compute_kernel_wiring rule 3).
set(QTIP325_SHADERS_DIR ${CMAKE_CURRENT_BINARY_DIR}/qtip325_shaders)
set(QTIP325_SPV ${QTIP325_SHADERS_DIR}/qtip325_deq.spv)
set(QTIP325_HDR ${QTIP325_SHADERS_DIR}/qtip325_deq.h)
set(QTIP325_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/shaders/qtip325_deq.comp)
# Configure-time generation too: the syntax gate sweeps TUs without building
# the test target, so the header must exist on disk right after configure.
# Skipped when no shader toolchain is on PATH (e.g. pytest's standalone
# configure of this directory): the build-time command below fails the same
# way there as any other shader target.
if(OMARCHY_GLSLC OR OMARCHY_GLSLANG)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${QTIP325_SHADERS_DIR}")
  if(OMARCHY_GLSLC)
    execute_process(
      COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${QTIP325_SRC}"
              -o "${QTIP325_SPV}"
      RESULT_VARIABLE QTIP325_CFG_RESULT
      ERROR_VARIABLE QTIP325_CFG_ERR)
  else()
    execute_process(
      COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 "${QTIP325_SRC}"
              -o "${QTIP325_SPV}"
      RESULT_VARIABLE QTIP325_CFG_RESULT
      ERROR_VARIABLE QTIP325_CFG_ERR)
  endif()
  if(QTIP325_CFG_RESULT EQUAL 0)
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -DINPUT=${QTIP325_SPV} -DOUTPUT=${QTIP325_HDR}
              -DNAME=qtip325_deq
              -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
      RESULT_VARIABLE QTIP325_CFG_RESULT
      ERROR_VARIABLE QTIP325_CFG_ERR)
  endif()
  if(NOT QTIP325_CFG_RESULT EQUAL 0)
    message(FATAL_ERROR "qtip325_deq test-local shader build failed: ${QTIP325_CFG_ERR}")
  endif()
endif()
if(OMARCHY_GLSLC)
  add_custom_command(
    OUTPUT "${QTIP325_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${QTIP325_SHADERS_DIR}"
    COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${QTIP325_SRC}"
            -o "${QTIP325_SPV}"
    DEPENDS "${QTIP325_SRC}"
    VERBATIM)
else()
  add_custom_command(
    OUTPUT "${QTIP325_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${QTIP325_SHADERS_DIR}"
    COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 "${QTIP325_SRC}"
            -o "${QTIP325_SPV}"
    DEPENDS "${QTIP325_SRC}"
    VERBATIM)
endif()
add_custom_command(
  OUTPUT "${QTIP325_HDR}"
  COMMAND
    "${CMAKE_COMMAND}" -DINPUT=${QTIP325_SPV} -DOUTPUT=${QTIP325_HDR}
    -DNAME=qtip325_deq
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
  DEPENDS "${QTIP325_SPV}"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
  VERBATIM)
target_sources(omarchy_qtip325_deq_lavapipe_tests PRIVATE "${QTIP325_HDR}")
target_include_directories(omarchy_qtip325_deq_lavapipe_tests PRIVATE
                           ${QTIP325_SHADERS_DIR})
add_test(NAME omarchy_qtip325_deq_lavapipe_tests COMMAND omarchy_qtip325_deq_lavapipe_tests)
set_tests_properties(omarchy_qtip325_deq_lavapipe_tests PROPERTIES TIMEOUT 300)

add_executable(omarchy_fitq_deq_lavapipe_tests test_fitq_deq_lavapipe.cpp)
target_link_libraries(omarchy_fitq_deq_lavapipe_tests PRIVATE mlx doctest)
if(TARGET Vulkan::Vulkan)
  target_link_libraries(omarchy_fitq_deq_lavapipe_tests PRIVATE Vulkan::Vulkan)
endif()
target_include_directories(omarchy_fitq_deq_lavapipe_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_include_directories(omarchy_fitq_deq_lavapipe_tests PRIVATE
                           ${CMAKE_BINARY_DIR}/mlx/backend/omarchy/shaders)
# Same test-local shader build as qtip325_deq — dispatch-level prototype,
# no ComputeKernel row (check_compute_kernel_wiring rule 3).
set(FITQ_SHADERS_DIR ${CMAKE_CURRENT_BINARY_DIR}/fitq_shaders)
set(FITQ_SPV ${FITQ_SHADERS_DIR}/fitq_deq.spv)
set(FITQ_HDR ${FITQ_SHADERS_DIR}/fitq_deq.h)
set(FITQ_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/shaders/fitq_deq.comp)
if(OMARCHY_GLSLC OR OMARCHY_GLSLANG)
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQ_SHADERS_DIR}")
  if(OMARCHY_GLSLC)
    execute_process(
      COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${FITQ_SRC}"
              -o "${FITQ_SPV}"
      RESULT_VARIABLE FITQ_CFG_RESULT
      ERROR_VARIABLE FITQ_CFG_ERR)
  else()
    execute_process(
      COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 "${FITQ_SRC}"
              -o "${FITQ_SPV}"
      RESULT_VARIABLE FITQ_CFG_RESULT
      ERROR_VARIABLE FITQ_CFG_ERR)
  endif()
  if(FITQ_CFG_RESULT EQUAL 0)
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -DINPUT=${FITQ_SPV} -DOUTPUT=${FITQ_HDR}
              -DNAME=fitq_deq
              -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
      RESULT_VARIABLE FITQ_CFG_RESULT
      ERROR_VARIABLE FITQ_CFG_ERR)
  endif()
  if(NOT FITQ_CFG_RESULT EQUAL 0)
    message(FATAL_ERROR "fitq_deq test-local shader build failed: ${FITQ_CFG_ERR}")
  endif()
endif()
if(OMARCHY_GLSLC)
  add_custom_command(
    OUTPUT "${FITQ_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQ_SHADERS_DIR}"
    COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${FITQ_SRC}"
            -o "${FITQ_SPV}"
    DEPENDS "${FITQ_SRC}"
    VERBATIM)
else()
  add_custom_command(
    OUTPUT "${FITQ_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQ_SHADERS_DIR}"
    COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3 "${FITQ_SRC}"
            -o "${FITQ_SPV}"
    DEPENDS "${FITQ_SRC}"
    VERBATIM)
endif()
add_custom_command(
  OUTPUT "${FITQ_HDR}"
  COMMAND
    "${CMAKE_COMMAND}" -DINPUT=${FITQ_SPV} -DOUTPUT=${FITQ_HDR}
    -DNAME=fitq_deq
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
  DEPENDS "${FITQ_SPV}"
          "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
  VERBATIM)
target_sources(omarchy_fitq_deq_lavapipe_tests PRIVATE "${FITQ_HDR}")
target_include_directories(omarchy_fitq_deq_lavapipe_tests PRIVATE
                           ${FITQ_SHADERS_DIR})
add_test(NAME omarchy_fitq_deq_lavapipe_tests COMMAND omarchy_fitq_deq_lavapipe_tests)
set_tests_properties(omarchy_fitq_deq_lavapipe_tests PROPERTIES TIMEOUT 300)

# FITQ container end-to-end: reads the pinned .fitq conformance
# fixtures, verifies the reader contract, then runs decode + rotate +
# fused GEMV on Vulkan (dispatch-level prototype, no ComputeKernel
# row). Two test-local shaders, same guarded pattern as fitq_deq.
add_executable(omarchy_fitq_container_lavapipe_tests
               test_fitq_container_lavapipe.cpp)
target_link_libraries(omarchy_fitq_container_lavapipe_tests PRIVATE mlx doctest)
if(TARGET Vulkan::Vulkan)
  target_link_libraries(omarchy_fitq_container_lavapipe_tests PRIVATE
                        Vulkan::Vulkan)
endif()
target_include_directories(omarchy_fitq_container_lavapipe_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy
                           ${json_SOURCE_DIR}/single_include/nlohmann)
target_compile_definitions(omarchy_fitq_container_lavapipe_tests PRIVATE
                           FITQ_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/fitq")
set(FITQC_SHADERS_DIR ${CMAKE_CURRENT_BINARY_DIR}/fitqc_shaders)
foreach(FITQC_NAME IN ITEMS fitq_deq fitq_rot)
  set(FITQC_SPV ${FITQC_SHADERS_DIR}/${FITQC_NAME}.spv)
  set(FITQC_HDR ${FITQC_SHADERS_DIR}/${FITQC_NAME}.h)
  set(FITQC_SRC
      ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/shaders/${FITQC_NAME}.comp)
  if(OMARCHY_GLSLC OR OMARCHY_GLSLANG)
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQC_SHADERS_DIR}")
    if(OMARCHY_GLSLC)
      execute_process(
        COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${FITQC_SRC}"
                -o "${FITQC_SPV}"
        RESULT_VARIABLE FITQC_CFG_RESULT
        ERROR_VARIABLE FITQC_CFG_ERR)
    else()
      execute_process(
        COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3
                "${FITQC_SRC}" -o "${FITQC_SPV}"
        RESULT_VARIABLE FITQC_CFG_RESULT
        ERROR_VARIABLE FITQC_CFG_ERR)
    endif()
    if(FITQC_CFG_RESULT EQUAL 0)
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -DINPUT=${FITQC_SPV} -DOUTPUT=${FITQC_HDR}
                -DNAME=${FITQC_NAME}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
        RESULT_VARIABLE FITQC_CFG_RESULT
        ERROR_VARIABLE FITQC_CFG_ERR)
    endif()
    if(NOT FITQC_CFG_RESULT EQUAL 0)
      message(FATAL_ERROR "${FITQC_NAME} test-local shader build failed: ${FITQC_CFG_ERR}")
    endif()
  endif()
  if(OMARCHY_GLSLC)
    add_custom_command(
      OUTPUT "${FITQC_SPV}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQC_SHADERS_DIR}"
      COMMAND "${OMARCHY_GLSLC}" -O --target-env=vulkan1.3 "${FITQC_SRC}"
              -o "${FITQC_SPV}"
      DEPENDS "${FITQC_SRC}"
      VERBATIM)
  else()
    add_custom_command(
      OUTPUT "${FITQC_SPV}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${FITQC_SHADERS_DIR}"
      COMMAND "${OMARCHY_GLSLANG}" -V -Os --target-env vulkan1.3
              "${FITQC_SRC}" -o "${FITQC_SPV}"
      DEPENDS "${FITQC_SRC}"
      VERBATIM)
  endif()
  add_custom_command(
    OUTPUT "${FITQC_HDR}"
    COMMAND
      "${CMAKE_COMMAND}" -DINPUT=${FITQC_SPV} -DOUTPUT=${FITQC_HDR}
      -DNAME=${FITQC_NAME}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
    DEPENDS "${FITQC_SPV}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/embed_spirv.cmake"
    VERBATIM)
  target_sources(omarchy_fitq_container_lavapipe_tests PRIVATE "${FITQC_HDR}")
endforeach()
target_include_directories(omarchy_fitq_container_lavapipe_tests PRIVATE
                           ${FITQC_SHADERS_DIR})
add_test(NAME omarchy_fitq_container_lavapipe_tests COMMAND omarchy_fitq_container_lavapipe_tests)
set_tests_properties(omarchy_fitq_container_lavapipe_tests PROPERTIES TIMEOUT 300)

add_executable(omarchy_quant_amax_bits_tests test_quant_amax_bits.cpp)
target_include_directories(omarchy_quant_amax_bits_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_quant_amax_bits_tests COMMAND omarchy_quant_amax_bits_tests)
add_executable(omarchy_sdpa_prefill_select_tests test_sdpa_prefill_select.cpp)
target_include_directories(omarchy_sdpa_prefill_select_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_sdpa_prefill_select_tests COMMAND omarchy_sdpa_prefill_select_tests)

add_executable(omarchy_rdna_fa_select_tests test_rdna_fa_select.cpp)
target_include_directories(omarchy_rdna_fa_select_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_rdna_fa_select_tests COMMAND omarchy_rdna_fa_select_tests)

add_executable(omarchy_inference_weight_tests test_inference_weights.cpp)
target_include_directories(omarchy_inference_weight_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy
                           ${Vulkan_INCLUDE_DIRS})
add_test(NAME omarchy_inference_weight_tests COMMAND omarchy_inference_weight_tests)

add_executable(omarchy_vram_activations_tests test_vram_activations.cpp)
target_include_directories(omarchy_vram_activations_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../..
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy
                           ${Vulkan_INCLUDE_DIRS})
add_test(NAME omarchy_vram_activations_tests COMMAND omarchy_vram_activations_tests)

# The pure selector suites live next to the headers they exercise and need
# no mlx library: the same sources the standalone run-*-tests.sh scripts
# compile, so the standing battery covers them too.
add_executable(omarchy_weight_placement_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/tests/weight_placement_test.cpp)
target_include_directories(omarchy_weight_placement_tests PRIVATE
                           ${Vulkan_INCLUDE_DIRS})
add_test(NAME omarchy_weight_placement_tests COMMAND omarchy_weight_placement_tests)

add_executable(omarchy_memory_type_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/tests/memory_type_test.cpp)
target_include_directories(omarchy_memory_type_tests PRIVATE
                           ${Vulkan_INCLUDE_DIRS})
add_test(NAME omarchy_memory_type_tests COMMAND omarchy_memory_type_tests)

# PR 519: a small Vulkan op and then a clean exit(0). The crash lived in the
# static Runtime destructor after main returned; a segfault at exit fails
# the test, so the process itself is the assertion.
add_executable(omarchy_exit_teardown_tests test_exit_teardown.cpp)
target_link_libraries(omarchy_exit_teardown_tests PRIVATE mlx)
target_compile_options(omarchy_exit_teardown_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_exit_teardown_tests PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_exit_teardown_tests COMMAND omarchy_exit_teardown_tests)
# The crash this test covers is the NVIDIA teardown path, so the allow-non-
# apple switch must be on wherever a discrete GPU exists, and a wedged
# DeviceWaitIdle must fail the test instead of hanging the suite.
set_tests_properties(omarchy_exit_teardown_tests PROPERTIES
    ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
    TIMEOUT 300)

add_executable(omarchy_thread_exit_teardown_tests test_thread_exit_teardown.cpp)
target_link_libraries(omarchy_thread_exit_teardown_tests PRIVATE mlx)
target_compile_options(omarchy_thread_exit_teardown_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_thread_exit_teardown_tests PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_thread_exit_teardown_tests COMMAND omarchy_thread_exit_teardown_tests)
# Same teardown class as the exit test: the failing path is a signal at
# thread exit, so the standalone process is the assertion and a wedged
# join must fail, not hang.
set_tests_properties(omarchy_thread_exit_teardown_tests PROPERTIES
    ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
    TIMEOUT 300)

add_executable(omarchy_runtime_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_runtime.cpp)
target_link_libraries(omarchy_runtime_tests PRIVATE mlx doctest)
target_compile_options(omarchy_runtime_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_runtime_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_runtime_tests)
add_test(NAME omarchy_runtime_tests COMMAND omarchy_runtime_tests)

add_executable(omarchy_copy_offset_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_copy_offsets.cpp)
target_link_libraries(omarchy_copy_offset_tests PRIVATE mlx doctest)
target_compile_options(omarchy_copy_offset_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_copy_offset_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_copy_offset_tests)
add_test(NAME omarchy_copy_offset_tests COMMAND omarchy_copy_offset_tests)

add_executable(omarchy_primitive_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_primitives.cpp)
target_link_libraries(omarchy_primitive_tests PRIVATE mlx doctest)
target_compile_options(omarchy_primitive_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_primitive_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_primitive_tests)
add_test(NAME omarchy_primitive_tests COMMAND omarchy_primitive_tests)

add_executable(omarchy_custom_kernel_translate_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_custom_kernel_translate.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/custom_kernel.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/m2v_route.cpp)
target_link_libraries(omarchy_custom_kernel_translate_tests PRIVATE mlx doctest)
# The test-only translate entry lives in custom_kernel.cpp under this define;
# the target compiles that file itself so the export exists at link time.
target_include_directories(omarchy_custom_kernel_translate_tests
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx
                           PRIVATE ${CMAKE_BINARY_DIR}/mlx/backend/omarchy/shaders)
target_compile_definitions(omarchy_custom_kernel_translate_tests
                           PRIVATE MLX_OMARCHY_TEST_TRANSLATE)
target_compile_options(omarchy_custom_kernel_translate_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_custom_kernel_translate_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_custom_kernel_translate_tests)
add_test(NAME omarchy_custom_kernel_translate_tests
         COMMAND omarchy_custom_kernel_translate_tests)

# metal2vk routing policy: pure C++, no GPU and no mlx linkage.
add_executable(omarchy_m2v_route_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_m2v_route.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/m2v_route.cpp)
target_link_libraries(omarchy_m2v_route_tests PRIVATE doctest)
target_include_directories(
    omarchy_m2v_route_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_compile_options(omarchy_m2v_route_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_m2v_route_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_m2v_route_tests)
add_test(NAME omarchy_m2v_route_tests
         COMMAND omarchy_m2v_route_tests)

# cooperative-matrix shape selector: pure C++, no GPU, no Vulkan, no mlx
# linkage. coopmat_select.cpp is deliberately free of all three.
add_executable(omarchy_coopmat_select_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_coopmat_select.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/coopmat_select.cpp)
target_link_libraries(omarchy_coopmat_select_tests PRIVATE doctest)
target_include_directories(
    omarchy_coopmat_select_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../..)
target_compile_options(omarchy_coopmat_select_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_coopmat_select_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_coopmat_select_tests)
add_test(NAME omarchy_coopmat_select_tests
         COMMAND omarchy_coopmat_select_tests)

add_executable(omarchy_sparse_bind_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sparse_bind.cpp)
target_link_libraries(omarchy_sparse_bind_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sparse_bind_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sparse_bind_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

add_test(NAME omarchy_sparse_bind_tests
         COMMAND omarchy_sparse_bind_tests)
set_tests_properties(omarchy_sparse_bind_tests PROPERTIES
                     ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                     TIMEOUT 120)

# Sparse texture parity suite. It writes texels for a comparison with Metal
# (.github/workflows/sparse-texture-parity.yml), so ctest does not run it.
set(SPARSE_FORMAT_NAMES
    ${CMAKE_CURRENT_BINARY_DIR}/sparse_format/sparse_format_names.inc)
add_custom_command(
  OUTPUT ${SPARSE_FORMAT_NAMES}
  COMMAND ${CMAKE_COMMAND} -DHEADER=${Vulkan_INCLUDE_DIR}/vulkan/vulkan_core.h
          -DOUTPUT=${SPARSE_FORMAT_NAMES}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/sparse_format_names.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/sparse_format_names.cmake
          ${Vulkan_INCLUDE_DIR}/vulkan/vulkan_core.h
  VERBATIM)
# The syntax gate compiles this suite without building it, so it builds this.
add_custom_target(omarchy_sparse_format_names DEPENDS ${SPARSE_FORMAT_NAMES})
add_executable(omarchy_sparse_texture_parity
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sparse_texture_parity.cpp
               ${SPARSE_FORMAT_NAMES})
add_dependencies(omarchy_sparse_texture_parity omarchy_sparse_format_names)
target_include_directories(omarchy_sparse_texture_parity
                           PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/sparse_format)
target_link_libraries(omarchy_sparse_texture_parity PRIVATE mlx)
target_compile_options(omarchy_sparse_texture_parity
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sparse_texture_parity
                    PRIVATE ${SANITIZER_LINK_FLAGS})

# Device extension-name selection: pure C++, no GPU, no Vulkan, no mlx
# linkage. device_exts.cpp is deliberately free of all three.
add_executable(omarchy_device_exts_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_device_exts.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/device_exts.cpp)
target_link_libraries(omarchy_device_exts_tests PRIVATE doctest)
target_include_directories(
    omarchy_device_exts_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../..)
target_compile_options(omarchy_device_exts_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_device_exts_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_device_exts_tests)
add_test(NAME omarchy_device_exts_tests
         COMMAND omarchy_device_exts_tests)

# GPU inventory parsing and merge policy: pure C++, no GPU and no mlx
# linkage. The Vulkan inventory implementation itself is exercised by the
# mlx-omarchy-info CLI on hardware.
add_executable(omarchy_gpu_inventory_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gpu_inventory.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/mlx-omarchy-info/gpu_inventory.cpp)
target_link_libraries(omarchy_gpu_inventory_tests PRIVATE doctest ${CMAKE_DL_LIBS})
target_include_directories(
    omarchy_gpu_inventory_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../tools/mlx-omarchy-info)
target_compile_options(omarchy_gpu_inventory_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gpu_inventory_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_gpu_inventory_tests)
add_test(NAME omarchy_gpu_inventory_tests
         COMMAND omarchy_gpu_inventory_tests)

# Dependency tracker: header-only, pure C++, no GPU and no mlx linkage.
add_executable(omarchy_dep_tracker_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_dep_tracker.cpp)
target_link_libraries(omarchy_dep_tracker_tests PRIVATE doctest)
target_include_directories(
    omarchy_dep_tracker_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_compile_options(omarchy_dep_tracker_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_dep_tracker_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_dep_tracker_tests)
add_test(NAME omarchy_dep_tracker_tests
         COMMAND omarchy_dep_tracker_tests)

# Per-eval env cache: pure host logic inside libmlx (device.cpp), no GPU.
add_executable(omarchy_env_cache_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_env_cache.cpp)
target_link_libraries(omarchy_env_cache_tests PRIVATE mlx doctest)
target_compile_options(omarchy_env_cache_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_env_cache_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_env_cache_tests)
add_test(NAME omarchy_env_cache_tests COMMAND omarchy_env_cache_tests)

# KernelRecheck debug entry: translate one generated-MSL file from argv.
add_executable(omarchy_custom_kernel_translate_dump
               ${CMAKE_CURRENT_SOURCE_DIR}/translate_dump_main.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/custom_kernel.cpp)
target_link_libraries(omarchy_custom_kernel_translate_dump PRIVATE mlx)
target_include_directories(omarchy_custom_kernel_translate_dump
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx
                           PRIVATE ${CMAKE_BINARY_DIR}/mlx/backend/omarchy/shaders)
target_compile_definitions(omarchy_custom_kernel_translate_dump
                           PRIVATE MLX_OMARCHY_TEST_TRANSLATE)
target_compile_options(omarchy_custom_kernel_translate_dump
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_custom_kernel_translate_dump
                    PRIVATE ${SANITIZER_LINK_FLAGS})

add_executable(omarchy_ane_bundle_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/ane/test_bundle.cpp)
target_link_libraries(omarchy_ane_bundle_tests PRIVATE mlx doctest)
target_include_directories(omarchy_ane_bundle_tests
                           PRIVATE ${json_SOURCE_DIR}/single_include/nlohmann)
target_compile_options(omarchy_ane_bundle_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_ane_bundle_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_ane_bundle_tests)
add_test(NAME omarchy_ane_bundle_tests COMMAND omarchy_ane_bundle_tests)
# ane/runtime.cpp is compiled into libmlx only when MLX_OMARCHY_ANE_SOURCE_DIR
# is set, which defines mlx-omarchy-ane-worker alongside it. Because
# tools/mlx-omarchy-ane-worker is added after tests/ in the top-level
# CMakeLists.txt, TARGET mlx-omarchy-ane-worker exists here only when
# MLX_OMARCHY_ANE_SOURCE_DIR built the private ANE runtime into libmlx.
if(TARGET mlx-omarchy-ane-worker)
  add_executable(omarchy_ane_runtime_tests
                 ${CMAKE_CURRENT_SOURCE_DIR}/ane/test_runtime.cpp)
  target_link_libraries(omarchy_ane_runtime_tests PRIVATE mlx doctest)
  target_compile_options(omarchy_ane_runtime_tests
                         PRIVATE ${SANITIZER_COMPILE_FLAGS})
  target_link_options(omarchy_ane_runtime_tests PRIVATE ${SANITIZER_LINK_FLAGS})
  doctest_discover_tests(omarchy_ane_runtime_tests)
  add_test(NAME omarchy_ane_runtime_tests COMMAND omarchy_ane_runtime_tests)
endif()
add_executable(omarchy_ane_worker_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/ane/test_worker.cpp)
target_link_libraries(omarchy_ane_worker_tests PRIVATE mlx doctest)
target_compile_options(omarchy_ane_worker_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_ane_worker_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_ane_worker_tests)
add_test(NAME omarchy_ane_worker_tests COMMAND omarchy_ane_worker_tests)

# Host-only ABI profile gate tests (E3.1). No /proc, /sys, libane, or
# ANE device touched; runs on any architecture so the gate's decision
# logic is covered even when the binary cannot link the worker.
add_executable(omarchy_ane_worker_gate_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/ane/test_worker_gate.cpp)
target_link_libraries(omarchy_ane_worker_gate_tests PRIVATE mlx doctest)
target_compile_options(omarchy_ane_worker_gate_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_ane_worker_gate_tests PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_ane_worker_gate_tests)
add_test(NAME omarchy_ane_worker_gate_tests
         COMMAND omarchy_ane_worker_gate_tests)
add_executable(omarchy_ane_tile_layout_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/ane/test_tile_layout.cpp)
target_link_libraries(omarchy_ane_tile_layout_tests PRIVATE mlx doctest)
target_compile_options(omarchy_ane_tile_layout_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_ane_tile_layout_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_ane_tile_layout_tests)
add_test(NAME omarchy_ane_tile_layout_tests
         COMMAND omarchy_ane_tile_layout_tests)


if(TARGET mlx-omarchy-ane-worker)
  add_executable(mlx-omarchy-ane-smoke
                 ${CMAKE_CURRENT_SOURCE_DIR}/ane/runtime_hardware_smoke.cpp)
  target_link_libraries(mlx-omarchy-ane-smoke PRIVATE mlx)
  add_dependencies(mlx-omarchy-ane-smoke mlx-omarchy-ane-worker)
endif()


add_executable(omarchy_kv_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_kv_ops.cpp)
target_link_libraries(omarchy_kv_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_kv_ops_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_kv_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_kv_ops_tests)

add_test(NAME omarchy_kv_ops_tests COMMAND omarchy_kv_ops_tests)

add_executable(omarchy_error_contract_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_error_contract.cpp)
target_link_libraries(omarchy_error_contract_tests PRIVATE mlx doctest)
target_compile_options(omarchy_error_contract_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_error_contract_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_error_contract_tests)
add_test(NAME omarchy_error_contract_tests
         COMMAND omarchy_error_contract_tests)

add_executable(omarchy_shape_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_shape_ops.cpp)
target_link_libraries(omarchy_shape_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_shape_ops_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_shape_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_shape_ops_tests)
add_test(NAME omarchy_shape_ops_tests COMMAND omarchy_shape_ops_tests)

add_executable(omarchy_reduce_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_reduce_ops.cpp)
target_link_libraries(omarchy_reduce_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_reduce_ops_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_reduce_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_reduce_ops_tests)
add_test(NAME omarchy_reduce_ops_tests COMMAND omarchy_reduce_ops_tests)

add_executable(omarchy_reduce_row_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_reduce_row.cpp)
target_link_libraries(omarchy_reduce_row_tests PRIVATE mlx doctest)
target_compile_options(omarchy_reduce_row_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_reduce_row_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_reduce_row_tests)
add_test(NAME omarchy_reduce_row_tests COMMAND omarchy_reduce_row_tests)

add_executable(omarchy_vocab_tail_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_vocab_tail.cpp)
target_link_libraries(omarchy_vocab_tail_tests PRIVATE mlx doctest)
target_compile_options(omarchy_vocab_tail_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_vocab_tail_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_vocab_tail_tests)
add_test(NAME omarchy_vocab_tail_tests COMMAND omarchy_vocab_tail_tests)

add_executable(omarchy_indexing_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_indexing_ops.cpp)
target_link_libraries(omarchy_indexing_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_indexing_ops_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_indexing_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_indexing_ops_tests)
add_test(NAME omarchy_indexing_ops_tests COMMAND omarchy_indexing_ops_tests)

add_executable(omarchy_matmul_family_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_matmul_family.cpp)
target_link_libraries(omarchy_matmul_family_tests PRIVATE mlx doctest)
target_compile_options(omarchy_matmul_family_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_matmul_family_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_matmul_family_tests)
add_test(NAME omarchy_matmul_family_tests
         COMMAND omarchy_matmul_family_tests)
# Metal/Vulkan quantization kernel dispatch parity (quant_dispatch_parity.json).
# One TEST_CASE per table row; scripts/ci/quant_dispatch_parity.py run reads
# each case's dispatch from its MLX_OMARCHY_STEP_TIMELINE file.
add_executable(omarchy_quant_dispatch_parity_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_quant_dispatch_parity.cpp)
target_link_libraries(omarchy_quant_dispatch_parity_tests PRIVATE mlx doctest)
target_compile_options(omarchy_quant_dispatch_parity_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_quant_dispatch_parity_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_quant_dispatch_parity_tests)
add_test(NAME omarchy_quant_dispatch_parity_tests
         COMMAND omarchy_quant_dispatch_parity_tests)

add_executable(omarchy_distributed_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_distributed_ops.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/distributed/test_ring_socket_contract.cpp)
target_link_libraries(omarchy_distributed_tests PRIVATE mlx doctest)
target_compile_options(omarchy_distributed_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_distributed_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_distributed_tests)
add_test(NAME omarchy_distributed_tests
         COMMAND omarchy_distributed_tests)

add_executable(omarchy_compiled_tape_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_compiled_tape.cpp)
target_link_libraries(omarchy_compiled_tape_tests PRIVATE mlx doctest)
target_compile_options(omarchy_compiled_tape_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_compiled_tape_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_compiled_tape_tests)
add_test(NAME omarchy_compiled_tape_tests
         COMMAND omarchy_compiled_tape_tests)

add_executable(omarchy_fft_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_fft_ops.cpp)
target_link_libraries(omarchy_fft_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fft_ops_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fft_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_fft_ops_tests)
add_test(NAME omarchy_fft_ops_tests COMMAND omarchy_fft_ops_tests)

add_executable(omarchy_fast_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_fast_ops.cpp)
target_link_libraries(omarchy_fast_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fast_ops_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fast_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_fast_ops_tests)
add_test(NAME omarchy_fast_ops_tests COMMAND omarchy_fast_ops_tests)

add_executable(omarchy_gdn_prefill_profile_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_prefill_profile.cpp)
target_link_libraries(omarchy_gdn_prefill_profile_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_prefill_profile_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_prefill_profile_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_gdn_prefill_profile_tests)
add_test(NAME omarchy_gdn_prefill_profile_tests
         COMMAND omarchy_gdn_prefill_profile_tests)

add_executable(omarchy_gdn_fast_route_repeat_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_fast_route_repeat.cpp)
target_link_libraries(omarchy_gdn_fast_route_repeat_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_fast_route_repeat_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_fast_route_repeat_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_gdn_fast_route_repeat_tests)
add_test(NAME omarchy_gdn_fast_route_repeat_tests
         COMMAND omarchy_gdn_fast_route_repeat_tests)

add_executable(omarchy_gdn_gqa_bf16a_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_gqa_bf16a.cpp)
target_link_libraries(omarchy_gdn_gqa_bf16a_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_gqa_bf16a_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_gqa_bf16a_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_gdn_gqa_bf16a_tests)
add_test(NAME omarchy_gdn_gqa_bf16a_tests
         COMMAND omarchy_gdn_gqa_bf16a_tests)

# GDN legacy-part dispatch: Hk==Hv decode/prefill stay fused under the
# m1-g13-legacy capability simulation (main() pins MLX_OMARCHY_CAPS_SIM).
add_executable(omarchy_gdn_legacy_policy_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_legacy_policy.cpp)
target_link_libraries(omarchy_gdn_legacy_policy_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_legacy_policy_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_legacy_policy_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_legacy_policy_tests)
add_test(NAME omarchy_gdn_legacy_policy_tests
         COMMAND omarchy_gdn_legacy_policy_tests)

# GDN ops route on G18G: every GDN dispatch composes under the m6-g18g
# capability simulation (main() pins MLX_OMARCHY_CAPS_SIM); the fused
# kernels miscompute on the part (PAR-35).
add_executable(omarchy_gdn_g18g_ops_route_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_g18g_ops_route.cpp)
target_link_libraries(omarchy_gdn_g18g_ops_route_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_g18g_ops_route_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_g18g_ops_route_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_g18g_ops_route_tests)
add_test(NAME omarchy_gdn_g18g_ops_route_tests
         COMMAND omarchy_gdn_g18g_ops_route_tests)

# Batched GDN decode (B > 1): rows bit-equal to per-row B=1 decode, fused.
add_executable(omarchy_gdn_decode_batch_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_decode_batch.cpp)
target_link_libraries(omarchy_gdn_decode_batch_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_decode_batch_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_decode_batch_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_decode_batch_tests)
add_test(NAME omarchy_gdn_decode_batch_tests
         COMMAND omarchy_gdn_decode_batch_tests)

# End-to-end bf16 recurrent state for GDN decode.
add_executable(omarchy_gdn_bf16_state_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_bf16_state.cpp)
target_link_libraries(omarchy_gdn_bf16_state_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_bf16_state_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_bf16_state_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_bf16_state_tests)
add_test(NAME omarchy_gdn_bf16_state_tests
         COMMAND omarchy_gdn_bf16_state_tests)

# Fused GDN decode conv + gated-delta step (MLX_OMARCHY_GDN_CONV_DELTA): the
# production pair's bytes from one dispatch.
add_executable(omarchy_gdn_conv_delta_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_conv_delta.cpp)
target_link_libraries(omarchy_gdn_conv_delta_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_conv_delta_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_conv_delta_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_conv_delta_tests)
add_test(NAME omarchy_gdn_conv_delta_tests
         COMMAND omarchy_gdn_conv_delta_tests)

# Fused Qwen4 hyper-connection mixer (fast::hc_residual_mix): the composed
# GatedResidual chain's bytes from two dispatches.
add_executable(omarchy_hc_residual_mix_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_hc_residual_mix.cpp)
target_link_libraries(omarchy_hc_residual_mix_tests PRIVATE mlx doctest)
target_compile_options(omarchy_hc_residual_mix_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_hc_residual_mix_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_hc_residual_mix_tests)
add_test(NAME omarchy_hc_residual_mix_tests
         COMMAND omarchy_hc_residual_mix_tests)

# Indexed decode attention (fast::indexed_attention): the gathered masked
# SDPA's values from one dispatch over the index list.
add_executable(omarchy_indexed_attention_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_indexed_attention.cpp)
target_link_libraries(omarchy_indexed_attention_tests PRIVATE mlx doctest)
target_compile_options(omarchy_indexed_attention_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_indexed_attention_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_indexed_attention_tests)
add_test(NAME omarchy_indexed_attention_tests
         COMMAND omarchy_indexed_attention_tests)

# Qwen4 QSA indexer select (fast::indexer_scores + fast::indexer_expand):
# block scoring and top-k pick expansion against the composed chain.
add_executable(omarchy_indexer_select_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_indexer_select.cpp)
target_link_libraries(omarchy_indexer_select_tests PRIVATE mlx doctest)
target_compile_options(omarchy_indexer_select_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_indexer_select_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_indexer_select_tests)
add_test(NAME omarchy_indexer_select_tests
         COMMAND omarchy_indexer_select_tests)

# Batch-shared bf16 decode GEMV (MLX_OMARCHY_QMV_BATCH, default on): per-row bit
# identity over many random datasets, plus trace-proven engagement.
add_executable(omarchy_qmv_batch_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_qmv_batch.cpp)
target_link_libraries(omarchy_qmv_batch_tests PRIVATE mlx doctest)
target_compile_options(omarchy_qmv_batch_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_qmv_batch_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_qmv_batch_tests)
add_test(NAME omarchy_qmv_batch_tests
         COMMAND omarchy_qmv_batch_tests)
add_executable(omarchy_gdn_maskless_correctness_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_gdn_maskless_correctness.cpp)
target_compile_definitions(omarchy_gdn_maskless_correctness_tests
                           PRIVATE GDN_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/gdn_coopmat")
target_link_libraries(omarchy_gdn_maskless_correctness_tests PRIVATE mlx doctest)
target_compile_options(omarchy_gdn_maskless_correctness_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_gdn_maskless_correctness_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_gdn_maskless_correctness_tests)
add_test(NAME omarchy_gdn_maskless_correctness_tests
         COMMAND omarchy_gdn_maskless_correctness_tests)

add_executable(omarchy_linalg_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_linalg_ops.cpp)
target_link_libraries(omarchy_linalg_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_linalg_ops_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_linalg_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_linalg_ops_tests)
add_test(NAME omarchy_linalg_ops_tests COMMAND omarchy_linalg_ops_tests)
add_executable(omarchy_eig_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_eig_ops.cpp)
target_link_libraries(omarchy_eig_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_eig_ops_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_eig_ops_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_eig_ops_tests)
add_test(NAME omarchy_eig_ops_tests COMMAND omarchy_eig_ops_tests)


add_executable(omarchy_take_fill_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_take_negative_fill.cpp)
target_link_libraries(omarchy_take_fill_tests PRIVATE mlx doctest)
target_compile_options(omarchy_take_fill_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_take_fill_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_take_fill_tests)
add_test(NAME omarchy_take_fill_tests COMMAND omarchy_take_fill_tests)

add_executable(omarchy_take_bool_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_take_bool.cpp)
target_link_libraries(omarchy_take_bool_tests PRIVATE mlx doctest)
target_compile_options(omarchy_take_bool_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_take_bool_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_take_bool_tests)
add_test(NAME omarchy_take_bool_tests COMMAND omarchy_take_bool_tests)

add_executable(omarchy_take_u8_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_take_u8.cpp)
target_link_libraries(omarchy_take_u8_tests PRIVATE mlx doctest)
target_compile_options(omarchy_take_u8_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_take_u8_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_take_u8_tests)
add_test(NAME omarchy_take_u8_tests COMMAND omarchy_take_u8_tests)

add_executable(omarchy_f16_rne_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_f16_rne.cpp)
target_link_libraries(omarchy_f16_rne_tests PRIVATE mlx doctest)
target_compile_options(omarchy_f16_rne_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_f16_rne_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_f16_rne_tests)
add_test(NAME omarchy_f16_rne_tests COMMAND omarchy_f16_rne_tests)
# test_eq_math and test_sdpa_norm_regression are still owned by their
# respective authors. omarchy_topk_ops_tests is UNREGISTERED (2026-09-02,
# IndexingTopkRepair): its single case only exercised WideRowTopK's
# reverted wide-row kernel, and the kernel's shader source was lost in
# the stash sweep, so the suite had nothing real to test. The wide-row
# capability gap is pinned by the refusal test in test_indexing_ops.cpp
# ("argpartition wide rows keep the named refusal..."), which flips to a
# value test when a correct selection kernel lands. Placeholder stubs
# that assert nothing are forbidden: unregister the target instead.
# See hub IRC Main 2026-09-02 for the no-placeholder rule.

add_executable(omarchy_conv_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_general.cpp)
target_link_libraries(omarchy_conv_tests PRIVATE mlx doctest)
target_compile_options(omarchy_conv_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_conv_tests PRIVATE ${SANITIZER_LINK_FLAGS})

add_executable(omarchy_conv_gemm_decomp_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_conv_gemm_decomp.cpp)
target_link_libraries(omarchy_conv_gemm_decomp_tests PRIVATE mlx doctest)
target_compile_options(omarchy_conv_gemm_decomp_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_conv_gemm_decomp_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_conv_gemm_decomp_tests)
add_test(NAME omarchy_conv_gemm_decomp_tests
         COMMAND omarchy_conv_gemm_decomp_tests)

add_executable(omarchy_trig_reduction_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_trig_reduction.cpp)
target_link_libraries(omarchy_trig_reduction_tests PRIVATE mlx doctest)
target_compile_options(omarchy_trig_reduction_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_trig_reduction_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_trig_reduction_tests)
add_test(NAME omarchy_trig_reduction_tests
         COMMAND omarchy_trig_reduction_tests)

doctest_discover_tests(omarchy_conv_tests)
add_test(NAME omarchy_conv_tests COMMAND omarchy_conv_tests)

add_executable(omarchy_complex_ops_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_complex_ops.cpp)
target_link_libraries(omarchy_complex_ops_tests PRIVATE mlx doctest)
target_compile_options(omarchy_complex_ops_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_complex_ops_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_complex_ops_tests)
add_test(NAME omarchy_complex_ops_tests
         COMMAND omarchy_complex_ops_tests)

add_executable(omarchy_select_layout_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_select_ops.cpp)
target_link_libraries(omarchy_select_layout_tests PRIVATE mlx doctest)
target_compile_options(omarchy_select_layout_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_select_layout_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_select_layout_tests)
add_test(NAME omarchy_select_layout_tests
         COMMAND omarchy_select_layout_tests)

add_executable(omarchy_fft_general_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_fft_general.cpp)
target_link_libraries(omarchy_fft_general_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fft_general_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fft_general_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_fft_general_tests)
add_test(NAME omarchy_fft_general_tests COMMAND omarchy_fft_general_tests)

add_executable(omarchy_fast_regression_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_norm_regression.cpp)
target_link_libraries(omarchy_fast_regression_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fast_regression_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fast_regression_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_fast_regression_tests)
add_test(NAME omarchy_fast_regression_tests COMMAND omarchy_fast_regression_tests)

# F16 causal ragged SDPA: the 2026-09-11 upstream wrong values and NaN at
# qsl=127 ksl=65 (receipts/2026-09-11-f16-sdpa-causal).
add_executable(omarchy_sdpa_causal_ragged_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_causal_ragged.cpp)
target_link_libraries(omarchy_sdpa_causal_ragged_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sdpa_causal_ragged_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sdpa_causal_ragged_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_sdpa_causal_ragged_tests)
add_test(NAME omarchy_sdpa_causal_ragged_tests
         COMMAND omarchy_sdpa_causal_ragged_tests)

# Sliding-window SDPA and its tiled backward (upstream #5214, #5223): values
# against a double host reference, and 0-ULP parity of the tile skip.
add_executable(omarchy_sdpa_vjp_window_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_vjp_window.cpp)
target_link_libraries(omarchy_sdpa_vjp_window_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sdpa_vjp_window_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sdpa_vjp_window_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_sdpa_vjp_window_tests)
add_test(NAME omarchy_sdpa_vjp_window_tests
         COMMAND omarchy_sdpa_vjp_window_tests)

# ScatterDeterminism: float scatter reductions (hardware fp32 atomicAdd
# for Sum, CAS fp32 multiply for Prod, fp32 scratch for half types),
# bool Scatter (packed-byte deterministic RMW), and non-dense layout
# materialization for indices and updates.
add_executable(omarchy_scatter_determinism_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_scatter_determinism.cpp)
target_link_libraries(omarchy_scatter_determinism_tests PRIVATE mlx doctest)
target_compile_options(omarchy_scatter_determinism_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_scatter_determinism_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_scatter_determinism_tests)
add_test(NAME omarchy_scatter_determinism_tests
         COMMAND omarchy_scatter_determinism_tests)

# FixEqualNanAndMath: W2 equal_nan flag plumbing on Equal + the bool
# comparison sextet through logical_or.comp, W5 log10 exactness
# (f32-exact powers of ten), and W8 sin/cos/tan on the common and
# full-magnitude paths.
add_executable(omarchy_eq_math_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_eq_math.cpp)
target_link_libraries(omarchy_eq_math_tests PRIVATE mlx doctest)
target_compile_options(omarchy_eq_math_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_eq_math_tests PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_eq_math_tests)
add_test(NAME omarchy_eq_math_tests COMMAND omarchy_eq_math_tests)

# FuseDecodeChains: decode dispatch counter harness (host-side trace
# counters over a faithful Qwen2.5-0.5B decode step) and fused-chain
# compiled-versus-eager equivalence tests.
add_executable(omarchy_decode_dispatch_count
               ${CMAKE_CURRENT_SOURCE_DIR}/decode_dispatch_count.cpp)
target_link_libraries(omarchy_decode_dispatch_count PRIVATE mlx doctest)

add_executable(omarchy_gdn_tile_grid_coverage
               ${CMAKE_CURRENT_SOURCE_DIR}/gdn_tile_grid_coverage.cpp)
target_link_libraries(omarchy_gdn_tile_grid_coverage PRIVATE mlx doctest)
add_test(NAME omarchy_gdn_tile_grid_coverage_tests
         COMMAND omarchy_gdn_tile_grid_coverage)
target_compile_options(omarchy_decode_dispatch_count
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_decode_dispatch_count
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_decode_dispatch_count
         COMMAND omarchy_decode_dispatch_count)

# QmmGeometry: the decode Qmm column geometry (MLX_OMARCHY_QMM_GEOM) keeps
# the base bytes in every accepted geometry, refuses an unknown value and
# reports the chip-gated default.
add_executable(omarchy_qmm_geometry_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_qmm_geometry.cpp)
target_link_libraries(omarchy_qmm_geometry_tests PRIVATE mlx)
target_compile_options(omarchy_qmm_geometry_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_qmm_geometry_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_qmm_geometry_tests COMMAND omarchy_qmm_geometry_tests)

# QmmOutRows: the lm_head logits output passes maxStorageBufferRange
# at context 8192 (issue 560), so the QMM eval splits whole output rows
# into aligned, range-legal binding chunks. Pure math; the dispatch
# wrapper uses the same helpers.
add_executable(omarchy_qmm_out_rows_tests test_qmm_out_rows.cpp)
target_include_directories(omarchy_qmm_out_rows_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_qmm_out_rows_tests
         COMMAND omarchy_qmm_out_rows_tests)

add_executable(omarchy_sdpa_decode_mask_layout_tests test_sdpa_decode_mask_layout.cpp)
target_include_directories(omarchy_sdpa_decode_mask_layout_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_sdpa_decode_mask_layout_tests
         COMMAND omarchy_sdpa_decode_mask_layout_tests)

add_executable(omarchy_sdpa_decode_mask_flag_tests test_sdpa_decode_mask_flag.cpp)
target_include_directories(omarchy_sdpa_decode_mask_flag_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
add_test(NAME omarchy_sdpa_decode_mask_flag_tests
         COMMAND omarchy_sdpa_decode_mask_flag_tests)

# Whole-step host timeline ring: pure C++ unit tests (no GPU), but timeline
# gates read env_str() in device.cpp so this target links mlx for the symbol.
find_package(Threads REQUIRED)
add_executable(omarchy_step_timeline_tests test_step_timeline.cpp)
target_include_directories(omarchy_step_timeline_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_link_libraries(omarchy_step_timeline_tests PRIVATE mlx Threads::Threads)
target_compile_options(omarchy_step_timeline_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_step_timeline_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_step_timeline_tests
         COMMAND omarchy_step_timeline_tests)

# ICD selection policy (system Honeykrisp ICD beats the packaged driver, retry
# onto the system ICD, actionable error). Header-only, no mlx linkage; it was
# only runnable by hand (tests/run-identity-tests.sh) before this target.
add_executable(omarchy_honeykrisp_identity_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/tests/honeykrisp_identity_test.cpp)
target_compile_options(omarchy_honeykrisp_identity_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_honeykrisp_identity_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_honeykrisp_identity_tests
         COMMAND omarchy_honeykrisp_identity_tests)

# One-op GPU eval ordering test: proves eval.cpp stamps step_begin/batch_open
# before the first primitive's pipeline_lookup/desc_update/cmd_begin/cmd_record.
add_executable(omarchy_step_timeline_eval_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_step_timeline_eval.cpp)
target_link_libraries(omarchy_step_timeline_eval_tests PRIVATE mlx)
target_compile_options(omarchy_step_timeline_eval_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_step_timeline_eval_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_step_timeline_eval_tests
         COMMAND omarchy_step_timeline_eval_tests)

# Bf16FusedDecode: the fused single-query decode SDPA stays one dispatch,
# agrees with the f32-score composition it replaced, and refuses uncovered
# decode shapes by falling through to that composition.
add_executable(omarchy_sdpa_decode_fused_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_decode_fused.cpp)
target_link_libraries(omarchy_sdpa_decode_fused_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sdpa_decode_fused_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sdpa_decode_fused_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_sdpa_decode_fused_tests
         COMMAND omarchy_sdpa_decode_fused_tests)

# Split-K bf16 single-query decode SDPA: error against a float64 reference no larger than the fused kernel's, two dispatches, uncovered shapes unchanged.
add_executable(omarchy_sdpa_split_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_split.cpp)
target_link_libraries(omarchy_sdpa_split_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sdpa_split_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sdpa_split_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_sdpa_split_tests
         COMMAND omarchy_sdpa_split_tests)

# RoPE position-index edge cases (0, 1, max_ctx): the fused and the composed
# rope_rms_norm/rope chains must agree bit-for-bit and match the host-double
# reference at every position boundary.
add_executable(omarchy_rope_position_edge_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_rope_position_edges.cpp)
target_link_libraries(omarchy_rope_position_edge_tests PRIVATE mlx doctest)
target_compile_options(omarchy_rope_position_edge_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_rope_position_edge_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_rope_position_edge_tests
         COMMAND omarchy_rope_position_edge_tests)


# FUSE-3 fold 1: the split pass 1 with the rope norm+rotation folded into
# its Q load writes the same scratch as the unfused rope_rms_norm + pass 1
# pair, word for word.
add_executable(omarchy_fuse3_rope_fold_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_fuse3_rope_fold.cpp)
target_link_libraries(omarchy_fuse3_rope_fold_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fuse3_rope_fold_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fuse3_rope_fold_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_fuse3_rope_fold_tests
         COMMAND omarchy_fuse3_rope_fold_tests)

# SdpaPrefillFlashBF16Hd128: the flash-style long-L prefill route agrees
# with the f32-score composition at bf16 storage granularity, splits
# dispatches per q tile, and refuses masks/causal to the composition.
# Route order (2026-10-09): the chunked composed coopmat route is the
# default wherever it serves (it caps score chunks at 1 GiB and measured
# 3.2x over flash at the H3 demo shape); flash serves non-coopmat
# devices and the explicit pin.
add_executable(omarchy_sdpa_prefill_flash_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_sdpa_prefill_flash.cpp)
target_link_libraries(omarchy_sdpa_prefill_flash_tests PRIVATE mlx doctest)
target_compile_options(omarchy_sdpa_prefill_flash_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_sdpa_prefill_flash_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_sdpa_prefill_flash_tests
         COMMAND omarchy_sdpa_prefill_flash_tests)

add_executable(omarchy_int8_matmul_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_int8_matmul.cpp)
target_link_libraries(omarchy_int8_matmul_tests PRIVATE mlx doctest)
target_compile_options(omarchy_int8_matmul_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_int8_matmul_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_int8_matmul_tests
         COMMAND omarchy_int8_matmul_tests)
# FuseDecodeChains: fused elementwise-chain compiled-versus-eager
# equivalence tests plus dispatch-collapse and bf16-refusal guards.
add_executable(omarchy_fused_chain_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_fused_chain.cpp)
target_link_libraries(omarchy_fused_chain_tests PRIVATE mlx doctest)
target_compile_options(omarchy_fused_chain_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_fused_chain_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_fused_chain_tests)
add_test(NAME omarchy_fused_chain_tests COMMAND omarchy_fused_chain_tests)

# The physical parity runner selects this test; the lavapipe CTest suite cannot run it.
add_executable(omarchy_sg8_prefill_swiglu_tests test_sg8_prefill_swiglu.cpp)
target_link_libraries(omarchy_sg8_prefill_swiglu_tests PRIVATE mlx doctest)

# Pure selection gate for the SG8 SwiGLU fold (device name only, no GPU).
add_executable(omarchy_sg8_swiglu_gate_tests test_sg8_swiglu_gate.cpp)
target_link_libraries(omarchy_sg8_swiglu_gate_tests PRIVATE mlx doctest)
doctest_discover_tests(omarchy_sg8_swiglu_gate_tests)
add_test(NAME omarchy_sg8_swiglu_gate_tests COMMAND omarchy_sg8_swiglu_gate_tests)

# Pure selection for the large Intel bf16 qmm prefill tiles (shape and device limits only, no GPU).
add_executable(omarchy_intel_qmm_tile_tests test_intel_qmm_tile.cpp)
target_link_libraries(omarchy_intel_qmm_tile_tests PRIVATE mlx doctest)
doctest_discover_tests(omarchy_intel_qmm_tile_tests)
add_test(NAME omarchy_intel_qmm_tile_tests COMMAND omarchy_intel_qmm_tile_tests)

# Pure selection for the large Xe16 dense bf16 matmul tiles.
add_executable(omarchy_xe16_big_tile_tests test_xe16_big_tile.cpp)
target_link_libraries(omarchy_xe16_big_tile_tests PRIVATE mlx doctest)
doctest_discover_tests(omarchy_xe16_big_tile_tests)
add_test(NAME omarchy_xe16_big_tile_tests COMMAND omarchy_xe16_big_tile_tests)
# Pure dispatch helpers of qmm_prefill_select.h that no other suite pins: the
# tile-family capability probe, the CMAT16 device defaults, the prefer-64 and
# rows128 M floors, the cheap-dequant env read and the occupancy floor. No GPU:
# the cases that read the environment run in a forked child.
add_executable(omarchy_qmm_prefill_dispatch_env_tests
               test_qmm_prefill_dispatch_env.cpp)
target_link_libraries(omarchy_qmm_prefill_dispatch_env_tests PRIVATE mlx doctest)
doctest_discover_tests(omarchy_qmm_prefill_dispatch_env_tests)
add_test(NAME omarchy_qmm_prefill_dispatch_env_tests
         COMMAND omarchy_qmm_prefill_dispatch_env_tests)

# WrongValueSweep: float-to-bool casts decide from encoded bits (driver
# denorm flush turned f32/bf16 subnormals into False), and same-mode
# convolve / padded pool keep exact boundary bytes under allocator
# churn (the scalar-fill drain the batching commit removed).
add_executable(omarchy_wrong_value_sweep_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_wrong_value_sweep.cpp)
target_link_libraries(omarchy_wrong_value_sweep_tests PRIVATE mlx doctest)
target_compile_options(omarchy_wrong_value_sweep_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_wrong_value_sweep_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_wrong_value_sweep_tests)
add_test(NAME omarchy_wrong_value_sweep_tests
         COMMAND omarchy_wrong_value_sweep_tests)

# TwoRankDistributed: the five distributed primitives value-proven on a
# real two-rank ring group over loopback. The doctest binary is ONE rank's
# process and fails its own group-size guards when run alone, so the
# registered test is the launcher script, which runs ranks 0 and 1 against
# a localhost hostfile and requires both green. No
# doctest_discover_tests here: discovery would run the binary without
# MLX_RANK/MLX_HOSTFILE and fail by design.
add_executable(omarchy_two_rank_harness
               ${CMAKE_CURRENT_SOURCE_DIR}/distributed/test_two_rank.cpp)
target_link_libraries(omarchy_two_rank_harness PRIVATE mlx doctest)
target_compile_options(omarchy_two_rank_harness
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_two_rank_harness PRIVATE ${SANITIZER_LINK_FLAGS})

add_test(NAME omarchy_two_rank_harness
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/distributed/run-two-rank.sh
                 $<TARGET_FILE:omarchy_two_rank_harness>)

# CapabilitySimulation: one binary, one MLX_OMARCHY_CAPS_SIM profile per
# invocation (test_capability_simulation.cpp). Each registered test runs
# the real kernels on whatever device the host has (llvmpipe for
# software development) under one simulated capability profile and
# asserts the intended outcome: correct result through the gate-chosen
# fallback, or the loud named refusal for a simulated axis the hardware
# cannot back. ALLOW_NON_APPLE is set here because these tests exist to
# run on non-Apple software drivers; on Omarchy hardware the flag only
# widens acceptance of the same Honeykrisp device.
add_executable(omarchy_capability_sim_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_capability_simulation.cpp)
target_link_libraries(omarchy_capability_sim_tests PRIVATE mlx doctest)
target_compile_options(omarchy_capability_sim_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_capability_sim_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

foreach(_capsim_profile IN ITEMS
            m1-honeykrisp-fork
            m1-stock-no-coopmat
            subgroup-size-64
            small-shared-memory
            smem-pair-unmet
            no-cooperative-matrix
            m1-g13-legacy
            workgroup-256
            workgroup-128
            m3-g15g
            m3-pro-g15s
            m3-max-g15c
            nvidia-c16-coopmat
            radv-rdna-subgroup64-pin32
            rdna4-radv-coopmat16
            no-16bit-storage
            storage-range-below-bin)
  add_test(NAME omarchy_capability_sim_tests/${_capsim_profile}
           COMMAND omarchy_capability_sim_tests ${_capsim_profile})
  set_tests_properties(omarchy_capability_sim_tests/${_capsim_profile}
                       PROPERTIES
                       ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                       TIMEOUT 1800)
endforeach()

# m6-g18g supplies the device name, not the host driver's matrix features.
# Exercise the scalar prefill route even on a coopmat-capable test host.
add_test(NAME omarchy_capability_sim_tests/m6-g18g-qmm
         COMMAND omarchy_capability_sim_tests m6-g18g
                 "--test-case=G18G short Q4 prefill*")
set_tests_properties(omarchy_capability_sim_tests/m6-g18g-qmm PROPERTIES
  ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1;MLX_OMARCHY_NO_COOPMAT=1"
  SKIP_REGULAR_EXPRESSION "Skipping: no qualifying Vulkan device"
  TIMEOUT 120)

# HwProbe device_info parity (matrix lane #7, rows A15/A19/B9). Tests
# the public keys oMLX (dflash, oq, memory_monitor) and TensorFold
# (kernels/device.py, threads.py, prefill_mm.py) read on real Apple
# silicon and on a dev-box llvmpipe path (MLX_OMARCHY_ALLOW_NON_APPLE=1).
add_executable(omarchy_device_info_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_device_info_real_values.cpp)
target_link_libraries(omarchy_device_info_tests PRIVATE mlx doctest)
target_compile_options(omarchy_device_info_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_device_info_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_device_info_tests)
add_test(NAME omarchy_device_info_tests COMMAND omarchy_device_info_tests)
set_tests_properties(omarchy_device_info_tests
                     PROPERTIES
                     ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                     TIMEOUT 120)

# EXL3 trellis decode (M3a): the GPU kernel vs the op's bit-exact CPU
# reference (mlx/fast.cpp exl3 mirror) and the GEMV acceptance gate.
# Runs on Honeykrisp and on the dev-box llvmpipe path.
add_executable(omarchy_exl3_decode_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_exl3_decode.cpp)
target_link_libraries(omarchy_exl3_decode_tests PRIVATE mlx doctest)
target_compile_options(omarchy_exl3_decode_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_exl3_decode_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_exl3_decode_tests)
add_test(NAME omarchy_exl3_decode_tests COMMAND omarchy_exl3_decode_tests)
set_tests_properties(omarchy_exl3_decode_tests
                     PROPERTIES
                     ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                     TIMEOUT 600)

# Issue 537: a size-1 Load must publish its bytes before eval_cpu returns,
# because the evaluator fences cross-stream consumers right after it. The
# test itself is CPU only; library start-up still opens a Vulkan device,
# so software Vulkan (lavapipe) is enough.
add_executable(omarchy_load_scalar_publish_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_load_scalar_publish.cpp)
target_link_libraries(omarchy_load_scalar_publish_tests PRIVATE mlx doctest)
target_compile_options(omarchy_load_scalar_publish_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_load_scalar_publish_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

doctest_discover_tests(omarchy_load_scalar_publish_tests)
add_test(NAME omarchy_load_scalar_publish_tests
         COMMAND omarchy_load_scalar_publish_tests)
set_tests_properties(omarchy_load_scalar_publish_tests
                     PROPERTIES
                     ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                     TIMEOUT 120)

# PR-LILYVFT: VkDeviceCreateInfo feature-chain contract. aurora-lily
# measured sparse residency, robust access, and buffer-device-address
# capture/replay as costly on Honeykrisp-M5; the omarchy chain requests
# none of them, and this test pins that whitelist by intercepting the
# vkCreateDevice call. Software Vulkan (lavapipe) is enough.
add_executable(omarchy_feature_chain_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_feature_chain.cpp)
target_link_libraries(omarchy_feature_chain_tests PRIVATE mlx doctest)
target_compile_options(omarchy_feature_chain_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_feature_chain_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})

add_test(NAME omarchy_feature_chain_tests
         COMMAND omarchy_feature_chain_tests)
set_tests_properties(omarchy_feature_chain_tests
                     PROPERTIES
                     ENVIRONMENT "MLX_OMARCHY_ALLOW_NON_APPLE=1"
                     TIMEOUT 120)

# Fused shared-expert gated residual (fast::moe_shared_residual): one
# dispatch must carry the composed Sigmoid -> Multiply -> Add chain's
# bytes.
add_executable(omarchy_moe_shared_residual_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_moe_shared_residual.cpp)
target_link_libraries(omarchy_moe_shared_residual_tests PRIVATE mlx doctest)
target_compile_options(omarchy_moe_shared_residual_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_moe_shared_residual_tests
                     PRIVATE ${SANITIZER_LINK_FLAGS})
doctest_discover_tests(omarchy_moe_shared_residual_tests)

# Per-stream GPU load balancing (ml-explore/mlx#5133 Vulkan port): standalone
# unit tests for StreamBudget math, tick unwrapping, pause/wakeup, and registry.
add_executable(omarchy_stream_budget_tests
               ${CMAKE_CURRENT_SOURCE_DIR}/test_stream_budget.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy/stream_budget.cpp)
target_include_directories(omarchy_stream_budget_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../..)
target_link_libraries(omarchy_stream_budget_tests PRIVATE Threads::Threads)
target_compile_options(omarchy_stream_budget_tests
                       PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_stream_budget_tests
                    PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_stream_budget_tests
         COMMAND omarchy_stream_budget_tests)

# wG5: HINT8-PC W8A8 pack + Engram hash/dequant CPU-side twins.
add_executable(omarchy_hint8_pack_tests ${CMAKE_CURRENT_SOURCE_DIR}/test_hint8_pack.cpp)
target_link_libraries(omarchy_hint8_pack_tests PRIVATE mlx doctest)
target_include_directories(omarchy_hint8_pack_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_compile_options(omarchy_hint8_pack_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_hint8_pack_tests PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_hint8_pack_tests COMMAND omarchy_hint8_pack_tests)
set_tests_properties(omarchy_hint8_pack_tests PROPERTIES TIMEOUT 300)

add_executable(omarchy_engram_hash_tests ${CMAKE_CURRENT_SOURCE_DIR}/test_engram_hash.cpp)
target_link_libraries(omarchy_engram_hash_tests PRIVATE mlx doctest)
target_include_directories(omarchy_engram_hash_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_compile_options(omarchy_engram_hash_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_engram_hash_tests PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_engram_hash_tests COMMAND omarchy_engram_hash_tests)
set_tests_properties(omarchy_engram_hash_tests PROPERTIES TIMEOUT 300)

# wG5 HINT8-PC: zero-VRAM Engram mmap table path (decode parity, zero GPU
# bytes, page-fault bound). Spec/hash parity is omarchy_engram_hash_tests.
add_executable(omarchy_engram_mmap_tests ${CMAKE_CURRENT_SOURCE_DIR}/test_engram_mmap.cpp)
target_link_libraries(omarchy_engram_mmap_tests PRIVATE mlx doctest)
target_include_directories(omarchy_engram_mmap_tests PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../mlx/backend/omarchy)
target_compile_options(omarchy_engram_mmap_tests PRIVATE ${SANITIZER_COMPILE_FLAGS})
target_link_options(omarchy_engram_mmap_tests PRIVATE ${SANITIZER_LINK_FLAGS})
add_test(NAME omarchy_engram_mmap_tests COMMAND omarchy_engram_mmap_tests)
set_tests_properties(omarchy_engram_mmap_tests PROPERTIES TIMEOUT 300)
