// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/compute.h"

#include <stdexcept>
#include <utility>

#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/step_timeline.h"
#include "mlx/backend/omarchy/vulkan.h"

#include "arange_u32.h"
#include "arange_bf16.h"
#include "arange_f16.h"
#include "arange_f32.h"
#include "arange_i32.h"
#include "arange_i64.h"
#include "arange_u64.h"
#include "argreduce_f32.h"
#include "argreduce_bf16.h"
#include "argreduce_f16.h"
#include "argreduce_i8.h"
#include "argreduce_u8.h"
#include "argreduce_i16.h"
#include "argreduce_u16.h"
#include "argreduce_i32.h"
#include "argreduce_u32.h"
#include "argreduce_i64.h"
#include "argreduce_u64.h"
#include "cast_int_w1_w1.h"
#include "cast_int_w1_w2.h"
#include "cast_int_w1_w4.h"
#include "cast_int_w1_w8.h"
#include "cast_int_w2_w1.h"
#include "cast_int_w2_w2.h"
#include "cast_int_w2_w4.h"
#include "cast_int_w2_w8.h"
#include "cast_int_w4_w1.h"
#include "cast_int_w4_w2.h"
#include "cast_int_w4_w4.h"
#include "cast_int_w4_w8.h"
#include "cast_int_w8_w1.h"
#include "cast_int_w8_w2.h"
#include "cast_int_w8_w4.h"
#include "cast_int_w8_w8.h"
#include "elementwise_i8.h"
#include "elementwise_u8.h"
#include "elementwise_i16.h"
#include "elementwise_u16.h"
#include "elementwise_i64.h"
#include "elementwise_u64.h"
#include "cast_bf16_f16.h"
#include "cast_bool_f32.h"
#include "cast_bool_i32.h"
#include "cast_bool_f16.h"
#include "cast_bool_bf16.h"
#include "cast_bf16_f32.h"
#include "cast_f16_f32.h"
#include "cast_f16_bf16.h"
#include "cast_f32_bf16.h"
#include "cast_f32_f16.h"
#include "cast_bf16_i32.h"
#include "cast_f16_i32.h"
#include "cast_f32_i32.h"
#include "cast_u32_f32.h"
#include "cast_i32_bf16.h"
#include "cast_i32_f16.h"
#include "cast_i32_f32.h"
#include "elementwise_bf16.h"
#include "elementwise_lite_bf16.h"
#include "elementwise_lite_f16.h"
#include "elementwise_lite_f32.h"
#include "elementwise_i32.h"
#include "elementwise_u32.h"
#include "elementwise_f16.h"
#include "elementwise_f32.h"
#include "elementwise_hypot_bf16.h"
#include "elementwise_hypot_f16.h"
#include "elementwise_hypot_f32.h"
#include "elementwise_power_bf16.h"
#include "elementwise_power_f16.h"
#include "elementwise_power_f32.h"
#include "take_bf16.h"
#include "take_row_vec4.h"
#include "take_f16.h"
#include "take_f32.h"
#include "take_multi_bf16.h"
#include "take_multi_f16.h"
#include "take_multi_f32.h"
#include "take_multi_u32.h"
#include "take_u32.h"
#include "take_u16.h"
#include "take_i64.h"
#include "take_bool.h"
#include "take_u8.h"
#include "take_c64.h"
#include "take_multi_c64.h"
#include "take_multi_bool.h"
#include "take_multi_u8.h"
#include "take_multi_u16.h"
#include "take_multi_i64.h"
#include "slice_update_reduce_bf16.h"
#include "slice_update_reduce_f16.h"
#include "slice_update_reduce_f32.h"
#include "slice_update_reduce_u32.h"
#include "scatter_triple_u32.h"
#include "scatter_triple_f16.h"
#include "scatter_u8.h"
#include "scatter_i8.h"
#include "scatter_u16.h"
#include "scatter_i16.h"
#include "scatter_multi_u8.h"
#include "scatter_multi_i8.h"
#include "scatter_multi_u16.h"
#include "scatter_multi_i16.h"
#include "scatter_triple_u8.h"
#include "scatter_triple_i8.h"
#include "scatter_triple_u16.h"
#include "scatter_triple_i16.h"
#include "scatter_triple_bf16.h"
#include "scatter_bool_triple.h"
#include "gather_axis_c64.h"
#include "scatter_c64.h"
#include "scatter_axis_c64.h"
#include "scatter_fadd_triple_f32.h"
#include "scatter_fcas_triple_f32.h"
#include "scatter_general_u32.h"
#include "scatter_general_f16.h"
#include "scatter_general_bf16.h"
#include "scatter_general_bool.h"
#include "scatter_general_u8.h"
#include "scatter_general_i8.h"
#include "scatter_general_u16.h"
#include "scatter_general_i16.h"
#include "scatter_fadd_general_f32.h"
#include "scatter_fcas_general_f32.h"
#include "copy_general_bf16.h"
#include "copy_general_f16.h"
#include "slice_update_pair_f16.h"
#include "slice_update_pair_bf16.h"
#include "slice_update_pair_u128.h"
#include "copy_general_f32.h"
#include "copy_general_u32.h"
#include "copy_general_bool.h"
#include "copy_general_u8.h"
#include "copy_general_u16.h"
#include "copy_general_u64.h"
#include "copy_general_u128.h"
#include "fill_bf16.h"
#include "fill_f16.h"
#include "fill_f32.h"
#include "matmul_bf16.h"
#include "compare_bf16.h"
#include "compare_f16.h"
#include "compare_f32.h"
#include "compare_complex.h"
#include "compare_i32.h"
#include "compare_i64.h"
#include "compare_u32.h"
#include "compare_i8.h"
#include "compare_u8.h"
#include "compare_i16.h"
#include "compare_u16.h"
#include "matmul_f16.h"
#include "matmul_f32.h"
#include "matmul_f32_coopmat.h"
#include "matmul_complex64.h"
#include "matmul_vec_bf16.h"
#include "matmul_vec_wide_bf16.h"
#include "matmul_vec_batch1_bf16.h"
#include "matmul_vec_batch2_bf16.h"
#include "matmul_vec_batch3_bf16.h"
#include "matmul_vec_batch4_bf16.h"
#include "matmul_vec_batch5_bf16.h"
#include "matmul_vec_batch6_bf16.h"
#include "matmul_vec_batch7_bf16.h"
#include "matmul_vec_batch8_bf16.h"
#include "matmul_vec_batch1_f16.h"
#include "matmul_vec_batch2_f16.h"
#include "matmul_vec_batch3_f16.h"
#include "matmul_vec_batch4_f16.h"
#include "matmul_vec_batch5_f16.h"
#include "matmul_vec_batch6_f16.h"
#include "matmul_vec_batch7_f16.h"
#include "matmul_vec_batch8_f16.h"
#include "matmul_vec_batch1_f32.h"
#include "matmul_vec_batch2_f32.h"
#include "matmul_vec_batch3_f32.h"
#include "matmul_vec_batch4_f32.h"
#include "matmul_vec_batch5_f32.h"
#include "matmul_vec_batch6_f32.h"
#include "matmul_vec_batch7_f32.h"
#include "matmul_vec_batch8_f32.h"
#include "matmul_vec_f16.h"
#include "matmul_vec_f32.h"
#include "matmul_vec_multi_bf16.h"
#include "matmul_splitk_f32.h"
#include "matmul_splitk_vec4_f32.h"
#include "select_bf16.h"
#include "select_f16.h"
#include "select_f32.h"
#include "select_i32.h"
#include "select_bool.h"
#include "select_complex64.h"
#include "reduce_bf16.h"
#include "reduce_f16.h"
#include "reduce_f32.h"
#include "reduce_row_bf16.h"
#include "argreduce_chunk_f32.h"
#include "argreduce_chunk_f16.h"
#include "argreduce_chunk_bf16.h"
#include "argreduce_chunk_i32.h"
#include "argreduce_chunk_u32.h"
#include "argreduce_chunk_i64.h"
#include "argreduce_chunk_u64.h"
#include "argreduce_combine.h"
#include "argreduce_combine_i32.h"
#include "argreduce_combine_u32.h"
#include "argreduce_combine_i64.h"
#include "argreduce_combine_u64.h"
#include "logsumexp_chunk_f32.h"
#include "logsumexp_chunk_f16.h"
#include "logsumexp_chunk_bf16.h"
#include "logsumexp_combine_f32.h"
#include "logsumexp_combine_f16.h"
#include "logsumexp_combine_bf16.h"
#include "logsumexp_lanes_max_f32.h"
#include "logsumexp_lanes_max_f16.h"
#include "logsumexp_lanes_max_bf16.h"
#include "logsumexp_lanes_sum_f32.h"
#include "logsumexp_lanes_sum_f16.h"
#include "logsumexp_lanes_sum_bf16.h"
#include "logsumexp_lanes_merge_f32.h"
#include "logsumexp_lanes_merge_f16.h"
#include "logsumexp_lanes_merge_bf16.h"
#include "reduce_row_f16.h"
#include "reduce_row_f32.h"
#include "hadamard_bf16.h"
#include "hadamard_f16.h"
#include "hadamard_f32.h"
#include "exl3_decode_bf16.h"
#include "exl3_decode_f16.h"
#include "exl3_decode_f32.h"
#include "exl3_gemv_mr_f32.h"
#include "exl3_gemv_mr_kslab_f32.h"
#include "exl3_gemv_mr_ksplit_f32.h"
#include "exl3_gemv_mr_ksplit_reduce_f32.h"
#include "exl3_slc_plan.h"
#include "exl3_slc_cold2d_compact.h"
#include "exl3_slc_gather_batch.h"
#include "exl3_slc_deq.h"
#include "exl3_slc_hot_gemm.h"
#include "exl3_slc_cold2d.h"
#include "exl3_slc_cold_down.h"
#include "exl3_slc_combine.h"
#include "anyall_bf16.h"
#include "anyall_f16.h"
#include "anyall_f32.h"
#include "anyall_i32.h"
#include "anyall_u32.h"
#include "anyall_bool.h"
#include "reduce_general_bf16.h"
#include "reduce_general_f16.h"
#include "reduce_general_f32.h"
#include "reduce_general_i32.h"
#include "reduce_general_u32.h"
#include "reduce_general_bool.h"
#include "reduce_general_i8.h"
#include "reduce_general_u8.h"
#include "reduce_general_i16.h"
#include "reduce_general_u16.h"
#include "reduce_general_i64.h"
#include "reduce_general_u64.h"
#include "reduce_general_complex.h"
#include "logsumexp_bf16.h"
#include "logsumexp_f16.h"
#include "logsumexp_f32.h"
#include "softmax_bf16.h"
#include "softmax_f16.h"
#include "softmax_f32.h"
#include "softmax_mscombine_f32.h"
#include "sdpa_add_bias_bf16.h"
#include "sdpa_add_bias_f16.h"
#include "sdpa_add_bias_f32.h"
#include "softmax_normalize_bf16.h"
#include "softmax_normalize_f16.h"
#include "softmax_normalize_f32.h"
#include "fast_softmax_bf16_sg.h"
#include "fast_softmax_f16_sg.h"
#include "fast_softmax_f32_sg.h"
#include "categorical_gumbel_chunk_f32.h"
#include "categorical_gumbel_chunk_f16.h"
#include "categorical_gumbel_chunk_bf16.h"
#include "sort_bf16.h"
#include "sort_f16.h"
#include "sort_f32.h"
#include "sort_c64.h"
#include "argsort_bf16.h"
#include "argsort_f16.h"
#include "argsort_f32.h"
#include "argsort_c64.h"
#include "sort_i32.h"
#include "sort_u32.h"
#include "sort_i8.h"
#include "sort_u8.h"
#include "sort_i16.h"
#include "sort_u16.h"
#include "argsort_i32.h"
#include "argsort_u32.h"
#include "argsort_i8.h"
#include "argsort_u8.h"
#include "argsort_i16.h"
#include "argsort_u16.h"
#include "sort_merge_bf16.h"
#include "sort_merge_f16.h"
#include "sort_merge_f32.h"
#include "sort_merge_i32.h"
#include "sort_merge_u32.h"
#include "argsort_merge_bf16.h"
#include "argsort_merge_f16.h"
#include "argsort_merge_f32.h"
#include "argsort_merge_c64.h"
#include "argsort_merge_i32.h"
#include "argsort_merge_u32.h"
#include "argsort_radix_bf16.h"
#include "argsort_radix_f16.h"
#include "argsort_radix_f32.h"
#include "argsort_radix_i32.h"
#include "argsort_radix_u32.h"
#include "argpartition_head_f32.h"
#include "argsort_radix_wide_bf16.h"
#include "argsort_radix_wide_f16.h"
#include "argsort_radix_wide_f32.h"
#include "argsort_radix_wide_i32.h"
#include "argsort_radix_wide_u32.h"
#include "sort_radix_bf16.h"
#include "sort_radix_f16.h"
#include "sort_radix_f32.h"
#include "sort_radix_i32.h"
#include "sort_radix_u32.h"
#include "sort_radix_wide_bf16.h"
#include "sort_radix_wide_f16.h"
#include "sort_radix_wide_f32.h"
#include "sort_radix_wide_i32.h"
#include "sort_radix_wide_u32.h"
#include "searchsorted_i64.h"
#include "logical_or_bool.h"
#include "compare_bool.h"
#include "scan_bf16.h"
#include "fused_chain_f32.h"
#include "fused_chain_f16.h"
#include "fused_chain_bf16.h"
#include "fused_chain_f32_l128.h"
#include "fused_chain_f16_l128.h"
#include "fused_chain_bf16_l128.h"
#include "fused_chain_f32_to_bf16.h"
#include "fused_chain_f32_to_bf16_l128.h"
#include "fast_rope_bf16.h"
#include "fast_rope_halfsplit_bf16.h"
#include "fast_rope_halfsplit_f16.h"
#include "fast_rope_freqs_halfsplit_f16.h"
#include "fast_rope_freqs_halfsplit_bf16.h"
#include "fast_rope_f16.h"
#include "fast_rope_f32.h"
#include "fast_rope_freqs_bf16.h"
#include "fast_rope_norm_bf16.h"
#include "fast_rope_norm_apple_bf16.h"
#include "fast_rope_norm_pair_bf16.h"
#include "fast_rope_norm_pair_apple_bf16.h"
#include "fast_rope_norm_pair_bf16_w64.h"
#include "fast_rope_norm_pair_sg128_bf16.h"
#include "fast_rope_norm_sg128_bf16.h"
#include "fast_rope_norm_bf16_w128.h"
#include "fast_rope_norm_apple_bf16_w128.h"

#include "fast_rope_freqs_f16.h"
#include "fast_rope_freqs_f32.h"
#include "scan_f16.h"
#include "scan_f32.h"
#include "scan_general_bf16.h"
#include "scan_rows_bf16.h"
#include "scan_rows_f16.h"
#include "scan_rows_f32.h"
#include "scan_rows_block_sum_f32.h"
#include "scan_rows_block_sum_f16.h"
#include "scan_rows_block_sum_bf16.h"
#include "scan_rows_block_emit_f32.h"
#include "scan_rows_block_emit_f16.h"
#include "scan_rows_block_emit_bf16.h"
#include "scan_rows_i32.h"
#include "scan_rows_u32.h"
#include "scan_rows_interleaved_i32.h"
#include "scan_rows_interleaved_u32.h"
#include "scan_rows_i64.h"
#include "scan_rows_u64.h"
#include "scan_rows_bool_sum.h"
#include "scan_rows_minmax_f32.h"
#include "scan_rows_minmax_f16.h"
#include "scan_rows_minmax_bf16.h"
#include "scan_general_f16.h"
#include "scan_general_f32.h"
#include "scan_general_i32.h"
#include "scan_general_u32.h"
#include "scan_general_bool.h"
#include "scan_general_i8.h"
#include "scan_general_u8.h"
#include "scan_general_i16.h"
#include "scan_general_u16.h"
#include "scan_general_i64.h"
#include "scan_general_u64.h"
#include "scan_general_complex.h"
#include "searchsorted_bf16.h"
#include "searchsorted_f16.h"
#include "searchsorted_f32.h"
#include "searchsorted_i32.h"
#include "searchsorted_u32.h"
#include "random_bits_u32.h"
#include "qmm_bf16.h"
#include "qmm_f16.h"
#include "qmm_f32.h"
#include "qmm_vec_bf16.h"
#include "qmm_vec_f16.h"
#include "qmm_vec_f32.h"
#include "qmm_vec_subgroup_bf16.h"
#include "qmm_vec_subgroup_f16.h"
#include "qmm_vec_subgroup_f32.h"
#include "qmm_vec_q4_word_bf16.h"
#include "qmm_vec_q4_word_f16.h"
#include "qmm_vec_q4_word_f32.h"
#include "qmm_vec_q4_word_subgroup_bf16.h"
#include "qmm_vec_q4_word_subgroup_bf16_g128.h"
#include "qmm_vec_q4_word_subgroup_batch4_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch4_w1_bf16.h"
#include "qmm_vec_q4_batch2_w2_s4_bf16.h"
#include "qmm_vec_q4_batch3_w2_s4_bf16.h"
#include "qmm_vec_q4_batch4_w2_s4_bf16.h"
#include "qmm_vec_q4_word_subgroup_rows8_bf16.h"
#include "qmm_vec_q4_word_subgroup_rows8_rope_epi_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_w1_bf16.h"
#include "qmm_vec_q8_g64_batch2_bf16.h"
#include "qmm_vec_q8_g64_batch3_bf16.h"
#include "qmm_vec_q8_g64_batch4_bf16.h"
#include "qmm_vec_q8_g64_batch5_bf16.h"
#include "qmm_vec_q8_g64_batch6_bf16.h"
#include "qmm_vec_q8_g64_batch7_bf16.h"
#include "qmm_vec_q8_g64_batch8_bf16.h"
#include "qmm_vec_q8_g32_batch2_bf16.h"
#include "qmm_vec_q8_g32_batch3_bf16.h"
#include "qmm_vec_q8_g32_batch4_bf16.h"
#include "qmm_vec_q8_g32_batch5_bf16.h"
#include "qmm_vec_q8_g32_batch6_bf16.h"
#include "qmm_vec_q8_g32_batch7_bf16.h"
#include "qmm_vec_q8_g32_batch8_bf16.h"
#include "qmm_vec_q8_g128_batch2_bf16.h"
#include "qmm_vec_q8_g128_batch3_bf16.h"
#include "qmm_vec_q8_g128_batch4_bf16.h"
#include "qmm_vec_q8_g128_batch5_bf16.h"
#include "qmm_vec_q8_g128_batch6_bf16.h"
#include "qmm_vec_q8_g128_batch7_bf16.h"
#include "qmm_vec_q8_g128_batch8_bf16.h"
#include "qmm_vec_q8_g32_batch2_f16.h"
#include "qmm_vec_q8_g32_batch3_f16.h"
#include "qmm_vec_q8_g32_batch4_f16.h"
#include "qmm_vec_q8_g32_batch5_f16.h"
#include "qmm_vec_q8_g32_batch6_f16.h"
#include "qmm_vec_q8_g32_batch7_f16.h"
#include "qmm_vec_q8_g32_batch8_f16.h"
#include "qmm_vec_q8_g64_batch2_f16.h"
#include "qmm_vec_q8_g64_batch3_f16.h"
#include "qmm_vec_q8_g64_batch4_f16.h"
#include "qmm_vec_q8_g64_batch5_f16.h"
#include "qmm_vec_q8_g64_batch6_f16.h"
#include "qmm_vec_q8_g64_batch7_f16.h"
#include "qmm_vec_q8_g64_batch8_f16.h"
#include "qmm_vec_q8_g128_batch2_f16.h"
#include "qmm_vec_q8_g128_batch3_f16.h"
#include "qmm_vec_q8_g128_batch4_f16.h"
#include "qmm_vec_q8_g128_batch5_f16.h"
#include "qmm_vec_q8_g128_batch6_f16.h"
#include "qmm_vec_q8_g128_batch7_f16.h"
#include "qmm_vec_q8_g128_batch8_f16.h"
#include "qmm_vec_q4_g32_batch2_bf16.h"
#include "qmm_vec_q4_g32_batch3_bf16.h"
#include "qmm_vec_q4_g32_batch4_bf16.h"
#include "qmm_vec_q4_g32_batch5_bf16.h"
#include "qmm_vec_q4_g32_batch6_bf16.h"
#include "qmm_vec_q4_g32_batch7_bf16.h"
#include "qmm_vec_q4_g32_batch8_bf16.h"
#include "qmm_vec_q4_g128_batch2_bf16.h"
#include "qmm_vec_q4_g128_batch3_bf16.h"
#include "qmm_vec_q4_g128_batch4_bf16.h"
#include "qmm_vec_q4_g128_batch5_bf16.h"
#include "qmm_vec_q4_g128_batch6_bf16.h"
#include "qmm_vec_q4_g128_batch7_bf16.h"
#include "qmm_vec_q4_g128_batch8_bf16.h"
#include "qmm_vec_q4_g64_batch2_f16.h"
#include "qmm_vec_q4_g64_batch3_f16.h"
#include "qmm_vec_q4_g64_batch4_f16.h"
#include "qmm_vec_q4_g64_batch5_f16.h"
#include "qmm_vec_q4_g64_batch6_f16.h"
#include "qmm_vec_q4_g64_batch7_f16.h"
#include "qmm_vec_q4_g64_batch8_f16.h"
#include "qmm_vec_q2_batch2_bf16.h"
#include "qmm_vec_q2_batch3_bf16.h"
#include "qmm_vec_q2_batch4_bf16.h"
#include "qmm_vec_q2_batch5_bf16.h"
#include "qmm_vec_q2_batch6_bf16.h"
#include "qmm_vec_q2_batch7_bf16.h"
#include "qmm_vec_q2_batch8_bf16.h"
#include "qmm_vec_q3_batch2_bf16.h"
#include "qmm_vec_q3_batch3_bf16.h"
#include "qmm_vec_q3_batch4_bf16.h"
#include "qmm_vec_q3_batch5_bf16.h"
#include "qmm_vec_q3_batch6_bf16.h"
#include "qmm_vec_q3_batch7_bf16.h"
#include "qmm_vec_q3_batch8_bf16.h"
#include "qmm_vec_q4_g32_batch2_f16.h"
#include "qmm_vec_q4_g32_batch3_f16.h"
#include "qmm_vec_q4_g32_batch4_f16.h"
#include "qmm_vec_q4_g32_batch5_f16.h"
#include "qmm_vec_q4_g32_batch6_f16.h"
#include "qmm_vec_q4_g32_batch7_f16.h"
#include "qmm_vec_q4_g32_batch8_f16.h"
#include "qmm_vec_q4_g128_batch1_f16.h"
#include "qmm_vec_q4_g128_batch2_f16.h"
#include "qmm_vec_q4_g128_batch3_f16.h"
#include "qmm_vec_q4_g128_batch4_f16.h"
#include "qmm_vec_q4_g128_batch5_f16.h"
#include "qmm_vec_q4_g128_batch6_f16.h"
#include "qmm_vec_q4_g128_batch7_f16.h"
#include "qmm_vec_q4_g128_batch8_f16.h"
#include "qmm_vec_q4_word_subgroup_batch5_r2s8_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch5_r2s8_w1_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch6_r2s8_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch6_r2s8_w1_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch7_r2s8_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch7_r2s8_w1_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_w1_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_xs_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_f16xs_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch2_r4s4_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch3_r4s4_bf16.h"
#include "qmm_vec_q4_word_subgroup_batch4_f32.h"
#include "qmm_vec_q4_word_subgroup_batch4_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_batch8_f32.h"
#include "qmm_vec_q4_word_subgroup_batch8_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_batch5_r2s8_f32.h"
#include "qmm_vec_q4_word_subgroup_batch5_r2s8_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_batch6_r2s8_f32.h"
#include "qmm_vec_q4_word_subgroup_batch6_r2s8_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_batch7_r2s8_f32.h"
#include "qmm_vec_q4_word_subgroup_batch7_r2s8_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_f32.h"
#include "qmm_vec_q4_word_subgroup_batch8_r2s8_w1_f32.h"
#include "qmm_vec_q4_word_subgroup_f16.h"
#include "qmm_vec_q4_word_subgroup_f16_r2s4w2.h"
#include "qmm_vec_q4_word_subgroup_f32.h"
#include "qmm_vec_q4_multi_bf16.h"
#include "qmm_vec_q4_multi_f16.h"
#include "qmm_vec_q4_multi_f32.h"
#include "qmm_vec_q4_multi_subgroup_bf16.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s16.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s16w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s8w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast_p2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r1s8w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast.h"
#include "qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast_b1.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16w2.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16kcont.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16kconts16.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s4w2.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m0.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m1.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m2.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m3.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_3w.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s19w2_fast_3w.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r1s8w2_fast_3w.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s4w2_fast_3w.h"
#include "qmm_vec_q4_swiglu_bf16_r2s8w2.h"
#include "qmm_vec_q4_swiglu_bf16_r2s8w2_fast.h"
#include "qmm_vec_q4_swiglu_bf16_r1s8w2.h"
#include "qmm_vec_q4_multi_outgate_bf16.h"
#include "qmm_vec_q4_resnorm_bf16.h"
#include "qmm_vec_q4_resnorm_bf16_r2s8w2.h"
#include "qmm_vec_q4_resnorm_f16_r2s8.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s16w2.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2.h"
#include "qmm_vec_q4_resnorm_bf16_r2s8w2_vec.h"
#include "qmm_vec_q4_resnorm_bf16_r2s19w2_vec.h"
#include "qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast.h"
#include "qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast_p2.h"
#include "qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast.h"
#include "qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast_p2.h"
#include "qmm_vec_q4_resnorm_bf16_r2s20w2_vec_up_fast.h"
#include "qmm_vec_q4_resnorm_bf16_r2s19w2_vec_up_fast.h"
#include "qmm_vec_q4_outgate_resnorm_bf16.h"
#include "qmm_vec_q4_outgate_resnorm_bf16_r2s8w2.h"
#include "qmm_vec_q4_multi_token4_subgroup_bf16.h"
#include "qmm_vec_q4_multi_token16_subgroup_bf16.h"
#include "qmm_vec_q4_multi_token4_bf16.h"
#include "qmm_vec_q4_multi_token16_bf16.h"
#include "qmm_vec_q4_multi_token8_subgroup_bf16.h"
#include "qmm_vec_q4_multi_token8_bf16.h"
#include "qmm_vec_q4_multi_token4_resnorm_subgroup_bf16.h"
#include "qmm_vec_q4_multi_token4_rope_epi_subgroup_bf16.h"
#include "qmm_vec_q4_multi_subgroup_f16.h"
#include "qmm_vec_q4_multi_subgroup_f16_r2s4w2.h"
#include "qmm_vec_q4_multi_subgroup_f16_r2s8w2.h"
#include "qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast.h"
#include "qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast_3m.h"
#include "qmm_vec_q4_multi_subgroup_f32.h"
#include "sdpa_decode_native_f16.h"
#include "sdpa_decode_native_bf16.h"
#include "sdpa_decode_native_bf16_hd256.h"
#include "sdpa_decode_native_bf16_hd32.h"
#include "sdpa_decode_native_bf16_hd96.h"
#include "sdpa_decode_native_bf16_hd128.h"
#include "sdpa_decode_masked_bf16_hd128.h"
#include "sdpa_decode_rows_bf16_hd128.h"
#include "sdpa_prefill_flash_bf16_hd128.h"
#include "sdpa_prefill_flash_bf16_hd128_reuse.h"
#include "sdpa_decode_native_bf16_hd160.h"
#include "sdpa_decode_native_bf16_hd192.h"
#include "sdpa_decode_native_bf16_hd224.h"
#include "sdpa_decode_native_outgate_bf16.h"
#include "sdpa_decode_native_outgate_bf16_hd32.h"
#include "sdpa_decode_native_outgate_bf16_hd96.h"
#include "sdpa_decode_native_outgate_bf16_hd128.h"
#include "sdpa_decode_native_outgate_bf16_hd160.h"
#include "sdpa_decode_native_outgate_bf16_hd192.h"
#include "sdpa_decode_native_outgate_bf16_hd224.h"
#include "sdpa_decode_native_outgate_bf16_hd256.h"
#include "sdpa_decode_native_f16_hd128.h"
#include "sdpa_decode_native_p1_f16.h"
#include "sdpa_decode_native_p2_f16.h"
#include "sdpa_decode_native_p1_f16_hd128.h"
#include "sdpa_decode_native_p2_f16_hd128.h"
#include "sdpa_decode_split_p1_g1.h"
#include "sdpa_decode_split_p1_g2.h"
#include "sdpa_decode_split_p1_g4.h"
#include "sdpa_decode_split_p1_g8.h"
#include "sdpa_decode_split_p1_seg_g4.h"
#include "sdpa_decode_shared_prefix.h"
#include "sdpa_decode_private_tail_hd64_g4.h"
#include "sdpa_decode_private_tail_hd128_g3.h"
#include "sdpa_decode_private_tail_hd128_g4.h"
#include "sdpa_decode_shared_merge_hd64.h"
#include "sdpa_decode_split_p1_g1_qrope.h"
#include "sdpa_decode_split_p1_g2_qrope.h"
#include "sdpa_decode_split_p1_g4_qrope.h"
#include "sdpa_decode_split_p1_g8_qrope.h"
#include "sdpa_decode_split_p1_g3.h"
#include "sdpa_decode_split_p1_g5.h"
#include "sdpa_decode_split_p1_g6.h"
#include "sdpa_decode_split_p1_g7.h"
#include "sdpa_decode_split_p1v_g1.h"
#include "sdpa_decode_split_p1v_g2.h"
#include "sdpa_decode_split_p1v_g4.h"
#include "sdpa_decode_split_p1v_g8.h"
#include "sdpa_decode_split_p2.h"
#include "sdpa_decode_split_p1v_bk64.h"
#include "sdpa_decode_split_p1v_bk64_qrope.h"
#include "sdpa_decode_split_p1m_g4.h"
#include "sdpa_decode_onedisp_bf16_hd128.h"
#include "sdpa_decode_split_p2_bk64.h"
#include "sdpa_decode_split_p1_hd256_g1.h"
#include "sdpa_decode_split_p1_hd256_g2.h"
#include "sdpa_decode_split_p1_hd256_g4.h"
#include "sdpa_decode_split_p1_hd256_g4_qrope.h"
#include "sdpa_decode_split_p1_hd256_g4_qrope_apple.h"
#include "sdpa_decode_split_p1_hd256_g8.h"
#include "sdpa_decode_split_p1_hd256_g8_by4.h"
#include "sdpa_decode_split_p1_hd256_g8_by2.h"
#include "sdpa_decode_split_p1_hd256_g8_by1.h"
#include "sdpa_decode_split_p1v_hd256_g4.h"
#include "sdpa_decode_split_p2_hd256.h"
#include "sdpa_decode_split_p1_f16_g1.h"
#include "sdpa_decode_split_p1_f16_g2.h"
#include "sdpa_decode_split_p1_f16_g4.h"
#include "sdpa_decode_split_p1_f16_g8.h"
#include "sdpa_decode_split_p2_f16.h"
#include "sdpa_decode_split_p1_f16_hd256_g1.h"
#include "sdpa_decode_split_p1_f16_hd256_g2.h"
#include "sdpa_decode_split_p1_f16_hd256_g4.h"
#include "sdpa_decode_split_p1_f16_hd256_g8.h"
#include "sdpa_decode_split_p2_f16_hd256.h"
#include "sdpa_decode_split_p1kv_bk32_g4.h"
#include "sdpa_decode_split_p1kv_bk64_g4.h"
#include "sdpa_decode_split_p1kv_bk128_g4.h"
#include "sdpa_decode_split_p2_bk32.h"
#include "sdpa_decode_split_p1kv_hd256_bk32_g4.h"
#include "sdpa_decode_split_p1kv_hd256_bk64_g4.h"
#include "sdpa_decode_split_p1kv_hd256_bk128_g4.h"
#include "sdpa_decode_split_p2_hd256_bk32.h"
#include "sdpa_decode_split_p2_hd256_bk64.h"
#include "sdpa_decode_online_sg32_bf16_hd128.h"
#include "sdpa_decode_online_mask_sinks_sg32_bf16_hd128.h"
#include "sdpa_decode_online_q8_mask_sinks_sg32_bf16_hd128.h"
#include "sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128.h"
#include "sdpa_decode_kvarn_k4v2_sg32_bf16_hd128.h"
#include "sdpa_decode_kvarn_k4v2_sg8_bf16_hd128.h"
#include "sdpa_decode_kvarn_k4v2_sg16_bf16_hd128.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128_g13c.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b4.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b6.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b8.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd128.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd128_g13c.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd256.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd256.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd128_coh.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd128_coh.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd256_coh.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd256_coh.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split_coh.h"
#include "sdpa_decode_indexed_sg32_bf16_hd256.h"
#include "sdpa_decode_online_sg32_bf16_hd256.h"
#include "sdpa_decode_online_sg16_bf16_hd256.h"
#include "sdpa_decode_online_outgate_sg32_bf16_hd128.h"
#include "sdpa_decode_online_outgate_sg32_bf16_hd256.h"
#include "sdpa_decode_online_outgate_sg16_bf16_hd256.h"
#include "indexer_score_bf16.h"
#include "indexer_score_f32.h"
#include "indexer_score_row_bf16.h"
#include "indexer_score_row_f32.h"
#include "indexer_expand.h"
#include "sdpa_decode_split_p2_outgate_hd128.h"
#include "sdpa_decode_split_p2_outgate_hd256.h"
#include "sdpa_decode_split_p2_outgate_hd256_bk32.h"
#include "sdpa_decode_split_p2_outgate_hd256_bk64.h"
#include "partition_smallk_f32.h"
#include "partition_smallk_arg_f32.h"
#include "partition_smallk_f16.h"
#include "partition_smallk_arg_f16.h"
#include "partition_smallk_bf16.h"
#include "partition_smallk_arg_bf16.h"
#include "partition_smallk_i32.h"
#include "partition_smallk_arg_i32.h"
#include "partition_smallk_u32.h"
#include "partition_smallk_arg_u32.h"
#include "gdn_vjp_save_bf16.h"
#include "gdn_vjp_bf16.h"
#include "sdpa_vjp_odo_f32.h"
#include "sdpa_vjp_odo_f16.h"
#include "sdpa_vjp_odo_bf16.h"
#include "sdpa_vjp_ds_f32.h"
#include "sdpa_vjp_lse_f32.h"
#include "sdpa_vjp_accum_f32.h"
#include "sdpa_vjp_window_mask_f32.h"
#include "sdpa_vjp_reduce_f32.h"
#include "sdpa_vjp_reduce_f16.h"
#include "sdpa_vjp_reduce_bf16.h"
#include "gated_delta_decode_bf16.h"
#include "gated_delta_decode_bf16_sg32.h"
#include "gated_delta_decode_conv_norm_bf16_sg32.h"
#include "gated_delta_decode_conv_norm_bf16_sg32_fast.h"
#include "gated_delta_decode_conv_norm_split4_bf16_sg32_fast.h"
#include "gdn_norm_apply_bf16_sg32.h"
#include "hc_mix_down_gate.h"
#include "hc_mix_down_gate_q4.h"
#include "hc_mix_up_combine.h"
#include "hc_mix_up_combine_q4.h"
#include "hc_inject.h"
#include "moe_shared_residual.h"
#include "gated_delta_decode_conv_norm_ba_bf16_sg32.h"
#include "gated_delta_decode_perrow_bf16.h"
#include "gated_delta_decode_perrow_pf_bf16.h"
#include "gated_delta_decode_composed_bf16.h"
#include "gated_delta_decode_gqa_bf16.h"
#include "gated_delta_decode_state_bf16.h"
#include "gated_delta_decode_gqa_state_bf16.h"
#include "gated_delta_decode_composed_state_bf16.h"
#include "gated_delta_decode_perrow_state_bf16.h"
#include "gated_delta_decode_perrow_composed_state_bf16.h"
#include "gated_delta_decode_perrow_pf_state_bf16.h"
#include "gated_delta_decode_perrow_pfw_state_bf16.h"
#include "gated_delta_decode_perrow_pf_composed_state_bf16.h"
#include "gated_delta_decode_perrow_pf_composed_gqa_state_bf16.h"
#include "gated_delta_decode_perrow_composed_bf16.h"
#include "gated_delta_decode_perrow_pf_composed_bf16.h"
#include "gated_delta_decode_perrow_pf_composed_gqa_bf16.h"
#include "gated_delta_decode_perrow_pfw_bf16.h"
#include "gated_delta_decode_perrow_pf_conv_bf16.h"
#include "gated_delta_decode_perrow_pfw_conv_bf16.h"
#include "gated_delta_decode_perrow_pf_conv_norm_bf16.h"
#include "gated_delta_decode_perrow_pfw_conv_norm_bf16.h"
#include "gated_delta_decode_perrow_pf_conv_gqa_bf16.h"
#include "gated_delta_decode_perrow_pf_conv_norm_gqa_bf16.h"
#include "gated_delta_decode_perrow_pf_conv_norm_gqa_burst_bf16.h"
#include "gated_delta_decode_perrow_pfw_conv_norm_gqa_burst_bf16.h"
#include "gated_delta_prefill_bf16.h"
#include "gated_delta_prefill_legacy_bf16.h"
#include "gated_delta_product_bf16.h"
#include "gated_delta_product_k64_bf16.h"
#include "gated_delta_product_wy_prep_bf16.h"
#include "gated_delta_product_wy_scan_bf16.h"
#include "gated_delta_product_wy_out_bf16.h"
#include "gated_delta_product_wy_prep_k64_bf16.h"
#include "gated_delta_product_wy_scan_k64_bf16.h"
#include "gated_delta_product_wy_out_k64_bf16.h"
#include "gated_delta_prefill_coopmat_bf16.h"
#include "gated_delta_prefill_coopmat_batch_bf16.h"
#include "gated_delta_prefill_coopmat_split_prep_bf16.h"
#include "gated_delta_prefill_coopmat_split_walk_bf16.h"
#include "gated_delta_prefill_kktqkt.h"
#include "gated_delta_prefill_coopmat_hoist_bf16.h"
#include "gated_delta_prefill_recur32_bf16.h"
#include "gated_delta_prefill_recur32_masked_bf16.h"
#include "gated_delta_prefill_recur32_vec4_bf16.h"
#include "gated_delta_prefill_recur8_bf16.h"
#include "gated_delta_prefill_recur8_r2_bf16.h"
#include "gated_delta_prefill_recur8_staged_bf16.h"
#include "fast_norm_gated_bf16.h"
#include "fast_norm_gated_only_bf16.h"
#include "fast_norm_gated_apple_bf16.h"
#include "fast_norm_gated_only_apple_bf16.h"
#include "fast_norm_gated_sg128_bf16.h"
#include "fast_norm_gated_only_sg128_bf16.h"
#include "gdn_conv_decode_bf16.h"
#include "gdn_conv_decode_apple_bf16.h"
#include "qmm_vec_greedy_bf16.h"
#include "qmm_vec_greedy_word_bf16.h"
#include "bonsai_q1_qmv_subgroup_f32.h"
#include "bonsai_q1_qmv_subgroup_f16.h"
#include "bonsai_q1_qmv_subgroup_bf16.h"
#include "bonsai_q1_qmv_tree_f32.h"
#include "bonsai_q1_qmv_tree_f16.h"
#include "bonsai_q1_qmv_tree_bf16.h"
#include "bonsai_q1_dequant_f32.h"
#include "bonsai_q1_dequant_f16.h"
#include "bonsai_q1_dequant_bf16.h"
#include "bonsai_qmv_wide_subgroup_bf16_r2.h"
#include "bonsai_qmv_wide_subgroup_bf16_r3.h"
#include "bonsai_qmv_wide_subgroup_bf16_r4.h"
#include "bonsai_qmv_wide_subgroup_bf16_r5.h"
#include "bonsai_qmv_wide_subgroup_f16_r2.h"
#include "bonsai_qmv_wide_subgroup_f16_r3.h"
#include "bonsai_qmv_wide_subgroup_f16_r4.h"
#include "bonsai_qmv_wide_subgroup_f16_r5.h"
#include "qmm_tile_bf16.h"
#include "qmm_tile_f16.h"
#include "qmm_tile_rb_f16.h"
#include "qmm_tile_rb_precise_f16.h"
#include "qmm_coopmat_f16.h"
#include "qmm_coopmat_m16_f16.h"
#include "qmm_coopmat_bf16.h"
#include "qmm_coopmat_c16_bf16.h"
#include "qmm_coopmat_c16_bf16_k32.h"
#include "qmm_coopmat_c16_bf16_k64.h"
#include "qmm_coopmat_c16_bf16_m64.h"
#include "qmm_coopmat_c16_bf16_m64_k32.h"
#include "qmm_coopmat_c16_bf16_m64_k64.h"
#include "qmm_coopmat_c16_bf16_m128.h"
#include "qmm_coopmat_c16_bf16_m128_k32.h"
#include "qmm_coopmat_c16_bf16_m128_k64.h"
#include "qmm_coopmat_c16_bf16_m128_k32_n64.h"
#include "qmm_coopmat_m16_bf16.h"
#include "qmm_coopmat_x32.h"
#include "qmm_coopmat_m16_x32.h"
#include "qmm_coopmat_x32_fn.h"
#include "qmm_coopmat_m16_x32_fn.h"
#include "qmm_coopmat_m16_x32_fn_ldspad.h"
#include "qmm_coopmat_m16_x32_fn_chunk.h"
#include "qmm_coopmat_m16_x32_fn_chunk_pad.h"
#include "qmm_coopmat_xbf16_fn.h"
#include "qmm_coopmat_m16_xbf16_fn.h"
#include "qmm_coopmat_xbf16_fn_q4g32.h"
#include "qmm_coopmat_m16_xbf16_fn_q4g32.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_xbf16.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k32_xbf16.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64_xbf16.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad_xbf16.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad_k32_xbf16.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k32_xbf16.h"
#include "qmm_coopmat_xbf16_fn_q8g64.h"
#include "qmm_coopmat_m16_xbf16_fn_q8g64.h"
#include "qmm_coopmat_xbf16_fn_q8g32.h"
#include "qmm_coopmat_m16_xbf16_fn_q8g32.h"
#include "qmm_coopmat_xbf16_fn_q8g128.h"
#include "qmm_coopmat_m16_xbf16_fn_q8g128.h"
#include "qmm_coopmat_xbf16_q8g64.h"
#include "qmm_coopmat_m16_xbf16_q8g64.h"
#include "qmm_coopmat_xbf16_q8g32.h"
#include "qmm_coopmat_m16_xbf16_q8g32.h"
#include "qmm_coopmat_xbf16_q8g128.h"
#include "qmm_coopmat_m16_xbf16_q8g128.h"
#include "qmm_coopmat_x32_fn_rswap.h"
#include "qmm_coopmat_x32_fn_g2.h"
#include "qmm_coopmat_x32_fn_g4.h"
#include "qmm_coopmat_x32_fn_g8.h"
#include "qmm_coopmat_x32_fn_twon.h"
#include "qmm_coopmat_x32_fn_g4_chunk.h"
#include "qmm_coopmat_x32_fn_g4_pad.h"
#include "qmm_coopmat_x32_fn_g4_chunk_pad.h"
#include "qmm_coopmat_x32_fn_g4_pad_cheap.h"
#include "qmm_coopmat_x32_fn_g4_pad_k32.h"
#include "qmm_coopmat_x32_fn_g4_pad_k32_cheap.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad_cheap.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad_k32.h"
#include "qmm_coopmat_m64_x32_fn_g4_pad_k32_cheap.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_cheap.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k32.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k32_cheap.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_ahead.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm_ahead.h"
#include "qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_wahead.h"
#include "qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_wahead.h"
#include "gated_delta_decode_bf16.h"
#include "gated_delta_decode_perrow_bf16.h"
#include "gated_delta_decode_perrow_pf_bf16.h"
#include "gated_delta_prefill_bf16.h"
#include "gated_delta_prefill_legacy_bf16.h"
#include "gated_delta_product_bf16.h"
#include "gated_delta_product_k64_bf16.h"
#include "qmm_fma_precise_f16.h"
#include "matmul_fma_bf16.h"
#include "qmm_fma_f16.h"
#include "qmm_fma_bf16.h"
#include "qmm_fma_bf16_rows8.h"
#include "qmm_fma_bf16_rows4.h"
#include "qmm_fma_precise_bf16.h"
#include "matmul_bm32_bf16.h"
#include "binary_vec_f16.h"
#include "binary_vec_bf16.h"
#include "binary_simple_f32.h"
#include "binary_simple_f16.h"
#include "binary_simple_bf16.h"
#include "unary_vec_f16.h"
#include "unary_vec_bf16.h"
#include "matmul_rb_f16.h"
#include "matmul_rb_f32.h"
#include "swiglu_f16.h"
#include "swiglu_bf16.h"
#include "silu_f16.h"
#include "silu_bf16.h"
#include "fast_trio_norm_f16.h"
#include "fast_trio_rope_pair_f16.h"
#include "fast_trio_swiglu_f16.h"
#include "int8_matmul.h"
#include "int8_matmul_naive.h"
#include "int8_matmul_coop.h"
#include "int8_matmul_coop_i8.h"
#include "int8_matmul_coop_i8_v2.h"
#include "int8_matmul_gemv_i8.h"
#include "int8_matmul_gemv_batch1.h"
#include "int8_matmul_gemv_batch2.h"
#include "int8_matmul_gemv_batch3.h"
#include "int8_matmul_gemv_batch4.h"
#include "int8_matmul_gemv_batch5.h"
#include "int8_matmul_gemv_batch6.h"
#include "int8_matmul_gemv_batch7.h"
#include "int8_matmul_gemv_batch8.h"
#include "int8_matmul_f32fma.h"
#include "int8_matmul_f32coop.h"
#include "int8_swiglu_epilogue.h"
#include "quantize_int8_act_f32.h"
#include "quantize_int8_act_f16.h"
#include "quantize_int8_act_bf16.h"
#include "quantize_int8_act_rht_f32.h"
#include "quantize_int8_act_rht_f16.h"
#include "quantize_int8_act_rht_bf16.h"
#include "quantize_int8_act_sg_f32.h"
#include "quantize_int8_act_sg_f16.h"
#include "quantize_int8_act_sg_bf16.h"
#include "int8_matmul_f32coop_direct.h"
#include "gather_int8_matmul_f32coop.h"
#include "gather_int8_matmul_tile.h"
#include "int8_matmul_s8coop16.h"
#include "int8_matmul_s8coop16_v2.h"
#include "int8_matmul_s8coop16_v2_raw_f32.h"
#include "gather_int8_matmul_s8coop16.h"
#include "gather_int8_matmul_s8coop16_v2.h"
#include "gather_int8_matmul_gemv.h"
#include "matmul_f32_coopmat_bf16.h"
#include "qmm_tile_f32.h"
#include "dequant_f32.h"
#include "dequant_f16.h"
#include "quantize_f32.h"
#include "quantize_f16.h"
#include "dequant_bf16.h"
#include "dequant_q4_bf16_v.h"
#include "dequant_q4_bf16_t.h"
#include "quantize_bf16.h"
#include "gather_dequant_f32.h"
#include "gather_dequant_f16.h"
#include "gather_dequant_bf16.h"
#include "quantize_fp_f32.h"
#include "quantize_fp_f16.h"
#include "quantize_fp_bf16.h"
#include "dequant_fp_f32.h"
#include "dequant_fp_f16.h"
#include "dequant_fp_bf16.h"
#include "qmm_fp_f32.h"
#include "qmm_fp_f16.h"
#include "qmm_fp_bf16.h"
#include "qmm_vec_fp_f32.h"
#include "qmm_vec_fp_f16.h"
#include "qmm_vec_fp_bf16.h"
#include "qmm_vec_subgroup_fp_f32.h"
#include "qmm_vec_subgroup_fp_f16.h"
#include "qmm_vec_subgroup_fp_bf16.h"
#include "qmm_vec_fp4_word_subgroup_f32.h"
#include "qmm_vec_fp4_word_subgroup_f16.h"
#include "qmm_vec_fp4_word_subgroup_bf16.h"
#include "qmm_vec_mxfp4_batch2_bf16.h"
#include "qmm_vec_mxfp4_batch3_bf16.h"
#include "qmm_vec_mxfp4_batch4_bf16.h"
#include "qmm_vec_mxfp4_batch5_bf16.h"
#include "qmm_vec_mxfp4_batch6_bf16.h"
#include "qmm_vec_mxfp4_batch7_bf16.h"
#include "qmm_vec_mxfp4_batch8_bf16.h"
#include "qmm_vec_mxfp4_batch2_f16.h"
#include "qmm_vec_mxfp4_batch3_f16.h"
#include "qmm_vec_mxfp4_batch4_f16.h"
#include "qmm_vec_mxfp4_batch5_f16.h"
#include "qmm_vec_mxfp4_batch6_f16.h"
#include "qmm_vec_mxfp4_batch7_f16.h"
#include "qmm_vec_mxfp4_batch8_f16.h"
#include "qmm_vec_mxfp8_batch1_bf16.h"
#include "qmm_vec_mxfp8_batch2_bf16.h"
#include "qmm_vec_mxfp8_batch3_bf16.h"
#include "qmm_vec_mxfp8_batch4_bf16.h"
#include "qmm_vec_mxfp8_batch5_bf16.h"
#include "qmm_vec_mxfp8_batch6_bf16.h"
#include "qmm_vec_mxfp8_batch7_bf16.h"
#include "qmm_vec_mxfp8_batch8_bf16.h"
#include "qmm_vec_mxfp8_batch1_f16.h"
#include "qmm_vec_mxfp8_batch2_f16.h"
#include "qmm_vec_mxfp8_batch3_f16.h"
#include "qmm_vec_mxfp8_batch4_f16.h"
#include "qmm_vec_mxfp8_batch5_f16.h"
#include "qmm_vec_mxfp8_batch6_f16.h"
#include "qmm_vec_mxfp8_batch7_f16.h"
#include "qmm_vec_mxfp8_batch8_f16.h"
#include "qmm_vec_nvfp4_batch1_bf16.h"
#include "qmm_vec_nvfp4_batch2_bf16.h"
#include "qmm_vec_nvfp4_batch3_bf16.h"
#include "qmm_vec_nvfp4_batch4_bf16.h"
#include "qmm_vec_nvfp4_batch5_bf16.h"
#include "qmm_vec_nvfp4_batch6_bf16.h"
#include "qmm_vec_nvfp4_batch7_bf16.h"
#include "qmm_vec_nvfp4_batch8_bf16.h"
#include "qmm_vec_nvfp4_batch1_f16.h"
#include "qmm_vec_nvfp4_batch2_f16.h"
#include "qmm_vec_nvfp4_batch3_f16.h"
#include "qmm_vec_nvfp4_batch4_f16.h"
#include "qmm_vec_nvfp4_batch5_f16.h"
#include "qmm_vec_nvfp4_batch6_f16.h"
#include "qmm_vec_nvfp4_batch7_f16.h"
#include "qmm_vec_nvfp4_batch8_f16.h"
#include "qmm_tile_fp_f32.h"
#include "qmm_tile_fp_f16.h"
#include "qmm_tile_fp_bf16.h"
#include "conv_bf16.h"
#include "conv_dw1d_f32.h"
#include "conv_dw1d_f16.h"
#include "conv_dw1d_bf16.h"
#include "conv_dw2d_f32.h"
#include "conv_dw2d_f16.h"
#include "conv_dw2d_bf16.h"
#include "conv_transpose1d_ola_f32.h"
#include "conv_transpose1d_ola_f16.h"
#include "conv_transpose1d_ola_bf16.h"
#include "conv_transpose2d_ola_f16.h"
#include "matmul_f32_coopmat_qk.h"
#include "matmul_f32_coopmat_pv.h"
#include "clear_u32.h"
#include "greedy_high_bits_u32.h"
#include "gather_axis_bf16.h"
#include "gather_axis_f16.h"
#include "gather_axis_i64.h"
#include "gather_axis_u32.h"
#include "gather_axis_bool.h"
#include "masked_scatter_bf16.h"
#include "masked_scatter_bool.h"
#include "masked_scatter_f16.h"
#include "masked_scatter_u32.h"
#include "scatter_axis_bf16.h"
#include "scatter_axis_f16.h"
#include "scatter_axis_u32.h"
#include "scatter_bf16.h"
#include "scatter_f16.h"
#include "scatter_multi_bf16.h"
#include "scatter_multi_f16.h"
#include "scatter_bool.h"
#include "scatter_bool_multi.h"
#include "scatter_fadd_bf16.h"
#include "scatter_fadd_f16.h"
#include "scatter_fadd_f32.h"
#include "scatter_fadd_multi_f32.h"
#include "scatter_fcas_bf16.h"
#include "scatter_fcas_f16.h"
#include "scatter_fcas_f32.h"
#include "scatter_fcas_multi_f32.h"
#include "scatter_axis_bool.h"
#include "scatter_axis_fadd_bf16.h"
#include "scatter_axis_fadd_f16.h"
#include "scatter_axis_fadd_f32.h"
#include "scatter_axis_fcas_bf16.h"
#include "scatter_axis_fcas_f16.h"
#include "scatter_axis_fcas_f32.h"
#include "scatter_multi_u32.h"
#include "scatter_u32.h"
#include "conv_f16.h"
#include "conv_f32.h"
#include "block_mask_f32.h"
#include "gather_mm_f32.h"
#include "gather_mm_f16.h"
#include "gather_mm_bf16.h"
#include "segmented_mm_f32.h"
#include "segmented_mm_f16.h"
#include "segmented_mm_bf16.h"
#include "gather_qmm_f32.h"
#include "gather_qmm_f16.h"
#include "gather_qmm_bf16.h"
#include "gather_qmm_nb_f32.h"
#include "gather_qmm_nb_f16.h"
#include "gather_qmm_nb_bf16.h"
#include "gather_qmm_nb_fp_f32.h"
#include "gather_qmm_nb_fp_f16.h"
#include "gather_qmm_nb_fp_bf16.h"
#include "gather_qmm_nb_fp_hgs_f32.h"
#include "gather_qmm_nb_fp_hgs_f16.h"
#include "gather_qmm_nb_fp_hgs_bf16.h"
#include "gather_qmm_sub_f32.h"
#include "gather_qmm_sub_f16.h"
#include "gather_qmm_sub_bf16.h"
#include "gather_qmm_nb_sub_f32.h"
#include "gather_qmm_nb_sub_f16.h"
#include "gather_qmm_nb_sub_bf16.h"
#include "gather_qmm_tile_f16.h"
#include "gather_qmm_tile_bf16.h"
#include "gather_qmm_sub_direct_f16.h"
#include "gather_qmm_sub_direct_bf16.h"
#include "qmm_coopmat_f16_q4g32.h"
#include "qmm_coopmat_m16_f16_q4g32.h"
#include "qmm_coopmat_x32_q4g32.h"
#include "qmm_coopmat_m16_x32_q4g32.h"
#include "qmm_coopmat_x32_fn_q4g32.h"
#include "qmm_coopmat_m16_x32_fn_q4g32.h"
#include "qmm_coopmat_x32_fn_g4_pad_q4g32.h"
#include "qmm_coopmat_f16_q8g64.h"
#include "qmm_coopmat_m16_f16_q8g64.h"
#include "qmm_coopmat_x32_q8g64.h"
#include "qmm_coopmat_m16_x32_q8g64.h"
#include "qmm_coopmat_x32_fn_q8g64.h"
#include "qmm_coopmat_m16_x32_fn_q8g64.h"
#include "qmm_coopmat_x32_fn_g4_pad_q8g64.h"
#include "qmm_coopmat_f16_q8g32.h"
#include "qmm_coopmat_m16_f16_q8g32.h"
#include "qmm_coopmat_x32_q8g32.h"
#include "qmm_coopmat_m16_x32_q8g32.h"
#include "qmm_coopmat_x32_fn_q8g32.h"
#include "qmm_coopmat_m16_x32_fn_q8g32.h"
#include "qmm_coopmat_x32_fn_g4_pad_q8g32.h"
#include "qmm_coopmat_f16_q4g128.h"
#include "qmm_coopmat_m16_f16_q4g128.h"
#include "qmm_coopmat_x32_q4g128.h"
#include "qmm_coopmat_m16_x32_q4g128.h"
#include "qmm_coopmat_x32_fn_q4g128.h"
#include "qmm_coopmat_m16_x32_fn_q4g128.h"
#include "qmm_coopmat_x32_fn_g4_pad_q4g128.h"
#include "qmm_coopmat_f16_q8g128.h"
#include "qmm_coopmat_m16_f16_q8g128.h"
#include "qmm_coopmat_x32_q8g128.h"
#include "qmm_coopmat_m16_x32_q8g128.h"
#include "qmm_coopmat_x32_fn_q8g128.h"
#include "qmm_coopmat_m16_x32_fn_q8g128.h"
#include "qmm_coopmat_x32_fn_g4_pad_q8g128.h"
#include "qmm_vec_word_subgroup_f16_q4g32.h"
#include "qmm_vec_word_subgroup_bf16_q4g32.h"
#include "qmm_vec_word_subgroup_f16_q8g64.h"
#include "qmm_vec_word_subgroup_bf16_q8g64.h"
#include "qmm_vec_word_subgroup_f16_q8g32.h"
#include "qmm_vec_word_subgroup_bf16_q8g32.h"
#include "qmm_vec_word_subgroup_f16_q8g128.h"
#include "qmm_vec_word_subgroup_bf16_q8g128.h"
#include "qmm_vec_word_subgroup_bf16_q8g64_r2s16w2.h"
#include "qmm_vec_word_subgroup_bf16_q8g32_r2s16w2.h"
#include "qmm_vec_q2_word_subgroup_f32.h"
#include "qmm_vec_q2_word_subgroup_f32_const_f16.h"
#include "qmm_vec_q2_word_subgroup_f32_const_bf16.h"
#include "qmm_vec_q2_word_subgroup_f16.h"
#include "qmm_vec_q2_word_subgroup_bf16.h"
#include "qmm_vec_q3_word_subgroup_f32.h"
#include "qmm_vec_q3_word_subgroup_f16.h"
#include "qmm_vec_q3_word_subgroup_bf16.h"
#include "gather_qmm_sub_direct_r4_f16.h"
#include "gather_qmm_sub_direct_r4_bf16.h"
#include "gather_qmm_sub_direct_r8_f16.h"
#include "gather_qmm_sub_direct_r8_bf16.h"
#include "gather_qmm_sub_direct_r8_q3_f16.h"
#include "gather_qmm_nb_sub_fp_f32.h"
#include "gather_qmm_nb_sub_fp_f16.h"
#include "gather_qmm_nb_sub_fp_bf16.h"
#include "gather_qmm_nb_sub_fp_hgs_f32.h"
#include "gather_qmm_nb_sub_fp_hgs_f16.h"
#include "gather_qmm_nb_sub_fp_hgs_bf16.h"
#include "gather_qmm_fp_word_f32.h"
#include "gather_qmm_fp_word_f16.h"
#include "gather_qmm_fp_word_bf16.h"
#include "gather_qmm_fp4_word_bf16.h"
#include "gather_qmm_fp4_word2_bf16.h"
#include "gather_qmm_fp4_w2_r4s8_bf16.h"
#include "gather_qmm_nvfp4_w2_r4s8_bf16.h"
#include "gather_qmm_mxfp4_w2_r4s8_bf16.h"
#include "gather_qmm_mxfp8_w4_r4s8_bf16.h"
#include "gather_qmm_expert_group4.h"
#include "gather_qmm_nvfp4_w2_group4_bf16.h"
#include "gather_qmm_mxfp4_w2_group4_bf16.h"
#include "gather_qmm_mxfp8_w4_group4_bf16.h"
#include "gather_qmm_q4_w2_group4_bf16.h"
#include "gather_qmm_q4_w2_group4_f16.h"
#include "depth_attention_f32.h"
#include "inkling_short_conv_bf16.h"
#include "inkling_message_gate_pre_bf16.h"
#include "inkling_message_gate_post_f32.h"
#include "inkling_l2_clip_bf16.h"
#include "inkling_gated_mul_bf16.h"
#include "inkling_swiglu_interleaved_bf16.h"
#include "inkling_moe_router_f32.h"
#include "inkling_moe_combine_bf16.h"
#include "inkling_rel_mask_bf16.h"
#include "inkling_dyn_short_conv_bf16.h"
#include "inkling_rms_norm_cast_bf16.h"
#include "inkling_message_gate_post_norm_bf16.h"
#include "inkling_qkvr_norm_bf16.h"
#include "inkling_post_attn_conv_norm_bf16.h"
#include "inkling_post_mlp_conv_res_bf16.h"
#include "inkling_l2_clip_sg32_bf16.h"
#include "inkling_moe_router_sg32_f32.h"
#include "inkling_message_gate_post_sg32_f32.h"
#include "inkling_message_gate_post_batch_sg32_f32.h"
#include "qmm_vec_q4_top1_s8_bf16.h"
#include "qmm_vec_q4_top1_s16_bf16.h"
#include "qmm_vec_q4_top1_merge.h"
#include "qmm_vec_q4_top1_logits_bf16.h"
#include "inkling_message_gate_post_tile_f32.h"
#include "inkling_message_gate_post_norm_sg32_bf16.h"
#include "inkling_post_attn_conv_norm_sg32_bf16.h"
#include "inkling_post_mlp_conv_res_sg32_bf16.h"
#include "inkling_post_attn_conv_norm_split_sg32_bf16.h"
#include "inkling_post_attn_conv_norm_split_apply_sg32_bf16.h"
#include "inkling_post_attn_conv_norm_split_sumsq_sg32_bf16.h"
#include "inkling_post_mlp_conv_res_split_apply_sg32_bf16.h"
#include "inkling_moe_router_fused_vec4_sg32_f32.h"
#include "inkling_post_mlp_conv_res_split_sg32_bf16.h"
#include "inkling_post_mlp_conv_res_split_combine_sg32_bf16.h"
#include "inkling_post_mlp_conv_res_split_apply_combine_sg32_bf16.h"
#include "inkling_norm_apply_f32.h"
#include "depth_attention_norm_bf16.h"
#include "depth_attention_norm_sg32_bf16.h"
#include "inkling_rel_logits_mask_bf16.h"
#include "inkling_message_gate_pre_down_bf16.h"
#include "inkling_message_gate_pre_down_token_bf16.h"
#include "inkling_message_gate_pre_down_tile_bf16.h"
#include "inkling_message_gate_pre_down_pair_bf16.h"
#include "inkling_message_gate_pre_down_batch_bf16.h"
#include "inkling_message_gate_pre_down_batch_sg32_bf16.h"
#include "inkling_moe_router_scores_sg32_f32.h"
#include "inkling_moe_router_scores_batch_sg32_f32.h"
#include "inkling_moe_router_scores_tile_f32.h"
#include "sdpa_decode_split_ms_p1_r1_bf16_hd128.h"
#include "sdpa_decode_split_ms_p1_r2_bf16_hd128.h"
#include "sdpa_decode_split_ms_p1_r3_bf16_hd128.h"
#include "sdpa_decode_split_ms_p1_r4_bf16_hd128.h"
#include "sdpa_decode_split_ms_p1_r8_bf16_hd128.h"
#include "sdpa_decode_split_ms_p2_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r1_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r2_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r3_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r4_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r8_bf16_hd128.h"
#include "sdpa_decode_split_q4_ms_p1_r1_bf16_hd128.h"
#include "sdpa_decode_split_q4_ms_p1_r2_bf16_hd128.h"
#include "sdpa_decode_split_q4_ms_p1_r3_bf16_hd128.h"
#include "sdpa_decode_split_q4_ms_p1_r4_bf16_hd128.h"
#include "sdpa_decode_split_q4_ms_p1_r8_bf16_hd128.h"
#include "sdpa_decode_split_q8_ms_p1_r1_bf16_hd256.h"
#include "sdpa_decode_split_q8_ms_p1_r2_bf16_hd256.h"
#include "sdpa_decode_split_q8_ms_p1_r4_bf16_hd256.h"
#include "sdpa_decode_split_q8_ms_p1_r8_bf16_hd256.h"
#include "sdpa_decode_split_q8_ms_p1_r8_stage64_bf16_hd256.h"
#include "sdpa_decode_split_q4_ms_p1_r1_bf16_hd256.h"
#include "sdpa_decode_split_q4_ms_p1_r2_bf16_hd256.h"
#include "sdpa_decode_split_q4_ms_p1_r4_bf16_hd256.h"
#include "sdpa_decode_split_q4_ms_p1_r8_bf16_hd256.h"
#include "sdpa_decode_sealkv_q4_p1_r1_bf16_hd128.h"
#include "sdpa_decode_sealkv_q4_p1_r2_bf16_hd128.h"
#include "sdpa_decode_sealkv_q4_p1_r4_bf16_hd128.h"
#include "sdpa_decode_sealkv_q4_p1_r8_bf16_hd128.h"
#include "sdpa_decode_sealkv_q8_p1_r1_bf16_hd128.h"
#include "sdpa_decode_sealkv_q8_p1_r2_bf16_hd128.h"
#include "sdpa_decode_sealkv_q8_p1_r4_bf16_hd128.h"
#include "sdpa_decode_sealkv_q8_p1_r8_bf16_hd128.h"
#include "sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd128.h"
#include "sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd128.h"
#include "sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd128.h"
#include "sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd128.h"
#include "sdpa_decode_split_ms_p2_bf16_hd256.h"
#include "sdpa_decode_sealkv_q4_p1_r1_bf16_hd256.h"
#include "sdpa_decode_sealkv_q4_p1_r2_bf16_hd256.h"
#include "sdpa_decode_sealkv_q4_p1_r4_bf16_hd256.h"
#include "sdpa_decode_sealkv_q4_p1_r8_bf16_hd256.h"
#include "sdpa_decode_sealkv_q8_p1_r1_bf16_hd256.h"
#include "sdpa_decode_sealkv_q8_p1_r2_bf16_hd256.h"
#include "sdpa_decode_sealkv_q8_p1_r4_bf16_hd256.h"
#include "sdpa_decode_sealkv_q8_p1_r8_bf16_hd256.h"
#include "sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd256.h"
#include "sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd256.h"
#include "sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd256.h"
#include "sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd256.h"
#include "sealkv_seal_blocks_bf16.h"
#include "inkling_moe_router_topk_f32.h"
#include "reduce_row_extreme_bf16.h"
#include "reduce_row_extreme_f16.h"
#include "reduce_row_extreme_f32.h"
#include "reduce_col_i32.h"
#include "reduce_col_u32.h"
#include "reduce_col_bool_sum.h"
#include "reduce_col_anyall_bool.h"
#include "reduce_col_anyall_u32.h"
#include "reduce_row_chunk_f32.h"
#include "reduce_row_chunk_f16.h"
#include "reduce_row_chunk_bf16.h"
#include "reduce_row_combine_f32.h"
#include "reduce_row_combine_f16.h"
#include "reduce_row_combine_bf16.h"
#include "reduce_row_prod_single_f32.h"
#include "reduce_row_prod_single_f16.h"
#include "reduce_row_prod_single_bf16.h"
#include "reduce_row_prod_chunk_f32.h"
#include "reduce_row_prod_chunk_f16.h"
#include "reduce_row_prod_chunk_bf16.h"
#include "reduce_row_prod_merge_f32.h"
#include "reduce_row_prod_merge_f16.h"
#include "reduce_row_prod_merge_bf16.h"
#include "reduce_row_i64_chunk.h"
#include "reduce_row_i64_merge.h"
#include "reduce_row_u64_chunk.h"
#include "reduce_row_u64_merge.h"
#include "reduce_col_chunk_f32.h"
#include "reduce_col_chunk_f16.h"
#include "reduce_col_chunk_bf16.h"
#include "reduce_col_combine_f32.h"
#include "reduce_col_combine_f16.h"
#include "reduce_col_combine_bf16.h"
#include "reduce_row_chunk_bool.h"
#include "reduce_row_chunk_i32.h"
#include "reduce_row_chunk_u32.h"
#include "reduce_row_chunk_anyall_f32.h"
#include "reduce_row_chunk_anyall_f16.h"
#include "reduce_row_chunk_anyall_bf16.h"
#include "reduce_row_combine_i32.h"
#include "reduce_row_combine_u32.h"
#include "depth_attention_sg32_f32.h"
#include "depth_attention_vec4_sg32_f32.h"
#include "depth_attention_norm_vec4_sg32_bf16.h"
#include "depth_attention_vec4_apply_fold_sg32_f32.h"
#include "depth_attention_norm_vec4_apply_fold_sg32_bf16.h"
#include "depth_attention_vec4_apply_fold_recompute_sg32_f32.h"
#include "depth_attention_norm_vec4_apply_fold_recompute_sg32_bf16.h"
#include "inkling_rms_norm_cast_vec4_sg32_bf16.h"
#include "inkling_message_gate_pre_down_vec4_sg32_bf16.h"
#include "inkling_message_gate_pre_down_batch4_vec4_sg32_bf16.h"
#include "inkling_moe_router_scores_vec4_sg32_f32.h"
#include "inkling_moe_router_scores_batch4_vec4_sg32_f32.h"
#include "inkling_moe_router_fused_batch4_vec4_sg32_f32.h"
#include "inkling_moe_router_scores_batch8_vec4_sg32_f32.h"
#include "inkling_norm_apply_vec4_f32.h"
#include "inkling_qkvr_norm_sg32_bf16.h"
#include "inkling_qkvr_norm_sg32_kvconv_bf16.h"
#include "inkling_rel_logits_mask_2d_bf16.h"
#include "inkling_rel_logits_mask_2d_norm_bf16.h"
#include "sdpa_decode_single_ms_bf16_hd128.h"
#include "sdpa_decode_single_ms_outgate_bf16_hd128.h"
#include "sdpa_decode_single_ms_selfnorm_bf16_hd128.h"
#include "sdpa_decode_single_ms_shufflep_bf16_hd128.h"
#include "sdpa_decode_single_ms_outgate_shufflep_bf16_hd128.h"
#include "sdpa_decode_single_ms_selfnorm_shufflep_bf16_hd128.h"
#include "sdpa_decode_single_ms_rows_bf16_hd128.h"
#include "sdpa_decode_single_ms_rows_shufflep_bf16_hd128.h"
#include "lmhead_q2_screen.h"
#include "gather_qmm_nvfp4_w2_r2s8_bf16.h"
#include "gather_qmm_nvfp4_w2_r8s8_bf16.h"
#include "gather_qmm_nvfp4_l8s8_bf16.h"
#include "gather_qmm_nvfp4_combine_l8s8_bf16.h"
#include "gather_qmm_nvfp4_combine_l16s8_bf16.h"
#include "gather_qmm_nvfp4_l16s8_bf16.h"
#include "gather_qmm_nvfp4_l8s8r2_bf16.h"
#include "gather_qmm_nvfp4_l8s8r2_convres_epi_bf16.h"
#include "gather_qmm_mxfp4_l8s8_bf16.h"
#include "gather_qmm_mxfp4_l16s8_bf16.h"
#include "gather_qmm_nvfp4_group4_l8s8_bf16.h"
#include "gather_qmm_nvfp4_group4_l8s8_r2_bf16.h"
#include "gather_qmm_nvfp4_group4_l16s8_bf16.h"
#include "gather_qmm_mxfp4_group4_l8s8_bf16.h"
#include "gather_qmm_mxfp4_group4_l8s8_r2_bf16.h"
#include "gather_qmm_mxfp4_group4_l16s8_bf16.h"
#include "qmm_vec_q4_batch2_w2_s8_bf16.h"
#include "qmm_vec_q4_batch3_w2_s8_bf16.h"
#include "qmm_vec_q4_batch4_w2_inline_s8_bf16.h"
#include "qmm_vec_q4_batch5_w2_inline_s8_bf16.h"
#include "qmm_vec_q4_batch6_w2_inline_s8_bf16.h"
#include "qmm_vec_q4_batch7_w2_inline_s8_bf16.h"
#include "qmm_vec_q4_batch8_w2_inline_s8_bf16.h"
#include "qmm_vec_q4_batch2_lowreg_l8s8_bf16.h"
#include "qmm_vec_q4_batch3_lowreg_l8s8_bf16.h"
#include "qmm_vec_q4_batch4_lowreg_l8s8_bf16.h"
#include "qmm_vec_q4_batch2_lowreg_l16s8_bf16.h"
#include "qmm_vec_q4_batch3_lowreg_l16s8_bf16.h"
#include "qmm_vec_q4_batch4_lowreg_l16s8_bf16.h"
#include "qmm_vec_q4_batch4_lowreg_l32s8_bf16.h"
#include "inkling_message_gate_pre_down_r2_vec4_sg32_bf16.h"
#include "inkling_message_gate_pre_down_batch4_r2_vec4_sg32_bf16.h"
#include "inkling_message_gate_post_r64_vec2_sg32_f32.h"
#include "inkling_message_gate_pre_down_x3_sg32_bf16.h"
#include "inkling_message_gate_post_x3_sg32_f32.h"
#include "inkling_message_gate_post_batch4_r64_vec2_sg32_f32.h"
#include "inkling_message_gate_post_norm_r64_vec2_sg32_bf16.h"
#include "inkling_message_gate_post_norm_batch4_r64_vec2_sg32_bf16.h"
#include "depth_attention_scores_sg32_f32.h"
#include "depth_attention_mix_f32.h"
#include "depth_attention_norm_mix_f32.h"
#include "depth_attention_norm_apply_sg32_bf16.h"
#include "inkling_rms_norm_cast_sg32_bf16.h"
#include "gather_qmm_tile_fp_f16.h"
#include "gather_qmm_tile_fp_bf16.h"
#include "inkling_moe_router_topk_sg32_f32.h"
#include "qmm_vec6_c4r1_f16.h"
#include "qmm_vec6_c1r8_f16.h"
#include "qmm_vec6_c4r1_bf16.h"
#include "qmm_vec6_c1r8_bf16.h"
#include "gather_qmm_word_bf16.h"
#include "gather_qmm_word_f16.h"
#include "gather_qmm_q4_w2_r4s8_bf16.h"
#include "gather_qmm_q4_w2_rows_t3c4_bf16.h"
#include "gather_qmm_q4_w2_rows_t3c4_f16.h"
#include "gather_qmm_q4_w2_r4s8_f16.h"
#include "gather_qmm_q8_w4_r4s8_bf16.h"
#include "gather_qmm_q8_w4_r4s8_f16.h"
#include "gather_qmm_q8_w4_group4_bf16.h"
#include "gather_qmm_q8_w4_group4_f16.h"
#include "gather_qmm_q4_w2_r2s8_swiglu_bf16.h"
#include "gather_qmm_q4_w2_r2s8_swiglu_f16.h"
#include "gather_qmm_q4_w2_r2s8_wsum_bf16.h"
#include "gather_qmm_q4_w2_r2s4_moe_epi_bf16.h"
#include "gather_qmm_q4_w2_r2s8_wsum_f16.h"
#include "gather_qmm_word2_bf16.h"
#include "gather_qmm_word2_f16.h"
#include "gather_qmm_word_q3_bf16.h"
#include "gather_qmm_word_q3_f16.h"
#include "gather_qmm_word_q3_fast_bf16.h"
#include "gather_qmm_word_q3_fast_f16.h"
#include "gather_qmm_word_q5_bf16.h"
#include "gather_qmm_word_q5_f16.h"
#include "gather_qmm_word_q6_bf16.h"
#include "gather_qmm_word_q6_f16.h"
#include "fft_f32.h"
#include "fft_real_f32.h"
#include "fft_stage_f32.h"
#include "fast_rms_norm_f32.h"
#include "fast_rms_norm_f32_sg.h"
#include "fast_add_rms_norm_f32_sg.h"
#include "fast_add_layer_norm_f32_sg.h"
#include "fast_rms_norm_f32_vec4.h"
#include "fast_rms_norm_bf16in_f32_vec4.h"
#include "fast_rms_norm_f32_sg128.h"
#include "fast_add_rms_norm_bf16_vec4.h"
#include "fast_rms_norm_bf16_vec4.h"
#include "fast_rms_norm_bf16_sg.h"
#include "fast_rms_norm_f16_sg.h"
#include "fast_add_rms_norm_bf16_sg.h"
#include "fast_add_rms_norm_f16_sg.h"
#include "ergo_moe_inv_rms_bf16.h"
#include "ergo_moe_inv_rms_f16.h"
#include "ergo_moe_combine_bf16.h"
#include "ergo_moe_combine_f16.h"
#include "moe_weighted_sum_bf16.h"
#include "moe_softmax_topk_renorm_bf16.h"
#include "moe_reg_topk_renorm_bf16.h"
#include "moe_reg_topk_renorm_f16.h"
#include "geglu_bf16.h"
#include "ergo_post_res_norm_bf16.h"
#include "norm_add_bf16.h"
#include "norm_add_norm_bf16.h"
#include "rms_norm_sandwich_bf16.h"
#include "fast_rms_norm_f16.h"
#include "fast_rms_norm_bf16.h"
#include "fast_rms_norm_apple_bf16.h"
#include "fast_rms_norm_pair128_bf16.h"
#include "fast_rms_norm_apple_bf16_wg128.h"
#include "fast_add_norm_apple_bf16.h"
#include "fast_layer_norm_f32.h"
#include "fast_layer_norm_f16.h"
#include "fast_layer_norm_bf16.h"
#include "fast_layer_norm_f32_sg.h"
#include "fast_layer_norm_f16_sg.h"
#include "fast_layer_norm_bf16_sg.h"
#include "fast_rms_norm_vjp_dx_f32.h"
#include "fast_rms_norm_vjp_dx_f16.h"
#include "fast_rms_norm_vjp_dx_bf16.h"
#include "fast_layer_norm_vjp_dx_f32.h"
#include "fast_layer_norm_vjp_dx_f16.h"
#include "fast_layer_norm_vjp_dx_bf16.h"
#include "fast_rms_norm_vjp_dw_f32.h"
#include "fast_rms_norm_vjp_dw_f16.h"
#include "fast_rms_norm_vjp_dw_bf16.h"
#include "fast_layer_norm_vjp_dw_f32.h"
#include "fast_layer_norm_vjp_dw_f16.h"
#include "fast_layer_norm_vjp_dw_bf16.h"
#include "fast_rms_norm_vjp_dw_reduce_f32.h"
#include "fast_rms_norm_vjp_dw_reduce_f16.h"
#include "fast_rms_norm_vjp_dw_reduce_bf16.h"
#include "fast_cross_entropy_vjp_f32.h"
#include "fast_cross_entropy_vjp_f16.h"
#include "fast_cross_entropy_vjp_bf16.h"
#include "fast_cross_entropy_f32.h"
#include "fast_cross_entropy_f16.h"
#include "fast_cross_entropy_bf16.h"
#include "fp8_to_f32.h"
#include "fp8_to_f16.h"
#include "fp8_to_bf16.h"
#include "fp8_from_f32.h"
#include "fp8_from_f16.h"
#include "fp8_from_bf16.h"
#include "linalg_cholesky_f32.h"
#include "linalg_inverse_f32.h"
#include "linalg_lu_f32.h"
#include "linalg_qr_f32.h"
#include "linalg_eigh_f32.h"
#include "linalg_eig_f32.h"
#include "linalg_eig_f32_g18.h"
#include "linalg_inverse_f32_g18.h"
#include "linalg_qr_f32_g18.h"
#include "linalg_svd_f32.h"
#include "linalg_svd_finalize_f32.h"
#include "complex_elementwise.h"
#include "complex_real.h"
#include "complex_imag.h"
#include "complex_abs.h"
#include "complex_abs_as_complex.h"
#include "cast_f32_c64.h"
#include "cast_i32_c64.h"
#include "cast_u32_c64.h"
#include "cast_bool_c64.h"
#include "cast_f16_c64.h"
#include "cast_bf16_c64.h"
#include "cast_c64_f32.h"
#include "fill_c64.h"
#include "copy_general_c64.h"
#include "fill_u64.h"
#include "fill_u16.h"
#include "compare_u64.h"
#include "matmul_direct_f16_nn.h"
#include "matmul_direct_f16_nt.h"
#include "matmul_direct_f16_tn.h"
#include "matmul_direct_f16_tt.h"
#include "matmul_direct_f32_nn.h"
#include "matmul_direct_f32_nt.h"
#include "matmul_direct_f32_tn.h"
#include "matmul_direct_f32_tt.h"
#include "matmul_direct_f16_tn_ws8.h"
#include "matmul_direct_f16_nt_k4s8.h"
#include "matmul_direct_f16_nt_k2s8.h"
#include "matmul_direct_f32_nt_k4s8.h"
#include "matmul_direct_f32_tn_ws8.h"
#include "matmul_direct_f16_c16_nn.h"
#include "matmul_direct_f16_c16_nt.h"
#include "matmul_direct_f16_c16_tn.h"
#include "matmul_direct_f16_c16_tt.h"
#include "sdpa_prefill_flash_coopmat16_nax_f16_hd64.h"
#include "sdpa_prefill_flash_coopmat16_nax_f16_hd128.h"
#include "sdpa_prefill_flash_causal_coopmat16_f16_hd64.h"
#include "sdpa_prefill_flash_causal_coopmat16_f16.h"
#include "sdpa_prefill_flash_causal_coopmat16_f16_hd256.h"
#include "matmul_coopmat16_nax_f16.h"
#include "qmm_prefill_coopmat16_nax_f16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16.h"
#include "qmm_prefill_q8_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_coopmat_f16_q2.h"
#include "qmm_coopmat_x32_q2.h"
#include "qmm_prefill_q2_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_coopmat_f16_q3.h"
#include "qmm_coopmat_x32_q3.h"
#include "qmm_prefill_q3_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_coopmat_f16_q6.h"
#include "qmm_coopmat_x32_q6.h"
#include "qmm_prefill_q6_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s32w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s4w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast.h"
#include "qmm_vec_q4_swiglu_bf16_r1s4w2.h"
#include "qmm_vec_q4_swiglu_bf16_r1s4w2_fast.h"
#include "qmm_vec_q4_swiglu_bf16_r1s8w2_fast.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast_3m.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast_3m.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast_3m.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r4s8w2_up_fast_3m.h"
#include "qwen4_router_scores_f32.h"
#include "qwen4_router_fused_topk_renorm_bf16.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s31w2_up_fast_3m.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s31w2_fast_d4096_t512.h"
#include "qmm_vec_q4_multi_subgroup_bf16_r2s15w2_up_fast_4m.h"
#include "qmm_vec_q4_swiglu_bf16_r2s19w2_fast.h"
#include "qmm_vec_q4_swiglu_bf16_r2s19w2_fast_p2.h"
#include "qmm_vec_q4_swiglu_bf16_r2s32w2_fast.h"
#include "qmm_vec_q4_swiglu_bf16_r2s32w2_fast_p2.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d2048.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d4096.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast.h"
#include "sdpa_decode_online_rope_sg32_bf16_hd256_fast.h"
#include "sdpa_decode_online_rope_outgate_sg32_bf16_hd256_fast.h"
#include "sdpa_decode_native_rope_outgate_bf16_hd256.h"
#include "gather_dequant_norm_bf16.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d2048.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096_midsb.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p2.h"
#include "qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p3.h"
#include "qmm_vec_q4_swiglu_bf16_r2s16w2_fast.h"
#include "qmm_vec_q4_swiglu_f16_r2s16w2_fast.h"
#include "qmm_vec_q4_word_subgroup_f16_r2s32w2.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s16w2_fast_midsb_b1.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_convres_epi.h"
#include "qmm_vec_q4_word_subgroup_bf16_b1_hc_inject_epi.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_hc_inject_epi.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_b1.h"
#include "qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_midsb_b1.h"
#include "qmm_prefill_fp_coopmat16_nax_f16.h"
#include "qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_f16.h"
#include "qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_f16.h"
#include "gather_mm_tile_coopmat16_f16.h"
#include "gather_qmm_tile_fp_coopmat16_f16.h"
#include "gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_f16.h"
#include "gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_f16.h"
#include "gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_f16.h"
#include "gather_qmm_tile_affine_coopmat16_f16.h"
#include "gather_qmm_tile_affine_coopmat8_f16.h"
#include "gather_qmm_tile_affine_coopmat8_exp_f16.h"
#include "qmm_coopmat_sg4_f16c8_fn_g4_pad_k64.h"
#include "qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fm.h"
#include "qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fms.h"
#include "qmm_coopmat_sg8_f16c8_fn_g4_pad_k64.h"
#include "qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm.h"
#include "qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms.h"
#include "qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm_n1.h"
#include "qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms_n1.h"
#include "gather_qmm_tile_affine_coopmat8_bf16_as_f16.h"
#include "gather_qmm_tile_affine_coopmat8_exp_bf16_as_f16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_f16.h"
#include "gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_f16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_f16.h"
#include "gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_f16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_f16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_f16.h"
#ifdef MLX_OMARCHY_BF16_DIRECT
#include "matmul_direct_bf16_nn.h"
#include "matmul_direct_bf16_nt.h"
#include "matmul_direct_bf16_tn.h"
#include "matmul_direct_bf16_tt.h"
#include "matmul_direct_bf16_tn_ws8.h"
#include "matmul_direct_bf16_nt_k4s8.h"
#include "matmul_direct_bf16_nn_k6s8.h"
#include "qmm_direct_q4_bf16.h"
#include "matmul_direct_bf16_c16_nn.h"
#include "matmul_direct_bf16_c16_nt.h"
#include "matmul_direct_bf16_c16_tn.h"
#include "matmul_direct_bf16_c16_tt.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_tail.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_tail.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs_tail.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_plainkv.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail_plainkv.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_plainkv.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail_plainkv.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_steel.h"
#include "sdpa_prefill_flash_causal_coopmat_bf16_steel_hd256.h"
#include "sdpa_prefill_flash_mask_coopmat_bf16_steel_hd256.h"
#include "sdpa_prefill_flash_causal_coopmat16_bf16.h"
#include "sdpa_prefill_flash_causal_coopmat16_bf16_hd256.h"
#include "sdpa_prefill_flash_causal_coopmat16_nax_bf16.h"
#include "sdpa_prefill_flash_causal_coopmat16_nax_hd256_bf16.h"
#include "qmm_intel_bf16.h"
#include "qmm_intel_bf16_m32.h"
#include "qmm_intel_bf16_t128.h"
#include "qmm_intel_bf16_t256.h"
#include "matmul_bf16_coopmat_xe16_t128.h"
#include "matmul_bf16_coopmat_xe16_t256.h"
#include "qmm_intel_bf16_s16.h"
#include "qmm_intel_q2_bf16.h"
#include "qmm_intel_q3_bf16.h"
#include "qmm_intel_q6_bf16.h"
#include "qmm_intel_q8_bf16.h"
#include "qmm_intel_f16.h"
#include "qmm_intel_f16_m32.h"
#include "matmul_bf16_coopmat_xe16.h"
#include "qmm_coopmat16_xe.h"
#include "qmm_coopmat16_bf16.h"
#include "gather_qmm_tile_fp_coopmat16_bf16.h"
#include "gather_qmm_tile_fp_coopmat8_bf16.h"
#include "gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_bf16.h"
#include "gather_qmm_tile_nvfp4_coopmat16_v2_m64k32_bf16.h"
#include "gather_qmm_tile_nvfp4_coopmat16_v2_m64k64_bf16.h"
#include "gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_bf16.h"
#include "gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_bf16.h"
#include "gather_qmm_tile_affine_coopmat16_bf16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_bf16.h"
#include "gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_bf16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_bf16.h"
#include "gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_bf16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_bf16.h"
#include "gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_bf16.h"
#include "gather_qmm_tile_affine_coopmat8_bf16.h"
#include "gather_qmm_tile_affine_coopmat8_exp_bf16.h"
#include "qmm_prefill_fp_coopmat16_nax_bf16.h"
#include "qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_bf16.h"
#include "gather_mm_tile_coopmat16_bf16.h"
#include "gated_delta_prefill_coopmat16_nax_bf16.h"
#include "qmm_prefill_coopmat16_nax_bf16.h"
#include "qmm_prefill_coopmat16_nax_m16_bf16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m64k32_bf16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k64_bf16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_pipe_bf16.h"
#include "qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_bf16.h"
#include "qmm_prefill_q8_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_q2_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_q3_coopmat16_nax_v2_m128k32_bf16.h"
#include "qmm_prefill_q6_coopmat16_nax_v2_m128k32_bf16.h"
#include "inkling_rel_attention_prefill_coopmat16_bf16.h"
#include "inkling_rel_attention_prefill_coopmat8_bf16.h"
#include "sdpa_prefill_flash_coopmat16_nax_bf16_hd64.h"
#include "sdpa_prefill_flash_bidir_coopmat16_nax_bf16_hd128.h"
#include "matmul_coopmat16_nax_bf16.h"
#endif

namespace mlx::core::omarchy {

// its pipeline keeps the device default. A kernel in this table reached
// on a device reporting subgroup_size != 32 is only legal under a
// requiredSubgroupSize = 32 pin, and only when the hardware report
// admitted that pin for the workgroup's lane count
// (caps.subgroup_size_32_admitted_max_wg); create_pipeline fails closed
// otherwise rather than silently running at the wrong subgroup width.
uint32_t kernel_subgroup32_workgroup(ComputeKernel kernel) {
  switch (kernel) {
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu:
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM:
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead:
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead:
      return 256u;

    // 32-lane workgroups: a single subgroup per workgroup.
    case ComputeKernel::MatmulVecBF16:
    case ComputeKernel::MatmulVecMultiBF16:
    case ComputeKernel::SdpaDecodeNativeTwoPassP1F16:
    case ComputeKernel::SdpaDecodeNativeTwoPassP1F16Hd128:
    case ComputeKernel::InklingMoeRouterTopKSg32F32:
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16:
    case ComputeKernel::GatedDeltaPrefillCoopmat16NaxBF16:
    case ComputeKernel::SdpaFlashCoopmat16NaxBF16Hd64:
    case ComputeKernel::SdpaFlashBidirCoopmat16NaxBF16Hd128:
    case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd64:
    case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd128:
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16Hd256:
    case ComputeKernel::InklingQkvrNormSg32BF16:
    case ComputeKernel::InklingQkvrNormSg32KvConvBF16:
    case ComputeKernel::InklingRelLogitsMask2DNormBF16:
    case ComputeKernel::MoeRegTopkRenormBF16:
    case ComputeKernel::MoeRegTopkRenormF16:
    case ComputeKernel::GatedDeltaProductWyScanBF16:
    case ComputeKernel::GatedDeltaProductWyScanK64BF16:
    case ComputeKernel::GatedDeltaProductWyOutBF16:
    case ComputeKernel::GatedDeltaProductWyOutK64BF16:
      return 32u;

    // 64-lane workgroup (qmm_coopmat16_bf16.comp, router vec4 sg32).
    case ComputeKernel::QmmPrefillCoopmat16BF16:
    // 8x16x32 SINT8 cooperative-matrix route: 64-lane workgroup (two
    // 32-lane subgroups, one 8x16 output tile each).
    case ComputeKernel::Int8MatmulCoopI8Op:
    // CMAT16 32-row STEP_K twins (qmm_coopmat.comp -DCMAT16,
    // TILE_ROWS=32): same 64-lane workgroup, wider K staging step.
    case ComputeKernel::QmmPrefillCoopmat16BF16K32:
    case ComputeKernel::QmmPrefillCoopmat16BF16K64:
    case ComputeKernel::InklingMoeRouterScoresVec4Sg32F32:
    case ComputeKernel::InklingMoeRouterFusedVec4Sg32F32:
    case ComputeKernel::InklingMoeRouterScoresBatch4Vec4Sg32F32:
    case ComputeKernel::InklingMoeRouterFusedBatch4Vec4Sg32F32:
    case ComputeKernel::InklingMoeRouterScoresBatch8Vec4Sg32F32:
    case ComputeKernel::QmmPrefillCoopmat16NaxM16BF16:
      return 64u;

    // int8_matmul_coop_i8_v2.comp: 64 lanes, two 32-lane subgroups,
    // same 16x16 tile geometry as v1.
    case ComputeKernel::Int8MatmulCoopI8V2Op:
      return 64u;

    // int8_matmul_gemv_i8.comp: 256-lane workgroup, one lane per output
    // column.
    case ComputeKernel::Int8MatmulGemvI8Op:
    case ComputeKernel::Int8MatmulGemvBatch1Op:
    case ComputeKernel::Int8MatmulGemvBatch2Op:
    case ComputeKernel::Int8MatmulGemvBatch3Op:
    case ComputeKernel::Int8MatmulGemvBatch4Op:
    case ComputeKernel::Int8MatmulGemvBatch5Op:
    case ComputeKernel::Int8MatmulGemvBatch6Op:
    case ComputeKernel::Int8MatmulGemvBatch7Op:
    case ComputeKernel::Int8MatmulGemvBatch8Op:
    case ComputeKernel::GatherInt8MatmulGemvOp:
    case ComputeKernel::QuantizeInt8ActSgF32Op:
    case ComputeKernel::QuantizeInt8ActSgF16Op:
    case ComputeKernel::QuantizeInt8ActSgBF16Op:
    // exl3_gemv_mr.comp: 256-lane workgroup (8x32-lane warps); the
    // row-quad xor-reduce and s_p staging both assume subgroupSize 32.
    case ComputeKernel::Exl3GemvMrF32:
    case ComputeKernel::Exl3GemvMrKslabF32:
    // exl3_gemv_mr_ksplit{,_reduce}.comp: same 256-lane (8x32) workgroup.
    case ComputeKernel::Exl3GemvMrKsplitF32:
    case ComputeKernel::Exl3GemvMrKsplitReduceF32:
      return 256u;

    // 128-lane workgroups (SLOTS_PER_GROUP=4 or ROPE_NORM_THREADS=128).
    case ComputeKernel::QmmVecQ4WordSubgroupF16:
    case ComputeKernel::QmmVecQ4WordSubgroupF16R2S4W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16G128:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2Fast:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16B1HcInjectEpi:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1HcInjectEpi:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4W1BF16:
    case ComputeKernel::QmmVecQ4Batch2W2S4BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch2R4S4BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch3R4S4BF16:
    case ComputeKernel::QmmVecQ4Batch3W2S4BF16:
    case ComputeKernel::QmmVecQ4Batch4W2S4BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8W1BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupRows8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16:
    case ComputeKernel::QmmVecWordSubgroupF16Q4G32:
    case ComputeKernel::QmmVecWordSubgroupBF16Q4G32:
    case ComputeKernel::QmmVecWordSubgroupF16Q8G32:
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G32:
    case ComputeKernel::QmmVecWordSubgroupF16Q8G64:
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G64:
    case ComputeKernel::QmmVecQ4MultiSubgroupF16:
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S4W2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S4W2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S4W2Fast3w:
    case ComputeKernel::QmmVecQ4MultiOutgateBF16:
    case ComputeKernel::QmmVecQ4SwigluBF16R1S4W2:
    case ComputeKernel::QmmVecQ4SwigluBF16R1S4W2Fast:
    case ComputeKernel::QmmVecQ4MultiToken4SubgroupBF16:
    case ComputeKernel::GatedDeltaProductWyPrepBF16:
    case ComputeKernel::GatedDeltaProductWyPrepK64BF16:
    case ComputeKernel::QmmVecQ4MultiToken8SubgroupBF16:
    case ComputeKernel::QmmVecQ4MultiToken16SubgroupBF16:
    case ComputeKernel::QmmVecQ4MultiToken4ResNormSubgroupBF16:
    case ComputeKernel::QmmVecQ4MultiToken4RopeEpiSubgroupBF16:
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R2:
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R3:
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R4:
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R5:
    case ComputeKernel::BonsaiQmvWideSubgroupF16R2:
    case ComputeKernel::BonsaiQmvWideSubgroupF16R3:
    case ComputeKernel::BonsaiQmvWideSubgroupF16R4:
    case ComputeKernel::BonsaiQmvWideSubgroupF16R5:
    case ComputeKernel::FastRopeNormAppleBF16W128:
    // Decode-split SDPA phase kernels (sdpa_decode_split_p*.comp): a
    // 128-lane workgroup whose merge math hardcodes four subgroups
    // (s_part[sg], s_part[sg + 4u], i < 4 reduction loops). DEC-45 does
    // not open their == 32 gates; the table entry keeps the kernel ->
    // width map complete so a future widening needs no plumbing here.
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd128Qrope:
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd128Qrope:
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd128Qrope:
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd128Qrope:
    case ComputeKernel::SdpaDecodeSplitP1R3BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R5BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R6BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R7BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VR1BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VR2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VR8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope:
    case ComputeKernel::SdpaDecodeSplitP1MR4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1SegR4BF16Hd128:
    case ComputeKernel::SdpaDecodeSharedPrefix:
    case ComputeKernel::SdpaDecodePrivateTailHd64R4:
    case ComputeKernel::SdpaDecodePrivateTailHd128R3:
    case ComputeKernel::SdpaDecodePrivateTailHd128R4:
    case ComputeKernel::SdpaDecodeSharedMergeHd64:
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R8By4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R8By2BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R8By1BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256Qrope:
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256QropeApple:
    case ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP2BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R1F16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R2F16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R4F16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R8F16Hd128:
    case ComputeKernel::SdpaDecodeSplitP2F16Hd128:
    case ComputeKernel::SdpaDecodeSplitP1R1F16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R2F16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R4F16Hd256:
    case ComputeKernel::SdpaDecodeSplitP1R8F16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2F16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd128:
    case ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2OutgateBk32BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitP2OutgateBk64BF16Hd256:
    // MoE word-per-lane gather kernels (gather_qmm_word.comp,
    // gather_qmm_fp_word.comp): 32-lane subgroups, 128-lane workgroup.
    case ComputeKernel::GatherQmmWordBF16:
    case ComputeKernel::GatherQmmWordF16:
    case ComputeKernel::GatherQmmWord2BF16:
    case ComputeKernel::GatherQmmWord2F16:
    case ComputeKernel::GatherQmmWordQ3BF16:
    case ComputeKernel::GatherQmmWordQ3F16:
    case ComputeKernel::GatherQmmWordQ3FastBF16:
    case ComputeKernel::GatherQmmWordQ3FastF16:
    case ComputeKernel::GatherQmmWordQ5BF16:
    case ComputeKernel::GatherQmmWordQ5F16:
    case ComputeKernel::GatherQmmWordQ6BF16:
    case ComputeKernel::GatherQmmWordQ6F16:
    case ComputeKernel::GatherQmmFpWordF32:
    case ComputeKernel::GatherQmmFpWordF16:
    case ComputeKernel::GatherQmmFpWordBF16:
    case ComputeKernel::GatherQmmFp4WordBF16:
    case ComputeKernel::GatherQmmFp4Word2BF16:
    case ComputeKernel::GatherQmmTileFpCoopmat16BF16:
    case ComputeKernel::GatherQmmTileFpCoopmat8BF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat16BF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8BF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8F16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8BF16AsF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16AsF16:
    case ComputeKernel::GatherQmmTileFpCoopmat16F16:
    case ComputeKernel::GatherQmmTileAffineCoopmat16F16:
    case ComputeKernel::QmmPrefillFpCoopmat16NaxBF16:
    case ComputeKernel::QmmPrefillFpCoopmat16NaxF16:
    case ComputeKernel::GatherMmTileCoopmat16BF16:
    case ComputeKernel::QmmPrefillCoopmat16NaxBF16:
    case ComputeKernel::InklingRelAttentionPrefillCoopmat16BF16:
    case ComputeKernel::InklingRelAttentionPrefillCoopmat8BF16:
    case ComputeKernel::GatherMmTileCoopmat16F16:
    case ComputeKernel::MatmulBF16Coopmat16Nax:
    // Per-token recurrent GDN prefill scan
    // (gated_delta_prefill_recur32.comp): one 128-lane workgroup per
    // four (hv, dv) rows.
    case ComputeKernel::GatedDeltaPrefillRecur32BF16:
    case ComputeKernel::GatedDeltaPrefillRecur32MaskedBF16:
    case ComputeKernel::GatedDeltaPrefillRecur32Vec4BF16:
    // 8-lane specialization (gated_delta_prefill_recur8.comp): same
    // 128-thread workgroup, sixteen rows (four per 32-lane subgroup).
    case ComputeKernel::GatedDeltaPrefillRecur8BF16:
    case ComputeKernel::GatedDeltaPrefillRecur8R2BF16:
    // Shared-staged twin (gated_delta_prefill_recur8_staged.comp): same
    // 128-thread workgroup and sixteen rows.
    case ComputeKernel::GatedDeltaPrefillRecur8StagedBF16:
    // Dense 16x16x16 coopmat direct matmul (matmul_coopmat_direct.comp
    // -DCMAT16): a 128-lane workgroup of four 32-lane subgroups; the
    // shader already documents the requiredSubgroupSize pin.
    case ComputeKernel::MatmulDirectF16C16Nn:
    case ComputeKernel::MatmulDirectF16C16Nt:
    case ComputeKernel::MatmulDirectF16C16Tn:
    case ComputeKernel::MatmulDirectF16C16Tt:
    case ComputeKernel::MatmulF16Coopmat16Nax:
    case ComputeKernel::QmmPrefillCoopmat16NaxF16:
    case ComputeKernel::MatmulDirectBF16C16Nn:
    case ComputeKernel::MatmulDirectBF16C16Nt:
    case ComputeKernel::MatmulDirectBF16C16Tn:
    case ComputeKernel::MatmulDirectBF16C16Tt:
    // 128-lane Apple RMSNorm variant (NORM_WG=128): four 32-lane
    // subgroups, same reduction tree as the 256-lane build.
    case ComputeKernel::FastRmsNormAppleBF16WG128:
    case ComputeKernel::InklingL2ClipSg32BF16:
    case ComputeKernel::InklingMoeRouterScoresSg32F32:
    case ComputeKernel::InklingMoeRouterScoresBatchSg32F32:
    case ComputeKernel::Int8MatmulF32CoopDirectOp:
    case ComputeKernel::GatherInt8MatmulF32CoopOp:
    case ComputeKernel::Int8MatmulS8Coop16Op:
    case ComputeKernel::GatherInt8MatmulS8Coop16Op:
    case ComputeKernel::MatmulSplitKVec4F32:
    case ComputeKernel::FastRmsNormF32Sg128:
    case ComputeKernel::FastRmsNormBF16Sg:
    case ComputeKernel::SdpaDecodeSplitMsP1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP1R3BF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsOutgateBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsSelfNormBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsShufflePBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsOutgateShufflePBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsSelfNormShufflePBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsRowsBF16Hd128:
    case ComputeKernel::SdpaDecodeSingleMsRowsShufflePBF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R3BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R3BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R8BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R1BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R2BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R4BF16Hd128:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R8BF16Hd128:
    case ComputeKernel::SdpaDecodeSplitMsP2BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ4P1R8BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvQ8P1R8BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R1BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R2BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R4BF16Hd256:
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R8BF16Hd256:
    case ComputeKernel::GatherQmmExpertGroup4:
    // 128-lane workgroups (four 32-lane subgroups, four experts/cols per WG).
    case ComputeKernel::Qwen4RouterScoresF32:
    case ComputeKernel::Qwen4RouterFusedTopkRenormBF16:
    case ComputeKernel::GatherQmmQ4W2R2S4MoeEpiBF16:
    // Multi-WG barrier-free coalesced GDN decode (4 subgroups x 32 lanes).
    case ComputeKernel::GatedDeltaDecodeBF16Sg32:
    // 128-lane workgroups (four 32-lane subgroups, four rows per WG).
    case ComputeKernel::FastSoftmaxF32Sg:
    case ComputeKernel::FastSoftmaxF16Sg:
    // CMAT16 64-row SG4 twins (-DCMAT16 -DSG4): four 32-lane subgroups.
    case ComputeKernel::QmmPrefillCoopmat16BF16M64:
    case ComputeKernel::QmmPrefillCoopmat16BF16M64K32:
    case ComputeKernel::QmmPrefillCoopmat16BF16M64K64:
    case ComputeKernel::FastSoftmaxBF16Sg:
    case ComputeKernel::FastLayerNormF32Sg:
    case ComputeKernel::FastLayerNormF16Sg:
    case ComputeKernel::FastLayerNormBF16Sg:
    case ComputeKernel::FastRmsNormF16Sg:
    case ComputeKernel::FastRmsNormF32Sg:
    case ComputeKernel::FastAddRmsNormF32Sg:
    case ComputeKernel::FastAddRmsNormF16Sg:
    case ComputeKernel::FastAddRmsNormBF16Sg:
    // fast_add_layer_norm_f32_sg.comp: 128 threads = four 32-lane
    // subgroups, four rows per workgroup; the row select, the 32-lane
    // shuffle reduce and the lane + 32*k element map all assume 32.
    case ComputeKernel::FastAddLayerNormF32Sg:
    // int8_matmul_f32coop.comp: 128 threads = four 32-lane subgroups,
    // each owning a 32x32 quarter of the 64x64 tile.
    case ComputeKernel::Int8MatmulF32CoopOp:
    // logsumexp_lanes.comp wide passes: 128 threads = four 32-lane
    // subgroups; the lane map and the segment shuffles assume 32.
    case ComputeKernel::LogSumExpLanesMaxF32:
    case ComputeKernel::LogSumExpLanesMaxF16:
    case ComputeKernel::LogSumExpLanesMaxBF16:
    case ComputeKernel::LogSumExpLanesSumF32:
    case ComputeKernel::LogSumExpLanesSumF16:
    case ComputeKernel::LogSumExpLanesSumBF16:
      return 128u;

    // 256-lane workgroups (SLOTS_PER_GROUP=8, the APPLE_REDUCTION and
    // fast_rope_norm 256-thread trees, qmm_vec6.comp).
    case ComputeKernel::QmmVecSubgroupF32:
    case ComputeKernel::QmmVecSubgroupF16:
    case ComputeKernel::QmmVecSubgroupBF16:
    case ComputeKernel::QmmVecQ4WordSubgroupF32:
    case ComputeKernel::QmmVecSubgroupFpF32:
    case ComputeKernel::QmmVecSubgroupFpF16:
    case ComputeKernel::QmmVecSubgroupFpBF16:
    case ComputeKernel::QmmVecFp4WordSubgroupF32:
    case ComputeKernel::QmmVecFp4WordSubgroupF16:
    case ComputeKernel::QmmVecFp4WordSubgroupBF16:
    case ComputeKernel::QmmVecMxfp4Batch2BF16:
    case ComputeKernel::QmmVecMxfp4Batch3BF16:
    case ComputeKernel::QmmVecMxfp4Batch4BF16:
    case ComputeKernel::QmmVecMxfp4Batch5BF16:
    case ComputeKernel::QmmVecMxfp4Batch6BF16:
    case ComputeKernel::QmmVecMxfp4Batch7BF16:
    case ComputeKernel::QmmVecMxfp4Batch8BF16:
    case ComputeKernel::QmmVecMxfp4Batch2F16:
    case ComputeKernel::QmmVecMxfp4Batch3F16:
    case ComputeKernel::QmmVecMxfp4Batch4F16:
    case ComputeKernel::QmmVecMxfp4Batch5F16:
    case ComputeKernel::QmmVecMxfp4Batch6F16:
    case ComputeKernel::QmmVecMxfp4Batch7F16:
    case ComputeKernel::QmmVecMxfp4Batch8F16:
    case ComputeKernel::QmmVecMxfp8Batch1BF16:
    case ComputeKernel::QmmVecMxfp8Batch2BF16:
    case ComputeKernel::QmmVecMxfp8Batch3BF16:
    case ComputeKernel::QmmVecMxfp8Batch4BF16:
    case ComputeKernel::QmmVecMxfp8Batch5BF16:
    case ComputeKernel::QmmVecMxfp8Batch6BF16:
    case ComputeKernel::QmmVecMxfp8Batch7BF16:
    case ComputeKernel::QmmVecMxfp8Batch8BF16:
    case ComputeKernel::QmmVecMxfp8Batch1F16:
    case ComputeKernel::QmmVecMxfp8Batch2F16:
    case ComputeKernel::QmmVecMxfp8Batch3F16:
    case ComputeKernel::QmmVecMxfp8Batch4F16:
    case ComputeKernel::QmmVecMxfp8Batch5F16:
    case ComputeKernel::QmmVecMxfp8Batch6F16:
    case ComputeKernel::QmmVecMxfp8Batch7F16:
    case ComputeKernel::QmmVecMxfp8Batch8F16:
    case ComputeKernel::QmmVecNvfp4Batch1BF16:
    case ComputeKernel::QmmVecNvfp4Batch2BF16:
    case ComputeKernel::QmmVecNvfp4Batch3BF16:
    case ComputeKernel::QmmVecNvfp4Batch4BF16:
    case ComputeKernel::QmmVecNvfp4Batch5BF16:
    case ComputeKernel::QmmVecNvfp4Batch6BF16:
    case ComputeKernel::QmmVecNvfp4Batch7BF16:
    case ComputeKernel::QmmVecNvfp4Batch8BF16:
    case ComputeKernel::QmmVecNvfp4Batch1F16:
    case ComputeKernel::QmmVecNvfp4Batch2F16:
    case ComputeKernel::QmmVecNvfp4Batch3F16:
    case ComputeKernel::QmmVecNvfp4Batch4F16:
    case ComputeKernel::QmmVecNvfp4Batch5F16:
    case ComputeKernel::QmmVecNvfp4Batch6F16:
    case ComputeKernel::QmmVecNvfp4Batch7F16:
    case ComputeKernel::QmmVecNvfp4Batch8F16:
    case ComputeKernel::QmmVecQ2WordSubgroupF32:
    case ComputeKernel::QmmVecQ2WordSubgroupF32ConstF16:
    case ComputeKernel::QmmVecQ2WordSubgroupF32ConstBF16:
    case ComputeKernel::QmmVecQ2WordSubgroupF16:
    case ComputeKernel::QmmVecQ2WordSubgroupBF16:
    case ComputeKernel::QmmVecQ3WordSubgroupF32:
    case ComputeKernel::QmmVecQ3WordSubgroupF16:
    case ComputeKernel::QmmVecQ3WordSubgroupBF16:
    case ComputeKernel::QmmVecQ4MultiSubgroupF32:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2Fast:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2FastP2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2Fast:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2FastB1:
    case ComputeKernel::QmmVecWordSubgroupF16Q8G128:
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G128:
    case ComputeKernel::QmmVecQ8G64Batch2BF16:
    case ComputeKernel::QmmVecQ8G64Batch3BF16:
    case ComputeKernel::QmmVecQ8G64Batch4BF16:
    case ComputeKernel::QmmVecQ8G64Batch5BF16:
    case ComputeKernel::QmmVecQ8G64Batch6BF16:
    case ComputeKernel::QmmVecQ8G64Batch7BF16:
    case ComputeKernel::QmmVecQ8G64Batch8BF16:
    case ComputeKernel::QmmVecQ8G32Batch2BF16:
    case ComputeKernel::QmmVecQ8G32Batch3BF16:
    case ComputeKernel::QmmVecQ8G32Batch4BF16:
    case ComputeKernel::QmmVecQ8G32Batch5BF16:
    case ComputeKernel::QmmVecQ8G32Batch6BF16:
    case ComputeKernel::QmmVecQ8G32Batch7BF16:
    case ComputeKernel::QmmVecQ8G32Batch8BF16:
    case ComputeKernel::QmmVecQ8G128Batch2BF16:
    case ComputeKernel::QmmVecQ8G128Batch3BF16:
    case ComputeKernel::QmmVecQ8G128Batch4BF16:
    case ComputeKernel::QmmVecQ8G128Batch5BF16:
    case ComputeKernel::QmmVecQ8G128Batch6BF16:
    case ComputeKernel::QmmVecQ8G128Batch7BF16:
    case ComputeKernel::QmmVecQ8G128Batch8BF16:
    case ComputeKernel::QmmVecQ8G32Batch2F16:
    case ComputeKernel::QmmVecQ8G32Batch3F16:
    case ComputeKernel::QmmVecQ8G32Batch4F16:
    case ComputeKernel::QmmVecQ8G32Batch5F16:
    case ComputeKernel::QmmVecQ8G32Batch6F16:
    case ComputeKernel::QmmVecQ8G32Batch7F16:
    case ComputeKernel::QmmVecQ8G32Batch8F16:
    case ComputeKernel::QmmVecQ8G64Batch2F16:
    case ComputeKernel::QmmVecQ8G64Batch3F16:
    case ComputeKernel::QmmVecQ8G64Batch4F16:
    case ComputeKernel::QmmVecQ8G64Batch5F16:
    case ComputeKernel::QmmVecQ8G64Batch6F16:
    case ComputeKernel::QmmVecQ8G64Batch7F16:
    case ComputeKernel::QmmVecQ8G64Batch8F16:
    case ComputeKernel::QmmVecQ8G128Batch2F16:
    case ComputeKernel::QmmVecQ8G128Batch3F16:
    case ComputeKernel::QmmVecQ8G128Batch4F16:
    case ComputeKernel::QmmVecQ8G128Batch5F16:
    case ComputeKernel::QmmVecQ8G128Batch6F16:
    case ComputeKernel::QmmVecQ8G128Batch7F16:
    case ComputeKernel::QmmVecQ8G128Batch8F16:
    case ComputeKernel::QmmVecQ4G32Batch2BF16:
    case ComputeKernel::QmmVecQ4G32Batch3BF16:
    case ComputeKernel::QmmVecQ4G32Batch4BF16:
    case ComputeKernel::QmmVecQ4G32Batch5BF16:
    case ComputeKernel::QmmVecQ4G32Batch6BF16:
    case ComputeKernel::QmmVecQ4G32Batch7BF16:
    case ComputeKernel::QmmVecQ4G32Batch8BF16:
    case ComputeKernel::QmmVecQ4G128Batch2BF16:
    case ComputeKernel::QmmVecQ4G128Batch3BF16:
    case ComputeKernel::QmmVecQ4G128Batch4BF16:
    case ComputeKernel::QmmVecQ4G128Batch5BF16:
    case ComputeKernel::QmmVecQ4G128Batch6BF16:
    case ComputeKernel::QmmVecQ4G128Batch7BF16:
    case ComputeKernel::QmmVecQ4G128Batch8BF16:
    case ComputeKernel::QmmVecQ4G64Batch2F16:
    case ComputeKernel::QmmVecQ4G64Batch3F16:
    case ComputeKernel::QmmVecQ4G64Batch4F16:
    case ComputeKernel::QmmVecQ4G64Batch5F16:
    case ComputeKernel::QmmVecQ4G64Batch6F16:
    case ComputeKernel::QmmVecQ4G64Batch7F16:
    case ComputeKernel::QmmVecQ4G64Batch8F16:
    case ComputeKernel::QmmVecQ2Batch2BF16:
    case ComputeKernel::QmmVecQ2Batch3BF16:
    case ComputeKernel::QmmVecQ2Batch4BF16:
    case ComputeKernel::QmmVecQ2Batch5BF16:
    case ComputeKernel::QmmVecQ2Batch6BF16:
    case ComputeKernel::QmmVecQ2Batch7BF16:
    case ComputeKernel::QmmVecQ2Batch8BF16:
    case ComputeKernel::QmmVecQ3Batch2BF16:
    case ComputeKernel::QmmVecQ3Batch3BF16:
    case ComputeKernel::QmmVecQ3Batch4BF16:
    case ComputeKernel::QmmVecQ3Batch5BF16:
    case ComputeKernel::QmmVecQ3Batch6BF16:
    case ComputeKernel::QmmVecQ3Batch7BF16:
    case ComputeKernel::QmmVecQ3Batch8BF16:
    case ComputeKernel::QmmVecQ4G32Batch2F16:
    case ComputeKernel::QmmVecQ4G32Batch3F16:
    case ComputeKernel::QmmVecQ4G32Batch4F16:
    case ComputeKernel::QmmVecQ4G32Batch5F16:
    case ComputeKernel::QmmVecQ4G32Batch6F16:
    case ComputeKernel::QmmVecQ4G32Batch7F16:
    case ComputeKernel::QmmVecQ4G32Batch8F16:
    case ComputeKernel::QmmVecQ4G128Batch1F16:
    case ComputeKernel::QmmVecQ4G128Batch2F16:
    case ComputeKernel::QmmVecQ4G128Batch3F16:
    case ComputeKernel::QmmVecQ4G128Batch4F16:
    case ComputeKernel::QmmVecQ4G128Batch5F16:
    case ComputeKernel::QmmVecQ4G128Batch6F16:
    case ComputeKernel::QmmVecQ4G128Batch7F16:
    case ComputeKernel::QmmVecQ4G128Batch8F16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1BF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F16XsBF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8XsBF16:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4W1F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8W1F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F32:
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1F32:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member0:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member1:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member3:
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S8W2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast3w:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R1S8W2Fast3w:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Upfront:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast3M:
    case ComputeKernel::QmmVecQ4SwigluBF16R2S8W2:
    case ComputeKernel::QmmVecQ4SwigluBF16R2S8W2Fast:
    case ComputeKernel::QmmVecQ4SwigluBF16R1S8W2:
    case ComputeKernel::QmmVecQ4SwigluBF16R1S8W2Fast:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2Vec:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFast:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFastP2:
    case ComputeKernel::QmmVecQ4ResNormF16R2S8:
    case ComputeKernel::QmmVecQ4OutgateResNormBF16:
    case ComputeKernel::QmmVecQ4OutgateResNormBF16R2S8W2:
    case ComputeKernel::QmmVec6C4R1F16:
    case ComputeKernel::QmmVec6C4R1BF16:
    case ComputeKernel::QmmVec6C1R8F16:
    case ComputeKernel::QmmVec6C1R8BF16:
    case ComputeKernel::BonsaiQ1QmvSubgroupF32:
    case ComputeKernel::BonsaiQ1QmvSubgroupF16:
    case ComputeKernel::BonsaiQ1QmvSubgroupBF16:
    case ComputeKernel::FastRopeNormAppleBF16:
    case ComputeKernel::SdpaDecodeNativeRopeOutgateBF16Hd256:
    case ComputeKernel::FastRopeNormPairAppleBF16:
    case ComputeKernel::FastRopeNormPairSg128BF16:
    case ComputeKernel::FastRopeNormSg128BF16:
    case ComputeKernel::FastRmsNormAppleBF16:
    case ComputeKernel::FastAddRmsNormAppleBF16:
    case ComputeKernel::FastAddRmsNormBF16Vec4:
    case ComputeKernel::FastRmsNormBF16Vec4:
    case ComputeKernel::FastNormGatedAppleBF16:
    case ComputeKernel::FastNormGatedOnlyAppleBF16:
    case ComputeKernel::FastNormGatedSg128BF16:
    case ComputeKernel::FastNormGatedOnlySg128BF16:
    case ComputeKernel::GdnConvDecodeAppleBF16:
    case ComputeKernel::QmmVecGreedyBF16:
    // Decode-native SDPA bf16/composition-exact arms
    // (sdpa_decode_native.comp BF16_IO builds, 256-lane workgroups).
    // MoE subgroup gather kernels (gather_qmm_sub.comp): the cross-slot
    // merge indexes subgroup_totals[r * 8 + gl_SubgroupID], a hardcoded
    // eight subgroups in the 256-lane workgroup.
    case ComputeKernel::GatherQmmSubF32:
    case ComputeKernel::GatherQmmSubF16:
    case ComputeKernel::GatherQmmSubBF16:
    case ComputeKernel::ArgSortRadixU32:
    case ComputeKernel::ArgSortRadixI32:
    case ComputeKernel::ArgSortRadixF32:
    case ComputeKernel::ArgSortRadixF16:
    case ComputeKernel::ArgSortRadixBF16:
    case ComputeKernel::ArgSortRadixWideF32:
    case ComputeKernel::ArgSortRadixWideF16:
    case ComputeKernel::ArgSortRadixWideBF16:
    case ComputeKernel::ArgSortRadixWideI32:
    case ComputeKernel::ArgSortRadixWideU32:
    case ComputeKernel::SortRadixI32:
    case ComputeKernel::SortRadixU32:
    case ComputeKernel::SortRadixF32:
    case ComputeKernel::SortRadixF16:
    case ComputeKernel::SortRadixBF16:
    case ComputeKernel::SortRadixWideI32:
    case ComputeKernel::SortRadixWideU32:
    case ComputeKernel::SortRadixWideF32:
    case ComputeKernel::SortRadixWideF16:
    case ComputeKernel::SortRadixWideBF16:
    case ComputeKernel::GatherQmmNbSubF32:
    case ComputeKernel::GatherQmmNbSubF16:
    case ComputeKernel::GatherQmmNbSubBF16:
    case ComputeKernel::GatherQmmSubDirectF16:
    case ComputeKernel::GatherQmmSubDirectBF16:
    case ComputeKernel::GatherQmmSubDirectR4F16:
    case ComputeKernel::GatherQmmSubDirectR4BF16:
    case ComputeKernel::GatherQmmSubDirectR8F16:
    case ComputeKernel::GatherQmmSubDirectR8BF16:
    case ComputeKernel::GatherQmmSubDirectR8Q3F16:
    case ComputeKernel::GatherQmmNbSubFpF32:
    case ComputeKernel::GatherQmmNbSubFpF16:
    case ComputeKernel::GatherQmmNbSubFpBF16:
    case ComputeKernel::GatherQmmNbSubFpHgsF32:
    case ComputeKernel::GatherQmmNbSubFpHgsF16:
    case ComputeKernel::GatherQmmNbSubFpHgsBF16:
    // Fused gather+dequant+norm (gather_dequant_norm.comp): 32-lane
    // subgroupAdd plus an eight-subgroup combine, 256-lane workgroup.
    case ComputeKernel::GatherDequantNormBF16:
    case ComputeKernel::InklingMoeRouterSg32F32:
    case ComputeKernel::MoeSoftmaxTopkRenormBF16:
    case ComputeKernel::InklingMessageGatePostSg32F32:
    case ComputeKernel::InklingMessageGatePostBatchSg32F32:
    case ComputeKernel::QmmVecQ4Top1S8BF16:
    case ComputeKernel::InklingMessageGatePreDownBatchSg32BF16:
    case ComputeKernel::InklingPostAttnConvNormSg32BF16:
    case ComputeKernel::InklingPostMlpConvResSg32BF16:
    case ComputeKernel::InklingPostAttnConvNormSplitSg32BF16:
    case ComputeKernel::InklingPostMlpConvResSplitSg32BF16:
    case ComputeKernel::InklingPostAttnConvNormSplitApplySg32BF16:
    case ComputeKernel::InklingPostAttnConvNormSplitSumSqSg32BF16:
    case ComputeKernel::InklingPostMlpConvResSplitApplySg32BF16:
    case ComputeKernel::InklingPostMlpConvResSplitCombineSg32BF16:
    case ComputeKernel::InklingPostMlpConvResSplitApplyCombineSg32BF16:
    case ComputeKernel::DepthAttentionNormSg32BF16:
    case ComputeKernel::DepthAttentionSg32F32:
    case ComputeKernel::DepthAttentionVec4Sg32F32:
    case ComputeKernel::DepthAttentionNormVec4Sg32BF16:
    case ComputeKernel::DepthAttentionVec4ApplyFoldSg32F32:
    case ComputeKernel::DepthAttentionNormVec4ApplyFoldSg32BF16:
    case ComputeKernel::DepthAttentionVec4ApplyFoldRecomputeSg32F32:
    case ComputeKernel::DepthAttentionNormVec4ApplyFoldRecomputeSg32BF16:
    case ComputeKernel::InklingRmsNormCastVec4Sg32BF16:
    case ComputeKernel::InklingMessageGatePreDownVec4Sg32BF16:
    case ComputeKernel::InklingMessageGatePreDownBatch4Vec4Sg32BF16:
    case ComputeKernel::InklingMessageGatePreDownR2Vec4Sg32BF16:
    case ComputeKernel::InklingMessageGatePreDownBatch4R2Vec4Sg32BF16:
    case ComputeKernel::InklingMessageGatePostR64Vec2Sg32F32:
    case ComputeKernel::InklingMessageGatePostBatch4R64Vec2Sg32F32:
    case ComputeKernel::InklingMessageGatePostNormR64Vec2Sg32BF16:
    case ComputeKernel::InklingMessageGatePostNormBatch4R64Vec2Sg32BF16:
    case ComputeKernel::InklingMessageGatePreDownX3Sg32BF16:
    case ComputeKernel::InklingMessageGatePostX3Sg32F32:
    case ComputeKernel::DepthAttentionScoresSg32F32:
    case ComputeKernel::DepthAttentionNormApplySg32BF16:
    case ComputeKernel::InklingRmsNormCastSg32BF16:
    case ComputeKernel::MatmulVecWideBF16:
    case ComputeKernel::MatmulVecBatch1BF16:
    case ComputeKernel::MatmulVecBatch2BF16:
    case ComputeKernel::MatmulVecBatch3BF16:
    case ComputeKernel::MatmulVecBatch4BF16:
    case ComputeKernel::MatmulVecBatch5BF16:
    case ComputeKernel::MatmulVecBatch6BF16:
    case ComputeKernel::MatmulVecBatch7BF16:
    case ComputeKernel::MatmulVecBatch8BF16:
    case ComputeKernel::MatmulVecBatch1F16:
    case ComputeKernel::MatmulVecBatch2F16:
    case ComputeKernel::MatmulVecBatch3F16:
    case ComputeKernel::MatmulVecBatch4F16:
    case ComputeKernel::MatmulVecBatch5F16:
    case ComputeKernel::MatmulVecBatch6F16:
    case ComputeKernel::MatmulVecBatch7F16:
    case ComputeKernel::MatmulVecBatch8F16:
    case ComputeKernel::MatmulVecBatch1F32:
    case ComputeKernel::MatmulVecBatch2F32:
    case ComputeKernel::MatmulVecBatch3F32:
    case ComputeKernel::MatmulVecBatch4F32:
    case ComputeKernel::MatmulVecBatch5F32:
    case ComputeKernel::MatmulVecBatch6F32:
    case ComputeKernel::MatmulVecBatch7F32:
    case ComputeKernel::MatmulVecBatch8F32:
    case ComputeKernel::MatmulSplitKF32:
    case ComputeKernel::GatherQmmQ4W2R4S8BF16:
    case ComputeKernel::GatherQmmQ4W2R4S8F16:
    case ComputeKernel::GatherQmmQ4W2RowsT3C4BF16:
    case ComputeKernel::GatherQmmQ4W2RowsT3C4F16:
    case ComputeKernel::GatherQmmQ8W4R4S8BF16:
    case ComputeKernel::GatherQmmQ8W4R4S8F16:
    case ComputeKernel::GatherQmmQ8W4Group4BF16:
    case ComputeKernel::GatherQmmQ8W4Group4F16:
    case ComputeKernel::GatherQmmQ4W2R2S8SwigluBF16:
    case ComputeKernel::GatherQmmQ4W2R2S8SwigluF16:
    case ComputeKernel::GatherQmmQ4W2R2S8WsumBF16:
    case ComputeKernel::GatherQmmQ4W2R2S8WsumF16:
    case ComputeKernel::GatherQmmFp4W2R4S8BF16:
    case ComputeKernel::FastRmsNormF32Vec4:
    case ComputeKernel::FastRmsNormBF16InF32Vec4:
    case ComputeKernel::GatherQmmNvfp4W2R4S8BF16:
    case ComputeKernel::GatherQmmNvfp4W2R2S8BF16:
    case ComputeKernel::GatherQmmNvfp4W2R8S8BF16:
    case ComputeKernel::GatherQmmNvfp4L8S8BF16:
    case ComputeKernel::GatherQmmNvfp4L16S8BF16:
    case ComputeKernel::GatherQmmNvfp4L8S8R2BF16:
    case ComputeKernel::GatherQmmNvfp4L8S8R2ConvResEpiBF16:
    case ComputeKernel::GatherQmmNvfp4L8S8CmbBF16:
    case ComputeKernel::GatherQmmNvfp4L16S8CmbBF16:
    case ComputeKernel::GatherQmmMxfp4L8S8BF16:
    case ComputeKernel::GatherQmmMxfp4L16S8BF16:
    case ComputeKernel::GatherQmmNvfp4Group4L8S8BF16:
    case ComputeKernel::GatherQmmNvfp4Group4L8S8R2BF16:
    case ComputeKernel::GatherQmmNvfp4Group4L16S8BF16:
    case ComputeKernel::GatherQmmMxfp4Group4L8S8BF16:
    case ComputeKernel::GatherQmmMxfp4Group4L8S8R2BF16:
    case ComputeKernel::GatherQmmMxfp4Group4L16S8BF16:
    case ComputeKernel::QmmVecQ4Batch2W2S8BF16:
    case ComputeKernel::QmmVecQ4Batch3W2S8BF16:
    case ComputeKernel::QmmVecQ4Batch4W2InlineS8BF16:
    case ComputeKernel::QmmVecQ4Batch5W2InlineS8BF16:
    case ComputeKernel::QmmVecQ4Batch6W2InlineS8BF16:
    case ComputeKernel::QmmVecQ4Batch7W2InlineS8BF16:
    case ComputeKernel::QmmVecQ4Batch8W2InlineS8BF16:
    case ComputeKernel::QmmVecQ4Batch2LowRegL8S8BF16:
    case ComputeKernel::QmmVecQ4Batch3LowRegL8S8BF16:
    case ComputeKernel::QmmVecQ4Batch4LowRegL8S8BF16:
    case ComputeKernel::QmmVecQ4Batch2LowRegL16S8BF16:
    case ComputeKernel::QmmVecQ4Batch3LowRegL16S8BF16:
    case ComputeKernel::QmmVecQ4Batch4LowRegL16S8BF16:
    case ComputeKernel::QmmVecQ4Batch4LowRegL32S8BF16:
    case ComputeKernel::GatherQmmMxfp4W2R4S8BF16:
    case ComputeKernel::GatherQmmMxfp8W4R4S8BF16:
    case ComputeKernel::GatherQmmNvfp4W2Group4BF16:
    case ComputeKernel::GatherQmmMxfp4W2Group4BF16:
    case ComputeKernel::GatherQmmMxfp8W4Group4BF16:
    case ComputeKernel::GatherQmmQ4W2Group4BF16:
    case ComputeKernel::GatherQmmQ4W2Group4F16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K64BF16:
    case ComputeKernel::GatherQmmTileMxfp4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M128K32F16:
    case ComputeKernel::GatherQmmTileMxfp4Coopmat16V2M128K32F16:
    case ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32F16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32F16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M64K32F16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32F16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M128K32F16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M64K32BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K64BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16:
    case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ2Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ3Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ6Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::Int8MatmulS8Coop16V2Op:
    case ComputeKernel::GatherInt8MatmulS8Coop16V2Op:
    case ComputeKernel::Int8MatmulS8Coop16V2RawF32Op:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16:
    case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillQ2Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillQ3Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillQ6Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillNvfp4Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillMxfp4Coopmat16NaxV2M128K32F16:
    case ComputeKernel::QmmPrefillMxfp8Coopmat16NaxV2M128K32F16:
    // CMAT16 128-row SG8 twins (-DCMAT16 -DSG8): the DEC-20 route
    // default tile; eight 32-lane subgroups.
    case ComputeKernel::QmmPrefillCoopmat16BF16M128:
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K32:
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K64:
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K32N64:
    case ComputeKernel::ErgoMoeInvRmsBF16:
    case ComputeKernel::ErgoMoeInvRmsF16:
    case ComputeKernel::ErgoPostResNormBF16:
    // 256-lane workgroups (SLOTS_PER_GROUP=8, ROWS_PER_SLOT=4).
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R4S8W2UpfrontFast3M:
      return 256u;

    // 320-lane workgroups (SLOTS_PER_GROUP=10).
    case ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFast:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFastP2:
      return 320u;

    // 608/640-lane workgroups (SLOTS_PER_GROUP=19/20).
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S19W2Vec:
    case ComputeKernel::QmmVecQ4ResNormBF16R2S19W2VecUpFast:
      return 608u;
    case ComputeKernel::QmmVecQ4ResNormBF16R2S20W2VecUpFast:
      return 640u;

    // 992-lane workgroups (SLOTS_PER_GROUP=31).
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512:
      return 992u;

    // 512-lane workgroups (SLOTS_PER_GROUP=16).
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1:
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G64R2S16W2:
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G32R2S16W2:
    case ComputeKernel::QmmVecQ4SwigluBF16R2S16W2Fast:
    case ComputeKernel::QmmVecQ4SwigluF16R2S16W2Fast:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16KCONT:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M:
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast:
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M:
    case ComputeKernel::QmmVecQ4ResNormBF16:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2Fast:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD2048:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD4096:
    // Online-decode SDPA 16-subgroup builds (SUBGROUPS=16, 512 lanes).
    case ComputeKernel::SdpaDecodeOnlineSg16BF16Hd256:
    case ComputeKernel::SdpaDecodeOnlineOutgateSg16BF16Hd256:
    case ComputeKernel::InklingMessageGatePostNormSg32BF16:
    case ComputeKernel::QmmVecQ4Top1S16BF16:
    // Fused KVarN SDPA 16-subgroup build (SUBGROUPS=16, 512 lanes).
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg16BF16Hd128:
      return 512u;

    // 1024-lane workgroups (SLOTS_PER_GROUP=32).
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2Fast:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2FastB1:
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2FastMidsbB1:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2Fast:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD2048:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3:
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M:
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast:
    // Decode-native f16 and two-pass P2 builds (1024-lane workgroups)
    // plus the online-decode SDPA 32-subgroup family (SUBGROUPS=32).
    case ComputeKernel::SdpaDecodeNativeF16:
    case ComputeKernel::SdpaDecodeNativeF16Hd128:
    case ComputeKernel::SdpaDecodeNativeTwoPassP2F16:
    case ComputeKernel::SdpaDecodeNativeTwoPassP2F16Hd128:
    case ComputeKernel::SdpaDecodeOnlineSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineMaskSinksSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13C:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8:
    case ComputeKernel::SdpaDecodeOnlineSg32BF16Hd256:
    case ComputeKernel::SdpaDecodeIndexedSg32BF16Hd256:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256Fast:
    case ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd256:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128Coh:
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256Coh:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128Coh:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Coh:
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256SplitCoh:
    // Coalesced-state GDN decode family
    // (gated_delta_decode_*_sg32.comp): 32 subgroups in a 1024-lane
    // workgroup, subgroupAdd reductions across 32 lanes.
    case ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32:
    case ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast:
    case ComputeKernel::GatedDeltaDecodeConvNormBaBF16Sg32:
      return 1024u;

    case ComputeKernel::GatedDeltaDecodeConvNormSplit4BF16Sg32Fast:
      return 256u;

    case ComputeKernel::GatedDeltaNormApplyBF16Sg32:
      return 128u;

    case ComputeKernel::HcMixDownGateBF16:
    case ComputeKernel::HcMixUpCombineBF16:
    case ComputeKernel::HcMixDownGateQ4BF16:
    case ComputeKernel::HcMixUpCombineQ4BF16:
    // Fused KVarN SDPA 8-subgroup build (SUBGROUPS=8, 256 lanes).
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg8BF16Hd128:
      return 256u;

    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M:
      return 480u;

    case ComputeKernel::QmmVecQ4SwigluBF16R2S19W2Fast:
    case ComputeKernel::QmmVecQ4SwigluBF16R2S19W2FastP2:
      return 608u;

    case ComputeKernel::QmmVecQ4SwigluBF16R2S32W2Fast:
    case ComputeKernel::QmmVecQ4SwigluBF16R2S32W2FastP2:
    case ComputeKernel::QmmVecQ4WordSubgroupF16R2S32W2:
      return 1024u;

    default:
      return 0u;
  }
}





namespace {

using ShaderBytes = std::pair<const unsigned char*, size_t>;

ShaderBytes shader_bytes(ComputeKernel kernel) {
  using namespace shaders;
  switch (kernel) {
    case ComputeKernel::ElementwiseF32:
      return {elementwise_f32, elementwise_f32_size};
    case ComputeKernel::ElementwiseF16:
      return {elementwise_f16, elementwise_f16_size};
    case ComputeKernel::ElementwiseBF16:
      return {elementwise_bf16, elementwise_bf16_size};
    case ComputeKernel::ElementwisePowerF32:
      return {elementwise_power_f32, elementwise_power_f32_size};
    case ComputeKernel::ElementwisePowerF16:
      return {elementwise_power_f16, elementwise_power_f16_size};
    case ComputeKernel::ElementwisePowerBF16:
      return {elementwise_power_bf16, elementwise_power_bf16_size};
    case ComputeKernel::ElementwiseHypotF32:
      return {elementwise_hypot_f32, elementwise_hypot_f32_size};
    case ComputeKernel::ElementwiseHypotF16:
      return {elementwise_hypot_f16, elementwise_hypot_f16_size};
    case ComputeKernel::ElementwiseHypotBF16:
      return {elementwise_hypot_bf16, elementwise_hypot_bf16_size};
    case ComputeKernel::ElementwiseLiteF32:
      return {elementwise_lite_f32, elementwise_lite_f32_size};
    case ComputeKernel::ElementwiseLiteF16:
      return {elementwise_lite_f16, elementwise_lite_f16_size};
    case ComputeKernel::ElementwiseLiteBF16:
      return {elementwise_lite_bf16, elementwise_lite_bf16_size};
    case ComputeKernel::CastF16F32:
      return {cast_f16_f32, cast_f16_f32_size};
    case ComputeKernel::CastBoolF32:
      return {cast_bool_f32, cast_bool_f32_size};
    case ComputeKernel::CastBoolI32:
      return {cast_bool_i32, cast_bool_i32_size};
    case ComputeKernel::CastBoolF16:
      return {cast_bool_f16, cast_bool_f16_size};
    case ComputeKernel::CastBoolBF16:
      return {cast_bool_bf16, cast_bool_bf16_size};
    case ComputeKernel::CastF32F16:
      return {cast_f32_f16, cast_f32_f16_size};
    case ComputeKernel::CastBF16F32:
      return {cast_bf16_f32, cast_bf16_f32_size};
    case ComputeKernel::CastF32BF16:
      return {cast_f32_bf16, cast_f32_bf16_size};
    case ComputeKernel::CastBF16F16:
      return {cast_bf16_f16, cast_bf16_f16_size};
    case ComputeKernel::CastF16BF16:
      return {cast_f16_bf16, cast_f16_bf16_size};
    case ComputeKernel::CastI32F32:
      return {cast_i32_f32, cast_i32_f32_size};
    case ComputeKernel::CastF32I32:
      return {cast_f32_i32, cast_f32_i32_size};
    case ComputeKernel::CastI32F16:
      return {cast_i32_f16, cast_i32_f16_size};
    case ComputeKernel::CastF16I32:
      return {cast_f16_i32, cast_f16_i32_size};
    case ComputeKernel::CastI32BF16:
      return {cast_i32_bf16, cast_i32_bf16_size};
    case ComputeKernel::CastBF16I32:
      return {cast_bf16_i32, cast_bf16_i32_size};
    case ComputeKernel::CastU32F32:
      return {cast_u32_f32, cast_u32_f32_size};
    case ComputeKernel::ArgReduceF32:
      return {argreduce_f32, argreduce_f32_size};
    case ComputeKernel::ArgReduceF16:
      return {argreduce_f16, argreduce_f16_size};
    case ComputeKernel::ArgReduceBF16:
      return {argreduce_bf16, argreduce_bf16_size};
    case ComputeKernel::ArgReduceI8:
      return {argreduce_i8, argreduce_i8_size};
    case ComputeKernel::ArgReduceU8:
      return {argreduce_u8, argreduce_u8_size};
    case ComputeKernel::ArgReduceI16:
      return {argreduce_i16, argreduce_i16_size};
    case ComputeKernel::ArgReduceU16:
      return {argreduce_u16, argreduce_u16_size};
    case ComputeKernel::ArgReduceI32:
      return {argreduce_i32, argreduce_i32_size};
    case ComputeKernel::ArgReduceU32:
      return {argreduce_u32, argreduce_u32_size};
    case ComputeKernel::ArgReduceI64:
      return {argreduce_i64, argreduce_i64_size};
    case ComputeKernel::ArgReduceU64:
      return {argreduce_u64, argreduce_u64_size};
    case ComputeKernel::ArangeF32:
      return {arange_f32, arange_f32_size};
    case ComputeKernel::ArangeF16:
      return {arange_f16, arange_f16_size};
    case ComputeKernel::ArangeBF16:
      return {arange_bf16, arange_bf16_size};
    case ComputeKernel::ArangeI32:
      return {arange_i32, arange_i32_size};
    case ComputeKernel::ArangeU32:
      return {arange_u32, arange_u32_size};
    case ComputeKernel::ArangeI64:
      return {arange_i64, arange_i64_size};
    case ComputeKernel::ArangeU64:
      return {arange_u64, arange_u64_size};
    case ComputeKernel::ReduceF32:
      return {reduce_f32, reduce_f32_size};
    case ComputeKernel::ReduceF16:
      return {reduce_f16, reduce_f16_size};
    case ComputeKernel::ReduceBF16:
      return {reduce_bf16, reduce_bf16_size};
    case ComputeKernel::MatmulF32:
      return {matmul_f32, matmul_f32_size};
    case ComputeKernel::MatmulF32Coopmat:
      return {matmul_f32_coopmat, matmul_f32_coopmat_size};
    case ComputeKernel::MatmulF16:
      return {matmul_f16, matmul_f16_size};
    case ComputeKernel::MatmulBF16:
      return {matmul_bf16, matmul_bf16_size};
    case ComputeKernel::FillF32:
      return {fill_f32, fill_f32_size};
    case ComputeKernel::FillF16:
      return {fill_f16, fill_f16_size};
    case ComputeKernel::FillBF16:
      return {fill_bf16, fill_bf16_size};
    case ComputeKernel::MatmulVecF32:
      return {matmul_vec_f32, matmul_vec_f32_size};
    case ComputeKernel::MatmulVecF16:
      return {matmul_vec_f16, matmul_vec_f16_size};
    case ComputeKernel::MatmulVecBF16:
      return {matmul_vec_bf16, matmul_vec_bf16_size};
    case ComputeKernel::MatmulVecWideBF16:
      return {matmul_vec_wide_bf16, matmul_vec_wide_bf16_size};
    case ComputeKernel::MatmulVecBatch1BF16:
      return {matmul_vec_batch1_bf16, matmul_vec_batch1_bf16_size};
    case ComputeKernel::MatmulVecBatch2BF16:
      return {matmul_vec_batch2_bf16, matmul_vec_batch2_bf16_size};
    case ComputeKernel::MatmulVecBatch3BF16:
      return {matmul_vec_batch3_bf16, matmul_vec_batch3_bf16_size};
    case ComputeKernel::MatmulVecBatch4BF16:
      return {matmul_vec_batch4_bf16, matmul_vec_batch4_bf16_size};
    case ComputeKernel::MatmulVecBatch5BF16:
      return {matmul_vec_batch5_bf16, matmul_vec_batch5_bf16_size};
    case ComputeKernel::MatmulVecBatch6BF16:
      return {matmul_vec_batch6_bf16, matmul_vec_batch6_bf16_size};
    case ComputeKernel::MatmulVecBatch7BF16:
      return {matmul_vec_batch7_bf16, matmul_vec_batch7_bf16_size};
    case ComputeKernel::MatmulVecBatch8BF16:
      return {matmul_vec_batch8_bf16, matmul_vec_batch8_bf16_size};
    case ComputeKernel::MatmulVecBatch1F16:
      return {matmul_vec_batch1_f16, matmul_vec_batch1_f16_size};
    case ComputeKernel::MatmulVecBatch2F16:
      return {matmul_vec_batch2_f16, matmul_vec_batch2_f16_size};
    case ComputeKernel::MatmulVecBatch3F16:
      return {matmul_vec_batch3_f16, matmul_vec_batch3_f16_size};
    case ComputeKernel::MatmulVecBatch4F16:
      return {matmul_vec_batch4_f16, matmul_vec_batch4_f16_size};
    case ComputeKernel::MatmulVecBatch5F16:
      return {matmul_vec_batch5_f16, matmul_vec_batch5_f16_size};
    case ComputeKernel::MatmulVecBatch6F16:
      return {matmul_vec_batch6_f16, matmul_vec_batch6_f16_size};
    case ComputeKernel::MatmulVecBatch7F16:
      return {matmul_vec_batch7_f16, matmul_vec_batch7_f16_size};
    case ComputeKernel::MatmulVecBatch8F16:
      return {matmul_vec_batch8_f16, matmul_vec_batch8_f16_size};
    case ComputeKernel::MatmulVecBatch1F32:
      return {matmul_vec_batch1_f32, matmul_vec_batch1_f32_size};
    case ComputeKernel::MatmulVecBatch2F32:
      return {matmul_vec_batch2_f32, matmul_vec_batch2_f32_size};
    case ComputeKernel::MatmulVecBatch3F32:
      return {matmul_vec_batch3_f32, matmul_vec_batch3_f32_size};
    case ComputeKernel::MatmulVecBatch4F32:
      return {matmul_vec_batch4_f32, matmul_vec_batch4_f32_size};
    case ComputeKernel::MatmulVecBatch5F32:
      return {matmul_vec_batch5_f32, matmul_vec_batch5_f32_size};
    case ComputeKernel::MatmulVecBatch6F32:
      return {matmul_vec_batch6_f32, matmul_vec_batch6_f32_size};
    case ComputeKernel::MatmulVecBatch7F32:
      return {matmul_vec_batch7_f32, matmul_vec_batch7_f32_size};
    case ComputeKernel::MatmulVecBatch8F32:
      return {matmul_vec_batch8_f32, matmul_vec_batch8_f32_size};
    case ComputeKernel::MatmulVecMultiBF16:
      return {matmul_vec_multi_bf16, matmul_vec_multi_bf16_size};
    case ComputeKernel::MatmulSplitKF32:
      return {matmul_splitk_f32, matmul_splitk_f32_size};
    case ComputeKernel::MatmulSplitKVec4F32:
      return {matmul_splitk_vec4_f32, matmul_splitk_vec4_f32_size};
    case ComputeKernel::SoftmaxF32:
      return {softmax_f32, softmax_f32_size};
    case ComputeKernel::SoftmaxF16:
      return {softmax_f16, softmax_f16_size};
    case ComputeKernel::SoftmaxBF16:
      return {softmax_bf16, softmax_bf16_size};
    case ComputeKernel::SoftmaxNormalizeF32:
      return {softmax_normalize_f32, softmax_normalize_f32_size};
    case ComputeKernel::SoftmaxNormalizeF16:
      return {softmax_normalize_f16, softmax_normalize_f16_size};
    case ComputeKernel::SoftmaxNormalizeBF16:
      return {softmax_normalize_bf16, softmax_normalize_bf16_size};
    case ComputeKernel::SoftmaxMsCombineF32:
      return {softmax_mscombine_f32, softmax_mscombine_f32_size};
    case ComputeKernel::FastSoftmaxF32Sg:
      return {fast_softmax_f32_sg, fast_softmax_f32_sg_size};
    case ComputeKernel::FastSoftmaxF16Sg:
      return {fast_softmax_f16_sg, fast_softmax_f16_sg_size};
    case ComputeKernel::FastSoftmaxBF16Sg:
      return {fast_softmax_bf16_sg, fast_softmax_bf16_sg_size};
    case ComputeKernel::CategoricalGumbelChunkF32:
      return {categorical_gumbel_chunk_f32, categorical_gumbel_chunk_f32_size};
    case ComputeKernel::CategoricalGumbelChunkF16:
      return {categorical_gumbel_chunk_f16, categorical_gumbel_chunk_f16_size};
    case ComputeKernel::CategoricalGumbelChunkBF16:
      return {categorical_gumbel_chunk_bf16, categorical_gumbel_chunk_bf16_size};
    case ComputeKernel::LogSumExpF32:
      return {logsumexp_f32, logsumexp_f32_size};
    case ComputeKernel::LogSumExpF16:
      return {logsumexp_f16, logsumexp_f16_size};
    case ComputeKernel::LogSumExpBF16:
      return {logsumexp_bf16, logsumexp_bf16_size};
    case ComputeKernel::SelectF32:
      return {select_f32, select_f32_size};
    case ComputeKernel::SelectF16:
      return {select_f16, select_f16_size};
    case ComputeKernel::SelectBF16:
      return {select_bf16, select_bf16_size};
    case ComputeKernel::SelectI32:
      return {select_i32, select_i32_size};
    case ComputeKernel::SelectBool:
      return {select_bool, select_bool_size};
    case ComputeKernel::SelectComplex64:
      return {select_complex64, select_complex64_size};
    case ComputeKernel::SelectI64:
      // int64/uint64 select rides the same two-raw-words u2 variant as
      // complex64: a select copies bits per element and both dtypes are
      // exactly two 32-bit words, so no separate SPIR-V is needed.
      return {select_complex64, select_complex64_size};
    case ComputeKernel::CompareF32:
      return {compare_f32, compare_f32_size};
    case ComputeKernel::CompareF16:
      return {compare_f16, compare_f16_size};
    case ComputeKernel::CompareBF16:
      return {compare_bf16, compare_bf16_size};
    case ComputeKernel::CompareI32:
      return {compare_i32, compare_i32_size};
    case ComputeKernel::CompareU32:
      return {compare_u32, compare_u32_size};
    case ComputeKernel::CompareI64:
      return {compare_i64, compare_i64_size};
    case ComputeKernel::CompareComplex:
      return {compare_complex, compare_complex_size};
    case ComputeKernel::LogicalOrBool:
      return {logical_or_bool, logical_or_bool_size};
    case ComputeKernel::CompareBool:
      return {compare_bool, compare_bool_size};
    case ComputeKernel::ElementwiseI32:
      return {elementwise_i32, elementwise_i32_size};
    case ComputeKernel::ElementwiseU32:
      return {elementwise_u32, elementwise_u32_size};
    case ComputeKernel::ScanF32:
      return {scan_f32, scan_f32_size};
    case ComputeKernel::ScanF16:
      return {scan_f16, scan_f16_size};
    case ComputeKernel::ScanBF16:
      return {scan_bf16, scan_bf16_size};
    case ComputeKernel::ScanRowsF32:
      return {scan_rows_f32, scan_rows_f32_size};
    case ComputeKernel::ScanRowsF16:
      return {scan_rows_f16, scan_rows_f16_size};
    case ComputeKernel::ScanRowsBF16:
      return {scan_rows_bf16, scan_rows_bf16_size};
    case ComputeKernel::ScanRowsBlockSumF32:
      return {scan_rows_block_sum_f32, scan_rows_block_sum_f32_size};
    case ComputeKernel::ScanRowsBlockSumF16:
      return {scan_rows_block_sum_f16, scan_rows_block_sum_f16_size};
    case ComputeKernel::ScanRowsBlockSumBF16:
      return {scan_rows_block_sum_bf16, scan_rows_block_sum_bf16_size};
    case ComputeKernel::ScanRowsBlockEmitF32:
      return {scan_rows_block_emit_f32, scan_rows_block_emit_f32_size};
    case ComputeKernel::ScanRowsBlockEmitF16:
      return {scan_rows_block_emit_f16, scan_rows_block_emit_f16_size};
    case ComputeKernel::ScanRowsBlockEmitBF16:
      return {scan_rows_block_emit_bf16, scan_rows_block_emit_bf16_size};
    case ComputeKernel::ScanRowsI32:
      return {scan_rows_i32, scan_rows_i32_size};
    case ComputeKernel::ScanRowsU32:
      return {scan_rows_u32, scan_rows_u32_size};
    case ComputeKernel::ScanRowsInterleavedI32:
      return {scan_rows_interleaved_i32, scan_rows_interleaved_i32_size};
    case ComputeKernel::ScanRowsInterleavedU32:
      return {scan_rows_interleaved_u32, scan_rows_interleaved_u32_size};
    case ComputeKernel::ScanRowsI64:
      return {scan_rows_i64, scan_rows_i64_size};
    case ComputeKernel::ScanRowsU64:
      return {scan_rows_u64, scan_rows_u64_size};
    case ComputeKernel::ScanRowsBoolSum:
      return {scan_rows_bool_sum, scan_rows_bool_sum_size};
    case ComputeKernel::ScanRowsMinMaxF32:
      return {scan_rows_minmax_f32, scan_rows_minmax_f32_size};
    case ComputeKernel::ScanRowsMinMaxF16:
      return {scan_rows_minmax_f16, scan_rows_minmax_f16_size};
    case ComputeKernel::ScanRowsMinMaxBF16:
      return {scan_rows_minmax_bf16, scan_rows_minmax_bf16_size};
    case ComputeKernel::SearchSortedF32:
      return {searchsorted_f32, searchsorted_f32_size};
    case ComputeKernel::SearchSortedF16:
      return {searchsorted_f16, searchsorted_f16_size};
    case ComputeKernel::SearchSortedBF16:
      return {searchsorted_bf16, searchsorted_bf16_size};
    case ComputeKernel::SearchSortedI32:
      return {searchsorted_i32, searchsorted_i32_size};
    case ComputeKernel::SearchSortedU32:
      return {searchsorted_u32, searchsorted_u32_size};
    case ComputeKernel::SearchSortedI64:
      return {searchsorted_i64, searchsorted_i64_size};
    case ComputeKernel::ReduceGeneralF32:
      return {reduce_general_f32, reduce_general_f32_size};
    case ComputeKernel::ReduceGeneralF16:
      return {reduce_general_f16, reduce_general_f16_size};
    case ComputeKernel::ReduceGeneralBF16:
      return {reduce_general_bf16, reduce_general_bf16_size};
    case ComputeKernel::ReduceGeneralI32:
      return {reduce_general_i32, reduce_general_i32_size};
    case ComputeKernel::ReduceGeneralU32:
      return {reduce_general_u32, reduce_general_u32_size};
    case ComputeKernel::ReduceGeneralBool:
      return {reduce_general_bool, reduce_general_bool_size};
    case ComputeKernel::ReduceGeneralI8:
      return {reduce_general_i8, reduce_general_i8_size};
    case ComputeKernel::ReduceGeneralU8:
      return {reduce_general_u8, reduce_general_u8_size};
    case ComputeKernel::ReduceGeneralI16:
      return {reduce_general_i16, reduce_general_i16_size};
    case ComputeKernel::ReduceGeneralU16:
      return {reduce_general_u16, reduce_general_u16_size};
    case ComputeKernel::ReduceGeneralI64:
      return {reduce_general_i64, reduce_general_i64_size};
    case ComputeKernel::ReduceGeneralU64:
      return {reduce_general_u64, reduce_general_u64_size};
    case ComputeKernel::ReduceGeneralComplex:
      return {reduce_general_complex, reduce_general_complex_size};
    case ComputeKernel::AnyAllF32:
      return {anyall_f32, anyall_f32_size};
    case ComputeKernel::AnyAllF16:
      return {anyall_f16, anyall_f16_size};
    case ComputeKernel::AnyAllBF16:
      return {anyall_bf16, anyall_bf16_size};
    case ComputeKernel::AnyAllI32:
      return {anyall_i32, anyall_i32_size};
    case ComputeKernel::AnyAllU32:
      return {anyall_u32, anyall_u32_size};
    case ComputeKernel::AnyAllBool:
      return {anyall_bool, anyall_bool_size};
    case ComputeKernel::ScanGeneralF32:
      return {scan_general_f32, scan_general_f32_size};
    case ComputeKernel::ScanGeneralF16:
      return {scan_general_f16, scan_general_f16_size};
    case ComputeKernel::ScanGeneralBF16:
      return {scan_general_bf16, scan_general_bf16_size};
    case ComputeKernel::ScanGeneralI32:
      return {scan_general_i32, scan_general_i32_size};
    case ComputeKernel::ScanGeneralU32:
      return {scan_general_u32, scan_general_u32_size};
    case ComputeKernel::ScanGeneralBool:
      return {scan_general_bool, scan_general_bool_size};
    case ComputeKernel::ScanGeneralI8:
      return {scan_general_i8, scan_general_i8_size};
    case ComputeKernel::ScanGeneralU8:
      return {scan_general_u8, scan_general_u8_size};
    case ComputeKernel::ScanGeneralI16:
      return {scan_general_i16, scan_general_i16_size};
    case ComputeKernel::ScanGeneralU16:
      return {scan_general_u16, scan_general_u16_size};
    case ComputeKernel::ScanGeneralI64:
      return {scan_general_i64, scan_general_i64_size};
    case ComputeKernel::ScanGeneralU64:
      return {scan_general_u64, scan_general_u64_size};
    case ComputeKernel::ScanGeneralComplex:
      return {scan_general_complex, scan_general_complex_size};
    case ComputeKernel::HadamardF32:
      return {hadamard_f32, hadamard_f32_size};
    case ComputeKernel::HadamardF16:
      return {hadamard_f16, hadamard_f16_size};
    case ComputeKernel::HadamardBF16:
      return {hadamard_bf16, hadamard_bf16_size};
    case ComputeKernel::Exl3DecodeF32:
      return {exl3_decode_f32, exl3_decode_f32_size};
    case ComputeKernel::Exl3DecodeF16:
      return {exl3_decode_f16, exl3_decode_f16_size};
    case ComputeKernel::Exl3DecodeBF16:
      return {exl3_decode_bf16, exl3_decode_bf16_size};
    case ComputeKernel::Exl3GemvMrF32:
      return {exl3_gemv_mr_f32, exl3_gemv_mr_f32_size};
    case ComputeKernel::Exl3GemvMrKslabF32:
      return {exl3_gemv_mr_kslab_f32, exl3_gemv_mr_kslab_f32_size};
    case ComputeKernel::Exl3GemvMrKsplitF32:
      return {exl3_gemv_mr_ksplit_f32, exl3_gemv_mr_ksplit_f32_size};
    case ComputeKernel::Exl3GemvMrKsplitReduceF32:
      return {exl3_gemv_mr_ksplit_reduce_f32,
              exl3_gemv_mr_ksplit_reduce_f32_size};
    case ComputeKernel::Exl3SlcPlan:
      return {exl3_slc_plan, exl3_slc_plan_size};
    case ComputeKernel::Exl3SlcCold2dCompact:
      return {exl3_slc_cold2d_compact, exl3_slc_cold2d_compact_size};
    case ComputeKernel::Exl3SlcGatherBatch:
      return {exl3_slc_gather_batch, exl3_slc_gather_batch_size};
    case ComputeKernel::Exl3SlcDeq:
      return {exl3_slc_deq, exl3_slc_deq_size};
    case ComputeKernel::Exl3SlcHotGemm:
      return {exl3_slc_hot_gemm, exl3_slc_hot_gemm_size};
    case ComputeKernel::Exl3SlcCold2d:
      return {exl3_slc_cold2d, exl3_slc_cold2d_size};
    case ComputeKernel::Exl3SlcColdDown:
      return {exl3_slc_cold_down, exl3_slc_cold_down_size};
    case ComputeKernel::Exl3SlcCombine:
      return {exl3_slc_combine, exl3_slc_combine_size};
    case ComputeKernel::TakeF32:
      return {take_f32, take_f32_size};
    case ComputeKernel::TakeF16:
      return {take_f16, take_f16_size};
    case ComputeKernel::TakeBF16:
      return {take_bf16, take_bf16_size};
    case ComputeKernel::TakeRowVec4:
      return {take_row_vec4, take_row_vec4_size};
    case ComputeKernel::TakeU32:
      return {take_u32, take_u32_size};
    case ComputeKernel::TakeU16:
      return {take_u16, take_u16_size};
    case ComputeKernel::TakeI64:
      return {take_i64, take_i64_size};
    case ComputeKernel::TakeBool:
      return {take_bool, take_bool_size};
    case ComputeKernel::TakeU8:
      return {take_u8, take_u8_size};
    case ComputeKernel::TakeComplex64:
      return {take_c64, take_c64_size};
    case ComputeKernel::TakeMultiF32:
      return {take_multi_f32, take_multi_f32_size};
    case ComputeKernel::TakeMultiF16:
      return {take_multi_f16, take_multi_f16_size};
    case ComputeKernel::TakeMultiBF16:
      return {take_multi_bf16, take_multi_bf16_size};
    case ComputeKernel::TakeMultiU32:
      return {take_multi_u32, take_multi_u32_size};
    case ComputeKernel::TakeMultiU16:
      return {take_multi_u16, take_multi_u16_size};
    case ComputeKernel::TakeMultiI64:
      return {take_multi_i64, take_multi_i64_size};
    case ComputeKernel::TakeMultiBool:
      return {take_multi_bool, take_multi_bool_size};
    case ComputeKernel::TakeMultiU8:
      return {take_multi_u8, take_multi_u8_size};
    case ComputeKernel::TakeMultiComplex64:
      return {take_multi_c64, take_multi_c64_size};
    case ComputeKernel::SliceUpdateReduceF32:
      return {slice_update_reduce_f32, slice_update_reduce_f32_size};
    case ComputeKernel::SliceUpdateReduceF16:
      return {slice_update_reduce_f16, slice_update_reduce_f16_size};
    case ComputeKernel::SliceUpdateReduceBF16:
      return {slice_update_reduce_bf16, slice_update_reduce_bf16_size};
    case ComputeKernel::SliceUpdateReduceU32:
      return {slice_update_reduce_u32, slice_update_reduce_u32_size};
    case ComputeKernel::ScatterTripleU32:
      return {scatter_triple_u32, scatter_triple_u32_size};
    case ComputeKernel::ScatterTripleF16:
      return {scatter_triple_f16, scatter_triple_f16_size};
    case ComputeKernel::ScatterTripleBF16:
      return {scatter_triple_bf16, scatter_triple_bf16_size};
    case ComputeKernel::ScatterBoolTriple:
      return {scatter_bool_triple, scatter_bool_triple_size};
    case ComputeKernel::ScatterGeneralU32:
      return {scatter_general_u32, scatter_general_u32_size};
    case ComputeKernel::ScatterGeneralF16:
      return {scatter_general_f16, scatter_general_f16_size};
    case ComputeKernel::ScatterGeneralBF16:
      return {scatter_general_bf16, scatter_general_bf16_size};
    case ComputeKernel::ScatterGeneralBool:
      return {scatter_general_bool, scatter_general_bool_size};
    case ComputeKernel::ScatterGeneralU8:
      return {scatter_general_u8, scatter_general_u8_size};
    case ComputeKernel::ScatterGeneralI8:
      return {scatter_general_i8, scatter_general_i8_size};
    case ComputeKernel::ScatterGeneralU16:
      return {scatter_general_u16, scatter_general_u16_size};
    case ComputeKernel::ScatterGeneralI16:
      return {scatter_general_i16, scatter_general_i16_size};
    case ComputeKernel::CopyGeneralF32:
      return {copy_general_f32, copy_general_f32_size};
    case ComputeKernel::CopyGeneralF16:
      return {copy_general_f16, copy_general_f16_size};
    case ComputeKernel::SliceUpdatePairF16:
      return {slice_update_pair_f16, slice_update_pair_f16_size};
    case ComputeKernel::SliceUpdatePairBF16:
      return {slice_update_pair_bf16, slice_update_pair_bf16_size};
    case ComputeKernel::SliceUpdatePairU128:
      return {slice_update_pair_u128, slice_update_pair_u128_size};
    case ComputeKernel::CopyGeneralBF16:
      return {copy_general_bf16, copy_general_bf16_size};
    case ComputeKernel::CopyGeneralU32:
      return {copy_general_u32, copy_general_u32_size};
    case ComputeKernel::CopyGeneralBool:
      return {copy_general_bool, copy_general_bool_size};
    case ComputeKernel::CopyGeneralU8:
      return {copy_general_u8, copy_general_u8_size};
    case ComputeKernel::CopyGeneralU16:
      return {copy_general_u16, copy_general_u16_size};
    case ComputeKernel::CopyGeneralU64:
      return {copy_general_u64, copy_general_u64_size};
    case ComputeKernel::CopyGeneralU128:
      return {copy_general_u128, copy_general_u128_size};
    case ComputeKernel::ArgSortF32:
      return {argsort_f32, argsort_f32_size};
    case ComputeKernel::ArgSortF16:
      return {argsort_f16, argsort_f16_size};
    case ComputeKernel::ArgSortBF16:
      return {argsort_bf16, argsort_bf16_size};
    case ComputeKernel::ArgSortC64:
      return {argsort_c64, argsort_c64_size};
    case ComputeKernel::SortI32:
      return {sort_i32, sort_i32_size};
    case ComputeKernel::SortU32:
      return {sort_u32, sort_u32_size};
    case ComputeKernel::SortI8:
      return {sort_i8, sort_i8_size};
    case ComputeKernel::SortU8:
      return {sort_u8, sort_u8_size};
    case ComputeKernel::SortI16:
      return {sort_i16, sort_i16_size};
    case ComputeKernel::SortU16:
      return {sort_u16, sort_u16_size};
    case ComputeKernel::ArgSortI32:
      return {argsort_i32, argsort_i32_size};
    case ComputeKernel::ArgSortU32:
      return {argsort_u32, argsort_u32_size};
    case ComputeKernel::ArgSortI8:
      return {argsort_i8, argsort_i8_size};
    case ComputeKernel::ArgSortU8:
      return {argsort_u8, argsort_u8_size};
    case ComputeKernel::ArgSortI16:
      return {argsort_i16, argsort_i16_size};
    case ComputeKernel::ArgSortU16:
      return {argsort_u16, argsort_u16_size};
    case ComputeKernel::SortMergeF32:
      return {sort_merge_f32, sort_merge_f32_size};
    case ComputeKernel::SortMergeF16:
      return {sort_merge_f16, sort_merge_f16_size};
    case ComputeKernel::SortMergeBF16:
      return {sort_merge_bf16, sort_merge_bf16_size};
    case ComputeKernel::SortMergeI32:
      return {sort_merge_i32, sort_merge_i32_size};
    case ComputeKernel::SortMergeU32:
      return {sort_merge_u32, sort_merge_u32_size};
    case ComputeKernel::ArgSortMergeF32:
      return {argsort_merge_f32, argsort_merge_f32_size};
    case ComputeKernel::ArgSortMergeF16:
      return {argsort_merge_f16, argsort_merge_f16_size};
    case ComputeKernel::ArgSortMergeBF16:
      return {argsort_merge_bf16, argsort_merge_bf16_size};
    case ComputeKernel::ArgSortMergeC64:
      return {argsort_merge_c64, argsort_merge_c64_size};
    case ComputeKernel::ArgSortMergeI32:
      return {argsort_merge_i32, argsort_merge_i32_size};
    case ComputeKernel::ArgSortMergeU32:
      return {argsort_merge_u32, argsort_merge_u32_size};
    case ComputeKernel::ArgSortRadixI32:
      return {argsort_radix_i32, argsort_radix_i32_size};
    case ComputeKernel::ArgSortRadixU32:
      return {argsort_radix_u32, argsort_radix_u32_size};
    case ComputeKernel::ArgSortRadixF32:
      return {argsort_radix_f32, argsort_radix_f32_size};
    case ComputeKernel::ArgSortRadixF16:
      return {argsort_radix_f16, argsort_radix_f16_size};
    case ComputeKernel::ArgSortRadixBF16:
      return {argsort_radix_bf16, argsort_radix_bf16_size};
    case ComputeKernel::ArgSortRadixWideF32:
      return {argsort_radix_wide_f32, argsort_radix_wide_f32_size};
    case ComputeKernel::ArgPartitionHeadF32:
      return {argpartition_head_f32, argpartition_head_f32_size};
    case ComputeKernel::ArgSortRadixWideF16:
      return {argsort_radix_wide_f16, argsort_radix_wide_f16_size};
    case ComputeKernel::ArgSortRadixWideBF16:
      return {argsort_radix_wide_bf16, argsort_radix_wide_bf16_size};
    case ComputeKernel::ArgSortRadixWideI32:
      return {argsort_radix_wide_i32, argsort_radix_wide_i32_size};
    case ComputeKernel::ArgSortRadixWideU32:
      return {argsort_radix_wide_u32, argsort_radix_wide_u32_size};
    case ComputeKernel::SortRadixI32:
      return {sort_radix_i32, sort_radix_i32_size};
    case ComputeKernel::SortRadixU32:
      return {sort_radix_u32, sort_radix_u32_size};
    case ComputeKernel::SortRadixF32:
      return {sort_radix_f32, sort_radix_f32_size};
    case ComputeKernel::SortRadixF16:
      return {sort_radix_f16, sort_radix_f16_size};
    case ComputeKernel::SortRadixBF16:
      return {sort_radix_bf16, sort_radix_bf16_size};
    case ComputeKernel::SortRadixWideI32:
      return {sort_radix_wide_i32, sort_radix_wide_i32_size};
    case ComputeKernel::SortRadixWideU32:
      return {sort_radix_wide_u32, sort_radix_wide_u32_size};
    case ComputeKernel::SortRadixWideF32:
      return {sort_radix_wide_f32, sort_radix_wide_f32_size};
    case ComputeKernel::SortRadixWideF16:
      return {sort_radix_wide_f16, sort_radix_wide_f16_size};
    case ComputeKernel::SortRadixWideBF16:
      return {sort_radix_wide_bf16, sort_radix_wide_bf16_size};
    case ComputeKernel::RandomBitsU32:
      return {random_bits_u32, random_bits_u32_size};
    case ComputeKernel::QmmF32:
      return {qmm_f32, qmm_f32_size};
    case ComputeKernel::GatherAxisU32:
      return {gather_axis_u32, gather_axis_u32_size};
    case ComputeKernel::GatherAxisI64:
      return {gather_axis_i64, gather_axis_i64_size};
    case ComputeKernel::GatherAxisF16:
      return {gather_axis_f16, gather_axis_f16_size};
    case ComputeKernel::GatherAxisBF16:
      return {gather_axis_bf16, gather_axis_bf16_size};
    case ComputeKernel::GatherAxisBool:
      return {gather_axis_bool, gather_axis_bool_size};
    case ComputeKernel::GatherAxisComplex64:
      return {gather_axis_c64, gather_axis_c64_size};
    case ComputeKernel::ScatterU32:
      return {scatter_u32, scatter_u32_size};
    case ComputeKernel::ScatterF16:
      return {scatter_f16, scatter_f16_size};
    case ComputeKernel::ScatterBF16:
      return {scatter_bf16, scatter_bf16_size};
    case ComputeKernel::ScatterComplex64:
      return {scatter_c64, scatter_c64_size};
    case ComputeKernel::ScatterMultiU32:
      return {scatter_multi_u32, scatter_multi_u32_size};
    case ComputeKernel::ScatterMultiF16:
      return {scatter_multi_f16, scatter_multi_f16_size};
    case ComputeKernel::ScatterMultiBF16:
      return {scatter_multi_bf16, scatter_multi_bf16_size};
    case ComputeKernel::ScatterAxisU32:
      return {scatter_axis_u32, scatter_axis_u32_size};
    case ComputeKernel::ScatterAxisF16:
      return {scatter_axis_f16, scatter_axis_f16_size};
    case ComputeKernel::ScatterAxisBF16:
      return {scatter_axis_bf16, scatter_axis_bf16_size};
    case ComputeKernel::ScatterAxisComplex64:
      return {scatter_axis_c64, scatter_axis_c64_size};
    case ComputeKernel::MaskedScatterU32:
      return {masked_scatter_u32, masked_scatter_u32_size};
    case ComputeKernel::MaskedScatterF16:
      return {masked_scatter_f16, masked_scatter_f16_size};
    case ComputeKernel::MaskedScatterBF16:
      return {masked_scatter_bf16, masked_scatter_bf16_size};
    case ComputeKernel::MaskedScatterBool:
      return {masked_scatter_bool, masked_scatter_bool_size};
    case ComputeKernel::ClearU32:
      return {clear_u32, clear_u32_size};
    case ComputeKernel::GreedyHighBitsU32:
      return {greedy_high_bits_u32, greedy_high_bits_u32_size};
    case ComputeKernel::QmmF16:
      return {qmm_f16, qmm_f16_size};
    case ComputeKernel::QmmBF16:
      return {qmm_bf16, qmm_bf16_size};
    case ComputeKernel::DequantF32:
      return {dequant_f32, dequant_f32_size};
    case ComputeKernel::DequantF16:
      return {dequant_f16, dequant_f16_size};
    case ComputeKernel::QuantizeF32:
      return {quantize_f32, quantize_f32_size};
    case ComputeKernel::QuantizeF16:
      return {quantize_f16, quantize_f16_size};
    case ComputeKernel::QuantizeBF16:
      return {quantize_bf16, quantize_bf16_size};
    case ComputeKernel::DequantBF16:
      return {dequant_bf16, dequant_bf16_size};
    case ComputeKernel::DequantQ4BF16V:
      return {dequant_q4_bf16_v, dequant_q4_bf16_v_size};
    case ComputeKernel::DequantQ4BF16T:
      return {dequant_q4_bf16_t, dequant_q4_bf16_t_size};
    case ComputeKernel::GatherDequantF32:
      return {gather_dequant_f32, gather_dequant_f32_size};
    case ComputeKernel::GatherDequantF16:
      return {gather_dequant_f16, gather_dequant_f16_size};
    case ComputeKernel::GatherDequantBF16:
      return {gather_dequant_bf16, gather_dequant_bf16_size};
    case ComputeKernel::ConvF32:
      return {conv_f32, conv_f32_size};
    case ComputeKernel::ConvF16:
      return {conv_f16, conv_f16_size};
    case ComputeKernel::ConvBF16:
      return {conv_bf16, conv_bf16_size};
    case ComputeKernel::SortF32:
      return {sort_f32, sort_f32_size};
    case ComputeKernel::SortF16:
      return {sort_f16, sort_f16_size};
    case ComputeKernel::SortBF16:
      return {sort_bf16, sort_bf16_size};
    case ComputeKernel::SortC64:
      return {sort_c64, sort_c64_size};
    case ComputeKernel::BlockMaskF32:
      return {block_mask_f32, block_mask_f32_size};
    case ComputeKernel::GatherMmF32:
      return {gather_mm_f32, gather_mm_f32_size};
    case ComputeKernel::GatherMmF16:
      return {gather_mm_f16, gather_mm_f16_size};
    case ComputeKernel::GatherMmBF16:
      return {gather_mm_bf16, gather_mm_bf16_size};
    case ComputeKernel::SegmentedMmF32:
      return {segmented_mm_f32, segmented_mm_f32_size};
    case ComputeKernel::SegmentedMmF16:
      return {segmented_mm_f16, segmented_mm_f16_size};
    case ComputeKernel::SegmentedMmBF16:
      return {segmented_mm_bf16, segmented_mm_bf16_size};
    case ComputeKernel::GatherQmmF32:
      return {gather_qmm_f32, gather_qmm_f32_size};
    case ComputeKernel::GatherQmmF16:
      return {gather_qmm_f16, gather_qmm_f16_size};
    case ComputeKernel::GatherQmmBF16:
      return {gather_qmm_bf16, gather_qmm_bf16_size};
    case ComputeKernel::GatherQmmNbF32:
      return {gather_qmm_nb_f32, gather_qmm_nb_f32_size};
    case ComputeKernel::GatherQmmNbF16:
      return {gather_qmm_nb_f16, gather_qmm_nb_f16_size};
    case ComputeKernel::GatherQmmSubF32:
      return {gather_qmm_sub_f32, gather_qmm_sub_f32_size};
    case ComputeKernel::GatherQmmSubF16:
      return {gather_qmm_sub_f16, gather_qmm_sub_f16_size};
    case ComputeKernel::GatherQmmSubBF16:
      return {gather_qmm_sub_bf16, gather_qmm_sub_bf16_size};
    case ComputeKernel::GatherQmmNbSubF32:
      return {gather_qmm_nb_sub_f32, gather_qmm_nb_sub_f32_size};
    case ComputeKernel::GatherQmmNbSubF16:
      return {gather_qmm_nb_sub_f16, gather_qmm_nb_sub_f16_size};
    case ComputeKernel::GatherQmmNbSubBF16:
      return {gather_qmm_nb_sub_bf16, gather_qmm_nb_sub_bf16_size};
    case ComputeKernel::FftF32:
      return {fft_f32, fft_f32_size};
    case ComputeKernel::FftRealF32:
      return {fft_real_f32, fft_real_f32_size};
    case ComputeKernel::FftStageF32:
      return {fft_stage_f32, fft_stage_f32_size};
    case ComputeKernel::GatherQmmNbBF16:
      return {gather_qmm_nb_bf16, gather_qmm_nb_bf16_size};
    case ComputeKernel::FastRmsNormF32:
      return {fast_rms_norm_f32, fast_rms_norm_f32_size};
    case ComputeKernel::FastRmsNormF32Sg:
      return {fast_rms_norm_f32_sg, fast_rms_norm_f32_sg_size};
    case ComputeKernel::FastAddRmsNormF32Sg:
      return {fast_add_rms_norm_f32_sg, fast_add_rms_norm_f32_sg_size};
    case ComputeKernel::FastAddLayerNormF32Sg:
      return {fast_add_layer_norm_f32_sg, fast_add_layer_norm_f32_sg_size};
    case ComputeKernel::FastRmsNormF32Vec4:
      return {fast_rms_norm_f32_vec4, fast_rms_norm_f32_vec4_size};
    case ComputeKernel::FastRmsNormBF16InF32Vec4:
      return {fast_rms_norm_bf16in_f32_vec4,
              fast_rms_norm_bf16in_f32_vec4_size};
    case ComputeKernel::FastRmsNormF32Sg128:
      return {fast_rms_norm_f32_sg128, fast_rms_norm_f32_sg128_size};
    case ComputeKernel::FastAddRmsNormBF16Vec4:
      return {fast_add_rms_norm_bf16_vec4, fast_add_rms_norm_bf16_vec4_size};
    case ComputeKernel::FastRmsNormBF16Vec4:
      return {fast_rms_norm_bf16_vec4, fast_rms_norm_bf16_vec4_size};
    case ComputeKernel::FastRmsNormBF16Sg:
      return {fast_rms_norm_bf16_sg, fast_rms_norm_bf16_sg_size};
    case ComputeKernel::FastRmsNormF16Sg:
      return {fast_rms_norm_f16_sg, fast_rms_norm_f16_sg_size};
    case ComputeKernel::FastAddRmsNormF16Sg:
      return {fast_add_rms_norm_f16_sg, fast_add_rms_norm_f16_sg_size};
    case ComputeKernel::FastAddRmsNormBF16Sg:
      return {fast_add_rms_norm_bf16_sg, fast_add_rms_norm_bf16_sg_size};
    case ComputeKernel::FastRmsNormF16:
      return {fast_rms_norm_f16, fast_rms_norm_f16_size};
    case ComputeKernel::FastRmsNormBF16:
      return {fast_rms_norm_bf16, fast_rms_norm_bf16_size};
    case ComputeKernel::FastRmsNormAppleBF16:
      return {fast_rms_norm_apple_bf16, fast_rms_norm_apple_bf16_size};
    case ComputeKernel::FastRmsNormPair128BF16:
      return {fast_rms_norm_pair128_bf16, fast_rms_norm_pair128_bf16_size};
    case ComputeKernel::FastRmsNormAppleBF16WG128:
      return {fast_rms_norm_apple_bf16_wg128, fast_rms_norm_apple_bf16_wg128_size};
    case ComputeKernel::FastLayerNormF32:
      return {fast_layer_norm_f32, fast_layer_norm_f32_size};
    case ComputeKernel::FastLayerNormF16:
      return {fast_layer_norm_f16, fast_layer_norm_f16_size};
    case ComputeKernel::FastLayerNormBF16:
      return {fast_layer_norm_bf16, fast_layer_norm_bf16_size};
    case ComputeKernel::FastLayerNormF32Sg:
      return {fast_layer_norm_f32_sg, fast_layer_norm_f32_sg_size};
    case ComputeKernel::FastLayerNormF16Sg:
      return {fast_layer_norm_f16_sg, fast_layer_norm_f16_sg_size};
    case ComputeKernel::FastLayerNormBF16Sg:
      return {fast_layer_norm_bf16_sg, fast_layer_norm_bf16_sg_size};
    case ComputeKernel::FastRmsNormVjpDxF32:
      return {fast_rms_norm_vjp_dx_f32, fast_rms_norm_vjp_dx_f32_size};
    case ComputeKernel::FastRmsNormVjpDxF16:
      return {fast_rms_norm_vjp_dx_f16, fast_rms_norm_vjp_dx_f16_size};
    case ComputeKernel::FastRmsNormVjpDxBF16:
      return {fast_rms_norm_vjp_dx_bf16, fast_rms_norm_vjp_dx_bf16_size};
    case ComputeKernel::FastLayerNormVjpDxF32:
      return {fast_layer_norm_vjp_dx_f32, fast_layer_norm_vjp_dx_f32_size};
    case ComputeKernel::FastLayerNormVjpDxF16:
      return {fast_layer_norm_vjp_dx_f16, fast_layer_norm_vjp_dx_f16_size};
    case ComputeKernel::FastLayerNormVjpDxBF16:
      return {fast_layer_norm_vjp_dx_bf16, fast_layer_norm_vjp_dx_bf16_size};
    case ComputeKernel::FastRmsNormVjpDwF32:
      return {fast_rms_norm_vjp_dw_f32, fast_rms_norm_vjp_dw_f32_size};
    case ComputeKernel::FastRmsNormVjpDwF16:
      return {fast_rms_norm_vjp_dw_f16, fast_rms_norm_vjp_dw_f16_size};
    case ComputeKernel::FastRmsNormVjpDwBF16:
      return {fast_rms_norm_vjp_dw_bf16, fast_rms_norm_vjp_dw_bf16_size};
    case ComputeKernel::FastLayerNormVjpDwF32:
      return {fast_layer_norm_vjp_dw_f32, fast_layer_norm_vjp_dw_f32_size};
    case ComputeKernel::FastLayerNormVjpDwF16:
      return {fast_layer_norm_vjp_dw_f16, fast_layer_norm_vjp_dw_f16_size};
    case ComputeKernel::FastLayerNormVjpDwBF16:
      return {fast_layer_norm_vjp_dw_bf16, fast_layer_norm_vjp_dw_bf16_size};
    case ComputeKernel::FastRmsNormVjpDwReduceF32:
      return {
          fast_rms_norm_vjp_dw_reduce_f32,
          fast_rms_norm_vjp_dw_reduce_f32_size};
    case ComputeKernel::FastRmsNormVjpDwReduceF16:
      return {
          fast_rms_norm_vjp_dw_reduce_f16,
          fast_rms_norm_vjp_dw_reduce_f16_size};
    case ComputeKernel::FastRmsNormVjpDwReduceBF16:
      return {
          fast_rms_norm_vjp_dw_reduce_bf16,
          fast_rms_norm_vjp_dw_reduce_bf16_size};
    case ComputeKernel::CrossEntropyVjpF32:
      return {fast_cross_entropy_vjp_f32, fast_cross_entropy_vjp_f32_size};
    case ComputeKernel::CrossEntropyVjpF16:
      return {fast_cross_entropy_vjp_f16, fast_cross_entropy_vjp_f16_size};
    case ComputeKernel::CrossEntropyVjpBF16:
      return {fast_cross_entropy_vjp_bf16, fast_cross_entropy_vjp_bf16_size};
    case ComputeKernel::CrossEntropyF32:
      return {fast_cross_entropy_f32, fast_cross_entropy_f32_size};
    case ComputeKernel::CrossEntropyF16:
      return {fast_cross_entropy_f16, fast_cross_entropy_f16_size};
    case ComputeKernel::FastRopeF32:
      return {fast_rope_f32, fast_rope_f32_size};
    case ComputeKernel::FastRopeF16:
      return {fast_rope_f16, fast_rope_f16_size};
    case ComputeKernel::FastRopeBF16:
      return {fast_rope_bf16, fast_rope_bf16_size};
    case ComputeKernel::FastRopeHalfSplitBF16:
      return {fast_rope_halfsplit_bf16, fast_rope_halfsplit_bf16_size};
    case ComputeKernel::FastRopeHalfSplitF16:
      return {fast_rope_halfsplit_f16, fast_rope_halfsplit_f16_size};
    case ComputeKernel::FastRopeFreqsHalfSplitF16:
      return {fast_rope_freqs_halfsplit_f16, fast_rope_freqs_halfsplit_f16_size};
    case ComputeKernel::FastRopeFreqsHalfSplitBF16:
      return {fast_rope_freqs_halfsplit_bf16, fast_rope_freqs_halfsplit_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvBF16Pf:
      return {
          gated_delta_decode_perrow_pf_conv_bf16,
          gated_delta_decode_perrow_pf_conv_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvBF16PfWide:
      return {
          gated_delta_decode_perrow_pfw_conv_bf16,
          gated_delta_decode_perrow_pfw_conv_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16Pf:
      return {
          gated_delta_decode_perrow_pf_conv_norm_bf16,
          gated_delta_decode_perrow_pf_conv_norm_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16PfWide:
      return {
          gated_delta_decode_perrow_pfw_conv_norm_bf16,
          gated_delta_decode_perrow_pfw_conv_norm_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvBF16PfGqa:
      return {
          gated_delta_decode_perrow_pf_conv_gqa_bf16,
          gated_delta_decode_perrow_pf_conv_gqa_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16PfGqa:
      return {
          gated_delta_decode_perrow_pf_conv_norm_gqa_bf16,
          gated_delta_decode_perrow_pf_conv_norm_gqa_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16PfGqaBurst:
      return {
          gated_delta_decode_perrow_pf_conv_norm_gqa_burst_bf16,
          gated_delta_decode_perrow_pf_conv_norm_gqa_burst_bf16_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16PfGqaBurstWide:
      return {
          gated_delta_decode_perrow_pfw_conv_norm_gqa_burst_bf16,
          gated_delta_decode_perrow_pfw_conv_norm_gqa_burst_bf16_size};
    case ComputeKernel::GatedDeltaDecodeStateBF16:
      return {gated_delta_decode_state_bf16, gated_delta_decode_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodeGqaStateBF16:
      return {gated_delta_decode_gqa_state_bf16, gated_delta_decode_gqa_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodeComposedStateBF16:
      return {gated_delta_decode_composed_state_bf16, gated_delta_decode_composed_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodeUntiledStateBF16:
      return {gated_delta_decode_perrow_state_bf16, gated_delta_decode_perrow_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodeUntiledComposedStateBF16:
      return {gated_delta_decode_perrow_composed_state_bf16, gated_delta_decode_perrow_composed_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodePfStateBF16:
      return {gated_delta_decode_perrow_pf_state_bf16, gated_delta_decode_perrow_pf_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodePfWideStateBF16:
      return {gated_delta_decode_perrow_pfw_state_bf16, gated_delta_decode_perrow_pfw_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodePfComposedStateBF16:
      return {gated_delta_decode_perrow_pf_composed_state_bf16, gated_delta_decode_perrow_pf_composed_state_bf16_size};
    case ComputeKernel::GatedDeltaDecodePfComposedGqaStateBF16:
      return {gated_delta_decode_perrow_pf_composed_gqa_state_bf16, gated_delta_decode_perrow_pf_composed_gqa_state_bf16_size};
    case ComputeKernel::FastRopeFreqsF32:
      return {fast_rope_freqs_f32, fast_rope_freqs_f32_size};
    case ComputeKernel::FastRopeFreqsF16:
      return {fast_rope_freqs_f16, fast_rope_freqs_f16_size};
    case ComputeKernel::FastRopeFreqsBF16:
      return {fast_rope_freqs_bf16, fast_rope_freqs_bf16_size};
    case ComputeKernel::FastRopeNormBF16:
      return {fast_rope_norm_bf16, fast_rope_norm_bf16_size};
    case ComputeKernel::FastRopeNormAppleBF16:
      return {fast_rope_norm_apple_bf16, fast_rope_norm_apple_bf16_size};
    case ComputeKernel::FastRopeNormPairBF16:
      return {fast_rope_norm_pair_bf16, fast_rope_norm_pair_bf16_size};
    case ComputeKernel::FastRopeNormPairAppleBF16:
      return {fast_rope_norm_pair_apple_bf16,
              fast_rope_norm_pair_apple_bf16_size};
    case ComputeKernel::FastRopeNormPairBF16W64:
      return {fast_rope_norm_pair_bf16_w64, fast_rope_norm_pair_bf16_w64_size};
    case ComputeKernel::FastRopeNormPairSg128BF16:
      return {fast_rope_norm_pair_sg128_bf16,
              fast_rope_norm_pair_sg128_bf16_size};
    case ComputeKernel::FastRopeNormSg128BF16:
      return {fast_rope_norm_sg128_bf16, fast_rope_norm_sg128_bf16_size};
    case ComputeKernel::SdpaDecodeOnlineSg32BF16Hd128:
      return {sdpa_decode_online_sg32_bf16_hd128,
              sdpa_decode_online_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineMaskSinksSg32BF16Hd128:
      return {sdpa_decode_online_mask_sinks_sg32_bf16_hd128,
              sdpa_decode_online_mask_sinks_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineQ8MaskSinksSg32BF16Hd128:
      return {sdpa_decode_online_q8_mask_sinks_sg32_bf16_hd128,
              sdpa_decode_online_q8_mask_sinks_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128:
      return {sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128,
              sdpa_decode_online_q4_mask_sinks_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg32BF16Hd128:
      return {sdpa_decode_kvarn_k4v2_sg32_bf16_hd128,
              sdpa_decode_kvarn_k4v2_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg8BF16Hd128:
      return {sdpa_decode_kvarn_k4v2_sg8_bf16_hd128,
              sdpa_decode_kvarn_k4v2_sg8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeKvarnK4V2Sg16BF16Hd128:
      return {sdpa_decode_kvarn_k4v2_sg16_bf16_hd128,
              sdpa_decode_kvarn_k4v2_sg16_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128:
      return {sdpa_decode_online_rope_sg32_bf16_hd128,
              sdpa_decode_online_rope_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13C:
      return {sdpa_decode_online_rope_sg32_bf16_hd128_g13c,
              sdpa_decode_online_rope_sg32_bf16_hd128_g13c_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4:
      return {sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b4,
              sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b4_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB6:
      return {sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b6,
              sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b6_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8:
      return {sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b8,
              sdpa_decode_online_rope_sg32_bf16_hd128_g13c_b8_size};
    case ComputeKernel::SdpaDecodeOnlineSg32BF16Hd256:
      return {sdpa_decode_online_sg32_bf16_hd256,
              sdpa_decode_online_sg32_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeIndexedSg32BF16Hd256:
      return {sdpa_decode_indexed_sg32_bf16_hd256,
              sdpa_decode_indexed_sg32_bf16_hd256_size};
    case ComputeKernel::IndexerScoreRowBF16:
      return {indexer_score_row_bf16, indexer_score_row_bf16_size};
    case ComputeKernel::IndexerScoreRowF32:
      return {indexer_score_row_f32, indexer_score_row_f32_size};
    case ComputeKernel::IndexerScoreBF16:
      return {indexer_score_bf16, indexer_score_bf16_size};
    case ComputeKernel::IndexerScoreF32:
      return {indexer_score_f32, indexer_score_f32_size};
    case ComputeKernel::IndexerExpand:
      return {indexer_expand, indexer_expand_size};
    case ComputeKernel::SdpaDecodeOnlineSg16BF16Hd256:
      return {sdpa_decode_online_sg16_bf16_hd256,
              sdpa_decode_online_sg16_bf16_hd256_size};
    case ComputeKernel::FastRopeNormBF16W128:
      return {fast_rope_norm_bf16_w128, fast_rope_norm_bf16_w128_size};
    case ComputeKernel::FastRopeNormAppleBF16W128:
      return {fast_rope_norm_apple_bf16_w128, fast_rope_norm_apple_bf16_w128_size};

    case ComputeKernel::CrossEntropyBF16:
      return {fast_cross_entropy_bf16, fast_cross_entropy_bf16_size};
    case ComputeKernel::Fp8ToF32:
      return {fp8_to_f32, fp8_to_f32_size};
    case ComputeKernel::Fp8ToF16:
      return {fp8_to_f16, fp8_to_f16_size};
    case ComputeKernel::Fp8ToBF16:
      return {fp8_to_bf16, fp8_to_bf16_size};
    case ComputeKernel::Fp8FromF32:
      return {fp8_from_f32, fp8_from_f32_size};
    case ComputeKernel::Fp8FromF16:
      return {fp8_from_f16, fp8_from_f16_size};
    case ComputeKernel::Fp8FromBF16:
      return {fp8_from_bf16, fp8_from_bf16_size};
    // Wave 7: linear algebra kernels.
    case ComputeKernel::LinalgCholeskyF32:
      return {linalg_cholesky_f32, linalg_cholesky_f32_size};
    case ComputeKernel::LinalgInverseF32:
      return {linalg_inverse_f32, linalg_inverse_f32_size};
    case ComputeKernel::LinalgInverseF32G18:
      return {linalg_inverse_f32_g18, linalg_inverse_f32_g18_size};
    case ComputeKernel::LinalgLuF32:
      return {linalg_lu_f32, linalg_lu_f32_size};
    case ComputeKernel::LinalgQrF32:
      return {linalg_qr_f32, linalg_qr_f32_size};
    case ComputeKernel::LinalgQrF32G18:
      return {linalg_qr_f32_g18, linalg_qr_f32_g18_size};
    case ComputeKernel::LinalgEighF32:
      return {linalg_eigh_f32, linalg_eigh_f32_size};
    case ComputeKernel::LinalgSvdF32:
      return {linalg_svd_f32, linalg_svd_f32_size};
    case ComputeKernel::LinalgEigF32:
      return {linalg_eig_f32, linalg_eig_f32_size};
    case ComputeKernel::LinalgEigF32G18:
      return {linalg_eig_f32_g18, linalg_eig_f32_g18_size};
    case ComputeKernel::LinalgSvdFinalizeF32:
      return {linalg_svd_finalize_f32, linalg_svd_finalize_f32_size};
    // Complex64Transport: complex64 transport and elementwise. See
    // the enum comment in compute.h for the vec2 element layout.
    case ComputeKernel::ComplexElementwise:
      return {complex_elementwise, complex_elementwise_size};
    case ComputeKernel::ComplexReal:
      return {complex_real, complex_real_size};
    case ComputeKernel::ComplexImag:
      return {complex_imag, complex_imag_size};
    case ComputeKernel::ComplexAbs:
      return {complex_abs, complex_abs_size};
    case ComputeKernel::ComplexAbsAsComplex:
      return {complex_abs_as_complex, complex_abs_as_complex_size};
    case ComputeKernel::CastF32Complex64:
      return {cast_f32_c64, cast_f32_c64_size};
    case ComputeKernel::CastI32Complex64:
      return {cast_i32_c64, cast_i32_c64_size};
    case ComputeKernel::CastU32Complex64:
      return {cast_u32_c64, cast_u32_c64_size};
    case ComputeKernel::CastBoolComplex64:
      return {cast_bool_c64, cast_bool_c64_size};
    case ComputeKernel::CastIntW1W1:
      return {cast_int_w1_w1, cast_int_w1_w1_size};
    case ComputeKernel::CastIntW1W2:
      return {cast_int_w1_w2, cast_int_w1_w2_size};
    case ComputeKernel::CastIntW1W4:
      return {cast_int_w1_w4, cast_int_w1_w4_size};
    case ComputeKernel::CastIntW1W8:
      return {cast_int_w1_w8, cast_int_w1_w8_size};
    case ComputeKernel::CastIntW2W1:
      return {cast_int_w2_w1, cast_int_w2_w1_size};
    case ComputeKernel::CastIntW2W2:
      return {cast_int_w2_w2, cast_int_w2_w2_size};
    case ComputeKernel::CastIntW2W4:
      return {cast_int_w2_w4, cast_int_w2_w4_size};
    case ComputeKernel::CastIntW2W8:
      return {cast_int_w2_w8, cast_int_w2_w8_size};
    case ComputeKernel::CastIntW4W1:
      return {cast_int_w4_w1, cast_int_w4_w1_size};
    case ComputeKernel::CastIntW4W2:
      return {cast_int_w4_w2, cast_int_w4_w2_size};
    case ComputeKernel::CastIntW4W4:
      return {cast_int_w4_w4, cast_int_w4_w4_size};
    case ComputeKernel::CastIntW4W8:
      return {cast_int_w4_w8, cast_int_w4_w8_size};
    case ComputeKernel::CastIntW8W1:
      return {cast_int_w8_w1, cast_int_w8_w1_size};
    case ComputeKernel::CastIntW8W2:
      return {cast_int_w8_w2, cast_int_w8_w2_size};
    case ComputeKernel::CastIntW8W4:
      return {cast_int_w8_w4, cast_int_w8_w4_size};
    case ComputeKernel::CastIntW8W8:
      return {cast_int_w8_w8, cast_int_w8_w8_size};
    case ComputeKernel::CastF16Complex64:
      return {cast_f16_c64, cast_f16_c64_size};
    case ComputeKernel::CastBF16Complex64:
      return {cast_bf16_c64, cast_bf16_c64_size};
    case ComputeKernel::CastComplex64F32:
      return {cast_c64_f32, cast_c64_f32_size};
    case ComputeKernel::FillComplex64:
      return {fill_c64, fill_c64_size};
    case ComputeKernel::FillU64:
      return {fill_u64, fill_u64_size};
    case ComputeKernel::FillU16:
      return {fill_u16, fill_u16_size};
    case ComputeKernel::CompareU64:
      return {compare_u64, compare_u64_size};
    case ComputeKernel::ElementwiseI8:
      return {elementwise_i8, elementwise_i8_size};
    case ComputeKernel::ElementwiseU8:
      return {elementwise_u8, elementwise_u8_size};
    case ComputeKernel::ElementwiseI16:
      return {elementwise_i16, elementwise_i16_size};
    case ComputeKernel::ElementwiseU16:
      return {elementwise_u16, elementwise_u16_size};
    case ComputeKernel::ElementwiseI64:
      return {elementwise_i64, elementwise_i64_size};
    case ComputeKernel::ElementwiseU64:
      return {elementwise_u64, elementwise_u64_size};
    case ComputeKernel::CompareI8:
      return {compare_i8, compare_i8_size};
    case ComputeKernel::CompareU8:
      return {compare_u8, compare_u8_size};
    case ComputeKernel::CompareI16:
      return {compare_i16, compare_i16_size};
    case ComputeKernel::CompareU16:
      return {compare_u16, compare_u16_size};
    case ComputeKernel::ScatterU8:
      return {scatter_u8, scatter_u8_size};
    case ComputeKernel::ScatterI8:
      return {scatter_i8, scatter_i8_size};
    case ComputeKernel::ScatterU16:
      return {scatter_u16, scatter_u16_size};
    case ComputeKernel::ScatterI16:
      return {scatter_i16, scatter_i16_size};
    case ComputeKernel::ScatterMultiU8:
      return {scatter_multi_u8, scatter_multi_u8_size};
    case ComputeKernel::ScatterMultiI8:
      return {scatter_multi_i8, scatter_multi_i8_size};
    case ComputeKernel::ScatterMultiU16:
      return {scatter_multi_u16, scatter_multi_u16_size};
    case ComputeKernel::ScatterMultiI16:
      return {scatter_multi_i16, scatter_multi_i16_size};
    case ComputeKernel::ScatterTripleU8:
      return {scatter_triple_u8, scatter_triple_u8_size};
    case ComputeKernel::ScatterTripleI8:
      return {scatter_triple_i8, scatter_triple_i8_size};
    case ComputeKernel::ScatterTripleU16:
      return {scatter_triple_u16, scatter_triple_u16_size};
    case ComputeKernel::ScatterTripleI16:
      return {scatter_triple_i16, scatter_triple_i16_size};
    case ComputeKernel::CopyGeneralComplex64:
      return {copy_general_c64, copy_general_c64_size};
    case ComputeKernel::ScatterFAddF32:
      return {scatter_fadd_f32, scatter_fadd_f32_size};
    case ComputeKernel::ScatterFAddF16:
      return {scatter_fadd_f16, scatter_fadd_f16_size};
    case ComputeKernel::ScatterFAddBF16:
      return {scatter_fadd_bf16, scatter_fadd_bf16_size};
    case ComputeKernel::ScatterFAddMultiF32:
      return {scatter_fadd_multi_f32, scatter_fadd_multi_f32_size};
    case ComputeKernel::ScatterFAddTripleF32:
      return {scatter_fadd_triple_f32, scatter_fadd_triple_f32_size};
    case ComputeKernel::ScatterFAddGeneralF32:
      return {scatter_fadd_general_f32, scatter_fadd_general_f32_size};
    case ComputeKernel::ScatterFCasF32:
      return {scatter_fcas_f32, scatter_fcas_f32_size};
    case ComputeKernel::ScatterFCasF16:
      return {scatter_fcas_f16, scatter_fcas_f16_size};
    case ComputeKernel::ScatterFCasBF16:
      return {scatter_fcas_bf16, scatter_fcas_bf16_size};
    case ComputeKernel::ScatterFCasMultiF32:
      return {scatter_fcas_multi_f32, scatter_fcas_multi_f32_size};
    case ComputeKernel::ScatterFCasTripleF32:
      return {scatter_fcas_triple_f32, scatter_fcas_triple_f32_size};
    case ComputeKernel::ScatterFCasGeneralF32:
      return {scatter_fcas_general_f32, scatter_fcas_general_f32_size};
    case ComputeKernel::ScatterBool:
      return {scatter_bool, scatter_bool_size};
    case ComputeKernel::ScatterBoolMulti:
      return {scatter_bool_multi, scatter_bool_multi_size};
    case ComputeKernel::ScatterAxisFAddF32:
      return {scatter_axis_fadd_f32, scatter_axis_fadd_f32_size};
    case ComputeKernel::ScatterAxisFAddF16:
      return {scatter_axis_fadd_f16, scatter_axis_fadd_f16_size};
    case ComputeKernel::ScatterAxisFAddBF16:
      return {scatter_axis_fadd_bf16, scatter_axis_fadd_bf16_size};
    case ComputeKernel::ScatterAxisFCasF32:
      return {scatter_axis_fcas_f32, scatter_axis_fcas_f32_size};
    case ComputeKernel::ScatterAxisFCasF16:
      return {scatter_axis_fcas_f16, scatter_axis_fcas_f16_size};
    case ComputeKernel::ScatterAxisFCasBF16:
      return {scatter_axis_fcas_bf16, scatter_axis_fcas_bf16_size};
    case ComputeKernel::ScatterAxisBool:
      return {scatter_axis_bool, scatter_axis_bool_size};
    case ComputeKernel::QmmVecF32:
      return {qmm_vec_f32, qmm_vec_f32_size};
    case ComputeKernel::QmmVecF16:
      return {qmm_vec_f16, qmm_vec_f16_size};
    case ComputeKernel::QmmVecBF16:
      return {qmm_vec_bf16, qmm_vec_bf16_size};
    case ComputeKernel::QmmVecSubgroupF32:
      return {qmm_vec_subgroup_f32, qmm_vec_subgroup_f32_size};
    case ComputeKernel::QmmVecSubgroupF16:
      return {qmm_vec_subgroup_f16, qmm_vec_subgroup_f16_size};
    case ComputeKernel::QmmVecSubgroupBF16:
      return {qmm_vec_subgroup_bf16, qmm_vec_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4WordF32:
      return {qmm_vec_q4_word_f32, qmm_vec_q4_word_f32_size};
    case ComputeKernel::QmmVecQ4WordF16:
      return {qmm_vec_q4_word_f16, qmm_vec_q4_word_f16_size};
    case ComputeKernel::QmmVecQ4WordBF16:
      return {qmm_vec_q4_word_bf16, qmm_vec_q4_word_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupF32:
      return {
          qmm_vec_q4_word_subgroup_f32,
          qmm_vec_q4_word_subgroup_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupF16:
      return {
          qmm_vec_q4_word_subgroup_f16,
          qmm_vec_q4_word_subgroup_f16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupF16R2S4W2:
      return {
          qmm_vec_q4_word_subgroup_f16_r2s4w2,
          qmm_vec_q4_word_subgroup_f16_r2s4w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupF16R2S32W2:
      return {
          qmm_vec_q4_word_subgroup_f16_r2s32w2,
          qmm_vec_q4_word_subgroup_f16_r2s32w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16G128:
      return {
          qmm_vec_q4_word_subgroup_bf16_g128,
          qmm_vec_q4_word_subgroup_bf16_g128_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16:
      return {
          qmm_vec_q4_word_subgroup_bf16,
          qmm_vec_q4_word_subgroup_bf16_size};
    case ComputeKernel::QmmTileF32:
      return {qmm_tile_f32, qmm_tile_f32_size};
    case ComputeKernel::QmmTileF16:
      return {qmm_tile_f16, qmm_tile_f16_size};
    case ComputeKernel::QmmTileRbF16:
      return {qmm_tile_rb_f16, qmm_tile_rb_f16_size};
    case ComputeKernel::QmmTileRbPreciseF16:
      return {qmm_tile_rb_precise_f16, qmm_tile_rb_precise_f16_size};
    case ComputeKernel::QmmPrefillCoopmatF16:
      return {qmm_coopmat_f16, qmm_coopmat_f16_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16:
      return {qmm_coopmat_m16_f16, qmm_coopmat_m16_f16_size};
    case ComputeKernel::QmmPrefillCoopmatBF16:
      return {qmm_coopmat_bf16, qmm_coopmat_bf16_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16:
      return {qmm_coopmat_c16_bf16, qmm_coopmat_c16_bf16_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16K32:
      return {qmm_coopmat_c16_bf16_k32, qmm_coopmat_c16_bf16_k32_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16K64:
      return {qmm_coopmat_c16_bf16_k64, qmm_coopmat_c16_bf16_k64_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M64:
      return {qmm_coopmat_c16_bf16_m64, qmm_coopmat_c16_bf16_m64_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M64K32:
      return {
          qmm_coopmat_c16_bf16_m64_k32,
          qmm_coopmat_c16_bf16_m64_k32_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M64K64:
      return {
          qmm_coopmat_c16_bf16_m64_k64,
          qmm_coopmat_c16_bf16_m64_k64_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M128:
      return {
          qmm_coopmat_c16_bf16_m128, qmm_coopmat_c16_bf16_m128_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K32:
      return {
          qmm_coopmat_c16_bf16_m128_k32,
          qmm_coopmat_c16_bf16_m128_k32_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K64:
      return {
          qmm_coopmat_c16_bf16_m128_k64,
          qmm_coopmat_c16_bf16_m128_k64_size};
    case ComputeKernel::QmmPrefillCoopmat16BF16M128K32N64:
      return {
          qmm_coopmat_c16_bf16_m128_k32_n64,
          qmm_coopmat_c16_bf16_m128_k32_n64_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16:
      return {qmm_coopmat_m16_bf16, qmm_coopmat_m16_bf16_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32:
      return {qmm_coopmat_x32, qmm_coopmat_x32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32:
      return {qmm_coopmat_m16_x32, qmm_coopmat_m16_x32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullN:
      return {qmm_coopmat_x32_fn, qmm_coopmat_x32_fn_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullN:
      return {qmm_coopmat_m16_x32_fn, qmm_coopmat_m16_x32_fn_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNLdsPad:
      return {
          qmm_coopmat_m16_x32_fn_ldspad,
          qmm_coopmat_m16_x32_fn_ldspad_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNChunk:
      return {
          qmm_coopmat_m16_x32_fn_chunk,
          qmm_coopmat_m16_x32_fn_chunk_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNChunkPad:
      return {
          qmm_coopmat_m16_x32_fn_chunk_pad,
          qmm_coopmat_m16_x32_fn_chunk_pad_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullN:
      return {qmm_coopmat_xbf16_fn, qmm_coopmat_xbf16_fn_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullN:
      return {
          qmm_coopmat_m16_xbf16_fn, qmm_coopmat_m16_xbf16_fn_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullNQ4G32:
      return {
          qmm_coopmat_xbf16_fn_q4g32, qmm_coopmat_xbf16_fn_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullNQ4G32:
      return {
          qmm_coopmat_m16_xbf16_fn_q4g32,
          qmm_coopmat_m16_xbf16_fn_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPad:
      return {
          qmm_coopmat_sg4_x32_fn_g4_pad_xbf16,
          qmm_coopmat_sg4_x32_fn_g4_pad_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK32:
      return {
          qmm_coopmat_sg4_x32_fn_g4_pad_k32_xbf16,
          qmm_coopmat_sg4_x32_fn_g4_pad_k32_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16Xbf16FullNLdsPadK64:
      return {
          qmm_coopmat_sg4_x32_fn_g4_pad_k64_xbf16,
          qmm_coopmat_sg4_x32_fn_g4_pad_k64_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPad:
      return {
          qmm_coopmat_m64_x32_fn_g4_pad_xbf16,
          qmm_coopmat_m64_x32_fn_g4_pad_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16Xbf16FullNLdsPadK32:
      return {
          qmm_coopmat_m64_x32_fn_g4_pad_k32_xbf16,
          qmm_coopmat_m64_x32_fn_g4_pad_k32_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16Xbf16FullNLdsPadK32:
      return {
          qmm_coopmat_sg8_x32_fn_g4_pad_k32_xbf16,
          qmm_coopmat_sg8_x32_fn_g4_pad_k32_xbf16_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullNQ8G64:
      return {qmm_coopmat_xbf16_fn_q8g64, qmm_coopmat_xbf16_fn_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G64:
      return {
          qmm_coopmat_m16_xbf16_fn_q8g64,
          qmm_coopmat_m16_xbf16_fn_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullNQ8G32:
      return {qmm_coopmat_xbf16_fn_q8g32, qmm_coopmat_xbf16_fn_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G32:
      return {
          qmm_coopmat_m16_xbf16_fn_q8g32,
          qmm_coopmat_m16_xbf16_fn_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16FullNQ8G128:
      return {
          qmm_coopmat_xbf16_fn_q8g128, qmm_coopmat_xbf16_fn_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16FullNQ8G128:
      return {
          qmm_coopmat_m16_xbf16_fn_q8g128,
          qmm_coopmat_m16_xbf16_fn_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16Q8G64:
      return {qmm_coopmat_xbf16_q8g64, qmm_coopmat_xbf16_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16Q8G64:
      return {
          qmm_coopmat_m16_xbf16_q8g64, qmm_coopmat_m16_xbf16_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16Q8G32:
      return {qmm_coopmat_xbf16_q8g32, qmm_coopmat_xbf16_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16Q8G32:
      return {
          qmm_coopmat_m16_xbf16_q8g32, qmm_coopmat_m16_xbf16_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16Xbf16Q8G128:
      return {qmm_coopmat_xbf16_q8g128, qmm_coopmat_xbf16_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16Xbf16Q8G128:
      return {
          qmm_coopmat_m16_xbf16_q8g128,
          qmm_coopmat_m16_xbf16_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterSwap:
      return {qmm_coopmat_x32_fn_rswap, qmm_coopmat_x32_fn_rswap_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG2:
      return {qmm_coopmat_x32_fn_g2, qmm_coopmat_x32_fn_g2_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG4:
      return {qmm_coopmat_x32_fn_g4, qmm_coopmat_x32_fn_g4_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNRasterG8:
      return {qmm_coopmat_x32_fn_g8, qmm_coopmat_x32_fn_g8_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNTwoN:
      return {qmm_coopmat_x32_fn_twon, qmm_coopmat_x32_fn_twon_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNChunk:
      return {qmm_coopmat_x32_fn_g4_chunk, qmm_coopmat_x32_fn_g4_chunk_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPad:
      return {qmm_coopmat_x32_fn_g4_pad, qmm_coopmat_x32_fn_g4_pad_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNChunkPad:
      return {qmm_coopmat_x32_fn_g4_chunk_pad,
              qmm_coopmat_x32_fn_g4_chunk_pad_size};
    case ComputeKernel::GatedDeltaDecodeBF16:
      return {gated_delta_decode_bf16, gated_delta_decode_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16Pf:
      return {
          gated_delta_decode_perrow_pf_bf16,
          gated_delta_decode_perrow_pf_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16Untiled:
      return {
          gated_delta_decode_perrow_bf16,
          gated_delta_decode_perrow_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16Composed:
      return {
          gated_delta_decode_composed_bf16,
          gated_delta_decode_composed_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16Gqa:
      return {
          gated_delta_decode_gqa_bf16,
          gated_delta_decode_gqa_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16PfComposed:
      return {
          gated_delta_decode_perrow_pf_composed_bf16,
          gated_delta_decode_perrow_pf_composed_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16PfWide:
      return {
          gated_delta_decode_perrow_pfw_bf16,
          gated_delta_decode_perrow_pfw_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16PfComposedGqa:
      return {
          gated_delta_decode_perrow_pf_composed_gqa_bf16,
          gated_delta_decode_perrow_pf_composed_gqa_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16UntiledComposed:
      return {
          gated_delta_decode_perrow_composed_bf16,
          gated_delta_decode_perrow_composed_bf16_size};
    case ComputeKernel::GatedDeltaPrefillBF16:
      return {gated_delta_prefill_bf16, gated_delta_prefill_bf16_size};
    case ComputeKernel::GatedDeltaPrefillLegacyBF16:
      return {
          gated_delta_prefill_legacy_bf16,
          gated_delta_prefill_legacy_bf16_size};
    case ComputeKernel::GatedDeltaProductBF16:
      return {gated_delta_product_bf16, gated_delta_product_bf16_size};
    case ComputeKernel::GatedDeltaProductK64BF16:
      return {
          gated_delta_product_k64_bf16, gated_delta_product_k64_bf16_size};
    case ComputeKernel::GatedDeltaProductWyPrepBF16:
      return {
          gated_delta_product_wy_prep_bf16,
          gated_delta_product_wy_prep_bf16_size};
    case ComputeKernel::GatedDeltaProductWyScanBF16:
      return {
          gated_delta_product_wy_scan_bf16,
          gated_delta_product_wy_scan_bf16_size};
    case ComputeKernel::GatedDeltaProductWyOutBF16:
      return {
          gated_delta_product_wy_out_bf16,
          gated_delta_product_wy_out_bf16_size};
    case ComputeKernel::GatedDeltaProductWyPrepK64BF16:
      return {
          gated_delta_product_wy_prep_k64_bf16,
          gated_delta_product_wy_prep_k64_bf16_size};
    case ComputeKernel::GatedDeltaProductWyScanK64BF16:
      return {
          gated_delta_product_wy_scan_k64_bf16,
          gated_delta_product_wy_scan_k64_bf16_size};
    case ComputeKernel::GatedDeltaProductWyOutK64BF16:
      return {
          gated_delta_product_wy_out_k64_bf16,
          gated_delta_product_wy_out_k64_bf16_size};
    case ComputeKernel::GatedDeltaPrefillCoopmatBF16:
      return {
          gated_delta_prefill_coopmat_bf16,
          gated_delta_prefill_coopmat_bf16_size};
    case ComputeKernel::GatedDeltaPrefillCoopmatBatchBF16:
      return {
          gated_delta_prefill_coopmat_batch_bf16,
          gated_delta_prefill_coopmat_batch_bf16_size};
    case ComputeKernel::GatedDeltaPrefillCoopmatSplitPrepBF16:
      return {
          gated_delta_prefill_coopmat_split_prep_bf16,
          gated_delta_prefill_coopmat_split_prep_bf16_size};
    case ComputeKernel::GatedDeltaPrefillCoopmatSplitWalkBF16:
      return {
          gated_delta_prefill_coopmat_split_walk_bf16,
          gated_delta_prefill_coopmat_split_walk_bf16_size};
    case ComputeKernel::GatedDeltaPrefillKktqkt:
      return {
          gated_delta_prefill_kktqkt,
          gated_delta_prefill_kktqkt_size};
    case ComputeKernel::GatedDeltaPrefillCoopmatHoistBF16:
      return {
          gated_delta_prefill_coopmat_hoist_bf16,
          gated_delta_prefill_coopmat_hoist_bf16_size};
    case ComputeKernel::GatedDeltaPrefillRecur32BF16:
      return {
          gated_delta_prefill_recur32_bf16,
          gated_delta_prefill_recur32_bf16_size};
    case ComputeKernel::GatedDeltaPrefillRecur8BF16:
      return {
          gated_delta_prefill_recur8_bf16,
          gated_delta_prefill_recur8_bf16_size};
    case ComputeKernel::GatedDeltaPrefillRecur8R2BF16:
      return {
          gated_delta_prefill_recur8_r2_bf16,
          gated_delta_prefill_recur8_r2_bf16_size};
    case ComputeKernel::GatedDeltaPrefillRecur8StagedBF16:
      return {
          gated_delta_prefill_recur8_staged_bf16,
          gated_delta_prefill_recur8_staged_bf16_size};
    case ComputeKernel::FastNormGatedBF16:
      return {fast_norm_gated_bf16, fast_norm_gated_bf16_size};
    case ComputeKernel::FastNormGatedAppleBF16:
      return {fast_norm_gated_apple_bf16, fast_norm_gated_apple_bf16_size};
    case ComputeKernel::FastNormGatedOnlyBF16:
      return {fast_norm_gated_only_bf16, fast_norm_gated_only_bf16_size};
    case ComputeKernel::FastNormGatedOnlyAppleBF16:
      return {fast_norm_gated_only_apple_bf16,
              fast_norm_gated_only_apple_bf16_size};
    case ComputeKernel::FastNormGatedSg128BF16:
      return {fast_norm_gated_sg128_bf16, fast_norm_gated_sg128_bf16_size};
    case ComputeKernel::FastNormGatedOnlySg128BF16:
      return {fast_norm_gated_only_sg128_bf16,
              fast_norm_gated_only_sg128_bf16_size};
    case ComputeKernel::GdnConvDecodeBF16:
      return {gdn_conv_decode_bf16, gdn_conv_decode_bf16_size};
    case ComputeKernel::GdnConvDecodeAppleBF16:
      return {gdn_conv_decode_apple_bf16, gdn_conv_decode_apple_bf16_size};
    case ComputeKernel::QmmVecGreedyBF16:
      return {qmm_vec_greedy_bf16, qmm_vec_greedy_bf16_size};
    case ComputeKernel::QmmVecGreedyWordBF16:
      return {qmm_vec_greedy_word_bf16, qmm_vec_greedy_word_bf16_size};
    case ComputeKernel::BonsaiQ1QmvSubgroupF32:
      return {bonsai_q1_qmv_subgroup_f32, bonsai_q1_qmv_subgroup_f32_size};
    case ComputeKernel::BonsaiQ1QmvSubgroupF16:
      return {bonsai_q1_qmv_subgroup_f16, bonsai_q1_qmv_subgroup_f16_size};
    case ComputeKernel::BonsaiQ1QmvSubgroupBF16:
      return {bonsai_q1_qmv_subgroup_bf16,
              bonsai_q1_qmv_subgroup_bf16_size};
    case ComputeKernel::BonsaiQ1QmvTreeF32:
      return {bonsai_q1_qmv_tree_f32, bonsai_q1_qmv_tree_f32_size};
    case ComputeKernel::BonsaiQ1QmvTreeF16:
      return {bonsai_q1_qmv_tree_f16, bonsai_q1_qmv_tree_f16_size};
    case ComputeKernel::BonsaiQ1QmvTreeBF16:
      return {bonsai_q1_qmv_tree_bf16, bonsai_q1_qmv_tree_bf16_size};
    case ComputeKernel::BonsaiQ1DequantF32:
      return {bonsai_q1_dequant_f32, bonsai_q1_dequant_f32_size};
    case ComputeKernel::BonsaiQ1DequantF16:
      return {bonsai_q1_dequant_f16, bonsai_q1_dequant_f16_size};
    case ComputeKernel::BonsaiQ1DequantBF16:
      return {bonsai_q1_dequant_bf16, bonsai_q1_dequant_bf16_size};
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R2:
      return {bonsai_qmv_wide_subgroup_bf16_r2,
              bonsai_qmv_wide_subgroup_bf16_r2_size};
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R3:
      return {bonsai_qmv_wide_subgroup_bf16_r3,
              bonsai_qmv_wide_subgroup_bf16_r3_size};
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R4:
      return {bonsai_qmv_wide_subgroup_bf16_r4,
              bonsai_qmv_wide_subgroup_bf16_r4_size};
    case ComputeKernel::BonsaiQmvWideSubgroupBF16R5:
      return {bonsai_qmv_wide_subgroup_bf16_r5,
              bonsai_qmv_wide_subgroup_bf16_r5_size};
    case ComputeKernel::BonsaiQmvWideSubgroupF16R2:
      return {bonsai_qmv_wide_subgroup_f16_r2,
              bonsai_qmv_wide_subgroup_f16_r2_size};
    case ComputeKernel::BonsaiQmvWideSubgroupF16R3:
      return {bonsai_qmv_wide_subgroup_f16_r3,
              bonsai_qmv_wide_subgroup_f16_r3_size};
    case ComputeKernel::BonsaiQmvWideSubgroupF16R4:
      return {bonsai_qmv_wide_subgroup_f16_r4,
              bonsai_qmv_wide_subgroup_f16_r4_size};
    case ComputeKernel::BonsaiQmvWideSubgroupF16R5:
      return {bonsai_qmv_wide_subgroup_f16_r5,
              bonsai_qmv_wide_subgroup_f16_r5_size};
    case ComputeKernel::QmmPrefillFmaF16:
      return {qmm_fma_f16, qmm_fma_f16_size};
    case ComputeKernel::MatmulBF16Coopmat:
      return {matmul_f32_coopmat_bf16, matmul_f32_coopmat_bf16_size};
    case ComputeKernel::QmmPrefillFmaPreciseF16:
      return {qmm_fma_precise_f16, qmm_fma_precise_f16_size};
    case ComputeKernel::QmmPrefillFmaBF16:
      return {qmm_fma_bf16, qmm_fma_bf16_size};
    case ComputeKernel::QmmPrefillFmaPreciseBF16:
      return {qmm_fma_precise_bf16, qmm_fma_precise_bf16_size};
    case ComputeKernel::QmmPrefillFmaRows8BF16:
      return {qmm_fma_bf16_rows8, qmm_fma_bf16_rows8_size};
    case ComputeKernel::QmmPrefillFmaRows4BF16:
      return {qmm_fma_bf16_rows4, qmm_fma_bf16_rows4_size};
    case ComputeKernel::MatmulBf16Fma:
      return {matmul_fma_bf16, matmul_fma_bf16_size};
    case ComputeKernel::MatmulBf16Bm32:
      return {matmul_bm32_bf16, matmul_bm32_bf16_size};
    case ComputeKernel::QmmTileBF16:
      return {qmm_tile_bf16, qmm_tile_bf16_size};
    case ComputeKernel::FusedChainF32:
      return {fused_chain_f32, fused_chain_f32_size};
    case ComputeKernel::FusedChainF16:
      return {fused_chain_f16, fused_chain_f16_size};
    case ComputeKernel::QuantizeFpF32:
      return {quantize_fp_f32, quantize_fp_f32_size};
    case ComputeKernel::FusedChainBF16:
      return {fused_chain_bf16, fused_chain_bf16_size};
    case ComputeKernel::FusedChainF32L128:
      return {fused_chain_f32_l128, fused_chain_f32_l128_size};
    case ComputeKernel::FusedChainF16L128:
      return {fused_chain_f16_l128, fused_chain_f16_l128_size};
    case ComputeKernel::FusedChainBF16L128:
      return {fused_chain_bf16_l128, fused_chain_bf16_l128_size};
    case ComputeKernel::FusedChainF32ToBF16:
      return {fused_chain_f32_to_bf16, fused_chain_f32_to_bf16_size};
    case ComputeKernel::FusedChainF32ToBF16L128:
      return {fused_chain_f32_to_bf16_l128, fused_chain_f32_to_bf16_l128_size};
    case ComputeKernel::BinaryVecF16:
      return {binary_vec_f16, binary_vec_f16_size};
    case ComputeKernel::BinaryVecBF16:
      return {binary_vec_bf16, binary_vec_bf16_size};
    case ComputeKernel::BinarySimpleF32:
      return {binary_simple_f32, binary_simple_f32_size};
    case ComputeKernel::BinarySimpleF16:
      return {binary_simple_f16, binary_simple_f16_size};
    case ComputeKernel::BinarySimpleBF16:
      return {binary_simple_bf16, binary_simple_bf16_size};
    case ComputeKernel::UnaryVecF16:
      return {unary_vec_f16, unary_vec_f16_size};
    case ComputeKernel::UnaryVecBF16:
      return {unary_vec_bf16, unary_vec_bf16_size};
    case ComputeKernel::MatmulRbF16:
      return {matmul_rb_f16, matmul_rb_f16_size};
    case ComputeKernel::MatmulRbF32:
      return {matmul_rb_f32, matmul_rb_f32_size};
    case ComputeKernel::SwigluF16:
      return {swiglu_f16, swiglu_f16_size};
    case ComputeKernel::SwigluBF16:
      return {swiglu_bf16, swiglu_bf16_size};
    case ComputeKernel::SiluF16:
      return {silu_f16, silu_f16_size};
    case ComputeKernel::SiluBF16:
      return {silu_bf16, silu_bf16_size};
    case ComputeKernel::ConvDw1dF32:
      return {conv_dw1d_f32, conv_dw1d_f32_size};
    case ComputeKernel::ConvDw1dF16:
      return {conv_dw1d_f16, conv_dw1d_f16_size};
    case ComputeKernel::ConvDw1dBF16:
      return {conv_dw1d_bf16, conv_dw1d_bf16_size};
    case ComputeKernel::ConvDw2dF32:
      return {conv_dw2d_f32, conv_dw2d_f32_size};
    case ComputeKernel::ConvDw2dF16:
      return {conv_dw2d_f16, conv_dw2d_f16_size};
    case ComputeKernel::ConvDw2dBF16:
      return {conv_dw2d_bf16, conv_dw2d_bf16_size};
    case ComputeKernel::ConvTranspose1dOlaF32:
      return {conv_transpose1d_ola_f32, conv_transpose1d_ola_f32_size};
    case ComputeKernel::ConvTranspose1dOlaF16:
      return {conv_transpose1d_ola_f16, conv_transpose1d_ola_f16_size};
    case ComputeKernel::ConvTranspose1dOlaBF16:
      return {conv_transpose1d_ola_bf16, conv_transpose1d_ola_bf16_size};
    case ComputeKernel::ConvTranspose2dOlaF16:
      return {conv_transpose2d_ola_f16, conv_transpose2d_ola_f16_size};
    case ComputeKernel::MatmulF32CoopmatQkBF16:
      return {matmul_f32_coopmat_qk, matmul_f32_coopmat_qk_size};
    case ComputeKernel::MatmulF32CoopmatPvBF16:
      return {matmul_f32_coopmat_pv, matmul_f32_coopmat_pv_size};
    case ComputeKernel::FastTrioNormF16:
      return {fast_trio_norm_f16, fast_trio_norm_f16_size};
    case ComputeKernel::FastTrioRopePairF16:
      return {fast_trio_rope_pair_f16, fast_trio_rope_pair_f16_size};
    case ComputeKernel::FastTrioSwigluF16:
      return {fast_trio_swiglu_f16, fast_trio_swiglu_f16_size};
    case ComputeKernel::Int8MatmulOp:
      return {int8_matmul, int8_matmul_size};
    case ComputeKernel::Int8MatmulNaiveOp:
      return {int8_matmul_naive, int8_matmul_naive_size};
    case ComputeKernel::Int8MatmulCoopOp:
      return {int8_matmul_coop, int8_matmul_coop_size};
    case ComputeKernel::Int8MatmulCoopI8Op:
      return {int8_matmul_coop_i8, int8_matmul_coop_i8_size};
    case ComputeKernel::Int8MatmulCoopI8V2Op:
      return {int8_matmul_coop_i8_v2, int8_matmul_coop_i8_v2_size};
    case ComputeKernel::Int8MatmulGemvI8Op:
      return {int8_matmul_gemv_i8, int8_matmul_gemv_i8_size};
    case ComputeKernel::Int8MatmulGemvBatch1Op:
      return {int8_matmul_gemv_batch1, int8_matmul_gemv_batch1_size};
    case ComputeKernel::Int8MatmulGemvBatch2Op:
      return {int8_matmul_gemv_batch2, int8_matmul_gemv_batch2_size};
    case ComputeKernel::Int8MatmulGemvBatch3Op:
      return {int8_matmul_gemv_batch3, int8_matmul_gemv_batch3_size};
    case ComputeKernel::Int8MatmulGemvBatch4Op:
      return {int8_matmul_gemv_batch4, int8_matmul_gemv_batch4_size};
    case ComputeKernel::Int8MatmulGemvBatch5Op:
      return {int8_matmul_gemv_batch5, int8_matmul_gemv_batch5_size};
    case ComputeKernel::Int8MatmulGemvBatch6Op:
      return {int8_matmul_gemv_batch6, int8_matmul_gemv_batch6_size};
    case ComputeKernel::Int8MatmulGemvBatch7Op:
      return {int8_matmul_gemv_batch7, int8_matmul_gemv_batch7_size};
    case ComputeKernel::Int8MatmulGemvBatch8Op:
      return {int8_matmul_gemv_batch8, int8_matmul_gemv_batch8_size};
    case ComputeKernel::Int8MatmulF32FmaOp:
      return {int8_matmul_f32fma, int8_matmul_f32fma_size};
    case ComputeKernel::Int8MatmulF32CoopOp:
      return {int8_matmul_f32coop, int8_matmul_f32coop_size};
    case ComputeKernel::Int8SwigluEpilogueOp:
      return {int8_swiglu_epilogue, int8_swiglu_epilogue_size};
    case ComputeKernel::QmmVecQ4MultiF32:
      return {qmm_vec_q4_multi_f32, qmm_vec_q4_multi_f32_size};
    case ComputeKernel::QmmVecQ4MultiF16:
      return {qmm_vec_q4_multi_f16, qmm_vec_q4_multi_f16_size};
    case ComputeKernel::QmmVecQ4MultiBF16:
      return {qmm_vec_q4_multi_bf16, qmm_vec_q4_multi_bf16_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF32:
      return {
          qmm_vec_q4_multi_subgroup_f32, qmm_vec_q4_multi_subgroup_f32_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF16:
      return {
          qmm_vec_q4_multi_subgroup_f16, qmm_vec_q4_multi_subgroup_f16_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S4W2:
      return {
          qmm_vec_q4_multi_subgroup_f16_r2s4w2,
          qmm_vec_q4_multi_subgroup_f16_r2s4w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S8W2:
      return {
          qmm_vec_q4_multi_subgroup_f16_r2s8w2,
          qmm_vec_q4_multi_subgroup_f16_r2s8w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast:
      return {
          qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast,
          qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_f16_r2s16w2_up_fast_3m_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s16,
          qmm_vec_q4_word_subgroup_bf16_r2s16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16W2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s16w2,
          qmm_vec_q4_word_subgroup_bf16_r2s16w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16,
          qmm_vec_q4_multi_subgroup_bf16_r2s16_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2,
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16KCONT:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16kcont,
          qmm_vec_q4_multi_subgroup_bf16_r2s16kcont_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16KCONTS16:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16kconts16,
          qmm_vec_q4_multi_subgroup_bf16_r2s16kconts16_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S4W2:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s4w2,
          qmm_vec_q4_multi_subgroup_bf16_r2s4w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16:
      return {
          qmm_vec_q4_multi_subgroup_bf16,
          qmm_vec_q4_multi_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4MultiOutgateBF16:
      return {
          qmm_vec_q4_multi_outgate_bf16,
          qmm_vec_q4_multi_outgate_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken4SubgroupBF16:
      return {
          qmm_vec_q4_multi_token4_subgroup_bf16,
          qmm_vec_q4_multi_token4_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken16SubgroupBF16:
      return {
          qmm_vec_q4_multi_token16_subgroup_bf16,
          qmm_vec_q4_multi_token16_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken4BF16:
      return {qmm_vec_q4_multi_token4_bf16, qmm_vec_q4_multi_token4_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken16BF16:
      return {
          qmm_vec_q4_multi_token16_bf16,
          qmm_vec_q4_multi_token16_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken8SubgroupBF16:
      return {
          qmm_vec_q4_multi_token8_subgroup_bf16,
          qmm_vec_q4_multi_token8_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken8BF16:
      return {qmm_vec_q4_multi_token8_bf16, qmm_vec_q4_multi_token8_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken4ResNormSubgroupBF16:
      return {
          qmm_vec_q4_multi_token4_resnorm_subgroup_bf16,
          qmm_vec_q4_multi_token4_resnorm_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ4MultiToken4RopeEpiSubgroupBF16:
      return {
          qmm_vec_q4_multi_token4_rope_epi_subgroup_bf16,
          qmm_vec_q4_multi_token4_rope_epi_subgroup_bf16_size};
    case ComputeKernel::SdpaDecodeNativeF16:
      return {sdpa_decode_native_f16, sdpa_decode_native_f16_size};
    case ComputeKernel::SdpaDecodeNativeBF16:
      return {sdpa_decode_native_bf16, sdpa_decode_native_bf16_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd256:
      return {sdpa_decode_native_bf16_hd256, sdpa_decode_native_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeRowsBF16Hd128:
      return {sdpa_decode_rows_bf16_hd128, sdpa_decode_rows_bf16_hd128_size};
    case ComputeKernel::SdpaPrefillFlashBF16Hd128:
      return {sdpa_prefill_flash_bf16_hd128, sdpa_prefill_flash_bf16_hd128_size};
    case ComputeKernel::SdpaPrefillFlashBF16Hd128Reuse:
      return {sdpa_prefill_flash_bf16_hd128_reuse,
              sdpa_prefill_flash_bf16_hd128_reuse_size};
    case ComputeKernel::SdpaDecodeNativeTwoPassP1F16:
      return {sdpa_decode_native_p1_f16, sdpa_decode_native_p1_f16_size};
    case ComputeKernel::SdpaDecodeNativeTwoPassP2F16:
      return {sdpa_decode_native_p2_f16, sdpa_decode_native_p2_f16_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd32:
      return {sdpa_decode_native_bf16_hd32, sdpa_decode_native_bf16_hd32_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd96:
      return {sdpa_decode_native_bf16_hd96, sdpa_decode_native_bf16_hd96_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd128:
      return {sdpa_decode_native_bf16_hd128, sdpa_decode_native_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeMaskedBF16Hd128:
      return {sdpa_decode_masked_bf16_hd128, sdpa_decode_masked_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd160:
      return {sdpa_decode_native_bf16_hd160, sdpa_decode_native_bf16_hd160_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd192:
      return {sdpa_decode_native_bf16_hd192, sdpa_decode_native_bf16_hd192_size};
    case ComputeKernel::SdpaDecodeNativeBF16Hd224:
      return {sdpa_decode_native_bf16_hd224, sdpa_decode_native_bf16_hd224_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16:
      return {sdpa_decode_native_outgate_bf16, sdpa_decode_native_outgate_bf16_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd32:
      return {sdpa_decode_native_outgate_bf16_hd32, sdpa_decode_native_outgate_bf16_hd32_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd96:
      return {sdpa_decode_native_outgate_bf16_hd96, sdpa_decode_native_outgate_bf16_hd96_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd128:
      return {sdpa_decode_native_outgate_bf16_hd128, sdpa_decode_native_outgate_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd160:
      return {sdpa_decode_native_outgate_bf16_hd160, sdpa_decode_native_outgate_bf16_hd160_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd192:
      return {sdpa_decode_native_outgate_bf16_hd192, sdpa_decode_native_outgate_bf16_hd192_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd224:
      return {sdpa_decode_native_outgate_bf16_hd224, sdpa_decode_native_outgate_bf16_hd224_size};
    case ComputeKernel::SdpaDecodeNativeOutgateBF16Hd256:
      return {sdpa_decode_native_outgate_bf16_hd256, sdpa_decode_native_outgate_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeNativeF16Hd128:
      return {sdpa_decode_native_f16_hd128, sdpa_decode_native_f16_hd128_size};
    case ComputeKernel::SdpaDecodeNativeTwoPassP1F16Hd128:
      return {
          sdpa_decode_native_p1_f16_hd128, sdpa_decode_native_p1_f16_hd128_size};
    case ComputeKernel::SdpaDecodeNativeTwoPassP2F16Hd128:
      return {
          sdpa_decode_native_p2_f16_hd128, sdpa_decode_native_p2_f16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd128:
      return {sdpa_decode_split_p1_g1, sdpa_decode_split_p1_g1_size};
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd128:
      return {sdpa_decode_split_p1_g2, sdpa_decode_split_p1_g2_size};
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd128:
      return {sdpa_decode_split_p1_g4, sdpa_decode_split_p1_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd128:
      return {sdpa_decode_split_p1_g8, sdpa_decode_split_p1_g8_size};
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd128Qrope:
      return {sdpa_decode_split_p1_g1_qrope, sdpa_decode_split_p1_g1_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd128Qrope:
      return {sdpa_decode_split_p1_g2_qrope, sdpa_decode_split_p1_g2_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd128Qrope:
      return {sdpa_decode_split_p1_g4_qrope, sdpa_decode_split_p1_g4_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd128Qrope:
      return {sdpa_decode_split_p1_g8_qrope, sdpa_decode_split_p1_g8_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP1R3BF16Hd128:
      return {sdpa_decode_split_p1_g3, sdpa_decode_split_p1_g3_size};
    case ComputeKernel::SdpaDecodeSplitP1R5BF16Hd128:
      return {sdpa_decode_split_p1_g5, sdpa_decode_split_p1_g5_size};
    case ComputeKernel::SdpaDecodeSplitP1R6BF16Hd128:
      return {sdpa_decode_split_p1_g6, sdpa_decode_split_p1_g6_size};
    case ComputeKernel::SdpaDecodeSplitP1R7BF16Hd128:
      return {sdpa_decode_split_p1_g7, sdpa_decode_split_p1_g7_size};
    case ComputeKernel::SdpaDecodeSplitP1VR1BF16Hd128:
      return {sdpa_decode_split_p1v_g1, sdpa_decode_split_p1v_g1_size};
    case ComputeKernel::SdpaDecodeSplitP1VR2BF16Hd128:
      return {sdpa_decode_split_p1v_g2, sdpa_decode_split_p1v_g2_size};
    case ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd128:
      return {sdpa_decode_split_p1v_g4, sdpa_decode_split_p1v_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1VR8BF16Hd128:
      return {sdpa_decode_split_p1v_g8, sdpa_decode_split_p1v_g8_size};
    case ComputeKernel::SdpaDecodeSplitP2BF16Hd128:
      return {sdpa_decode_split_p2, sdpa_decode_split_p2_size};
    case ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128:
      return {sdpa_decode_split_p1v_bk64, sdpa_decode_split_p1v_bk64_size};
    case ComputeKernel::SdpaDecodeSplitP1VBk64R4BF16Hd128Qrope:
      return {sdpa_decode_split_p1v_bk64_qrope, sdpa_decode_split_p1v_bk64_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd128:
      return {sdpa_decode_split_p2_bk64, sdpa_decode_split_p2_bk64_size};
    case ComputeKernel::SdpaDecodeSplitP1MR4BF16Hd128:
      return {sdpa_decode_split_p1m_g4, sdpa_decode_split_p1m_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1SegR4BF16Hd128:
      return {
          sdpa_decode_split_p1_seg_g4, sdpa_decode_split_p1_seg_g4_size};
    case ComputeKernel::SdpaDecodeSharedPrefix:
      return {sdpa_decode_shared_prefix, sdpa_decode_shared_prefix_size};
    case ComputeKernel::SdpaDecodePrivateTailHd64R4:
      return {sdpa_decode_private_tail_hd64_g4, sdpa_decode_private_tail_hd64_g4_size};
    case ComputeKernel::SdpaDecodePrivateTailHd128R3:
      return {sdpa_decode_private_tail_hd128_g3, sdpa_decode_private_tail_hd128_g3_size};
    case ComputeKernel::SdpaDecodePrivateTailHd128R4:
      return {sdpa_decode_private_tail_hd128_g4, sdpa_decode_private_tail_hd128_g4_size};
    case ComputeKernel::SdpaDecodeSharedMergeHd64:
      return {sdpa_decode_shared_merge_hd64, sdpa_decode_shared_merge_hd64_size};
    case ComputeKernel::SdpaDecodeOnedispBF16Hd128:
      return {sdpa_decode_onedisp_bf16_hd128, sdpa_decode_onedisp_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitP1R1BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g1, sdpa_decode_split_p1_hd256_g1_size};
    case ComputeKernel::SdpaDecodeSplitP1R2BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g2, sdpa_decode_split_p1_hd256_g2_size};
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g4, sdpa_decode_split_p1_hd256_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256Qrope:
      return {
          sdpa_decode_split_p1_hd256_g4_qrope,
          sdpa_decode_split_p1_hd256_g4_qrope_size};
    case ComputeKernel::SdpaDecodeSplitP1R4BF16Hd256QropeApple:
      return {
          sdpa_decode_split_p1_hd256_g4_qrope_apple,
          sdpa_decode_split_p1_hd256_g4_qrope_apple_size};
    case ComputeKernel::SdpaDecodeSplitP1R8BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g8, sdpa_decode_split_p1_hd256_g8_size};
    case ComputeKernel::SdpaDecodeSplitP1R8By4BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g8_by4, sdpa_decode_split_p1_hd256_g8_by4_size};
    case ComputeKernel::SdpaDecodeSplitP1R8By2BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g8_by2, sdpa_decode_split_p1_hd256_g8_by2_size};
    case ComputeKernel::SdpaDecodeSplitP1R8By1BF16Hd256:
      return {sdpa_decode_split_p1_hd256_g8_by1, sdpa_decode_split_p1_hd256_g8_by1_size};
    case ComputeKernel::SdpaDecodeSplitP2BF16Hd256:
      return {sdpa_decode_split_p2_hd256, sdpa_decode_split_p2_hd256_size};
    case ComputeKernel::SdpaDecodeSplitP1R1F16Hd128:
      return {sdpa_decode_split_p1_f16_g1, sdpa_decode_split_p1_f16_g1_size};
    case ComputeKernel::SdpaDecodeSplitP1R2F16Hd128:
      return {sdpa_decode_split_p1_f16_g2, sdpa_decode_split_p1_f16_g2_size};
    case ComputeKernel::SdpaDecodeSplitP1R4F16Hd128:
      return {sdpa_decode_split_p1_f16_g4, sdpa_decode_split_p1_f16_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1R8F16Hd128:
      return {sdpa_decode_split_p1_f16_g8, sdpa_decode_split_p1_f16_g8_size};
    case ComputeKernel::SdpaDecodeSplitP2F16Hd128:
      return {sdpa_decode_split_p2_f16, sdpa_decode_split_p2_f16_size};
    case ComputeKernel::SdpaDecodeSplitP1R1F16Hd256:
      return {sdpa_decode_split_p1_f16_hd256_g1, sdpa_decode_split_p1_f16_hd256_g1_size};
    case ComputeKernel::SdpaDecodeSplitP1R2F16Hd256:
      return {sdpa_decode_split_p1_f16_hd256_g2, sdpa_decode_split_p1_f16_hd256_g2_size};
    case ComputeKernel::SdpaDecodeSplitP1R4F16Hd256:
      return {sdpa_decode_split_p1_f16_hd256_g4, sdpa_decode_split_p1_f16_hd256_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1R8F16Hd256:
      return {sdpa_decode_split_p1_f16_hd256_g8, sdpa_decode_split_p1_f16_hd256_g8_size};
    case ComputeKernel::SdpaDecodeSplitP2F16Hd256:
      return {sdpa_decode_split_p2_f16_hd256, sdpa_decode_split_p2_f16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitP1VR4BF16Hd256:
      return {sdpa_decode_split_p1v_hd256_g4, sdpa_decode_split_p1v_hd256_g4_size};
    case ComputeKernel::PartitionSmallKF32:
      return {partition_smallk_f32, partition_smallk_f32_size};
    case ComputeKernel::PartitionSmallKF16:
      return {partition_smallk_f16, partition_smallk_f16_size};
    case ComputeKernel::PartitionSmallKBF16:
      return {partition_smallk_bf16, partition_smallk_bf16_size};
    case ComputeKernel::PartitionSmallKArgF32:
      return {partition_smallk_arg_f32, partition_smallk_arg_f32_size};
    case ComputeKernel::PartitionSmallKArgF16:
      return {partition_smallk_arg_f16, partition_smallk_arg_f16_size};
    case ComputeKernel::PartitionSmallKArgBF16:
      return {partition_smallk_arg_bf16, partition_smallk_arg_bf16_size};
    case ComputeKernel::PartitionSmallKI32:
      return {partition_smallk_i32, partition_smallk_i32_size};
    case ComputeKernel::PartitionSmallKU32:
      return {partition_smallk_u32, partition_smallk_u32_size};
    case ComputeKernel::PartitionSmallKArgI32:
      return {partition_smallk_arg_i32, partition_smallk_arg_i32_size};
    case ComputeKernel::PartitionSmallKArgU32:
      return {partition_smallk_arg_u32, partition_smallk_arg_u32_size};
    case ComputeKernel::GdnVjpSaveBF16:
      return {gdn_vjp_save_bf16, gdn_vjp_save_bf16_size};
    case ComputeKernel::GdnVjpBF16:
      return {gdn_vjp_bf16, gdn_vjp_bf16_size};
    case ComputeKernel::SdpaVjpOdoF32:
      return {sdpa_vjp_odo_f32, sdpa_vjp_odo_f32_size};
    case ComputeKernel::SdpaVjpOdoF16:
      return {sdpa_vjp_odo_f16, sdpa_vjp_odo_f16_size};
    case ComputeKernel::SdpaVjpOdoBF16:
      return {sdpa_vjp_odo_bf16, sdpa_vjp_odo_bf16_size};
    case ComputeKernel::SdpaVjpDsF32:
      return {sdpa_vjp_ds_f32, sdpa_vjp_ds_f32_size};
    case ComputeKernel::SdpaVjpLseF32:
      return {sdpa_vjp_lse_f32, sdpa_vjp_lse_f32_size};
    case ComputeKernel::SdpaVjpAccumF32:
      return {sdpa_vjp_accum_f32, sdpa_vjp_accum_f32_size};
    case ComputeKernel::SdpaVjpWindowMaskF32:
      return {sdpa_vjp_window_mask_f32, sdpa_vjp_window_mask_f32_size};
    case ComputeKernel::SdpaVjpReduceF32:
      return {sdpa_vjp_reduce_f32, sdpa_vjp_reduce_f32_size};
    case ComputeKernel::SdpaVjpReduceF16:
      return {sdpa_vjp_reduce_f16, sdpa_vjp_reduce_f16_size};
    case ComputeKernel::SdpaVjpReduceBF16:
      return {sdpa_vjp_reduce_bf16, sdpa_vjp_reduce_bf16_size};
    case ComputeKernel::QuantizeFpF16:
      return {quantize_fp_f16, quantize_fp_f16_size};
    case ComputeKernel::QuantizeFpBF16:
      return {quantize_fp_bf16, quantize_fp_bf16_size};
    case ComputeKernel::DequantFpF32:
      return {dequant_fp_f32, dequant_fp_f32_size};
    case ComputeKernel::DequantFpF16:
      return {dequant_fp_f16, dequant_fp_f16_size};
    case ComputeKernel::DequantFpBF16:
      return {dequant_fp_bf16, dequant_fp_bf16_size};
    case ComputeKernel::QmmFpF32:
      return {qmm_fp_f32, qmm_fp_f32_size};
    case ComputeKernel::QmmFpF16:
      return {qmm_fp_f16, qmm_fp_f16_size};
    case ComputeKernel::QmmFpBF16:
      return {qmm_fp_bf16, qmm_fp_bf16_size};
    case ComputeKernel::QmmVecFpF32:
      return {qmm_vec_fp_f32, qmm_vec_fp_f32_size};
    case ComputeKernel::QmmVecFpF16:
      return {qmm_vec_fp_f16, qmm_vec_fp_f16_size};
    case ComputeKernel::QmmVecFpBF16:
      return {qmm_vec_fp_bf16, qmm_vec_fp_bf16_size};
    case ComputeKernel::QmmVecSubgroupFpF32:
      return {qmm_vec_subgroup_fp_f32, qmm_vec_subgroup_fp_f32_size};
    case ComputeKernel::QmmVecSubgroupFpF16:
      return {qmm_vec_subgroup_fp_f16, qmm_vec_subgroup_fp_f16_size};
    case ComputeKernel::QmmVecSubgroupFpBF16:
      return {qmm_vec_subgroup_fp_bf16, qmm_vec_subgroup_fp_bf16_size};
    case ComputeKernel::QmmVecFp4WordSubgroupF32:
      return {qmm_vec_fp4_word_subgroup_f32,
              qmm_vec_fp4_word_subgroup_f32_size};
    case ComputeKernel::QmmVecFp4WordSubgroupF16:
      return {qmm_vec_fp4_word_subgroup_f16,
              qmm_vec_fp4_word_subgroup_f16_size};
    case ComputeKernel::QmmVecFp4WordSubgroupBF16:
      return {qmm_vec_fp4_word_subgroup_bf16,
              qmm_vec_fp4_word_subgroup_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch2BF16:
      return {qmm_vec_mxfp4_batch2_bf16, qmm_vec_mxfp4_batch2_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch3BF16:
      return {qmm_vec_mxfp4_batch3_bf16, qmm_vec_mxfp4_batch3_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch4BF16:
      return {qmm_vec_mxfp4_batch4_bf16, qmm_vec_mxfp4_batch4_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch5BF16:
      return {qmm_vec_mxfp4_batch5_bf16, qmm_vec_mxfp4_batch5_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch6BF16:
      return {qmm_vec_mxfp4_batch6_bf16, qmm_vec_mxfp4_batch6_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch7BF16:
      return {qmm_vec_mxfp4_batch7_bf16, qmm_vec_mxfp4_batch7_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch8BF16:
      return {qmm_vec_mxfp4_batch8_bf16, qmm_vec_mxfp4_batch8_bf16_size};
    case ComputeKernel::QmmVecMxfp4Batch2F16:
      return {qmm_vec_mxfp4_batch2_f16, qmm_vec_mxfp4_batch2_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch3F16:
      return {qmm_vec_mxfp4_batch3_f16, qmm_vec_mxfp4_batch3_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch4F16:
      return {qmm_vec_mxfp4_batch4_f16, qmm_vec_mxfp4_batch4_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch5F16:
      return {qmm_vec_mxfp4_batch5_f16, qmm_vec_mxfp4_batch5_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch6F16:
      return {qmm_vec_mxfp4_batch6_f16, qmm_vec_mxfp4_batch6_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch7F16:
      return {qmm_vec_mxfp4_batch7_f16, qmm_vec_mxfp4_batch7_f16_size};
    case ComputeKernel::QmmVecMxfp4Batch8F16:
      return {qmm_vec_mxfp4_batch8_f16, qmm_vec_mxfp4_batch8_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch1BF16:
      return {qmm_vec_mxfp8_batch1_bf16, qmm_vec_mxfp8_batch1_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch2BF16:
      return {qmm_vec_mxfp8_batch2_bf16, qmm_vec_mxfp8_batch2_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch3BF16:
      return {qmm_vec_mxfp8_batch3_bf16, qmm_vec_mxfp8_batch3_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch4BF16:
      return {qmm_vec_mxfp8_batch4_bf16, qmm_vec_mxfp8_batch4_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch5BF16:
      return {qmm_vec_mxfp8_batch5_bf16, qmm_vec_mxfp8_batch5_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch6BF16:
      return {qmm_vec_mxfp8_batch6_bf16, qmm_vec_mxfp8_batch6_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch7BF16:
      return {qmm_vec_mxfp8_batch7_bf16, qmm_vec_mxfp8_batch7_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch8BF16:
      return {qmm_vec_mxfp8_batch8_bf16, qmm_vec_mxfp8_batch8_bf16_size};
    case ComputeKernel::QmmVecMxfp8Batch1F16:
      return {qmm_vec_mxfp8_batch1_f16, qmm_vec_mxfp8_batch1_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch2F16:
      return {qmm_vec_mxfp8_batch2_f16, qmm_vec_mxfp8_batch2_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch3F16:
      return {qmm_vec_mxfp8_batch3_f16, qmm_vec_mxfp8_batch3_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch4F16:
      return {qmm_vec_mxfp8_batch4_f16, qmm_vec_mxfp8_batch4_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch5F16:
      return {qmm_vec_mxfp8_batch5_f16, qmm_vec_mxfp8_batch5_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch6F16:
      return {qmm_vec_mxfp8_batch6_f16, qmm_vec_mxfp8_batch6_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch7F16:
      return {qmm_vec_mxfp8_batch7_f16, qmm_vec_mxfp8_batch7_f16_size};
    case ComputeKernel::QmmVecMxfp8Batch8F16:
      return {qmm_vec_mxfp8_batch8_f16, qmm_vec_mxfp8_batch8_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch1BF16:
      return {qmm_vec_nvfp4_batch1_bf16, qmm_vec_nvfp4_batch1_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch2BF16:
      return {qmm_vec_nvfp4_batch2_bf16, qmm_vec_nvfp4_batch2_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch3BF16:
      return {qmm_vec_nvfp4_batch3_bf16, qmm_vec_nvfp4_batch3_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch4BF16:
      return {qmm_vec_nvfp4_batch4_bf16, qmm_vec_nvfp4_batch4_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch5BF16:
      return {qmm_vec_nvfp4_batch5_bf16, qmm_vec_nvfp4_batch5_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch6BF16:
      return {qmm_vec_nvfp4_batch6_bf16, qmm_vec_nvfp4_batch6_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch7BF16:
      return {qmm_vec_nvfp4_batch7_bf16, qmm_vec_nvfp4_batch7_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch8BF16:
      return {qmm_vec_nvfp4_batch8_bf16, qmm_vec_nvfp4_batch8_bf16_size};
    case ComputeKernel::QmmVecNvfp4Batch1F16:
      return {qmm_vec_nvfp4_batch1_f16, qmm_vec_nvfp4_batch1_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch2F16:
      return {qmm_vec_nvfp4_batch2_f16, qmm_vec_nvfp4_batch2_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch3F16:
      return {qmm_vec_nvfp4_batch3_f16, qmm_vec_nvfp4_batch3_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch4F16:
      return {qmm_vec_nvfp4_batch4_f16, qmm_vec_nvfp4_batch4_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch5F16:
      return {qmm_vec_nvfp4_batch5_f16, qmm_vec_nvfp4_batch5_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch6F16:
      return {qmm_vec_nvfp4_batch6_f16, qmm_vec_nvfp4_batch6_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch7F16:
      return {qmm_vec_nvfp4_batch7_f16, qmm_vec_nvfp4_batch7_f16_size};
    case ComputeKernel::QmmVecNvfp4Batch8F16:
      return {qmm_vec_nvfp4_batch8_f16, qmm_vec_nvfp4_batch8_f16_size};
    case ComputeKernel::QmmTileFpF32:
      return {qmm_tile_fp_f32, qmm_tile_fp_f32_size};
    case ComputeKernel::QmmTileFpF16:
      return {qmm_tile_fp_f16, qmm_tile_fp_f16_size};
    case ComputeKernel::QmmTileFpBF16:
      return {qmm_tile_fp_bf16, qmm_tile_fp_bf16_size};
    case ComputeKernel::GatherQmmNbFpF32:
      return {gather_qmm_nb_fp_f32, gather_qmm_nb_fp_f32_size};
    case ComputeKernel::GatherQmmNbFpF16:
      return {gather_qmm_nb_fp_f16, gather_qmm_nb_fp_f16_size};
    case ComputeKernel::GatherQmmNbFpBF16:
      return {gather_qmm_nb_fp_bf16, gather_qmm_nb_fp_bf16_size};
    case ComputeKernel::GatherQmmNbFpHgsF32:
      return {gather_qmm_nb_fp_hgs_f32, gather_qmm_nb_fp_hgs_f32_size};
    case ComputeKernel::GatherQmmNbFpHgsF16:
      return {gather_qmm_nb_fp_hgs_f16, gather_qmm_nb_fp_hgs_f16_size};
    case ComputeKernel::GatherQmmNbFpHgsBF16:
      return {gather_qmm_nb_fp_hgs_bf16, gather_qmm_nb_fp_hgs_bf16_size};
    case ComputeKernel::MatmulComplex64:
      return {matmul_complex64, matmul_complex64_size};
    case ComputeKernel::MatmulDirectF16Nn:
      return {matmul_direct_f16_nn, matmul_direct_f16_nn_size};
    case ComputeKernel::MatmulDirectF16Nt:
      return {matmul_direct_f16_nt, matmul_direct_f16_nt_size};
    case ComputeKernel::MatmulDirectF16Tn:
      return {matmul_direct_f16_tn, matmul_direct_f16_tn_size};
    case ComputeKernel::MatmulDirectF16Tt:
      return {matmul_direct_f16_tt, matmul_direct_f16_tt_size};
    case ComputeKernel::MatmulDirectF32Nn:
      return {matmul_direct_f32_nn, matmul_direct_f32_nn_size};
    case ComputeKernel::MatmulDirectF32Nt:
      return {matmul_direct_f32_nt, matmul_direct_f32_nt_size};
    case ComputeKernel::MatmulDirectF32Tn:
      return {matmul_direct_f32_tn, matmul_direct_f32_tn_size};
    case ComputeKernel::MatmulDirectF32Tt:
      return {matmul_direct_f32_tt, matmul_direct_f32_tt_size};
    case ComputeKernel::MatmulDirectF16NtK4S8:
      return {matmul_direct_f16_nt_k4s8, matmul_direct_f16_nt_k4s8_size};
    case ComputeKernel::MatmulDirectF16NtK2S8:
      return {matmul_direct_f16_nt_k2s8, matmul_direct_f16_nt_k2s8_size};
    case ComputeKernel::MatmulDirectF16TnWS8:
      return {matmul_direct_f16_tn_ws8, matmul_direct_f16_tn_ws8_size};
    case ComputeKernel::MatmulDirectF32NtK4S8:
      return {matmul_direct_f32_nt_k4s8, matmul_direct_f32_nt_k4s8_size};
    case ComputeKernel::MatmulDirectF32TnWS8:
      return {matmul_direct_f32_tn_ws8, matmul_direct_f32_tn_ws8_size};
    case ComputeKernel::MatmulDirectF16C16Nn:
      return {matmul_direct_f16_c16_nn, matmul_direct_f16_c16_nn_size};
    case ComputeKernel::MatmulDirectF16C16Nt:
      return {matmul_direct_f16_c16_nt, matmul_direct_f16_c16_nt_size};
    case ComputeKernel::MatmulDirectF16C16Tn:
      return {matmul_direct_f16_c16_tn, matmul_direct_f16_c16_tn_size};
    case ComputeKernel::MatmulDirectF16C16Tt:
      return {matmul_direct_f16_c16_tt, matmul_direct_f16_c16_tt_size};
    case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd64:
      return {
          sdpa_prefill_flash_coopmat16_nax_f16_hd64,
          sdpa_prefill_flash_coopmat16_nax_f16_hd64_size};
    case ComputeKernel::SdpaFlashCoopmat16NaxF16Hd128:
      return {
          sdpa_prefill_flash_coopmat16_nax_f16_hd128,
          sdpa_prefill_flash_coopmat16_nax_f16_hd128_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16F16Hd64:
      return {
          sdpa_prefill_flash_causal_coopmat16_f16_hd64,
          sdpa_prefill_flash_causal_coopmat16_f16_hd64_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16F16:
      return {
          sdpa_prefill_flash_causal_coopmat16_f16,
          sdpa_prefill_flash_causal_coopmat16_f16_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16F16Hd256:
      return {
          sdpa_prefill_flash_causal_coopmat16_f16_hd256,
          sdpa_prefill_flash_causal_coopmat16_f16_hd256_size};
    case ComputeKernel::QmmPrefillFpCoopmat16NaxF16:
      return {
          qmm_prefill_fp_coopmat16_nax_f16,
          qmm_prefill_fp_coopmat16_nax_f16_size};
    case ComputeKernel::QmmPrefillNvfp4Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillMxfp4Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillMxfp8Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::GatherMmTileCoopmat16F16:
      return {
          gather_mm_tile_coopmat16_f16,
          gather_mm_tile_coopmat16_f16_size};
    case ComputeKernel::GatherQmmTileFpCoopmat16F16:
      return {
          gather_qmm_tile_fp_coopmat16_f16,
          gather_qmm_tile_fp_coopmat16_f16_size};
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M128K32F16:
      return {
          gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_f16,
          gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_f16_size};
    case ComputeKernel::GatherQmmTileMxfp4Coopmat16V2M128K32F16:
      return {
          gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_f16,
          gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_f16_size};
    case ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32F16:
      return {
          gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_f16,
          gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_f16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat16F16:
      return {
          gather_qmm_tile_affine_coopmat16_f16,
          gather_qmm_tile_affine_coopmat16_f16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8F16:
      return {
          gather_qmm_tile_affine_coopmat8_f16,
          gather_qmm_tile_affine_coopmat8_f16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpF16:
      return {
          gather_qmm_tile_affine_coopmat8_exp_f16,
          gather_qmm_tile_affine_coopmat8_exp_f16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8BF16AsF16:
      return {
          gather_qmm_tile_affine_coopmat8_bf16_as_f16,
          gather_qmm_tile_affine_coopmat8_bf16_as_f16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16AsF16:
      return {
          gather_qmm_tile_affine_coopmat8_exp_bf16_as_f16,
          gather_qmm_tile_affine_coopmat8_exp_bf16_as_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32F16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_f16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M64K32F16:
      return {
          gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_f16,
          gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32F16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_f16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M128K32F16:
      return {
          gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_f16,
          gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32RadvF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_f16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_f16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32RadvF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_f16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_f16_size};
    case ComputeKernel::MatmulF16Coopmat16Nax:
      return {matmul_coopmat16_nax_f16, matmul_coopmat16_nax_f16_size};
    case ComputeKernel::QmmPrefillCoopmat16NaxF16:
      return {qmm_prefill_coopmat16_nax_f16, qmm_prefill_coopmat16_nax_f16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_f16_size};
    case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_q8_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_q8_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillQ2Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_q2_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_q2_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillQ3Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_q3_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_q3_coopmat16_nax_v2_m128k32_f16_size};
    case ComputeKernel::QmmPrefillQ6Coopmat16NaxV2M128K32F16:
      return {
          qmm_prefill_q6_coopmat16_nax_v2_m128k32_f16,
          qmm_prefill_q6_coopmat16_nax_v2_m128k32_f16_size};
#ifdef MLX_OMARCHY_BF16_DIRECT
    case ComputeKernel::MatmulDirectBF16Nn:
      return {matmul_direct_bf16_nn, matmul_direct_bf16_nn_size};
    case ComputeKernel::MatmulDirectBF16Nt:
      return {matmul_direct_bf16_nt, matmul_direct_bf16_nt_size};
    case ComputeKernel::MatmulDirectBF16Tn:
      return {matmul_direct_bf16_tn, matmul_direct_bf16_tn_size};
    case ComputeKernel::MatmulDirectBF16Tt:
      return {matmul_direct_bf16_tt, matmul_direct_bf16_tt_size};
    case ComputeKernel::MatmulDirectBF16TnWS8:
      return {matmul_direct_bf16_tn_ws8, matmul_direct_bf16_tn_ws8_size};
    case ComputeKernel::MatmulDirectBF16NtK4S8:
      return {matmul_direct_bf16_nt_k4s8, matmul_direct_bf16_nt_k4s8_size};
    case ComputeKernel::MatmulDirectBF16NnK6S8:
      return {matmul_direct_bf16_nn_k6s8, matmul_direct_bf16_nn_k6s8_size};
    case ComputeKernel::QmmDirectQ4BF16:
      return {qmm_direct_q4_bf16, qmm_direct_q4_bf16_size};
    case ComputeKernel::MatmulDirectBF16C16Nn:
      return {
          matmul_direct_bf16_c16_nn, matmul_direct_bf16_c16_nn_size};
    case ComputeKernel::MatmulDirectBF16C16Nt:
      return {
          matmul_direct_bf16_c16_nt, matmul_direct_bf16_c16_nt_size};
    case ComputeKernel::MatmulDirectBF16C16Tn:
      return {
          matmul_direct_bf16_c16_tn, matmul_direct_bf16_c16_tn_size};
    case ComputeKernel::MatmulDirectBF16C16Tt:
      return {
          matmul_direct_bf16_c16_tt, matmul_direct_bf16_c16_tt_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16,
          sdpa_prefill_flash_causal_coopmat_bf16_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Tail:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_tail,
          sdpa_prefill_flash_causal_coopmat_bf16_tail_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Tail:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_tail,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_tail_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Rs:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Rs:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsTail:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2RsTail:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs_tail,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_heads2_rs_tail_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8PlainKv:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_plainkv,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_plainkv_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8TailPlainKv:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail_plainkv,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_tail_plainkv_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsPlainKv:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_plainkv,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_plainkv_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsTailPlainKv:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail_plainkv,
          sdpa_prefill_flash_causal_coopmat_bf16_qchunk8_rs_tail_plainkv_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Steel:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_steel,
          sdpa_prefill_flash_causal_coopmat_bf16_steel_size};
    case ComputeKernel::SdpaCausalFlashCoopmatBF16SteelHd256:
      return {
          sdpa_prefill_flash_causal_coopmat_bf16_steel_hd256,
          sdpa_prefill_flash_causal_coopmat_bf16_steel_hd256_size};
    case ComputeKernel::SdpaMaskFlashCoopmatBF16SteelHd256:
      return {
          sdpa_prefill_flash_mask_coopmat_bf16_steel_hd256,
          sdpa_prefill_flash_mask_coopmat_bf16_steel_hd256_size};
    case ComputeKernel::QmmPrefillIntelBF16:
      return {qmm_intel_bf16, qmm_intel_bf16_size};
    case ComputeKernel::QmmPrefillIntelBF16M32:
      return {qmm_intel_bf16_m32, qmm_intel_bf16_m32_size};
    case ComputeKernel::QmmPrefillIntelBF16T128:
      return {qmm_intel_bf16_t128, qmm_intel_bf16_t128_size};
    case ComputeKernel::QmmPrefillIntelBF16T256:
      return {qmm_intel_bf16_t256, qmm_intel_bf16_t256_size};
    case ComputeKernel::MatmulBF16CoopmatXe16T128:
      return {matmul_bf16_coopmat_xe16_t128, matmul_bf16_coopmat_xe16_t128_size};
    case ComputeKernel::MatmulBF16CoopmatXe16T256:
      return {matmul_bf16_coopmat_xe16_t256, matmul_bf16_coopmat_xe16_t256_size};
    case ComputeKernel::QmmPrefillIntelBF16S16:
      return {qmm_intel_bf16_s16, qmm_intel_bf16_s16_size};
    case ComputeKernel::QmmPrefillIntelQ2BF16:
      return {qmm_intel_q2_bf16, qmm_intel_q2_bf16_size};
    case ComputeKernel::QmmPrefillIntelQ3BF16:
      return {qmm_intel_q3_bf16, qmm_intel_q3_bf16_size};
    case ComputeKernel::QmmPrefillIntelQ6BF16:
      return {qmm_intel_q6_bf16, qmm_intel_q6_bf16_size};
    case ComputeKernel::QmmPrefillIntelQ8BF16:
      return {qmm_intel_q8_bf16, qmm_intel_q8_bf16_size};
    case ComputeKernel::QmmPrefillIntelF16:
      return {qmm_intel_f16, qmm_intel_f16_size};
    case ComputeKernel::QmmPrefillIntelF16M32:
      return {qmm_intel_f16_m32, qmm_intel_f16_m32_size};
    case ComputeKernel::MatmulBF16CoopmatXe16:
      return {matmul_bf16_coopmat_xe16, matmul_bf16_coopmat_xe16_size};
    case ComputeKernel::QmmPrefillCoopmat16XeBF16:
      return {qmm_coopmat16_xe, qmm_coopmat16_xe_size};
    case ComputeKernel::QmmPrefillCoopmatBF16x16:
      return {qmm_coopmat16_bf16, qmm_coopmat16_bf16_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16BF16:
      return {
          sdpa_prefill_flash_causal_coopmat16_bf16,
          sdpa_prefill_flash_causal_coopmat16_bf16_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16BF16Hd256:
      return {
          sdpa_prefill_flash_causal_coopmat16_bf16_hd256,
          sdpa_prefill_flash_causal_coopmat16_bf16_hd256_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16:
      return {
          sdpa_prefill_flash_causal_coopmat16_nax_bf16,
          sdpa_prefill_flash_causal_coopmat16_nax_bf16_size};
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16Hd256:
      return {
          sdpa_prefill_flash_causal_coopmat16_nax_hd256_bf16,
          sdpa_prefill_flash_causal_coopmat16_nax_hd256_bf16_size};
    case ComputeKernel::GatherQmmTileFpCoopmat16BF16:
      return {
          gather_qmm_tile_fp_coopmat16_bf16,
          gather_qmm_tile_fp_coopmat16_bf16_size};
    case ComputeKernel::GatherQmmTileFpCoopmat8BF16:
      return {
          gather_qmm_tile_fp_coopmat8_bf16,
          gather_qmm_tile_fp_coopmat8_bf16_size};
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M128K32BF16:
      return {
          gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_bf16,
          gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_bf16_size};
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K32BF16:
      return {
          gather_qmm_tile_nvfp4_coopmat16_v2_m64k32_bf16,
          gather_qmm_tile_nvfp4_coopmat16_v2_m64k32_bf16_size};
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K64BF16:
      return {
          gather_qmm_tile_nvfp4_coopmat16_v2_m64k64_bf16,
          gather_qmm_tile_nvfp4_coopmat16_v2_m64k64_bf16_size};
    case ComputeKernel::GatherQmmTileMxfp4Coopmat16V2M128K32BF16:
      return {
          gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_bf16,
          gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_bf16_size};
    case ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32BF16:
      return {
          gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_bf16,
          gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_bf16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat16BF16:
      return {
          gather_qmm_tile_affine_coopmat16_bf16,
          gather_qmm_tile_affine_coopmat16_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32BF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_bf16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M64K32BF16:
      return {
          gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_bf16,
          gather_qmm_tile_affine_q8_coopmat16_v2_m64k32_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32BF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_bf16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M128K32BF16:
      return {
          gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_bf16,
          gather_qmm_tile_affine_q8_coopmat16_v2_m128k32_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_bf16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m64k32_radv_bf16_size};
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16:
      return {
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_bf16,
          gather_qmm_tile_affine_q4_coopmat16_v2_m128k32_radv_bf16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8BF16:
      return {
          gather_qmm_tile_affine_coopmat8_bf16,
          gather_qmm_tile_affine_coopmat8_bf16_size};
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16:
      return {
          gather_qmm_tile_affine_coopmat8_exp_bf16,
          gather_qmm_tile_affine_coopmat8_exp_bf16_size};
    case ComputeKernel::QmmPrefillFpCoopmat16NaxBF16:
      return {
          qmm_prefill_fp_coopmat16_nax_bf16,
          qmm_prefill_fp_coopmat16_nax_bf16_size};
    case ComputeKernel::QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_nvfp4_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_mxfp4_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_mxfp8_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::GatherMmTileCoopmat16BF16:
      return {
          gather_mm_tile_coopmat16_bf16,
          gather_mm_tile_coopmat16_bf16_size};
    case ComputeKernel::GatedDeltaPrefillCoopmat16NaxBF16:
      return {
          gated_delta_prefill_coopmat16_nax_bf16,
          gated_delta_prefill_coopmat16_nax_bf16_size};
    case ComputeKernel::QmmPrefillCoopmat16NaxBF16:
      return {
          qmm_prefill_coopmat16_nax_bf16,
          qmm_prefill_coopmat16_nax_bf16_size};
    case ComputeKernel::QmmPrefillCoopmat16NaxM16BF16:
      return {
          qmm_prefill_coopmat16_nax_m16_bf16,
          qmm_prefill_coopmat16_nax_m16_bf16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M64K32BF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m64k32_bf16,
          qmm_prefill_q4_coopmat16_nax_v2_m64k32_bf16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K64BF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k64_bf16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k64_bf16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_pipe_bf16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_pipe_bf16_size};
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16:
      return {
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_bf16,
          qmm_prefill_q4_coopmat16_nax_v2_m128k32_radv_bf16_size};
    case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_q8_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_q8_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillQ2Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_q2_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_q2_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillQ3Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_q3_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_q3_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::QmmPrefillQ6Coopmat16NaxV2M128K32BF16:
      return {
          qmm_prefill_q6_coopmat16_nax_v2_m128k32_bf16,
          qmm_prefill_q6_coopmat16_nax_v2_m128k32_bf16_size};
    case ComputeKernel::InklingRelAttentionPrefillCoopmat16BF16:
      return {
          inkling_rel_attention_prefill_coopmat16_bf16,
          inkling_rel_attention_prefill_coopmat16_bf16_size};
    case ComputeKernel::InklingRelAttentionPrefillCoopmat8BF16:
      return {
          inkling_rel_attention_prefill_coopmat8_bf16,
          inkling_rel_attention_prefill_coopmat8_bf16_size};
    case ComputeKernel::SdpaFlashCoopmat16NaxBF16Hd64:
      return {
          sdpa_prefill_flash_coopmat16_nax_bf16_hd64,
          sdpa_prefill_flash_coopmat16_nax_bf16_hd64_size};
    case ComputeKernel::SdpaFlashBidirCoopmat16NaxBF16Hd128:
      return {
          sdpa_prefill_flash_bidir_coopmat16_nax_bf16_hd128,
          sdpa_prefill_flash_bidir_coopmat16_nax_bf16_hd128_size};
    case ComputeKernel::MatmulBF16Coopmat16Nax:
      return {
          matmul_coopmat16_nax_bf16,
          matmul_coopmat16_nax_bf16_size};
#else
    case ComputeKernel::MatmulDirectBF16Nn:
    case ComputeKernel::MatmulDirectBF16Nt:
    case ComputeKernel::MatmulDirectBF16Tn:
    case ComputeKernel::MatmulDirectBF16Tt:
    case ComputeKernel::MatmulDirectBF16TnWS8:
    case ComputeKernel::MatmulDirectBF16NtK4S8:
    case ComputeKernel::MatmulDirectBF16NnK6S8:
    case ComputeKernel::QmmDirectQ4BF16:
    case ComputeKernel::MatmulDirectBF16C16Nn:
    case ComputeKernel::MatmulDirectBF16C16Nt:
    case ComputeKernel::MatmulDirectBF16C16Tn:
    case ComputeKernel::MatmulDirectBF16C16Tt:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Tail:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Tail:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Tail:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Rs:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2Rs:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsTail:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8Heads2RsTail:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8PlainKv:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8TailPlainKv:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsPlainKv:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Qchunk8RsTailPlainKv:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16Steel:
    case ComputeKernel::SdpaCausalFlashCoopmatBF16SteelHd256:
    case ComputeKernel::SdpaMaskFlashCoopmatBF16SteelHd256:
    case ComputeKernel::QmmPrefillIntelBF16:
    case ComputeKernel::QmmPrefillIntelBF16M32:
    case ComputeKernel::QmmPrefillIntelBF16T128:
    case ComputeKernel::QmmPrefillIntelBF16T256:
    case ComputeKernel::QmmPrefillIntelBF16S16:
    case ComputeKernel::QmmPrefillIntelQ2BF16:
    case ComputeKernel::QmmPrefillIntelQ3BF16:
    case ComputeKernel::QmmPrefillIntelQ6BF16:
    case ComputeKernel::QmmPrefillIntelQ8BF16:
    case ComputeKernel::QmmPrefillIntelF16:
    case ComputeKernel::QmmPrefillIntelF16M32:
    case ComputeKernel::MatmulBF16CoopmatXe16:
    case ComputeKernel::MatmulBF16CoopmatXe16T128:
    case ComputeKernel::MatmulBF16CoopmatXe16T256:
    case ComputeKernel::QmmPrefillCoopmat16XeBF16:
    case ComputeKernel::QmmPrefillCoopmatBF16x16:
    case ComputeKernel::SdpaCausalFlashCoopmat16BF16:
    case ComputeKernel::SdpaCausalFlashCoopmat16BF16Hd256:
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16:
    case ComputeKernel::SdpaCausalFlashCoopmat16NaxBF16Hd256:
    case ComputeKernel::GatherQmmTileFpCoopmat16BF16:
    case ComputeKernel::GatherQmmTileFpCoopmat8BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileNvfp4Coopmat16V2M64K64BF16:
    case ComputeKernel::GatherQmmTileMxfp4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileMxfp8Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat16BF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M64K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ8Coopmat16V2M128K32BF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M64K32RadvBF16:
    case ComputeKernel::GatherQmmTileAffineQ4Coopmat16V2M128K32RadvBF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8BF16:
    case ComputeKernel::GatherQmmTileAffineCoopmat8ExpBF16:
    case ComputeKernel::QmmPrefillFpCoopmat16NaxBF16:
    case ComputeKernel::GatherMmTileCoopmat16BF16:
    case ComputeKernel::GatedDeltaPrefillCoopmat16NaxBF16:
    case ComputeKernel::QmmPrefillCoopmat16NaxBF16:
    case ComputeKernel::QmmPrefillCoopmat16NaxM16BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M64K32BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K64BF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32PipeBF16:
    case ComputeKernel::QmmPrefillQ4Coopmat16NaxV2M128K32RadvBF16:
    case ComputeKernel::QmmPrefillQ8Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ2Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ3Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillQ6Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillNvfp4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillMxfp4Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::QmmPrefillMxfp8Coopmat16NaxV2M128K32BF16:
    case ComputeKernel::InklingRelAttentionPrefillCoopmat16BF16:
    case ComputeKernel::InklingRelAttentionPrefillCoopmat8BF16:
    case ComputeKernel::SdpaFlashCoopmat16NaxBF16Hd64:
    case ComputeKernel::SdpaFlashBidirCoopmat16NaxBF16Hd128:
    case ComputeKernel::MatmulBF16Coopmat16Nax:
      break;
#endif
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4BF16:
      return {
          qmm_vec_q4_word_subgroup_batch4_bf16,
          qmm_vec_q4_word_subgroup_batch4_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch4_w1_bf16,
          qmm_vec_q4_word_subgroup_batch4_w1_bf16_size};
    case ComputeKernel::QmmVecQ4Batch2W2S4BF16:
      return {qmm_vec_q4_batch2_w2_s4_bf16, qmm_vec_q4_batch2_w2_s4_bf16_size};
    case ComputeKernel::QmmVecQ4Batch3W2S4BF16:
      return {qmm_vec_q4_batch3_w2_s4_bf16, qmm_vec_q4_batch3_w2_s4_bf16_size};
    case ComputeKernel::QmmVecQ4Batch4W2S4BF16:
      return {qmm_vec_q4_batch4_w2_s4_bf16, qmm_vec_q4_batch4_w2_s4_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupRows8BF16:
      return {
          qmm_vec_q4_word_subgroup_rows8_bf16,
          qmm_vec_q4_word_subgroup_rows8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupRows8RopeEpiBF16:
      return {
          qmm_vec_q4_word_subgroup_rows8_rope_epi_bf16,
          qmm_vec_q4_word_subgroup_rows8_rope_epi_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8BF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_bf16,
          qmm_vec_q4_word_subgroup_batch8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_w1_bf16,
          qmm_vec_q4_word_subgroup_batch8_w1_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch2BF16:
      return {qmm_vec_q8_g64_batch2_bf16, qmm_vec_q8_g64_batch2_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch3BF16:
      return {qmm_vec_q8_g64_batch3_bf16, qmm_vec_q8_g64_batch3_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch4BF16:
      return {qmm_vec_q8_g64_batch4_bf16, qmm_vec_q8_g64_batch4_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch5BF16:
      return {qmm_vec_q8_g64_batch5_bf16, qmm_vec_q8_g64_batch5_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch6BF16:
      return {qmm_vec_q8_g64_batch6_bf16, qmm_vec_q8_g64_batch6_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch7BF16:
      return {qmm_vec_q8_g64_batch7_bf16, qmm_vec_q8_g64_batch7_bf16_size};
    case ComputeKernel::QmmVecQ8G64Batch8BF16:
      return {qmm_vec_q8_g64_batch8_bf16, qmm_vec_q8_g64_batch8_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch2BF16:
      return {qmm_vec_q8_g32_batch2_bf16, qmm_vec_q8_g32_batch2_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch3BF16:
      return {qmm_vec_q8_g32_batch3_bf16, qmm_vec_q8_g32_batch3_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch4BF16:
      return {qmm_vec_q8_g32_batch4_bf16, qmm_vec_q8_g32_batch4_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch5BF16:
      return {qmm_vec_q8_g32_batch5_bf16, qmm_vec_q8_g32_batch5_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch6BF16:
      return {qmm_vec_q8_g32_batch6_bf16, qmm_vec_q8_g32_batch6_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch7BF16:
      return {qmm_vec_q8_g32_batch7_bf16, qmm_vec_q8_g32_batch7_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch8BF16:
      return {qmm_vec_q8_g32_batch8_bf16, qmm_vec_q8_g32_batch8_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch2BF16:
      return {qmm_vec_q8_g128_batch2_bf16, qmm_vec_q8_g128_batch2_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch3BF16:
      return {qmm_vec_q8_g128_batch3_bf16, qmm_vec_q8_g128_batch3_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch4BF16:
      return {qmm_vec_q8_g128_batch4_bf16, qmm_vec_q8_g128_batch4_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch5BF16:
      return {qmm_vec_q8_g128_batch5_bf16, qmm_vec_q8_g128_batch5_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch6BF16:
      return {qmm_vec_q8_g128_batch6_bf16, qmm_vec_q8_g128_batch6_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch7BF16:
      return {qmm_vec_q8_g128_batch7_bf16, qmm_vec_q8_g128_batch7_bf16_size};
    case ComputeKernel::QmmVecQ8G128Batch8BF16:
      return {qmm_vec_q8_g128_batch8_bf16, qmm_vec_q8_g128_batch8_bf16_size};
    case ComputeKernel::QmmVecQ8G32Batch2F16:
      return {qmm_vec_q8_g32_batch2_f16, qmm_vec_q8_g32_batch2_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch3F16:
      return {qmm_vec_q8_g32_batch3_f16, qmm_vec_q8_g32_batch3_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch4F16:
      return {qmm_vec_q8_g32_batch4_f16, qmm_vec_q8_g32_batch4_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch5F16:
      return {qmm_vec_q8_g32_batch5_f16, qmm_vec_q8_g32_batch5_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch6F16:
      return {qmm_vec_q8_g32_batch6_f16, qmm_vec_q8_g32_batch6_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch7F16:
      return {qmm_vec_q8_g32_batch7_f16, qmm_vec_q8_g32_batch7_f16_size};
    case ComputeKernel::QmmVecQ8G32Batch8F16:
      return {qmm_vec_q8_g32_batch8_f16, qmm_vec_q8_g32_batch8_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch2F16:
      return {qmm_vec_q8_g64_batch2_f16, qmm_vec_q8_g64_batch2_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch3F16:
      return {qmm_vec_q8_g64_batch3_f16, qmm_vec_q8_g64_batch3_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch4F16:
      return {qmm_vec_q8_g64_batch4_f16, qmm_vec_q8_g64_batch4_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch5F16:
      return {qmm_vec_q8_g64_batch5_f16, qmm_vec_q8_g64_batch5_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch6F16:
      return {qmm_vec_q8_g64_batch6_f16, qmm_vec_q8_g64_batch6_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch7F16:
      return {qmm_vec_q8_g64_batch7_f16, qmm_vec_q8_g64_batch7_f16_size};
    case ComputeKernel::QmmVecQ8G64Batch8F16:
      return {qmm_vec_q8_g64_batch8_f16, qmm_vec_q8_g64_batch8_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch2F16:
      return {qmm_vec_q8_g128_batch2_f16, qmm_vec_q8_g128_batch2_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch3F16:
      return {qmm_vec_q8_g128_batch3_f16, qmm_vec_q8_g128_batch3_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch4F16:
      return {qmm_vec_q8_g128_batch4_f16, qmm_vec_q8_g128_batch4_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch5F16:
      return {qmm_vec_q8_g128_batch5_f16, qmm_vec_q8_g128_batch5_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch6F16:
      return {qmm_vec_q8_g128_batch6_f16, qmm_vec_q8_g128_batch6_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch7F16:
      return {qmm_vec_q8_g128_batch7_f16, qmm_vec_q8_g128_batch7_f16_size};
    case ComputeKernel::QmmVecQ8G128Batch8F16:
      return {qmm_vec_q8_g128_batch8_f16, qmm_vec_q8_g128_batch8_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch2BF16:
      return {qmm_vec_q4_g32_batch2_bf16, qmm_vec_q4_g32_batch2_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch3BF16:
      return {qmm_vec_q4_g32_batch3_bf16, qmm_vec_q4_g32_batch3_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch4BF16:
      return {qmm_vec_q4_g32_batch4_bf16, qmm_vec_q4_g32_batch4_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch5BF16:
      return {qmm_vec_q4_g32_batch5_bf16, qmm_vec_q4_g32_batch5_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch6BF16:
      return {qmm_vec_q4_g32_batch6_bf16, qmm_vec_q4_g32_batch6_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch7BF16:
      return {qmm_vec_q4_g32_batch7_bf16, qmm_vec_q4_g32_batch7_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch8BF16:
      return {qmm_vec_q4_g32_batch8_bf16, qmm_vec_q4_g32_batch8_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch2BF16:
      return {qmm_vec_q4_g128_batch2_bf16, qmm_vec_q4_g128_batch2_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch3BF16:
      return {qmm_vec_q4_g128_batch3_bf16, qmm_vec_q4_g128_batch3_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch4BF16:
      return {qmm_vec_q4_g128_batch4_bf16, qmm_vec_q4_g128_batch4_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch5BF16:
      return {qmm_vec_q4_g128_batch5_bf16, qmm_vec_q4_g128_batch5_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch6BF16:
      return {qmm_vec_q4_g128_batch6_bf16, qmm_vec_q4_g128_batch6_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch7BF16:
      return {qmm_vec_q4_g128_batch7_bf16, qmm_vec_q4_g128_batch7_bf16_size};
    case ComputeKernel::QmmVecQ4G128Batch8BF16:
      return {qmm_vec_q4_g128_batch8_bf16, qmm_vec_q4_g128_batch8_bf16_size};
    case ComputeKernel::QmmVecQ4G64Batch2F16:
      return {qmm_vec_q4_g64_batch2_f16, qmm_vec_q4_g64_batch2_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch3F16:
      return {qmm_vec_q4_g64_batch3_f16, qmm_vec_q4_g64_batch3_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch4F16:
      return {qmm_vec_q4_g64_batch4_f16, qmm_vec_q4_g64_batch4_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch5F16:
      return {qmm_vec_q4_g64_batch5_f16, qmm_vec_q4_g64_batch5_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch6F16:
      return {qmm_vec_q4_g64_batch6_f16, qmm_vec_q4_g64_batch6_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch7F16:
      return {qmm_vec_q4_g64_batch7_f16, qmm_vec_q4_g64_batch7_f16_size};
    case ComputeKernel::QmmVecQ4G64Batch8F16:
      return {qmm_vec_q4_g64_batch8_f16, qmm_vec_q4_g64_batch8_f16_size};
    case ComputeKernel::QmmVecQ2Batch2BF16:
      return {qmm_vec_q2_batch2_bf16, qmm_vec_q2_batch2_bf16_size};
    case ComputeKernel::QmmVecQ2Batch3BF16:
      return {qmm_vec_q2_batch3_bf16, qmm_vec_q2_batch3_bf16_size};
    case ComputeKernel::QmmVecQ2Batch4BF16:
      return {qmm_vec_q2_batch4_bf16, qmm_vec_q2_batch4_bf16_size};
    case ComputeKernel::QmmVecQ2Batch5BF16:
      return {qmm_vec_q2_batch5_bf16, qmm_vec_q2_batch5_bf16_size};
    case ComputeKernel::QmmVecQ2Batch6BF16:
      return {qmm_vec_q2_batch6_bf16, qmm_vec_q2_batch6_bf16_size};
    case ComputeKernel::QmmVecQ2Batch7BF16:
      return {qmm_vec_q2_batch7_bf16, qmm_vec_q2_batch7_bf16_size};
    case ComputeKernel::QmmVecQ2Batch8BF16:
      return {qmm_vec_q2_batch8_bf16, qmm_vec_q2_batch8_bf16_size};
    case ComputeKernel::QmmVecQ3Batch2BF16:
      return {qmm_vec_q3_batch2_bf16, qmm_vec_q3_batch2_bf16_size};
    case ComputeKernel::QmmVecQ3Batch3BF16:
      return {qmm_vec_q3_batch3_bf16, qmm_vec_q3_batch3_bf16_size};
    case ComputeKernel::QmmVecQ3Batch4BF16:
      return {qmm_vec_q3_batch4_bf16, qmm_vec_q3_batch4_bf16_size};
    case ComputeKernel::QmmVecQ3Batch5BF16:
      return {qmm_vec_q3_batch5_bf16, qmm_vec_q3_batch5_bf16_size};
    case ComputeKernel::QmmVecQ3Batch6BF16:
      return {qmm_vec_q3_batch6_bf16, qmm_vec_q3_batch6_bf16_size};
    case ComputeKernel::QmmVecQ3Batch7BF16:
      return {qmm_vec_q3_batch7_bf16, qmm_vec_q3_batch7_bf16_size};
    case ComputeKernel::QmmVecQ3Batch8BF16:
      return {qmm_vec_q3_batch8_bf16, qmm_vec_q3_batch8_bf16_size};
    case ComputeKernel::QmmVecQ4G32Batch2F16:
      return {qmm_vec_q4_g32_batch2_f16, qmm_vec_q4_g32_batch2_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch3F16:
      return {qmm_vec_q4_g32_batch3_f16, qmm_vec_q4_g32_batch3_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch4F16:
      return {qmm_vec_q4_g32_batch4_f16, qmm_vec_q4_g32_batch4_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch5F16:
      return {qmm_vec_q4_g32_batch5_f16, qmm_vec_q4_g32_batch5_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch6F16:
      return {qmm_vec_q4_g32_batch6_f16, qmm_vec_q4_g32_batch6_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch7F16:
      return {qmm_vec_q4_g32_batch7_f16, qmm_vec_q4_g32_batch7_f16_size};
    case ComputeKernel::QmmVecQ4G32Batch8F16:
      return {qmm_vec_q4_g32_batch8_f16, qmm_vec_q4_g32_batch8_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch1F16:
      return {qmm_vec_q4_g128_batch1_f16, qmm_vec_q4_g128_batch1_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch2F16:
      return {qmm_vec_q4_g128_batch2_f16, qmm_vec_q4_g128_batch2_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch3F16:
      return {qmm_vec_q4_g128_batch3_f16, qmm_vec_q4_g128_batch3_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch4F16:
      return {qmm_vec_q4_g128_batch4_f16, qmm_vec_q4_g128_batch4_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch5F16:
      return {qmm_vec_q4_g128_batch5_f16, qmm_vec_q4_g128_batch5_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch6F16:
      return {qmm_vec_q4_g128_batch6_f16, qmm_vec_q4_g128_batch6_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch7F16:
      return {qmm_vec_q4_g128_batch7_f16, qmm_vec_q4_g128_batch7_f16_size};
    case ComputeKernel::QmmVecQ4G128Batch8F16:
      return {qmm_vec_q4_g128_batch8_f16, qmm_vec_q4_g128_batch8_f16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8BF16:
      return {
          qmm_vec_q4_word_subgroup_batch5_r2s8_bf16,
          qmm_vec_q4_word_subgroup_batch5_r2s8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch5_r2s8_w1_bf16,
          qmm_vec_q4_word_subgroup_batch5_r2s8_w1_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8BF16:
      return {
          qmm_vec_q4_word_subgroup_batch6_r2s8_bf16,
          qmm_vec_q4_word_subgroup_batch6_r2s8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch6_r2s8_w1_bf16,
          qmm_vec_q4_word_subgroup_batch6_r2s8_w1_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8BF16:
      return {
          qmm_vec_q4_word_subgroup_batch7_r2s8_bf16,
          qmm_vec_q4_word_subgroup_batch7_r2s8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch7_r2s8_w1_bf16,
          qmm_vec_q4_word_subgroup_batch7_r2s8_w1_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8BF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_bf16,
          qmm_vec_q4_word_subgroup_batch8_r2s8_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1BF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_w1_bf16,
          qmm_vec_q4_word_subgroup_batch8_r2s8_w1_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8XsBF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_xs_bf16,
          qmm_vec_q4_word_subgroup_batch8_r2s8_xs_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F16XsBF16:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_f16xs_bf16,
          qmm_vec_q4_word_subgroup_batch8_r2s8_f16xs_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch2R4S4BF16:
      return {
          qmm_vec_q4_word_subgroup_batch2_r4s4_bf16,
          qmm_vec_q4_word_subgroup_batch2_r4s4_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch3R4S4BF16:
      return {
          qmm_vec_q4_word_subgroup_batch3_r4s4_bf16,
          qmm_vec_q4_word_subgroup_batch3_r4s4_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4F32:
      return {
          qmm_vec_q4_word_subgroup_batch4_f32,
          qmm_vec_q4_word_subgroup_batch4_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch4W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch4_w1_f32,
          qmm_vec_q4_word_subgroup_batch4_w1_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8F32:
      return {
          qmm_vec_q4_word_subgroup_batch8_f32,
          qmm_vec_q4_word_subgroup_batch8_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch8_w1_f32,
          qmm_vec_q4_word_subgroup_batch8_w1_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8F32:
      return {
          qmm_vec_q4_word_subgroup_batch5_r2s8_f32,
          qmm_vec_q4_word_subgroup_batch5_r2s8_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch5R2S8W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch5_r2s8_w1_f32,
          qmm_vec_q4_word_subgroup_batch5_r2s8_w1_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8F32:
      return {
          qmm_vec_q4_word_subgroup_batch6_r2s8_f32,
          qmm_vec_q4_word_subgroup_batch6_r2s8_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch6R2S8W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch6_r2s8_w1_f32,
          qmm_vec_q4_word_subgroup_batch6_r2s8_w1_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8F32:
      return {
          qmm_vec_q4_word_subgroup_batch7_r2s8_f32,
          qmm_vec_q4_word_subgroup_batch7_r2s8_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch7R2S8W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch7_r2s8_w1_f32,
          qmm_vec_q4_word_subgroup_batch7_r2s8_w1_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8F32:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_f32,
          qmm_vec_q4_word_subgroup_batch8_r2s8_f32_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBatch8R2S8W1F32:
      return {
          qmm_vec_q4_word_subgroup_batch8_r2s8_w1_f32,
          qmm_vec_q4_word_subgroup_batch8_r2s8_w1_f32_size};
    case ComputeKernel::GatedDeltaPrefillRecur32MaskedBF16:
      return {
          gated_delta_prefill_recur32_masked_bf16,
          gated_delta_prefill_recur32_masked_bf16_size};
    case ComputeKernel::GatedDeltaPrefillRecur32Vec4BF16:
      return {
          gated_delta_prefill_recur32_vec4_bf16,
          gated_delta_prefill_recur32_vec4_bf16_size};
    case ComputeKernel::GatherQmmTileF16:
      return {gather_qmm_tile_f16, gather_qmm_tile_f16_size};
    case ComputeKernel::GatherQmmTileBF16:
      return {gather_qmm_tile_bf16, gather_qmm_tile_bf16_size};
    case ComputeKernel::GatherQmmSubDirectF16:
      return {gather_qmm_sub_direct_f16, gather_qmm_sub_direct_f16_size};
    case ComputeKernel::GatherQmmSubDirectBF16:
      return {gather_qmm_sub_direct_bf16, gather_qmm_sub_direct_bf16_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q4G32:
      return {qmm_coopmat_f16_q4g32, qmm_coopmat_f16_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16Q4G32:
      return {qmm_coopmat_m16_f16_q4g32, qmm_coopmat_m16_f16_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q4G32:
      return {qmm_coopmat_x32_q4g32, qmm_coopmat_x32_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32Q4G32:
      return {qmm_coopmat_m16_x32_q4g32, qmm_coopmat_m16_x32_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNQ4G32:
      return {qmm_coopmat_x32_fn_q4g32, qmm_coopmat_x32_fn_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNQ4G32:
      return {qmm_coopmat_m16_x32_fn_q4g32, qmm_coopmat_m16_x32_fn_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadQ4G32:
      return {qmm_coopmat_x32_fn_g4_pad_q4g32, qmm_coopmat_x32_fn_g4_pad_q4g32_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q8G64:
      return {qmm_coopmat_f16_q8g64, qmm_coopmat_f16_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q2:
      return {qmm_coopmat_f16_q2, qmm_coopmat_f16_q2_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q2:
      return {qmm_coopmat_x32_q2, qmm_coopmat_x32_q2_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q3:
      return {qmm_coopmat_f16_q3, qmm_coopmat_f16_q3_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q3:
      return {qmm_coopmat_x32_q3, qmm_coopmat_x32_q3_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q6:
      return {qmm_coopmat_f16_q6, qmm_coopmat_f16_q6_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q6:
      return {qmm_coopmat_x32_q6, qmm_coopmat_x32_q6_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16Q8G64:
      return {qmm_coopmat_m16_f16_q8g64, qmm_coopmat_m16_f16_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q8G64:
      return {qmm_coopmat_x32_q8g64, qmm_coopmat_x32_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32Q8G64:
      return {qmm_coopmat_m16_x32_q8g64, qmm_coopmat_m16_x32_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNQ8G64:
      return {qmm_coopmat_x32_fn_q8g64, qmm_coopmat_x32_fn_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNQ8G64:
      return {qmm_coopmat_m16_x32_fn_q8g64, qmm_coopmat_m16_x32_fn_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G64:
      return {qmm_coopmat_x32_fn_g4_pad_q8g64, qmm_coopmat_x32_fn_g4_pad_q8g64_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q8G32:
      return {qmm_coopmat_f16_q8g32, qmm_coopmat_f16_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16Q8G32:
      return {qmm_coopmat_m16_f16_q8g32, qmm_coopmat_m16_f16_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q8G32:
      return {qmm_coopmat_x32_q8g32, qmm_coopmat_x32_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32Q8G32:
      return {qmm_coopmat_m16_x32_q8g32, qmm_coopmat_m16_x32_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNQ8G32:
      return {qmm_coopmat_x32_fn_q8g32, qmm_coopmat_x32_fn_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNQ8G32:
      return {qmm_coopmat_m16_x32_fn_q8g32, qmm_coopmat_m16_x32_fn_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G32:
      return {qmm_coopmat_x32_fn_g4_pad_q8g32, qmm_coopmat_x32_fn_g4_pad_q8g32_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q4G128:
      return {qmm_coopmat_f16_q4g128, qmm_coopmat_f16_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16Q4G128:
      return {qmm_coopmat_m16_f16_q4g128, qmm_coopmat_m16_f16_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q4G128:
      return {qmm_coopmat_x32_q4g128, qmm_coopmat_x32_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32Q4G128:
      return {qmm_coopmat_m16_x32_q4g128, qmm_coopmat_m16_x32_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNQ4G128:
      return {qmm_coopmat_x32_fn_q4g128, qmm_coopmat_x32_fn_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNQ4G128:
      return {qmm_coopmat_m16_x32_fn_q4g128, qmm_coopmat_m16_x32_fn_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadQ4G128:
      return {qmm_coopmat_x32_fn_g4_pad_q4g128, qmm_coopmat_x32_fn_g4_pad_q4g128_size};
    case ComputeKernel::QmmPrefillCoopmatF16Q8G128:
      return {qmm_coopmat_f16_q8g128, qmm_coopmat_f16_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16F16Q8G128:
      return {qmm_coopmat_m16_f16_q8g128, qmm_coopmat_m16_f16_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32Q8G128:
      return {qmm_coopmat_x32_q8g128, qmm_coopmat_x32_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32Q8G128:
      return {qmm_coopmat_m16_x32_q8g128, qmm_coopmat_m16_x32_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNQ8G128:
      return {qmm_coopmat_x32_fn_q8g128, qmm_coopmat_x32_fn_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatM16BF16X32FullNQ8G128:
      return {qmm_coopmat_m16_x32_fn_q8g128, qmm_coopmat_m16_x32_fn_q8g128_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadQ8G128:
      return {qmm_coopmat_x32_fn_g4_pad_q8g128, qmm_coopmat_x32_fn_g4_pad_q8g128_size};
    case ComputeKernel::QmmVecWordSubgroupF16Q4G32:
      return {qmm_vec_word_subgroup_f16_q4g32, qmm_vec_word_subgroup_f16_q4g32_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q4G32:
      return {qmm_vec_word_subgroup_bf16_q4g32, qmm_vec_word_subgroup_bf16_q4g32_size};
    case ComputeKernel::QmmVecWordSubgroupF16Q8G64:
      return {qmm_vec_word_subgroup_f16_q8g64, qmm_vec_word_subgroup_f16_q8g64_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G64:
      return {qmm_vec_word_subgroup_bf16_q8g64, qmm_vec_word_subgroup_bf16_q8g64_size};
    case ComputeKernel::QmmVecWordSubgroupF16Q8G32:
      return {qmm_vec_word_subgroup_f16_q8g32, qmm_vec_word_subgroup_f16_q8g32_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G32:
      return {qmm_vec_word_subgroup_bf16_q8g32, qmm_vec_word_subgroup_bf16_q8g32_size};
    case ComputeKernel::QmmVecWordSubgroupF16Q8G128:
      return {qmm_vec_word_subgroup_f16_q8g128, qmm_vec_word_subgroup_f16_q8g128_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G128:
      return {qmm_vec_word_subgroup_bf16_q8g128, qmm_vec_word_subgroup_bf16_q8g128_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G64R2S16W2:
      return {qmm_vec_word_subgroup_bf16_q8g64_r2s16w2, qmm_vec_word_subgroup_bf16_q8g64_r2s16w2_size};
    case ComputeKernel::QmmVecWordSubgroupBF16Q8G32R2S16W2:
      return {qmm_vec_word_subgroup_bf16_q8g32_r2s16w2, qmm_vec_word_subgroup_bf16_q8g32_r2s16w2_size};
    case ComputeKernel::QmmVecQ2WordSubgroupF32:
      return {qmm_vec_q2_word_subgroup_f32,
              qmm_vec_q2_word_subgroup_f32_size};
    case ComputeKernel::QmmVecQ2WordSubgroupF32ConstF16:
      return {qmm_vec_q2_word_subgroup_f32_const_f16,
              qmm_vec_q2_word_subgroup_f32_const_f16_size};
    case ComputeKernel::QmmVecQ2WordSubgroupF32ConstBF16:
      return {qmm_vec_q2_word_subgroup_f32_const_bf16,
              qmm_vec_q2_word_subgroup_f32_const_bf16_size};
    case ComputeKernel::QmmVecQ2WordSubgroupF16:
      return {qmm_vec_q2_word_subgroup_f16,
              qmm_vec_q2_word_subgroup_f16_size};
    case ComputeKernel::QmmVecQ2WordSubgroupBF16:
      return {qmm_vec_q2_word_subgroup_bf16,
              qmm_vec_q2_word_subgroup_bf16_size};
    case ComputeKernel::QmmVecQ3WordSubgroupF32:
      return {qmm_vec_q3_word_subgroup_f32,
              qmm_vec_q3_word_subgroup_f32_size};
    case ComputeKernel::QmmVecQ3WordSubgroupF16:
      return {qmm_vec_q3_word_subgroup_f16,
              qmm_vec_q3_word_subgroup_f16_size};
    case ComputeKernel::QmmVecQ3WordSubgroupBF16:
      return {qmm_vec_q3_word_subgroup_bf16,
              qmm_vec_q3_word_subgroup_bf16_size};
    case ComputeKernel::GatherQmmSubDirectR4F16:
      return {gather_qmm_sub_direct_r4_f16, gather_qmm_sub_direct_r4_f16_size};
    case ComputeKernel::GatherQmmSubDirectR4BF16:
      return {gather_qmm_sub_direct_r4_bf16, gather_qmm_sub_direct_r4_bf16_size};
    case ComputeKernel::GatherQmmSubDirectR8F16:
      return {gather_qmm_sub_direct_r8_f16, gather_qmm_sub_direct_r8_f16_size};
    case ComputeKernel::GatherQmmSubDirectR8BF16:
      return {gather_qmm_sub_direct_r8_bf16, gather_qmm_sub_direct_r8_bf16_size};
    case ComputeKernel::GatherQmmSubDirectR8Q3F16:
      return {gather_qmm_sub_direct_r8_q3_f16, gather_qmm_sub_direct_r8_q3_f16_size};
    case ComputeKernel::GatherQmmNbSubFpF32:
      return {gather_qmm_nb_sub_fp_f32, gather_qmm_nb_sub_fp_f32_size};
    case ComputeKernel::GatherQmmNbSubFpF16:
      return {gather_qmm_nb_sub_fp_f16, gather_qmm_nb_sub_fp_f16_size};
    case ComputeKernel::GatherQmmNbSubFpBF16:
      return {gather_qmm_nb_sub_fp_bf16, gather_qmm_nb_sub_fp_bf16_size};
    case ComputeKernel::GatherQmmNbSubFpHgsF32:
      return {gather_qmm_nb_sub_fp_hgs_f32, gather_qmm_nb_sub_fp_hgs_f32_size};
    case ComputeKernel::GatherQmmNbSubFpHgsF16:
      return {gather_qmm_nb_sub_fp_hgs_f16, gather_qmm_nb_sub_fp_hgs_f16_size};
    case ComputeKernel::GatherQmmNbSubFpHgsBF16:
      return {gather_qmm_nb_sub_fp_hgs_bf16, gather_qmm_nb_sub_fp_hgs_bf16_size};
    case ComputeKernel::GatherQmmFpWordF32:
      return {gather_qmm_fp_word_f32, gather_qmm_fp_word_f32_size};
    case ComputeKernel::GatherQmmFpWordF16:
      return {gather_qmm_fp_word_f16, gather_qmm_fp_word_f16_size};
    case ComputeKernel::GatherQmmFpWordBF16:
      return {gather_qmm_fp_word_bf16, gather_qmm_fp_word_bf16_size};
    case ComputeKernel::GatherQmmFp4WordBF16:
      return {gather_qmm_fp4_word_bf16, gather_qmm_fp4_word_bf16_size};
    case ComputeKernel::GatherQmmFp4Word2BF16:
      return {gather_qmm_fp4_word2_bf16, gather_qmm_fp4_word2_bf16_size};
    case ComputeKernel::GatherQmmFp4W2R4S8BF16:
      return {gather_qmm_fp4_w2_r4s8_bf16, gather_qmm_fp4_w2_r4s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4W2R4S8BF16:
      return {gather_qmm_nvfp4_w2_r4s8_bf16, gather_qmm_nvfp4_w2_r4s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp4W2R4S8BF16:
      return {gather_qmm_mxfp4_w2_r4s8_bf16, gather_qmm_mxfp4_w2_r4s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp8W4R4S8BF16:
      return {gather_qmm_mxfp8_w4_r4s8_bf16, gather_qmm_mxfp8_w4_r4s8_bf16_size};
    case ComputeKernel::GatherQmmExpertGroup4:
      return {gather_qmm_expert_group4, gather_qmm_expert_group4_size};
    case ComputeKernel::GatherQmmNvfp4W2Group4BF16:
      return {gather_qmm_nvfp4_w2_group4_bf16, gather_qmm_nvfp4_w2_group4_bf16_size};
    case ComputeKernel::GatherQmmMxfp4W2Group4BF16:
      return {gather_qmm_mxfp4_w2_group4_bf16, gather_qmm_mxfp4_w2_group4_bf16_size};
    case ComputeKernel::GatherQmmMxfp8W4Group4BF16:
      return {gather_qmm_mxfp8_w4_group4_bf16, gather_qmm_mxfp8_w4_group4_bf16_size};
    case ComputeKernel::GatherQmmQ4W2Group4BF16:
      return {gather_qmm_q4_w2_group4_bf16, gather_qmm_q4_w2_group4_bf16_size};
    case ComputeKernel::GatherQmmQ4W2Group4F16:
      return {gather_qmm_q4_w2_group4_f16, gather_qmm_q4_w2_group4_f16_size};
    case ComputeKernel::DepthAttentionF32:
      return {depth_attention_f32, depth_attention_f32_size};
    case ComputeKernel::InklingShortConvBF16:
      return {inkling_short_conv_bf16, inkling_short_conv_bf16_size};
    case ComputeKernel::InklingMessageGatePreBF16:
      return {inkling_message_gate_pre_bf16, inkling_message_gate_pre_bf16_size};
    case ComputeKernel::InklingMessageGatePostF32:
      return {inkling_message_gate_post_f32, inkling_message_gate_post_f32_size};
    case ComputeKernel::InklingL2ClipBF16:
      return {inkling_l2_clip_bf16, inkling_l2_clip_bf16_size};
    case ComputeKernel::InklingGatedMulBF16:
      return {inkling_gated_mul_bf16, inkling_gated_mul_bf16_size};
    case ComputeKernel::InklingSwigluInterleavedBF16:
      return {inkling_swiglu_interleaved_bf16, inkling_swiglu_interleaved_bf16_size};
    case ComputeKernel::InklingMoeRouterF32:
      return {inkling_moe_router_f32, inkling_moe_router_f32_size};
    case ComputeKernel::InklingMoeCombineBF16:
      return {inkling_moe_combine_bf16, inkling_moe_combine_bf16_size};
    case ComputeKernel::ErgoMoeInvRmsBF16:
      return {ergo_moe_inv_rms_bf16, ergo_moe_inv_rms_bf16_size};
    case ComputeKernel::ErgoMoeInvRmsF16:
      return {ergo_moe_inv_rms_f16, ergo_moe_inv_rms_f16_size};
    case ComputeKernel::ErgoMoeCombineBF16:
      return {ergo_moe_combine_bf16, ergo_moe_combine_bf16_size};
    case ComputeKernel::ErgoMoeCombineF16:
      return {ergo_moe_combine_f16, ergo_moe_combine_f16_size};
    case ComputeKernel::MoeWeightedSumBF16:
      return {moe_weighted_sum_bf16, moe_weighted_sum_bf16_size};
    case ComputeKernel::MoeSoftmaxTopkRenormBF16:
      return {moe_softmax_topk_renorm_bf16, moe_softmax_topk_renorm_bf16_size};
    case ComputeKernel::MoeRegTopkRenormBF16:
      return {moe_reg_topk_renorm_bf16, moe_reg_topk_renorm_bf16_size};
    case ComputeKernel::MoeRegTopkRenormF16:
      return {moe_reg_topk_renorm_f16, moe_reg_topk_renorm_f16_size};
    case ComputeKernel::GegluBF16:
      return {geglu_bf16, geglu_bf16_size};
    case ComputeKernel::ErgoPostResNormBF16:
      return {ergo_post_res_norm_bf16, ergo_post_res_norm_bf16_size};
    case ComputeKernel::NormAddBF16:
      return {norm_add_bf16, norm_add_bf16_size};
    case ComputeKernel::NormAddNormBF16:
      return {norm_add_norm_bf16, norm_add_norm_bf16_size};
    case ComputeKernel::RmsNormSandwichBF16:
      return {rms_norm_sandwich_bf16, rms_norm_sandwich_bf16_size};
    case ComputeKernel::InklingRelMaskBF16:
      return {inkling_rel_mask_bf16, inkling_rel_mask_bf16_size};
    case ComputeKernel::InklingDynShortConvBF16:
      return {inkling_dyn_short_conv_bf16, inkling_dyn_short_conv_bf16_size};
    case ComputeKernel::InklingRmsNormCastBF16:
      return {inkling_rms_norm_cast_bf16, inkling_rms_norm_cast_bf16_size};
    case ComputeKernel::InklingMessageGatePostNormBF16:
      return {inkling_message_gate_post_norm_bf16, inkling_message_gate_post_norm_bf16_size};
    case ComputeKernel::InklingQkvrNormBF16:
      return {inkling_qkvr_norm_bf16, inkling_qkvr_norm_bf16_size};
    case ComputeKernel::InklingPostAttnConvNormBF16:
      return {inkling_post_attn_conv_norm_bf16, inkling_post_attn_conv_norm_bf16_size};
    case ComputeKernel::InklingPostMlpConvResBF16:
      return {inkling_post_mlp_conv_res_bf16, inkling_post_mlp_conv_res_bf16_size};
    case ComputeKernel::InklingL2ClipSg32BF16:
      return {inkling_l2_clip_sg32_bf16, inkling_l2_clip_sg32_bf16_size};
    case ComputeKernel::InklingMoeRouterSg32F32:
      return {inkling_moe_router_sg32_f32, inkling_moe_router_sg32_f32_size};
    case ComputeKernel::InklingMessageGatePostSg32F32:
      return {inkling_message_gate_post_sg32_f32, inkling_message_gate_post_sg32_f32_size};
    case ComputeKernel::InklingMessageGatePostBatchSg32F32:
      return {
          inkling_message_gate_post_batch_sg32_f32,
          inkling_message_gate_post_batch_sg32_f32_size};
    case ComputeKernel::QmmVecQ4Top1S8BF16:
      return {qmm_vec_q4_top1_s8_bf16, qmm_vec_q4_top1_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Top1S16BF16:
      return {qmm_vec_q4_top1_s16_bf16, qmm_vec_q4_top1_s16_bf16_size};
    case ComputeKernel::QmmVecQ4Top1Merge:
      return {qmm_vec_q4_top1_merge, qmm_vec_q4_top1_merge_size};
    case ComputeKernel::QmmVecQ4Top1LogitsBF16:
      return {qmm_vec_q4_top1_logits_bf16, qmm_vec_q4_top1_logits_bf16_size};
    case ComputeKernel::InklingMessageGatePostTileF32:
      return {inkling_message_gate_post_tile_f32, inkling_message_gate_post_tile_f32_size};
    case ComputeKernel::InklingMessageGatePostNormSg32BF16:
      return {inkling_message_gate_post_norm_sg32_bf16, inkling_message_gate_post_norm_sg32_bf16_size};
    case ComputeKernel::InklingPostAttnConvNormSg32BF16:
      return {inkling_post_attn_conv_norm_sg32_bf16, inkling_post_attn_conv_norm_sg32_bf16_size};
    case ComputeKernel::InklingPostMlpConvResSg32BF16:
      return {inkling_post_mlp_conv_res_sg32_bf16, inkling_post_mlp_conv_res_sg32_bf16_size};
    case ComputeKernel::InklingPostAttnConvNormSplitSg32BF16:
      return {inkling_post_attn_conv_norm_split_sg32_bf16, inkling_post_attn_conv_norm_split_sg32_bf16_size};
    case ComputeKernel::InklingPostMlpConvResSplitSg32BF16:
      return {inkling_post_mlp_conv_res_split_sg32_bf16, inkling_post_mlp_conv_res_split_sg32_bf16_size};
    case ComputeKernel::InklingPostAttnConvNormSplitApplySg32BF16:
      return {inkling_post_attn_conv_norm_split_apply_sg32_bf16, inkling_post_attn_conv_norm_split_apply_sg32_bf16_size};
    case ComputeKernel::InklingPostAttnConvNormSplitSumSqSg32BF16:
      return {inkling_post_attn_conv_norm_split_sumsq_sg32_bf16, inkling_post_attn_conv_norm_split_sumsq_sg32_bf16_size};
    case ComputeKernel::InklingPostMlpConvResSplitApplySg32BF16:
      return {inkling_post_mlp_conv_res_split_apply_sg32_bf16, inkling_post_mlp_conv_res_split_apply_sg32_bf16_size};
    case ComputeKernel::InklingPostMlpConvResSplitCombineSg32BF16:
      return {
          inkling_post_mlp_conv_res_split_combine_sg32_bf16,
          inkling_post_mlp_conv_res_split_combine_sg32_bf16_size};
    case ComputeKernel::InklingPostMlpConvResSplitApplyCombineSg32BF16:
      return {
          inkling_post_mlp_conv_res_split_apply_combine_sg32_bf16,
          inkling_post_mlp_conv_res_split_apply_combine_sg32_bf16_size};
    case ComputeKernel::InklingMoeRouterFusedVec4Sg32F32:
      return {inkling_moe_router_fused_vec4_sg32_f32, inkling_moe_router_fused_vec4_sg32_f32_size};
    case ComputeKernel::InklingNormApplyF32:
      return {inkling_norm_apply_f32, inkling_norm_apply_f32_size};
    case ComputeKernel::DepthAttentionNormBF16:
      return {depth_attention_norm_bf16, depth_attention_norm_bf16_size};
    case ComputeKernel::DepthAttentionNormSg32BF16:
      return {depth_attention_norm_sg32_bf16, depth_attention_norm_sg32_bf16_size};
    case ComputeKernel::InklingRelLogitsMaskBF16:
      return {inkling_rel_logits_mask_bf16, inkling_rel_logits_mask_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownBF16:
      return {inkling_message_gate_pre_down_bf16, inkling_message_gate_pre_down_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownTokenBF16:
      return {
          inkling_message_gate_pre_down_token_bf16,
          inkling_message_gate_pre_down_token_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownTileBF16:
      return {
          inkling_message_gate_pre_down_tile_bf16,
          inkling_message_gate_pre_down_tile_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownPairBF16:
      return {
          inkling_message_gate_pre_down_pair_bf16,
          inkling_message_gate_pre_down_pair_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownBatchBF16:
      return {
          inkling_message_gate_pre_down_batch_bf16,
          inkling_message_gate_pre_down_batch_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownBatchSg32BF16:
      return {
          inkling_message_gate_pre_down_batch_sg32_bf16,
          inkling_message_gate_pre_down_batch_sg32_bf16_size};
    case ComputeKernel::InklingMoeRouterScoresSg32F32:
      return {inkling_moe_router_scores_sg32_f32, inkling_moe_router_scores_sg32_f32_size};
    case ComputeKernel::InklingMoeRouterScoresBatchSg32F32:
      return {
          inkling_moe_router_scores_batch_sg32_f32,
          inkling_moe_router_scores_batch_sg32_f32_size};
    case ComputeKernel::InklingMoeRouterScoresTileF32:
      return {inkling_moe_router_scores_tile_f32, inkling_moe_router_scores_tile_f32_size};
    case ComputeKernel::SdpaDecodeSplitMsP1R1BF16Hd128:
      return {sdpa_decode_split_ms_p1_r1_bf16_hd128, sdpa_decode_split_ms_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP1R2BF16Hd128:
      return {sdpa_decode_split_ms_p1_r2_bf16_hd128, sdpa_decode_split_ms_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP1R3BF16Hd128:
      return {sdpa_decode_split_ms_p1_r3_bf16_hd128, sdpa_decode_split_ms_p1_r3_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP1R4BF16Hd128:
      return {sdpa_decode_split_ms_p1_r4_bf16_hd128, sdpa_decode_split_ms_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP1R8BF16Hd128:
      return {sdpa_decode_split_ms_p1_r8_bf16_hd128, sdpa_decode_split_ms_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP2BF16Hd128:
      return {sdpa_decode_split_ms_p2_bf16_hd128, sdpa_decode_split_ms_p2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R1BF16Hd128:
      return {sdpa_decode_split_q8_ms_p1_r1_bf16_hd128, sdpa_decode_split_q8_ms_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R2BF16Hd128:
      return {sdpa_decode_split_q8_ms_p1_r2_bf16_hd128, sdpa_decode_split_q8_ms_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R3BF16Hd128:
      return {sdpa_decode_split_q8_ms_p1_r3_bf16_hd128, sdpa_decode_split_q8_ms_p1_r3_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R4BF16Hd128:
      return {sdpa_decode_split_q8_ms_p1_r4_bf16_hd128, sdpa_decode_split_q8_ms_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8BF16Hd128:
      return {sdpa_decode_split_q8_ms_p1_r8_bf16_hd128, sdpa_decode_split_q8_ms_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R1BF16Hd128:
      return {sdpa_decode_split_q4_ms_p1_r1_bf16_hd128, sdpa_decode_split_q4_ms_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R2BF16Hd128:
      return {sdpa_decode_split_q4_ms_p1_r2_bf16_hd128, sdpa_decode_split_q4_ms_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R3BF16Hd128:
      return {sdpa_decode_split_q4_ms_p1_r3_bf16_hd128, sdpa_decode_split_q4_ms_p1_r3_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R4BF16Hd128:
      return {sdpa_decode_split_q4_ms_p1_r4_bf16_hd128, sdpa_decode_split_q4_ms_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R8BF16Hd128:
      return {sdpa_decode_split_q4_ms_p1_r8_bf16_hd128, sdpa_decode_split_q4_ms_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R1BF16Hd256:
      return {sdpa_decode_split_q8_ms_p1_r1_bf16_hd256, sdpa_decode_split_q8_ms_p1_r1_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R2BF16Hd256:
      return {sdpa_decode_split_q8_ms_p1_r2_bf16_hd256, sdpa_decode_split_q8_ms_p1_r2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R4BF16Hd256:
      return {sdpa_decode_split_q8_ms_p1_r4_bf16_hd256, sdpa_decode_split_q8_ms_p1_r4_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8BF16Hd256:
      return {sdpa_decode_split_q8_ms_p1_r8_bf16_hd256, sdpa_decode_split_q8_ms_p1_r8_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ8MsP1R8Stage64BF16Hd256:
      return {sdpa_decode_split_q8_ms_p1_r8_stage64_bf16_hd256,
              sdpa_decode_split_q8_ms_p1_r8_stage64_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R1BF16Hd256:
      return {sdpa_decode_split_q4_ms_p1_r1_bf16_hd256, sdpa_decode_split_q4_ms_p1_r1_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R2BF16Hd256:
      return {sdpa_decode_split_q4_ms_p1_r2_bf16_hd256, sdpa_decode_split_q4_ms_p1_r2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R4BF16Hd256:
      return {sdpa_decode_split_q4_ms_p1_r4_bf16_hd256, sdpa_decode_split_q4_ms_p1_r4_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitQ4MsP1R8BF16Hd256:
      return {sdpa_decode_split_q4_ms_p1_r8_bf16_hd256, sdpa_decode_split_q4_ms_p1_r8_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R1BF16Hd128:
      return {sdpa_decode_sealkv_q4_p1_r1_bf16_hd128, sdpa_decode_sealkv_q4_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R2BF16Hd128:
      return {sdpa_decode_sealkv_q4_p1_r2_bf16_hd128, sdpa_decode_sealkv_q4_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R4BF16Hd128:
      return {sdpa_decode_sealkv_q4_p1_r4_bf16_hd128, sdpa_decode_sealkv_q4_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R8BF16Hd128:
      return {sdpa_decode_sealkv_q4_p1_r8_bf16_hd128, sdpa_decode_sealkv_q4_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R1BF16Hd128:
      return {sdpa_decode_sealkv_q8_p1_r1_bf16_hd128, sdpa_decode_sealkv_q8_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R2BF16Hd128:
      return {sdpa_decode_sealkv_q8_p1_r2_bf16_hd128, sdpa_decode_sealkv_q8_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R4BF16Hd128:
      return {sdpa_decode_sealkv_q8_p1_r4_bf16_hd128, sdpa_decode_sealkv_q8_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R8BF16Hd128:
      return {sdpa_decode_sealkv_q8_p1_r8_bf16_hd128, sdpa_decode_sealkv_q8_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R1BF16Hd128:
      return {sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd128, sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R2BF16Hd128:
      return {sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd128, sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R4BF16Hd128:
      return {sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd128, sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R8BF16Hd128:
      return {sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd128, sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSplitMsP2BF16Hd256:
      return {sdpa_decode_split_ms_p2_bf16_hd256, sdpa_decode_split_ms_p2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R1BF16Hd256:
      return {sdpa_decode_sealkv_q4_p1_r1_bf16_hd256, sdpa_decode_sealkv_q4_p1_r1_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R2BF16Hd256:
      return {sdpa_decode_sealkv_q4_p1_r2_bf16_hd256, sdpa_decode_sealkv_q4_p1_r2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R4BF16Hd256:
      return {sdpa_decode_sealkv_q4_p1_r4_bf16_hd256, sdpa_decode_sealkv_q4_p1_r4_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ4P1R8BF16Hd256:
      return {sdpa_decode_sealkv_q4_p1_r8_bf16_hd256, sdpa_decode_sealkv_q4_p1_r8_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R1BF16Hd256:
      return {sdpa_decode_sealkv_q8_p1_r1_bf16_hd256, sdpa_decode_sealkv_q8_p1_r1_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R2BF16Hd256:
      return {sdpa_decode_sealkv_q8_p1_r2_bf16_hd256, sdpa_decode_sealkv_q8_p1_r2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R4BF16Hd256:
      return {sdpa_decode_sealkv_q8_p1_r4_bf16_hd256, sdpa_decode_sealkv_q8_p1_r4_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvQ8P1R8BF16Hd256:
      return {sdpa_decode_sealkv_q8_p1_r8_bf16_hd256, sdpa_decode_sealkv_q8_p1_r8_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R1BF16Hd256:
      return {sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd256, sdpa_decode_sealkv_k4v2_p1_r1_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R2BF16Hd256:
      return {sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd256, sdpa_decode_sealkv_k4v2_p1_r2_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R4BF16Hd256:
      return {sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd256, sdpa_decode_sealkv_k4v2_p1_r4_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSealKvK4V2P1R8BF16Hd256:
      return {sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd256, sdpa_decode_sealkv_k4v2_p1_r8_bf16_hd256_size};
    case ComputeKernel::SealKvSealBlocksBF16:
      return {sealkv_seal_blocks_bf16, sealkv_seal_blocks_bf16_size};
    case ComputeKernel::InklingMoeRouterTopKF32:
      return {inkling_moe_router_topk_f32, inkling_moe_router_topk_f32_size};
    case ComputeKernel::ReduceRowChunkF32:
      return {reduce_row_chunk_f32, reduce_row_chunk_f32_size};
    case ComputeKernel::ReduceRowChunkF16:
      return {reduce_row_chunk_f16, reduce_row_chunk_f16_size};
    case ComputeKernel::ReduceRowChunkBF16:
      return {reduce_row_chunk_bf16, reduce_row_chunk_bf16_size};
    case ComputeKernel::ReduceRowCombineF32:
      return {reduce_row_combine_f32, reduce_row_combine_f32_size};
    case ComputeKernel::ReduceRowCombineF16:
      return {reduce_row_combine_f16, reduce_row_combine_f16_size};
    case ComputeKernel::ReduceRowCombineBF16:
      return {reduce_row_combine_bf16, reduce_row_combine_bf16_size};
    case ComputeKernel::ReduceRowProdSingleF32:
      return {reduce_row_prod_single_f32, reduce_row_prod_single_f32_size};
    case ComputeKernel::ReduceRowProdSingleF16:
      return {reduce_row_prod_single_f16, reduce_row_prod_single_f16_size};
    case ComputeKernel::ReduceRowProdSingleBF16:
      return {reduce_row_prod_single_bf16, reduce_row_prod_single_bf16_size};
    case ComputeKernel::ReduceRowProdChunkF32:
      return {reduce_row_prod_chunk_f32, reduce_row_prod_chunk_f32_size};
    case ComputeKernel::ReduceRowProdChunkF16:
      return {reduce_row_prod_chunk_f16, reduce_row_prod_chunk_f16_size};
    case ComputeKernel::ReduceRowProdChunkBF16:
      return {reduce_row_prod_chunk_bf16, reduce_row_prod_chunk_bf16_size};
    case ComputeKernel::ReduceRowProdMergeF32:
      return {reduce_row_prod_merge_f32, reduce_row_prod_merge_f32_size};
    case ComputeKernel::ReduceRowProdMergeF16:
      return {reduce_row_prod_merge_f16, reduce_row_prod_merge_f16_size};
    case ComputeKernel::ReduceRowProdMergeBF16:
      return {reduce_row_prod_merge_bf16, reduce_row_prod_merge_bf16_size};
    case ComputeKernel::ReduceRowI64Chunk:
      return {reduce_row_i64_chunk, reduce_row_i64_chunk_size};
    case ComputeKernel::ReduceRowI64Merge:
      return {reduce_row_i64_merge, reduce_row_i64_merge_size};
    case ComputeKernel::ReduceRowU64Chunk:
      return {reduce_row_u64_chunk, reduce_row_u64_chunk_size};
    case ComputeKernel::ReduceRowU64Merge:
      return {reduce_row_u64_merge, reduce_row_u64_merge_size};
    case ComputeKernel::ReduceColChunkF32:
      return {reduce_col_chunk_f32, reduce_col_chunk_f32_size};
    case ComputeKernel::ReduceColChunkF16:
      return {reduce_col_chunk_f16, reduce_col_chunk_f16_size};
    case ComputeKernel::ReduceColChunkBF16:
      return {reduce_col_chunk_bf16, reduce_col_chunk_bf16_size};
    case ComputeKernel::ReduceColCombineF32:
      return {reduce_col_combine_f32, reduce_col_combine_f32_size};
    case ComputeKernel::ReduceColCombineF16:
      return {reduce_col_combine_f16, reduce_col_combine_f16_size};
    case ComputeKernel::ReduceColCombineBF16:
      return {reduce_col_combine_bf16, reduce_col_combine_bf16_size};
    case ComputeKernel::ReduceRowChunkBool:
      return {reduce_row_chunk_bool, reduce_row_chunk_bool_size};
    case ComputeKernel::ReduceRowChunkI32:
      return {reduce_row_chunk_i32, reduce_row_chunk_i32_size};
    case ComputeKernel::ReduceRowChunkU32:
      return {reduce_row_chunk_u32, reduce_row_chunk_u32_size};
    case ComputeKernel::ReduceRowChunkAnyAllF32:
      return {reduce_row_chunk_anyall_f32, reduce_row_chunk_anyall_f32_size};
    case ComputeKernel::ReduceRowChunkAnyAllF16:
      return {reduce_row_chunk_anyall_f16, reduce_row_chunk_anyall_f16_size};
    case ComputeKernel::ReduceRowChunkAnyAllBF16:
      return {reduce_row_chunk_anyall_bf16, reduce_row_chunk_anyall_bf16_size};
    case ComputeKernel::ReduceRowCombineI32:
      return {reduce_row_combine_i32, reduce_row_combine_i32_size};
    case ComputeKernel::ReduceRowCombineU32:
      return {reduce_row_combine_u32, reduce_row_combine_u32_size};
    case ComputeKernel::DepthAttentionSg32F32:
      return {depth_attention_sg32_f32, depth_attention_sg32_f32_size};
    case ComputeKernel::DepthAttentionVec4Sg32F32:
      return {
          depth_attention_vec4_sg32_f32,
          depth_attention_vec4_sg32_f32_size};
    case ComputeKernel::DepthAttentionNormVec4Sg32BF16:
      return {
          depth_attention_norm_vec4_sg32_bf16,
          depth_attention_norm_vec4_sg32_bf16_size};
    case ComputeKernel::DepthAttentionVec4ApplyFoldSg32F32:
      return {
          depth_attention_vec4_apply_fold_sg32_f32,
          depth_attention_vec4_apply_fold_sg32_f32_size};
    case ComputeKernel::DepthAttentionNormVec4ApplyFoldSg32BF16:
      return {
          depth_attention_norm_vec4_apply_fold_sg32_bf16,
          depth_attention_norm_vec4_apply_fold_sg32_bf16_size};
    case ComputeKernel::DepthAttentionVec4ApplyFoldRecomputeSg32F32:
      return {
          depth_attention_vec4_apply_fold_recompute_sg32_f32,
          depth_attention_vec4_apply_fold_recompute_sg32_f32_size};
    case ComputeKernel::DepthAttentionNormVec4ApplyFoldRecomputeSg32BF16:
      return {
          depth_attention_norm_vec4_apply_fold_recompute_sg32_bf16,
          depth_attention_norm_vec4_apply_fold_recompute_sg32_bf16_size};
    case ComputeKernel::InklingRmsNormCastVec4Sg32BF16:
      return {
          inkling_rms_norm_cast_vec4_sg32_bf16,
          inkling_rms_norm_cast_vec4_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownVec4Sg32BF16:
      return {
          inkling_message_gate_pre_down_vec4_sg32_bf16,
          inkling_message_gate_pre_down_vec4_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownBatch4Vec4Sg32BF16:
      return {
          inkling_message_gate_pre_down_batch4_vec4_sg32_bf16,
          inkling_message_gate_pre_down_batch4_vec4_sg32_bf16_size};
    case ComputeKernel::InklingMoeRouterScoresVec4Sg32F32:
      return {
          inkling_moe_router_scores_vec4_sg32_f32,
          inkling_moe_router_scores_vec4_sg32_f32_size};
    case ComputeKernel::InklingMoeRouterScoresBatch4Vec4Sg32F32:
      return {
          inkling_moe_router_scores_batch4_vec4_sg32_f32,
          inkling_moe_router_scores_batch4_vec4_sg32_f32_size};
    case ComputeKernel::InklingMoeRouterFusedBatch4Vec4Sg32F32:
      return {
          inkling_moe_router_fused_batch4_vec4_sg32_f32,
          inkling_moe_router_fused_batch4_vec4_sg32_f32_size};
    case ComputeKernel::InklingMoeRouterScoresBatch8Vec4Sg32F32:
      return {
          inkling_moe_router_scores_batch8_vec4_sg32_f32,
          inkling_moe_router_scores_batch8_vec4_sg32_f32_size};
    case ComputeKernel::InklingNormApplyVec4F32:
      return {inkling_norm_apply_vec4_f32, inkling_norm_apply_vec4_f32_size};
    case ComputeKernel::InklingQkvrNormSg32BF16:
      return {inkling_qkvr_norm_sg32_bf16, inkling_qkvr_norm_sg32_bf16_size};
    case ComputeKernel::InklingRelLogitsMask2DBF16:
      return {
          inkling_rel_logits_mask_2d_bf16,
          inkling_rel_logits_mask_2d_bf16_size};
    case ComputeKernel::InklingRelLogitsMask2DNormBF16:
      return {
          inkling_rel_logits_mask_2d_norm_bf16,
          inkling_rel_logits_mask_2d_norm_bf16_size};
    case ComputeKernel::SdpaDecodeSingleMsBF16Hd128:
      return {
          sdpa_decode_single_ms_bf16_hd128,
          sdpa_decode_single_ms_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsOutgateBF16Hd128:
      return {
          sdpa_decode_single_ms_outgate_bf16_hd128,
          sdpa_decode_single_ms_outgate_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsSelfNormBF16Hd128:
      return {
          sdpa_decode_single_ms_selfnorm_bf16_hd128,
          sdpa_decode_single_ms_selfnorm_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsShufflePBF16Hd128:
      return {
          sdpa_decode_single_ms_shufflep_bf16_hd128,
          sdpa_decode_single_ms_shufflep_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsOutgateShufflePBF16Hd128:
      return {
          sdpa_decode_single_ms_outgate_shufflep_bf16_hd128,
          sdpa_decode_single_ms_outgate_shufflep_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsSelfNormShufflePBF16Hd128:
      return {
          sdpa_decode_single_ms_selfnorm_shufflep_bf16_hd128,
          sdpa_decode_single_ms_selfnorm_shufflep_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsRowsBF16Hd128:
      return {
          sdpa_decode_single_ms_rows_bf16_hd128,
          sdpa_decode_single_ms_rows_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeSingleMsRowsShufflePBF16Hd128:
      return {
          sdpa_decode_single_ms_rows_shufflep_bf16_hd128,
          sdpa_decode_single_ms_rows_shufflep_bf16_hd128_size};
    case ComputeKernel::LmHeadQ2ScreenF32:
      return {lmhead_q2_screen, lmhead_q2_screen_size};
    case ComputeKernel::GatherQmmNvfp4W2R2S8BF16:
      return {
          gather_qmm_nvfp4_w2_r2s8_bf16,
          gather_qmm_nvfp4_w2_r2s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4W2R8S8BF16:
      return {
          gather_qmm_nvfp4_w2_r8s8_bf16,
          gather_qmm_nvfp4_w2_r8s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L8S8BF16:
      return {
          gather_qmm_nvfp4_l8s8_bf16,
          gather_qmm_nvfp4_l8s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L16S8BF16:
      return {
          gather_qmm_nvfp4_l16s8_bf16,
          gather_qmm_nvfp4_l16s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L8S8R2BF16:
      return {
          gather_qmm_nvfp4_l8s8r2_bf16,
          gather_qmm_nvfp4_l8s8r2_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L8S8R2ConvResEpiBF16:
      return {
          gather_qmm_nvfp4_l8s8r2_convres_epi_bf16,
          gather_qmm_nvfp4_l8s8r2_convres_epi_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L8S8CmbBF16:
      return {
          gather_qmm_nvfp4_combine_l8s8_bf16,
          gather_qmm_nvfp4_combine_l8s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4L16S8CmbBF16:
      return {
          gather_qmm_nvfp4_combine_l16s8_bf16,
          gather_qmm_nvfp4_combine_l16s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp4L8S8BF16:
      return {
          gather_qmm_mxfp4_l8s8_bf16,
          gather_qmm_mxfp4_l8s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp4L16S8BF16:
      return {
          gather_qmm_mxfp4_l16s8_bf16,
          gather_qmm_mxfp4_l16s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4Group4L8S8BF16:
      return {
          gather_qmm_nvfp4_group4_l8s8_bf16,
          gather_qmm_nvfp4_group4_l8s8_bf16_size};
    case ComputeKernel::GatherQmmNvfp4Group4L8S8R2BF16:
      return {
          gather_qmm_nvfp4_group4_l8s8_r2_bf16,
          gather_qmm_nvfp4_group4_l8s8_r2_bf16_size};
    case ComputeKernel::GatherQmmNvfp4Group4L16S8BF16:
      return {
          gather_qmm_nvfp4_group4_l16s8_bf16,
          gather_qmm_nvfp4_group4_l16s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp4Group4L8S8BF16:
      return {
          gather_qmm_mxfp4_group4_l8s8_bf16,
          gather_qmm_mxfp4_group4_l8s8_bf16_size};
    case ComputeKernel::GatherQmmMxfp4Group4L8S8R2BF16:
      return {
          gather_qmm_mxfp4_group4_l8s8_r2_bf16,
          gather_qmm_mxfp4_group4_l8s8_r2_bf16_size};
    case ComputeKernel::GatherQmmMxfp4Group4L16S8BF16:
      return {
          gather_qmm_mxfp4_group4_l16s8_bf16,
          gather_qmm_mxfp4_group4_l16s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch2W2S8BF16:
      return {
          qmm_vec_q4_batch2_w2_s8_bf16,
          qmm_vec_q4_batch2_w2_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch3W2S8BF16:
      return {
          qmm_vec_q4_batch3_w2_s8_bf16,
          qmm_vec_q4_batch3_w2_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch4W2InlineS8BF16:
      return {
          qmm_vec_q4_batch4_w2_inline_s8_bf16,
          qmm_vec_q4_batch4_w2_inline_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch5W2InlineS8BF16:
      return {
          qmm_vec_q4_batch5_w2_inline_s8_bf16,
          qmm_vec_q4_batch5_w2_inline_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch6W2InlineS8BF16:
      return {
          qmm_vec_q4_batch6_w2_inline_s8_bf16,
          qmm_vec_q4_batch6_w2_inline_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch7W2InlineS8BF16:
      return {
          qmm_vec_q4_batch7_w2_inline_s8_bf16,
          qmm_vec_q4_batch7_w2_inline_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch8W2InlineS8BF16:
      return {
          qmm_vec_q4_batch8_w2_inline_s8_bf16,
          qmm_vec_q4_batch8_w2_inline_s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch2LowRegL8S8BF16:
      return {
          qmm_vec_q4_batch2_lowreg_l8s8_bf16,
          qmm_vec_q4_batch2_lowreg_l8s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch3LowRegL8S8BF16:
      return {
          qmm_vec_q4_batch3_lowreg_l8s8_bf16,
          qmm_vec_q4_batch3_lowreg_l8s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch4LowRegL8S8BF16:
      return {
          qmm_vec_q4_batch4_lowreg_l8s8_bf16,
          qmm_vec_q4_batch4_lowreg_l8s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch2LowRegL16S8BF16:
      return {
          qmm_vec_q4_batch2_lowreg_l16s8_bf16,
          qmm_vec_q4_batch2_lowreg_l16s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch3LowRegL16S8BF16:
      return {
          qmm_vec_q4_batch3_lowreg_l16s8_bf16,
          qmm_vec_q4_batch3_lowreg_l16s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch4LowRegL16S8BF16:
      return {
          qmm_vec_q4_batch4_lowreg_l16s8_bf16,
          qmm_vec_q4_batch4_lowreg_l16s8_bf16_size};
    case ComputeKernel::QmmVecQ4Batch4LowRegL32S8BF16:
      return {
          qmm_vec_q4_batch4_lowreg_l32s8_bf16,
          qmm_vec_q4_batch4_lowreg_l32s8_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownR2Vec4Sg32BF16:
      return {
          inkling_message_gate_pre_down_r2_vec4_sg32_bf16,
          inkling_message_gate_pre_down_r2_vec4_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePreDownBatch4R2Vec4Sg32BF16:
      return {
          inkling_message_gate_pre_down_batch4_r2_vec4_sg32_bf16,
          inkling_message_gate_pre_down_batch4_r2_vec4_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePostR64Vec2Sg32F32:
      return {
          inkling_message_gate_post_r64_vec2_sg32_f32,
          inkling_message_gate_post_r64_vec2_sg32_f32_size};
    case ComputeKernel::InklingMessageGatePreDownX3Sg32BF16:
      return {
          inkling_message_gate_pre_down_x3_sg32_bf16,
          inkling_message_gate_pre_down_x3_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePostX3Sg32F32:
      return {
          inkling_message_gate_post_x3_sg32_f32,
          inkling_message_gate_post_x3_sg32_f32_size};
    case ComputeKernel::InklingMessageGatePostBatch4R64Vec2Sg32F32:
      return {
          inkling_message_gate_post_batch4_r64_vec2_sg32_f32,
          inkling_message_gate_post_batch4_r64_vec2_sg32_f32_size};
    case ComputeKernel::InklingMessageGatePostNormR64Vec2Sg32BF16:
      return {
          inkling_message_gate_post_norm_r64_vec2_sg32_bf16,
          inkling_message_gate_post_norm_r64_vec2_sg32_bf16_size};
    case ComputeKernel::InklingMessageGatePostNormBatch4R64Vec2Sg32BF16:
      return {
          inkling_message_gate_post_norm_batch4_r64_vec2_sg32_bf16,
          inkling_message_gate_post_norm_batch4_r64_vec2_sg32_bf16_size};
    case ComputeKernel::DepthAttentionScoresSg32F32:
      return {depth_attention_scores_sg32_f32, depth_attention_scores_sg32_f32_size};
    case ComputeKernel::DepthAttentionMixF32:
      return {depth_attention_mix_f32, depth_attention_mix_f32_size};
    case ComputeKernel::DepthAttentionNormMixF32:
      return {depth_attention_norm_mix_f32, depth_attention_norm_mix_f32_size};
    case ComputeKernel::DepthAttentionNormApplySg32BF16:
      return {depth_attention_norm_apply_sg32_bf16, depth_attention_norm_apply_sg32_bf16_size};
    case ComputeKernel::InklingRmsNormCastSg32BF16:
      return {inkling_rms_norm_cast_sg32_bf16, inkling_rms_norm_cast_sg32_bf16_size};
    case ComputeKernel::GatherQmmTileFpF16:
      return {gather_qmm_tile_fp_f16, gather_qmm_tile_fp_f16_size};
    case ComputeKernel::GatherQmmTileFpBF16:
      return {gather_qmm_tile_fp_bf16, gather_qmm_tile_fp_bf16_size};
    case ComputeKernel::InklingMoeRouterTopKSg32F32:
      return {inkling_moe_router_topk_sg32_f32, inkling_moe_router_topk_sg32_f32_size};
    case ComputeKernel::QuantizeInt8ActF32Op:
      return {quantize_int8_act_f32, quantize_int8_act_f32_size};
    case ComputeKernel::QuantizeInt8ActF16Op:
      return {quantize_int8_act_f16, quantize_int8_act_f16_size};
    case ComputeKernel::QuantizeInt8ActBF16Op:
      return {quantize_int8_act_bf16, quantize_int8_act_bf16_size};
    case ComputeKernel::QuantizeInt8ActRhtF32Op:
      return {quantize_int8_act_rht_f32, quantize_int8_act_rht_f32_size};
    case ComputeKernel::QuantizeInt8ActRhtF16Op:
      return {quantize_int8_act_rht_f16, quantize_int8_act_rht_f16_size};
    case ComputeKernel::QuantizeInt8ActRhtBF16Op:
      return {quantize_int8_act_rht_bf16, quantize_int8_act_rht_bf16_size};
    case ComputeKernel::QuantizeInt8ActSgF32Op:
      return {quantize_int8_act_sg_f32, quantize_int8_act_sg_f32_size};
    case ComputeKernel::QuantizeInt8ActSgF16Op:
      return {quantize_int8_act_sg_f16, quantize_int8_act_sg_f16_size};
    case ComputeKernel::QuantizeInt8ActSgBF16Op:
      return {quantize_int8_act_sg_bf16, quantize_int8_act_sg_bf16_size};
    case ComputeKernel::Int8MatmulF32CoopDirectOp:
      return {int8_matmul_f32coop_direct, int8_matmul_f32coop_direct_size};
    case ComputeKernel::GatherInt8MatmulF32CoopOp:
      return {gather_int8_matmul_f32coop, gather_int8_matmul_f32coop_size};
    case ComputeKernel::GatherInt8MatmulTileOp:
      return {gather_int8_matmul_tile, gather_int8_matmul_tile_size};
    case ComputeKernel::Int8MatmulS8Coop16Op:
      return {int8_matmul_s8coop16, int8_matmul_s8coop16_size};
    case ComputeKernel::Int8MatmulS8Coop16V2Op:
      return {int8_matmul_s8coop16_v2, int8_matmul_s8coop16_v2_size};
    case ComputeKernel::Int8MatmulS8Coop16V2RawF32Op:
      return {
          int8_matmul_s8coop16_v2_raw_f32,
          int8_matmul_s8coop16_v2_raw_f32_size};
    case ComputeKernel::GatherInt8MatmulS8Coop16Op:
      return {gather_int8_matmul_s8coop16, gather_int8_matmul_s8coop16_size};
    case ComputeKernel::GatherInt8MatmulS8Coop16V2Op:
      return {
          gather_int8_matmul_s8coop16_v2,
          gather_int8_matmul_s8coop16_v2_size};
    case ComputeKernel::GatherInt8MatmulGemvOp:
      return {gather_int8_matmul_gemv, gather_int8_matmul_gemv_size};
    case ComputeKernel::QmmVec6C4R1F16:
      return {qmm_vec6_c4r1_f16, qmm_vec6_c4r1_f16_size};
    case ComputeKernel::QmmVec6C1R8F16:
      return {qmm_vec6_c1r8_f16, qmm_vec6_c1r8_f16_size};
    case ComputeKernel::QmmVec6C4R1BF16:
      return {qmm_vec6_c4r1_bf16, qmm_vec6_c4r1_bf16_size};
    case ComputeKernel::QmmVec6C1R8BF16:
      return {qmm_vec6_c1r8_bf16, qmm_vec6_c1r8_bf16_size};
    case ComputeKernel::ReduceRowExtremeF32:
      return {reduce_row_extreme_f32, reduce_row_extreme_f32_size};
    case ComputeKernel::ReduceRowExtremeF16:
      return {reduce_row_extreme_f16, reduce_row_extreme_f16_size};
    case ComputeKernel::ReduceRowExtremeBF16:
      return {reduce_row_extreme_bf16, reduce_row_extreme_bf16_size};
    case ComputeKernel::ReduceColI32:
      return {reduce_col_i32, reduce_col_i32_size};
    case ComputeKernel::ReduceColU32:
      return {reduce_col_u32, reduce_col_u32_size};
    case ComputeKernel::ReduceColBoolSum:
      return {reduce_col_bool_sum, reduce_col_bool_sum_size};
    case ComputeKernel::ReduceColAnyAllBool:
      return {reduce_col_anyall_bool, reduce_col_anyall_bool_size};
    case ComputeKernel::ReduceColAnyAllU32:
      return {reduce_col_anyall_u32, reduce_col_anyall_u32_size};
    case ComputeKernel::ReduceRowF32:
      return {reduce_row_f32, reduce_row_f32_size};
    case ComputeKernel::ReduceRowF16:
      return {reduce_row_f16, reduce_row_f16_size};
    case ComputeKernel::ReduceRowBF16:
      return {reduce_row_bf16, reduce_row_bf16_size};
    case ComputeKernel::GatherQmmWordBF16:
      return {gather_qmm_word_bf16, gather_qmm_word_bf16_size};
    case ComputeKernel::GatherQmmWordF16:
      return {gather_qmm_word_f16, gather_qmm_word_f16_size};
    case ComputeKernel::GatherQmmQ4W2R4S8BF16:
      return {gather_qmm_q4_w2_r4s8_bf16, gather_qmm_q4_w2_r4s8_bf16_size};
    case ComputeKernel::GatherQmmQ4W2RowsT3C4BF16:
      return {gather_qmm_q4_w2_rows_t3c4_bf16, gather_qmm_q4_w2_rows_t3c4_bf16_size};
    case ComputeKernel::GatherQmmQ4W2RowsT3C4F16:
      return {gather_qmm_q4_w2_rows_t3c4_f16, gather_qmm_q4_w2_rows_t3c4_f16_size};
    case ComputeKernel::GatherQmmQ4W2R4S8F16:
      return {gather_qmm_q4_w2_r4s8_f16, gather_qmm_q4_w2_r4s8_f16_size};
    case ComputeKernel::GatherQmmQ8W4R4S8BF16:
      return {gather_qmm_q8_w4_r4s8_bf16, gather_qmm_q8_w4_r4s8_bf16_size};
    case ComputeKernel::GatherQmmQ8W4R4S8F16:
      return {gather_qmm_q8_w4_r4s8_f16, gather_qmm_q8_w4_r4s8_f16_size};
    case ComputeKernel::GatherQmmQ8W4Group4BF16:
      return {gather_qmm_q8_w4_group4_bf16, gather_qmm_q8_w4_group4_bf16_size};
    case ComputeKernel::GatherQmmQ8W4Group4F16:
      return {gather_qmm_q8_w4_group4_f16, gather_qmm_q8_w4_group4_f16_size};
    case ComputeKernel::GatherQmmQ4W2R2S8SwigluBF16:
      return {
          gather_qmm_q4_w2_r2s8_swiglu_bf16,
          gather_qmm_q4_w2_r2s8_swiglu_bf16_size};
    case ComputeKernel::GatherQmmQ4W2R2S8SwigluF16:
      return {
          gather_qmm_q4_w2_r2s8_swiglu_f16,
          gather_qmm_q4_w2_r2s8_swiglu_f16_size};
    case ComputeKernel::GatherQmmQ4W2R2S8WsumBF16:
      return {
          gather_qmm_q4_w2_r2s8_wsum_bf16,
          gather_qmm_q4_w2_r2s8_wsum_bf16_size};
    case ComputeKernel::GatherQmmQ4W2R2S4MoeEpiBF16:
      return {
          gather_qmm_q4_w2_r2s4_moe_epi_bf16,
          gather_qmm_q4_w2_r2s4_moe_epi_bf16_size};
    case ComputeKernel::GatherQmmQ4W2R2S8WsumF16:
      return {
          gather_qmm_q4_w2_r2s8_wsum_f16,
          gather_qmm_q4_w2_r2s8_wsum_f16_size};
    case ComputeKernel::ArgReduceChunkF32:
      return {argreduce_chunk_f32, argreduce_chunk_f32_size};
    case ComputeKernel::ArgReduceChunkF16:
      return {argreduce_chunk_f16, argreduce_chunk_f16_size};
    case ComputeKernel::ArgReduceChunkBF16:
      return {argreduce_chunk_bf16, argreduce_chunk_bf16_size};
    case ComputeKernel::ArgReduceChunkI32:
      return {argreduce_chunk_i32, argreduce_chunk_i32_size};
    case ComputeKernel::ArgReduceChunkU32:
      return {argreduce_chunk_u32, argreduce_chunk_u32_size};
    case ComputeKernel::ArgReduceChunkI64:
      return {argreduce_chunk_i64, argreduce_chunk_i64_size};
    case ComputeKernel::ArgReduceChunkU64:
      return {argreduce_chunk_u64, argreduce_chunk_u64_size};
    case ComputeKernel::ArgReduceCombine:
      return {argreduce_combine, argreduce_combine_size};
    case ComputeKernel::ArgReduceCombineI32:
      return {argreduce_combine_i32, argreduce_combine_i32_size};
    case ComputeKernel::ArgReduceCombineU32:
      return {argreduce_combine_u32, argreduce_combine_u32_size};
    case ComputeKernel::ArgReduceCombineI64:
      return {argreduce_combine_i64, argreduce_combine_i64_size};
    case ComputeKernel::ArgReduceCombineU64:
      return {argreduce_combine_u64, argreduce_combine_u64_size};
    case ComputeKernel::LogSumExpChunkF32:
      return {logsumexp_chunk_f32, logsumexp_chunk_f32_size};
    case ComputeKernel::LogSumExpChunkF16:
      return {logsumexp_chunk_f16, logsumexp_chunk_f16_size};
    case ComputeKernel::LogSumExpChunkBF16:
      return {logsumexp_chunk_bf16, logsumexp_chunk_bf16_size};
    case ComputeKernel::LogSumExpCombineF32:
      return {logsumexp_combine_f32, logsumexp_combine_f32_size};
    case ComputeKernel::LogSumExpCombineF16:
      return {logsumexp_combine_f16, logsumexp_combine_f16_size};
    case ComputeKernel::LogSumExpCombineBF16:
      return {logsumexp_combine_bf16, logsumexp_combine_bf16_size};
    case ComputeKernel::LogSumExpLanesMaxF32:
      return {logsumexp_lanes_max_f32, logsumexp_lanes_max_f32_size};
    case ComputeKernel::LogSumExpLanesMaxF16:
      return {logsumexp_lanes_max_f16, logsumexp_lanes_max_f16_size};
    case ComputeKernel::LogSumExpLanesMaxBF16:
      return {logsumexp_lanes_max_bf16, logsumexp_lanes_max_bf16_size};
    case ComputeKernel::LogSumExpLanesSumF32:
      return {logsumexp_lanes_sum_f32, logsumexp_lanes_sum_f32_size};
    case ComputeKernel::LogSumExpLanesSumF16:
      return {logsumexp_lanes_sum_f16, logsumexp_lanes_sum_f16_size};
    case ComputeKernel::LogSumExpLanesSumBF16:
      return {logsumexp_lanes_sum_bf16, logsumexp_lanes_sum_bf16_size};
    case ComputeKernel::LogSumExpLanesMergeF32:
      return {logsumexp_lanes_merge_f32, logsumexp_lanes_merge_f32_size};
    case ComputeKernel::LogSumExpLanesMergeF16:
      return {logsumexp_lanes_merge_f16, logsumexp_lanes_merge_f16_size};
    case ComputeKernel::LogSumExpLanesMergeBF16:
      return {logsumexp_lanes_merge_bf16, logsumexp_lanes_merge_bf16_size};
    case ComputeKernel::GatherQmmWord2BF16:
      return {gather_qmm_word2_bf16, gather_qmm_word2_bf16_size};
    case ComputeKernel::GatherQmmWord2F16:
      return {gather_qmm_word2_f16, gather_qmm_word2_f16_size};
    case ComputeKernel::GatherQmmWordQ3BF16:
      return {gather_qmm_word_q3_bf16, gather_qmm_word_q3_bf16_size};
    case ComputeKernel::GatherQmmWordQ3F16:
      return {gather_qmm_word_q3_f16, gather_qmm_word_q3_f16_size};
    case ComputeKernel::GatherQmmWordQ3FastBF16:
      return {gather_qmm_word_q3_fast_bf16, gather_qmm_word_q3_fast_bf16_size};
    case ComputeKernel::GatherQmmWordQ3FastF16:
      return {gather_qmm_word_q3_fast_f16, gather_qmm_word_q3_fast_f16_size};
    case ComputeKernel::GatherQmmWordQ5BF16:
      return {gather_qmm_word_q5_bf16, gather_qmm_word_q5_bf16_size};
    case ComputeKernel::GatherQmmWordQ5F16:
      return {gather_qmm_word_q5_f16, gather_qmm_word_q5_f16_size};
    case ComputeKernel::GatherQmmWordQ6BF16:
      return {gather_qmm_word_q6_bf16, gather_qmm_word_q6_bf16_size};
    case ComputeKernel::GatherQmmWordQ6F16:
      return {gather_qmm_word_q6_f16, gather_qmm_word_q6_f16_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadCheap:
      return {qmm_coopmat_x32_fn_g4_pad_cheap, qmm_coopmat_x32_fn_g4_pad_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadK32:
      return {qmm_coopmat_x32_fn_g4_pad_k32, qmm_coopmat_x32_fn_g4_pad_k32_size};
    case ComputeKernel::QmmPrefillCoopmatBF16X32FullNLdsPadK32Cheap:
      return {qmm_coopmat_x32_fn_g4_pad_k32_cheap, qmm_coopmat_x32_fn_g4_pad_k32_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPad:
      return {qmm_coopmat_m64_x32_fn_g4_pad, qmm_coopmat_m64_x32_fn_g4_pad_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPadCheap:
      return {qmm_coopmat_m64_x32_fn_g4_pad_cheap, qmm_coopmat_m64_x32_fn_g4_pad_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPadK32:
      return {qmm_coopmat_m64_x32_fn_g4_pad_k32, qmm_coopmat_m64_x32_fn_g4_pad_k32_size};
    case ComputeKernel::QmmPrefillCoopmatM64BF16X32FullNLdsPadK32Cheap:
      return {qmm_coopmat_m64_x32_fn_g4_pad_k32_cheap, qmm_coopmat_m64_x32_fn_g4_pad_k32_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPad:
      return {qmm_coopmat_sg4_x32_fn_g4_pad, qmm_coopmat_sg4_x32_fn_g4_pad_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadCheap:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_cheap, qmm_coopmat_sg4_x32_fn_g4_pad_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k32, qmm_coopmat_sg4_x32_fn_g4_pad_k32_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK32Cheap:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k32_cheap, qmm_coopmat_sg4_x32_fn_g4_pad_k32_cheap_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k64, qmm_coopmat_sg4_x32_fn_g4_pad_k64_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullM:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm, qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64, qmm_coopmat_sg8_x32_fn_g4_pad_k64_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullM:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64Swiglu:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu,
              qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftM:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms,
              qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftM:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms, qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_ahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_ahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64FullMAhead:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm_ahead, qmm_coopmat_sg4_x32_fn_g4_pad_k64_fm_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16X32FullNLdsPadK64ShiftMAhead:
      return {qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms_ahead, qmm_coopmat_sg4_x32_fn_g4_pad_k64_fms_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMN1Ahead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1_ahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_n1_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMN1Ahead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1_ahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_n1_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_ahead,
              qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64SwigluShiftMAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead,
              qmm_coopmat_sg8_x32_fn_g4_pad_k64_swiglu_fms_ahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64:
      return {qmm_coopmat_sg4_f16c8_fn_g4_pad_k64, qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64FullM:
      return {qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fm, qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fm_size};
    case ComputeKernel::QmmPrefillCoopmatSG4BF16F16C8FullNLdsPadK64ShiftM:
      return {qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fms, qmm_coopmat_sg4_f16c8_fn_g4_pad_k64_fms_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64:
      return {qmm_coopmat_sg8_f16c8_fn_g4_pad_k64, qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullM:
      return {qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm, qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftM:
      return {qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms, qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64FullMN1:
      return {qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm_n1, qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fm_n1_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16F16C8FullNLdsPadK64ShiftMN1:
      return {qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms_n1, qmm_coopmat_sg8_f16c8_fn_g4_pad_k64_fms_n1_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64FullMWAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_wahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fm_wahead_size};
    case ComputeKernel::QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftMWAhead:
      return {qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_wahead, qmm_coopmat_sg8_x32_fn_g4_pad_k64_fms_wahead_size};
    case ComputeKernel::QmmVecQ4ResNormBF16:
      return {qmm_vec_q4_resnorm_bf16, qmm_vec_q4_resnorm_bf16_size};
    case ComputeKernel::QmmVecQ4OutgateResNormBF16:
      return {
          qmm_vec_q4_outgate_resnorm_bf16, qmm_vec_q4_outgate_resnorm_bf16_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s8w2,
          qmm_vec_q4_word_subgroup_bf16_r2s8w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member0:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m0,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m0_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member1:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m1,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m1_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member2:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m2,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Member3:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m3,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_m3_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S8W2:
      return {
          qmm_vec_q4_swiglu_bf16_r2s8w2, qmm_vec_q4_swiglu_bf16_r2s8w2_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2:
      return {
          qmm_vec_q4_resnorm_bf16_r2s8w2, qmm_vec_q4_resnorm_bf16_r2s8w2_size};
    case ComputeKernel::QmmVecQ4ResNormF16R2S8:
      return {
          qmm_vec_q4_resnorm_f16_r2s8, qmm_vec_q4_resnorm_f16_r2s8_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2Vec:
      return {
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec,
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2Fast:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast,
          qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S8W2FastP2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast_p2,
          qmm_vec_q4_word_subgroup_bf16_r2s8w2_fast_p2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Fast3w:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_3w,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_fast_3w_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s19w2_fast_3w,
          qmm_vec_q4_multi_subgroup_bf16_r2s19w2_fast_3w_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S4W2Fast3w:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s4w2_fast_3w,
          qmm_vec_q4_multi_subgroup_bf16_r2s4w2_fast_3w_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R1S8W2Fast3w:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r1s8w2_fast_3w,
          qmm_vec_q4_multi_subgroup_bf16_r1s8w2_fast_3w_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S8W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r2s8w2_fast,
          qmm_vec_q4_swiglu_bf16_r2s8w2_fast_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFast:
      return {
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast,
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S8W2VecFastP2:
      return {
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast_p2,
          qmm_vec_q4_resnorm_bf16_r2s8w2_vec_fast_p2_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFast:
      return {
          qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast,
          qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S10W2VecFastP2:
      return {
          qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast_p2,
          qmm_vec_q4_resnorm_bf16_r2s10w2_vec_fast_p2_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S20W2VecUpFast:
      return {
          qmm_vec_q4_resnorm_bf16_r2s20w2_vec_up_fast,
          qmm_vec_q4_resnorm_bf16_r2s20w2_vec_up_fast_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S19W2Vec:
      return {
          qmm_vec_q4_resnorm_bf16_r2s19w2_vec,
          qmm_vec_q4_resnorm_bf16_r2s19w2_vec_size};
    case ComputeKernel::QmmVecQ4ResNormBF16R2S19W2VecUpFast:
      return {
          qmm_vec_q4_resnorm_bf16_r2s19w2_vec_up_fast,
          qmm_vec_q4_resnorm_bf16_r2s19w2_vec_up_fast_size};
    case ComputeKernel::QmmVecQ4OutgateResNormBF16R2S8W2:
      return {
          qmm_vec_q4_outgate_resnorm_bf16_r2s8w2,
          qmm_vec_q4_outgate_resnorm_bf16_r2s8w2_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd128:
      return {sdpa_decode_split_p1kv_bk32_g4, sdpa_decode_split_p1kv_bk32_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd128:
      return {sdpa_decode_split_p1kv_bk64_g4, sdpa_decode_split_p1kv_bk64_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd128:
      return {sdpa_decode_split_p1kv_bk128_g4, sdpa_decode_split_p1kv_bk128_g4_size};
    case ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd128:
      return {sdpa_decode_split_p2_bk32, sdpa_decode_split_p2_bk32_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk32R4BF16Hd256:
      return {sdpa_decode_split_p1kv_hd256_bk32_g4, sdpa_decode_split_p1kv_hd256_bk32_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk64R4BF16Hd256:
      return {sdpa_decode_split_p1kv_hd256_bk64_g4, sdpa_decode_split_p1kv_hd256_bk64_g4_size};
    case ComputeKernel::SdpaDecodeSplitP1KVBk128R4BF16Hd256:
      return {sdpa_decode_split_p1kv_hd256_bk128_g4, sdpa_decode_split_p1kv_hd256_bk128_g4_size};
    case ComputeKernel::SdpaDecodeSplitP2Bk32BF16Hd256:
      return {sdpa_decode_split_p2_hd256_bk32, sdpa_decode_split_p2_hd256_bk32_size};
    case ComputeKernel::SdpaDecodeSplitP2Bk64BF16Hd256:
      return {sdpa_decode_split_p2_hd256_bk64, sdpa_decode_split_p2_hd256_bk64_size};
    case ComputeKernel::FastAddRmsNormAppleBF16:
      return {fast_add_norm_apple_bf16, fast_add_norm_apple_bf16_size};
    case ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd128:
      return {
          sdpa_decode_online_outgate_sg32_bf16_hd128,
          sdpa_decode_online_outgate_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineOutgateSg32BF16Hd256:
      return {
          sdpa_decode_online_outgate_sg32_bf16_hd256,
          sdpa_decode_online_outgate_sg32_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeOnlineOutgateSg16BF16Hd256:
      return {
          sdpa_decode_online_outgate_sg16_bf16_hd256,
          sdpa_decode_online_outgate_sg16_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd128:
      return {
          sdpa_decode_split_p2_outgate_hd128,
          sdpa_decode_split_p2_outgate_hd128_size};
    case ComputeKernel::SdpaDecodeSplitP2OutgateBF16Hd256:
      return {
          sdpa_decode_split_p2_outgate_hd256,
          sdpa_decode_split_p2_outgate_hd256_size};
    case ComputeKernel::SdpaDecodeSplitP2OutgateBk32BF16Hd256:
      return {
          sdpa_decode_split_p2_outgate_hd256_bk32,
          sdpa_decode_split_p2_outgate_hd256_bk32_size};
    case ComputeKernel::SdpaDecodeSplitP2OutgateBk64BF16Hd256:
      return {
          sdpa_decode_split_p2_outgate_hd256_bk64,
          sdpa_decode_split_p2_outgate_hd256_bk64_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128G13C:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128_g13c,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128_g13c_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256:
      return {
          sdpa_decode_online_rope_sg32_bf16_hd256,
          sdpa_decode_online_rope_sg32_bf16_hd256_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32:
      return {
          gated_delta_decode_conv_norm_bf16_sg32,
          gated_delta_decode_conv_norm_bf16_sg32_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBF16Sg32Fast:
      return {
          gated_delta_decode_conv_norm_bf16_sg32_fast,
          gated_delta_decode_conv_norm_bf16_sg32_fast_size};
    case ComputeKernel::GatedDeltaDecodeConvNormBaBF16Sg32:
      return {
          gated_delta_decode_conv_norm_ba_bf16_sg32,
          gated_delta_decode_conv_norm_ba_bf16_sg32_size};
    case ComputeKernel::GatedDeltaDecodeConvNormSplit4BF16Sg32Fast:
      return {
          gated_delta_decode_conv_norm_split4_bf16_sg32_fast,
          gated_delta_decode_conv_norm_split4_bf16_sg32_fast_size};
    case ComputeKernel::GatedDeltaNormApplyBF16Sg32:
      return {
          gdn_norm_apply_bf16_sg32,
          gdn_norm_apply_bf16_sg32_size};
    case ComputeKernel::HcMixDownGateBF16:
      return {hc_mix_down_gate, hc_mix_down_gate_size};
    case ComputeKernel::HcMixUpCombineBF16:
      return {hc_mix_up_combine, hc_mix_up_combine_size};
    case ComputeKernel::HcMixDownGateQ4BF16:
      return {hc_mix_down_gate_q4, hc_mix_down_gate_q4_size};
    case ComputeKernel::HcMixUpCombineQ4BF16:
      return {hc_mix_up_combine_q4, hc_mix_up_combine_q4_size};
    case ComputeKernel::HcInjectBF16:
      return {hc_inject, hc_inject_size};
    case ComputeKernel::MoeSharedResidualBF16:
      return {moe_shared_residual, moe_shared_residual_size};
    case ComputeKernel::InklingQkvrNormSg32KvConvBF16:
      return {
          inkling_qkvr_norm_sg32_kvconv_bf16,
          inkling_qkvr_norm_sg32_kvconv_bf16_size};
    case ComputeKernel::GatedDeltaDecodeBF16Sg32:
      return {
          gated_delta_decode_bf16_sg32,
          gated_delta_decode_bf16_sg32_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R1S8W2:
      return {
          qmm_vec_q4_swiglu_bf16_r1s8w2, qmm_vec_q4_swiglu_bf16_r1s8w2_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2,
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Split:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd128Coh:
      return {
          sdpa_decode_online_rope_sg32_bf16_hd128_coh,
          sdpa_decode_online_rope_sg32_bf16_hd128_coh_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256Coh:
      return {
          sdpa_decode_online_rope_sg32_bf16_hd256_coh,
          sdpa_decode_online_rope_sg32_bf16_hd256_coh_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd128Coh:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128_coh,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd128_coh_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Coh:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_coh,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_coh_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256SplitCoh:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split_coh,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_split_coh_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s32w2,
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s4w2,
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2:
      return {
          qmm_vec_q4_word_subgroup_bf16_r1s8w2,
          qmm_vec_q4_word_subgroup_bf16_r1s8w2_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2Fast:
      return {
          qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast,
          qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R1S8W2FastB1:
      return {
          qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast_b1,
          qmm_vec_q4_word_subgroup_bf16_r1s8w2_fast_b1_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R1S4W2:
      return {
          qmm_vec_q4_swiglu_bf16_r1s4w2,
          qmm_vec_q4_swiglu_bf16_r1s4w2_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2Upfront:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2Fast:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast,
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2Fast:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast,
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R1S4W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r1s4w2_fast,
          qmm_vec_q4_swiglu_bf16_r1s4w2_fast_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2Fast:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast,
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_bf16_r2s16w2_up_fast_3m_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast_3m_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast,
          qmm_vec_q4_multi_subgroup_bf16_r2s32w2_up_fast_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R4S8W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r4s8w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_bf16_r4s8w2_up_fast_3m_size};
    case ComputeKernel::Qwen4RouterScoresF32:
      return {qwen4_router_scores_f32, qwen4_router_scores_f32_size};
    case ComputeKernel::Qwen4RouterFusedTopkRenormBF16:
      return {
          qwen4_router_fused_topk_renorm_bf16,
          qwen4_router_fused_topk_renorm_bf16_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s31w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_bf16_r2s31w2_up_fast_3m_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S31W2FastD4096T512:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s31w2_fast_d4096_t512,
          qmm_vec_q4_resnorm_vec4_bf16_r2s31w2_fast_d4096_t512_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s15w2_up_fast_4m,
          qmm_vec_q4_multi_subgroup_bf16_r2s15w2_up_fast_4m_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S19W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r2s19w2_fast,
          qmm_vec_q4_swiglu_bf16_r2s19w2_fast_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S19W2FastP2:
      return {
          qmm_vec_q4_swiglu_bf16_r2s19w2_fast_p2,
          qmm_vec_q4_swiglu_bf16_r2s19w2_fast_p2_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S32W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r2s32w2_fast,
          qmm_vec_q4_swiglu_bf16_r2s32w2_fast_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S32W2FastP2:
      return {
          qmm_vec_q4_swiglu_bf16_r2s32w2_fast_p2,
          qmm_vec_q4_swiglu_bf16_r2s32w2_fast_p2_size};
    case ComputeKernel::SdpaDecodeOnlineRopeSg32BF16Hd256Fast:
      return {
          sdpa_decode_online_rope_sg32_bf16_hd256_fast,
          sdpa_decode_online_rope_sg32_bf16_hd256_fast_size};
    case ComputeKernel::SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast:
      return {
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_fast,
          sdpa_decode_online_rope_outgate_sg32_bf16_hd256_fast_size};
    case ComputeKernel::SdpaDecodeNativeRopeOutgateBF16Hd256:
      return {
          sdpa_decode_native_rope_outgate_bf16_hd256,
          sdpa_decode_native_rope_outgate_bf16_hd256_size};
    case ComputeKernel::GatherDequantNormBF16:
      return {
          gather_dequant_norm_bf16,
          gather_dequant_norm_bf16_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD2048:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d2048,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d2048_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096Midsb:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096_midsb,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096_midsb_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p2,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p2_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P3:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p3,
          qmm_vec_q4_resnorm_vec4_bf16_r2s32w2_fast_d4096p3_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R2S16W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r2s16w2_fast,
          qmm_vec_q4_swiglu_bf16_r2s16w2_fast_size};
    case ComputeKernel::QmmVecQ4SwigluF16R2S16W2Fast:
      return {
          qmm_vec_q4_swiglu_f16_r2s16w2_fast,
          qmm_vec_q4_swiglu_f16_r2s16w2_fast_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s16w2_fast_midsb_b1,
          qmm_vec_q4_word_subgroup_bf16_r2s16w2_fast_midsb_b1_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1,
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1ConvResEpi:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_convres_epi,
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_convres_epi_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16B1HcInjectEpi:
      return {
          qmm_vec_q4_word_subgroup_bf16_b1_hc_inject_epi,
          qmm_vec_q4_word_subgroup_bf16_b1_hc_inject_epi_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S4W2FastB1HcInjectEpi:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_hc_inject_epi,
          qmm_vec_q4_word_subgroup_bf16_r2s4w2_fast_b1_hc_inject_epi_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2FastB1:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_b1,
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_b1_size};
    case ComputeKernel::QmmVecQ4WordSubgroupBF16R2S32W2FastMidsbB1:
      return {
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_midsb_b1,
          qmm_vec_q4_word_subgroup_bf16_r2s32w2_fast_midsb_b1_size};
    case ComputeKernel::QmmVecQ4SwigluBF16R1S8W2Fast:
      return {
          qmm_vec_q4_swiglu_bf16_r1s8w2_fast,
          qmm_vec_q4_swiglu_bf16_r1s8w2_fast_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2Fast:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast,
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD2048:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d2048,
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d2048_size};
    case ComputeKernel::QmmVecQ4ResNormVec4BF16R2S16W2FastD4096:
      return {
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d4096,
          qmm_vec_q4_resnorm_vec4_bf16_r2s16w2_fast_d4096_size};
    case ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast3M:
      return {
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast_3m,
          qmm_vec_q4_multi_subgroup_bf16_r2s8w2_up_fast_3m_size};
    case ComputeKernel::SdpaAddBiasF32:
      return {sdpa_add_bias_f32, sdpa_add_bias_f32_size};
    case ComputeKernel::SdpaAddBiasF16:
      return {sdpa_add_bias_f16, sdpa_add_bias_f16_size};
    case ComputeKernel::SdpaAddBiasBF16:
      return {sdpa_add_bias_bf16, sdpa_add_bias_bf16_size};
    case ComputeKernel::Custom:
    case ComputeKernel::Count:
      break;
  }
  throw std::invalid_argument("[omarchy] invalid compute kernel.");
}

// The workgroup lane count of every built-in kernel whose shader source
// assumes subgroupSize == 32 (DEC-45): qmm_vec.comp USE_SUBGROUP builds
// (LANES = QMM_LANES = 32, workgroup = SLOTS_PER_GROUP * 32), the
// qmm_vec6.comp/bonsai subgroup builds (LANES = 32), the
// APPLE_REDUCTION and fast_rope_norm(_pair) 32-lane reduction trees
// (ROPE_NORM_THREADS / 32 subgroups), and the two-subgroup CMAT16
// prefill build. 0 = the kernel does not assume a 32-lane subgroup, so

} // namespace

ComputeRuntime::ComputeRuntime(
    VkDevice device,
    uint32_t binding_limit,
    uint32_t subgroup_size,
    uint32_t required_subgroup_size,
    bool subgroup_size_16_admitted,
    bool subgroup_size_32_admitted,
    bool subgroup_size_64_admitted,
    bool subgroup_size_32_wide_admitted,
    uint32_t subgroup_size_32_admitted_max_wg,
    bool subgroup_size_fixed_32)
    : device_(device),
      binding_limit_(binding_limit),
      subgroup_size_(subgroup_size),
      required_subgroup_size_(required_subgroup_size),
      subgroup_size_16_admitted_(subgroup_size_16_admitted),
      subgroup_size_32_admitted_(subgroup_size_32_admitted),
      subgroup_size_64_admitted_(subgroup_size_64_admitted),
      subgroup_size_32_wide_admitted_(subgroup_size_32_wide_admitted),
      subgroup_size_32_admitted_max_wg_(
          subgroup_size_32_admitted_max_wg),
      subgroup_size_fixed_32_(subgroup_size_fixed_32) {
  auto& dt = vk::device_table();
  if (binding_limit_ == 0 || binding_limit_ > kComputeBindingBudget) {
    throw std::invalid_argument("[omarchy] invalid compute binding budget.");
  }
  std::array<VkDescriptorSetLayoutBinding, kComputeBindingBudget> bindings{};
  for (uint32_t index = 0; index < binding_limit_; ++index) {
    bindings[index].binding = index;
    bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[index].descriptorCount = 1;
    bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }

  // VK_KHR_push_descriptor resolved puts the whole runtime in push mode:
  // the descriptor layout carries PUSH_DESCRIPTOR_BIT, so no set may be
  // allocated from it and every dispatch pushes its descriptors inline.
  // MLX_OMARCHY_PUSH_DESCRIPTORS=0 stays on the classic pool-allocated
  // path; the bit is all-or-nothing for the layout.
  const char* push_env = omarchy::env_str("MLX_OMARCHY_PUSH_DESCRIPTORS");
  push_descriptors_ = !(push_env != nullptr && push_env[0] == '0') &&
      dt.CmdPushDescriptorSetKHR != nullptr;

  VkDescriptorSetLayoutCreateInfo descriptor_info{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  if (push_descriptors_) {
    descriptor_info.flags =
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  }
  descriptor_info.bindingCount = binding_limit_;
  descriptor_info.pBindings = bindings.data();
  VKX_CHECK(dt.CreateDescriptorSetLayout(
      device_, &descriptor_info, nullptr, &descriptor_layout_));

  // One compute range covers every push constant, the whole of ComputeParams.
  // The spec allows each stage in at most one range
  // (VUID-VkPipelineLayoutCreateInfo-pPushConstantRanges-00292). Two compute
  // ranges make the common runtime of Honeykrisp assert in debug builds at the
  // first compute pipeline. The whole struct is pushed from offset 0, so the
  // range must be sizeof(ComputeParams) or larger
  // (VUID-vkCmdPushConstants-size-00369). Honeykrisp reports a 256-byte push
  // constant limit; assert the struct stays within it.
  static_assert(sizeof(ComputeParams) <= 256, "push constant limit");
  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = sizeof(ComputeParams);
  VkPipelineLayoutCreateInfo pipeline_info{
      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipeline_info.setLayoutCount = 1;
  pipeline_info.pSetLayouts = &descriptor_layout_;
  pipeline_info.pushConstantRangeCount = 1;
  pipeline_info.pPushConstantRanges = &push_range;
  // The pipeline layout must carry PUSH_DESCRIPTOR_BIT for
  // vkCmdPushDescriptorSetKHR. In push mode bound sets are gone anyway:
  // the descriptor layout itself refuses allocation, so every dispatch
  // on this runtime pushes. The constant is missing from older Vulkan
  // headers; its spec value is fixed at 0x00000001.
#ifndef VK_PIPELINE_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
#define VK_PIPELINE_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR 0x00000001
#endif
  if (push_descriptors_) {
    pipeline_info.flags |= VK_PIPELINE_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
  }
  try {
    VKX_CHECK(dt.CreatePipelineLayout(
        device_, &pipeline_info, nullptr, &pipeline_layout_));
  } catch (...) {
    dt.DestroyDescriptorSetLayout(device_, descriptor_layout_, nullptr);
    descriptor_layout_ = VK_NULL_HANDLE;
    throw;
  }
}

ComputeRuntime::~ComputeRuntime() {
  auto& dt = vk::device_table();
  for (VkPipeline pipeline : pipelines_) {
    if (pipeline != VK_NULL_HANDLE) {
      dt.DestroyPipeline(device_, pipeline, nullptr);
    }
  }
  for (const auto& [_, pipeline] : dynamic_pipelines_) {
    dt.DestroyPipeline(device_, pipeline, nullptr);
  }
  if (pipeline_layout_ != VK_NULL_HANDLE) {
    dt.DestroyPipelineLayout(device_, pipeline_layout_, nullptr);
  }
  if (descriptor_layout_ != VK_NULL_HANDLE) {
    dt.DestroyDescriptorSetLayout(device_, descriptor_layout_, nullptr);
  }
}

void ComputeRuntime::abandon_vulkan_handles() {
  std::lock_guard<std::mutex> lock(mutex_);
  pipelines_.fill(VK_NULL_HANDLE);
  dynamic_pipelines_.clear();
  access_.clear();
  pipeline_layout_ = VK_NULL_HANDLE;
  descriptor_layout_ = VK_NULL_HANDLE;
}

VkPipeline ComputeRuntime::pipeline(ComputeKernel kernel) {
  size_t index = static_cast<size_t>(kernel);
  if (index >= pipelines_.size()) {
    throw std::invalid_argument("[omarchy] invalid compute kernel.");
  }
  timeline::ScopedEvent tl(
      timeline::Kind::PipelineLookup,
      timeline::SubKind::PipelineHit,
      0,
      static_cast<uint64_t>(index));
  std::lock_guard<std::mutex> lock(mutex_);
  if (pipelines_[index] == VK_NULL_HANDLE) {
    tl.set_subkind(timeline::SubKind::PipelineMiss);
    pipelines_[index] = create_pipeline(kernel);
  }
  return pipelines_[index];
}

VkPipeline ComputeRuntime::pipeline(
    const std::string& cache_key,
    std::span<const uint32_t> spirv) {
  return pipeline(cache_key, spirv, "main", nullptr);
}

VkPipeline ComputeRuntime::pipeline(
    const std::string& cache_key,
    std::span<const uint32_t> spirv,
    const std::string& entry_name,
    const VkSpecializationInfo* spec) {
  timeline::ScopedEvent tl(
      timeline::Kind::PipelineLookup,
      timeline::SubKind::PipelineHit,
      0,
      static_cast<uint64_t>(spirv.size()));
  std::lock_guard<std::mutex> lock(mutex_);
  auto [entry, inserted] = dynamic_pipelines_.try_emplace(cache_key);
  if (inserted) {
    tl.set_subkind(timeline::SubKind::PipelineMiss);
    try {
      entry->second = create_pipeline(spirv, entry_name, spec);
    } catch (...) {
      dynamic_pipelines_.erase(entry);
      throw;
    }
  }
  return entry->second;
}

VkPipeline ComputeRuntime::create_pipeline(ComputeKernel kernel) {
  auto [bytes, size] = shader_bytes(kernel);
  if (size == 0 || size % sizeof(uint32_t) != 0) {
    throw std::runtime_error("[omarchy] embedded SPIR-V has an invalid size.");
  }
  // The hoisted-products GDN prefill scan keeps its dot-chain hand-off inside
  // groups of LANES = 4 lanes, so it is exact at any subgroup size >= 4, and it
  // runs about 1.8x faster in 16-lane subgroups than in the device-wide 32-lane
  // pin (the driver picks 16 for it when unpinned). Where 16 is not legal it
  // keeps the global pin. The legacy build stays on the global pin.
  if ((kernel == ComputeKernel::GatedDeltaPrefillBF16 ||
       kernel == ComputeKernel::GatedDeltaProductBF16 ||
       kernel == ComputeKernel::GatedDeltaProductK64BF16) &&
      subgroup_size_16_admitted_) {
    return create_pipeline(
        std::span<const uint32_t>{
            reinterpret_cast<const uint32_t*>(bytes),
            size / sizeof(uint32_t)},
        "main",
        nullptr,
        16u);
  }
  // Kernels built at a non-default slot width pin their own
  // subgroup size (the QMM_LANES=16 build runs 16-lane subgroups).
  // Fail closed: a 16-lane shader on unpinned 32-lane hardware subgroups
  // corrupts output, and pinning without hardware admission violates
  // VUID-02761/02762/02757.
  if (kernel == ComputeKernel::QmmVecQ4MultiSubgroupBF16R2S16KCONTS16) {
    if (!subgroup_size_16_admitted_) {
      throw std::runtime_error(
          "[omarchy] QmmVecQ4MultiSubgroupBF16R2S16KCONTS16 requires "
          "requiredSubgroupSize = 16 on a 256-lane workgroup, which this"
          " device cannot legally pin.");
    }
    return create_pipeline(
        std::span<const uint32_t>{
            reinterpret_cast<const uint32_t*>(bytes),
            size / sizeof(uint32_t)},
        "main",
        nullptr,
        16u);
  }
  // The CMAT16 dense direct builds (MatmulDirect*C16*) and the DEC-18
  // QMV decode / Apple-norm kernel family (QmmVecQ4*Subgroup*,
  // *R2SxW2*, *NormApple*, GatherDequantNormBF16, GdnCon/Recur32) all
  // assume 32-lane subgroups: they are covered by the
  // kernel_subgroup32_workgroup table below, which applies the same
  // requiredSubgroupSize = 32 pin under each kernel's own workgroup
  // admission bound (subgroup_size_32_admitted_max_wg_). The R2S32W2
  // kernels sit in the table at 1024 lanes — selection still keeps
  // them native-32-only, and the pin fails closed at the exact
  // VUID-02757 bound if they are ever reached.
  if (kernel == ComputeKernel::QmmPrefillCoopmatBF16x16 ||
      kernel == ComputeKernel::SdpaCausalFlashCoopmat16BF16 ||
      kernel == ComputeKernel::SdpaCausalFlashCoopmat16BF16Hd256 ||
      kernel == ComputeKernel::SdpaCausalFlashCoopmat16F16Hd64 ||
      kernel == ComputeKernel::SdpaCausalFlashCoopmat16F16 ||
      kernel == ComputeKernel::SdpaCausalFlashCoopmat16F16Hd256) {
    // Same fail-closed rule as the 16-lane build, one wave up: the kernel
    // launches one 64-lane subgroup per workgroup. Pin 64 when the device
    // legally accepts it; unpinned is correct only when wave64 is both
    // native and what the global pin would ask for anyway.
    if (subgroup_size_64_admitted_) {
      return create_pipeline(
          std::span<const uint32_t>{
              reinterpret_cast<const uint32_t*>(bytes),
              size / sizeof(uint32_t)},
          "main",
          nullptr,
          64u);
    }
    if (subgroup_size_ != 64u ||
        (required_subgroup_size_ != 0u && required_subgroup_size_ != 64u)) {
      throw std::runtime_error(
          std::string("[omarchy] ") +
          (kernel == ComputeKernel::QmmPrefillCoopmatBF16x16
               ? "QmmPrefillCoopmatBF16x16"
               : "SdpaCausalFlashCoopmat16BF16") +
          " runs one 64-lane subgroup per workgroup, and this device can"
          " neither run that unpinned nor legally pin"
          " requiredSubgroupSize = 64.");
    }
  }
  // DEC-45: the 32-lane kernel family (qmm_vec/qmm_vec6/bonsai subgroup
  // builds, the APPLE_REDUCTION norm/rope trees, the CMAT16 prefill
  // build) assumes subgroupSize == 32. A device reporting a different
  // native size (64 on RADV, 16 on ANV) reaches them only through a
  // requiredSubgroupSize = 32 pin, and only when the hardware report
  // admitted that pin for the kernel's workgroup lane count. A
  // native-32 device takes the default below; anything else fails
  // closed rather than running the workgroup at the wrong width.
  const uint32_t subgroup32_wg = kernel_subgroup32_workgroup(kernel);
  if ((kernel == ComputeKernel::GatherQmmQ4W2Group4BF16 ||
       kernel == ComputeKernel::GatherQmmQ4W2Group4F16) &&
      subgroup32_wg != 0u) {
    // Pin requiredSubgroupSize = 32 whenever legally admitted (even on
    // native-32 devices) so SPIR-V 1.6 varying subgroup sizes cannot widen
    // the 32-lane compaction/reduction passes; otherwise require fixed-width
    // 32-lane hardware and fail closed on unpinnable varying-width devices.
    if (subgroup32_wg <= subgroup_size_32_admitted_max_wg_) {
      return create_pipeline(
          std::span<const uint32_t>{
              reinterpret_cast<const uint32_t*>(bytes),
              size / sizeof(uint32_t)},
          "main",
          nullptr,
          32u);
    }
    if (!subgroup_size_fixed_32_) {
      throw std::runtime_error(
          "[omarchy] Group4 kernel requires a guaranteed 32-lane subgroup in a " +
          std::to_string(subgroup32_wg) +
          "-lane workgroup; hardware is neither fixed-32 nor legally pinnable to 32.");
    }
    return create_pipeline(
        std::span<const uint32_t>{
            reinterpret_cast<const uint32_t*>(bytes),
            size / sizeof(uint32_t)},
        "main",
        nullptr,
        0u);
  }
  if (subgroup32_wg != 0u && subgroup_size_ != 32u) {
    if (subgroup32_wg > subgroup_size_32_admitted_max_wg_) {
      throw std::runtime_error(
          "[omarchy] kernel assumes subgroupSize = 32 in a " +
          std::to_string(subgroup32_wg) +
          "-lane workgroup; this device reports subgroup_size " +
          std::to_string(subgroup_size_) +
          " and cannot legally pin requiredSubgroupSize = 32 for it.");
    }
    return create_pipeline(
        std::span<const uint32_t>{
            reinterpret_cast<const uint32_t*>(bytes),
            size / sizeof(uint32_t)},
        "main",
        nullptr,
        32u);
  }
  return create_pipeline(
      std::span<const uint32_t>{
          reinterpret_cast<const uint32_t*>(bytes), size / sizeof(uint32_t)},
      "main",
      nullptr,
      required_subgroup_size_);
}

// Per-binding access from the SPIR-V: glslang lowers `readonly`/`writeonly`
// buffer blocks to NonWritable (24) / NonReadable (25) member decorations on
// the block struct. Variable -> pointer -> struct gives the binding's block.
// Unknown or undecorated bindings stay read+write (conservative). A binding
// never appears both NonWritable and NonReadable.
// MLX_OMARCHY_DEP_RW=0 disables the reflection (every binding read+write).
static ComputeRuntime::BindingAccess reflect_binding_access(
    std::span<const uint32_t> spirv) {
  ComputeRuntime::BindingAccess out;
  if (const char* v = omarchy::env_str("MLX_OMARCHY_DEP_RW");
      v != nullptr && v[0] == '0') {
    return out;
  }
  std::unordered_map<uint32_t, uint32_t> var_binding;   // var id -> binding
  std::unordered_map<uint32_t, uint32_t> var_pointer;   // var id -> pointer type id
  std::unordered_map<uint32_t, uint32_t> pointer_pointee;
  std::unordered_map<uint32_t, uint32_t> struct_flags;  // bit0 NonWritable, bit1 NonReadable
  uint32_t declared_mask = 0;
  size_t i = 5;
  while (i < spirv.size()) {
    uint32_t word = spirv[i];
    uint32_t count = word >> 16;
    uint32_t op = word & 0xffffu;
    if (count == 0 || i + count > spirv.size()) {
      return ComputeRuntime::BindingAccess{};
    }
    if (op == 71 && count >= 4 && spirv[i + 2] == 33) {          // OpDecorate Binding
      var_binding[spirv[i + 1]] = spirv[i + 3];
    } else if (op == 72 && count >= 4) {                          // OpMemberDecorate
      if (spirv[i + 3] == 24) {
        struct_flags[spirv[i + 1]] |= 1u;
      } else if (spirv[i + 3] == 25) {
        struct_flags[spirv[i + 1]] |= 2u;
      }
    } else if (op == 32 && count >= 4) {                          // OpTypePointer
      pointer_pointee[spirv[i + 1]] = spirv[i + 3];
    } else if (op == 59 && count >= 4) {                          // OpVariable
      var_pointer[spirv[i + 2]] = spirv[i + 1];
    }
    i += count;
  }
  for (const auto& [var, binding] : var_binding) {
    if (binding >= 32) {
      continue;
    }
    declared_mask |= 1u << binding;
    auto vp = var_pointer.find(var);
    if (vp == var_pointer.end()) {
      continue;
    }
    auto pp = pointer_pointee.find(vp->second);
    if (pp == pointer_pointee.end()) {
      continue;
    }
    auto sf = struct_flags.find(pp->second);
    if (sf == struct_flags.end()) {
      continue;
    }
    if ((sf->second & 1u) != 0u && (sf->second & 2u) == 0u) {
      out.write_mask &= ~(1u << binding);  // readonly
    } else if ((sf->second & 2u) != 0u && (sf->second & 1u) == 0u) {
      out.read_mask &= ~(1u << binding);   // writeonly
    }
  }
  // A binding index the SPIR-V never declares cannot be touched at all.
  // Kernels pad the dispatch table with duplicate bindings (the no-freqs
  // rope kernels repeat the offset buffer in the freqs slot); the default
  // all-ones mask would mark those read+write and force phantom hazards.
  out.read_mask &= declared_mask;
  out.write_mask &= declared_mask;
  return out;
}

// A module that decorates a variable (or block member) BuiltIn NumWorkgroups
// (11, 24) reads gl_NumWorkGroups. A malformed stream counts as reading it,
// which keeps the encoder's old clamp for that pipeline.
static bool reads_num_workgroups(std::span<const uint32_t> spirv) {
  for (size_t i = 5; i < spirv.size();) {
    const uint32_t count = spirv[i] >> 16;
    const uint32_t op = spirv[i] & 0xffffu;
    if (count == 0 || i + count > spirv.size()) {
      return true;
    }
    if ((op == 71 && count >= 4 && spirv[i + 2] == 11 && spirv[i + 3] == 24) ||
        (op == 72 && count >= 5 && spirv[i + 3] == 11 && spirv[i + 4] == 24)) {
      return true;
    }
    i += count;
  }
  return false;
}

ComputeRuntime::BindingAccess ComputeRuntime::binding_access(VkPipeline pipeline) {
  timeline::ScopedEvent tl(
      timeline::Kind::PipelineLookup, timeline::SubKind::BindingAccess);
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = access_.find(pipeline);
  return it == access_.end() ? BindingAccess{} : it->second;
}

VkPipeline ComputeRuntime::create_pipeline(
    std::span<const uint32_t> spirv,
    const std::string& entry_name,
    const VkSpecializationInfo* spec) {
  return create_pipeline(spirv, entry_name, spec, required_subgroup_size_);
}

VkPipeline ComputeRuntime::create_pipeline(
    std::span<const uint32_t> spirv,
    const std::string& entry_name,
    const VkSpecializationInfo* spec,
    uint32_t required_subgroup_size) {
  if (spirv.empty() || spirv.front() != 0x07230203u) {
    throw std::runtime_error("[omarchy] custom SPIR-V is invalid.");
  }
  auto& dt = vk::device_table();
  VkShaderModuleCreateInfo shader_info{
      VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  shader_info.codeSize = spirv.size_bytes();
  shader_info.pCode = spirv.data();
  VkShaderModule shader{VK_NULL_HANDLE};
  VKX_CHECK(dt.CreateShaderModule(device_, &shader_info, nullptr, &shader));

  VkPipelineShaderStageCreateInfo stage{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage.module = shader;
  stage.pName = entry_name.c_str();
  stage.pSpecializationInfo = spec;
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_size{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  subgroup_size.requiredSubgroupSize = required_subgroup_size;
  if (required_subgroup_size != 0) {
    stage.pNext = &subgroup_size;
  }
  VkComputePipelineCreateInfo pipeline_info{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipeline_info.stage = stage;
  pipeline_info.layout = pipeline_layout_;

  VkPipeline pipeline{VK_NULL_HANDLE};
  try {
    VKX_CHECK(dt.CreateComputePipelines(
        device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline));
  } catch (...) {
    dt.DestroyShaderModule(device_, shader, nullptr);
    throw;
  }
  dt.DestroyShaderModule(device_, shader, nullptr);
  auto access = reflect_binding_access(spirv);
  access.reads_grid_size = reads_num_workgroups(spirv);
  access_[pipeline] = access;
  return pipeline;
}

} // namespace mlx::core::omarchy
