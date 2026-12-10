// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::omarchy {

bool is_dynamic_offset_index_dtype(Dtype dtype);

// Reads start indices from an already host-visible, synchronized |indices|
// array, validates every start index (and optional per-axis copy extents
// against |target_shape| and |window_shape|) before arithmetic, and computes
// sum_i start[i] * strides[axes[i]] without signed overflow.
int64_t compute_dynamic_offset_host(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Shape* target_shape = nullptr,
    const Shape* window_shape = nullptr);

// Synchronizes |s| to publish GPU-written |indices| and returns the validated
// scalar item offset via compute_dynamic_offset_host().
int64_t compute_dynamic_offset_sync(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Stream& s,
    const Shape* target_shape = nullptr,
    const Shape* window_shape = nullptr);

} // namespace mlx::core::omarchy
