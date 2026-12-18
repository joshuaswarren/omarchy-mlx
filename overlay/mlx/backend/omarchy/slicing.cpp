// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Omarchy slicing support. slice_gpu and pad_gpu come from the shared GPU
// directory; concatenation copies each input into a window of the output
// through the shared strided-copy path. Dynamic offsets resolve on the
// host behind a stream synchronize: the start-indices array is small and
// the value feeds a strided copy as a scalar item offset, so this is a
// synchronized host read of device memory, not a CPU tensor kernel.

#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>

#include "mlx/backend/omarchy/unsupported.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/slicing.h"

namespace mlx::core {

void concatenate_gpu(
    const std::vector<array>& inputs,
    array& out,
    int axis,
    const Stream& s) {
  std::vector<int> sizes;
  sizes.push_back(0);
  for (auto& p : inputs) {
    sizes.push_back(p.shape(axis));
  }
  std::partial_sum(sizes.cbegin(), sizes.cend(), sizes.begin());

  // Always attach storage (malloc(0) yields a valid empty VulkanBuffer) so
  // eval'd zero-size outputs never leave array_desc_->data null.
  out.set_data(mlx::core::allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  auto strides = out.strides();
  auto flags = out.flags();
  flags.row_contiguous = false;
  flags.col_contiguous = false;
  flags.contiguous = false;

  for (int i = 0; i < inputs.size(); i++) {
    if (inputs[i].size() == 0) {
      continue;
    }
    array out_slice(inputs[i].shape(), out.dtype(), nullptr, {});
    size_t data_offset = strides[axis] * sizes[i];
    out_slice.copy_shared_buffer(
        out, strides, flags, out_slice.size(), data_offset);
    auto ctype = CopyType::GeneralGeneral;
    if (axis == 0 && inputs[i].flags().row_contiguous) {
      ctype = CopyType::Vector;
    }
    copy_gpu_inplace(inputs[i], out_slice, ctype, s);
  }
}

namespace omarchy {

bool is_dynamic_offset_index_dtype(Dtype dtype) {
  return dtype == int8 || dtype == uint8 || dtype == int16 || dtype == uint16 ||
      dtype == int32 || dtype == uint32 || dtype == int64 || dtype == uint64;
}

int64_t compute_dynamic_offset_host(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Shape* target_shape,
    const Shape* window_shape) {
  if (!is_dynamic_offset_index_dtype(indices.dtype())) {
    omarchy::unsupported("dynamic slice offset dtype", indices);
  }
  if (indices.ndim() > 1 || indices.size() < axes.size()) {
    omarchy::unsupported("dynamic slice offset shape", indices);
  }
  if (axes.empty()) {
    return 0;
  }
  const int64_t elem_stride =
      indices.ndim() == 0 ? 0 : indices.strides()[0];
  __int128 acc = 0;
  constexpr __int128 kMinI64 = std::numeric_limits<int64_t>::min();
  constexpr __int128 kMaxI64 = std::numeric_limits<int64_t>::max();
  auto accumulate = [&](const auto* words) {
    using ElemT = std::remove_cv_t<std::remove_pointer_t<decltype(words)>>;
    for (size_t i = 0; i < axes.size(); ++i) {
      const int ax = axes[i];
      if (ax < 0 || static_cast<size_t>(ax) >= strides.size()) {
        omarchy::unsupported("dynamic slice offset axis", indices);
      }
      const ElemT raw = words[static_cast<int64_t>(i) * elem_stride];
      if constexpr (std::is_unsigned_v<ElemT>) {
        if (static_cast<uint64_t>(raw) >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          omarchy::unsupported("dynamic slice start index out of range", indices);
        }
      }
      const int64_t start = static_cast<int64_t>(raw);
      if (start < 0) {
        omarchy::unsupported("dynamic slice start index out of range", indices);
      }
      if (target_shape != nullptr && window_shape != nullptr) {
        if (static_cast<size_t>(ax) >= target_shape->size() ||
            static_cast<size_t>(ax) >= window_shape->size()) {
          omarchy::unsupported("dynamic slice offset axis", indices);
        }
        const int64_t dim = (*target_shape)[ax];
        const int64_t win = (*window_shape)[ax];
        if (win < 0 || dim < win || start > dim - win) {
          omarchy::unsupported("dynamic slice start index out of range", indices);
        }
      }
      const __int128 term =
          static_cast<__int128>(start) * static_cast<__int128>(strides[ax]);
      if (term < kMinI64 || term > kMaxI64) {
        omarchy::unsupported("dynamic slice offset overflow", indices);
      }
      const __int128 next = acc + term;
      if (next < kMinI64 || next > kMaxI64) {
        omarchy::unsupported("dynamic slice offset overflow", indices);
      }
      acc = next;
    }
  };
  switch (indices.dtype()) {
    case int8:
      accumulate(indices.data<int8_t>());
      break;
    case uint8:
      accumulate(indices.data<uint8_t>());
      break;
    case int16:
      accumulate(indices.data<int16_t>());
      break;
    case uint16:
      accumulate(indices.data<uint16_t>());
      break;
    case int32:
      accumulate(indices.data<int32_t>());
      break;
    case uint32:
      accumulate(indices.data<uint32_t>());
      break;
    case int64:
      accumulate(indices.data<int64_t>());
      break;
    case uint64:
      accumulate(indices.data<uint64_t>());
      break;
    default:
      omarchy::unsupported("dynamic slice offset dtype", indices);
  }
  return static_cast<int64_t>(acc);
}

int64_t compute_dynamic_offset_sync(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Stream& s,
    const Shape* target_shape,
    const Shape* window_shape) {
  if (!is_dynamic_offset_index_dtype(indices.dtype())) {
    omarchy::unsupported("dynamic slice offset dtype", indices);
  }
  if (indices.ndim() > 1 || indices.size() < axes.size()) {
    omarchy::unsupported("dynamic slice offset shape", indices);
  }
  auto& encoder = omarchy::get_command_encoder(s);
  // Drain the stream so the start indices are current in host-visible
  // storage, then read and validate them. This is the same host-read-behind-
  // synchronize contract the reduce bounds checks use.
  array live_indices = indices;
  live_indices.eval();
  encoder.synchronize();
  return compute_dynamic_offset_host(
      live_indices, strides, axes, target_shape, window_shape);
}

} // namespace omarchy

array compute_dynamic_offset(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Stream& s) {
  const int64_t offset =
      omarchy::compute_dynamic_offset_sync(indices, strides, axes, s);
  array result({1}, int64, nullptr, {});
  result.set_data(mlx::core::allocator::malloc(result.nbytes()));
  *static_cast<int64_t*>(result.buffer().raw_ptr()) = offset;
  return result;
}

} // namespace mlx::core
