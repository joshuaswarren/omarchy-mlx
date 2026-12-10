// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Omarchy slicing support. slice_gpu and pad_gpu come from the shared GPU
// directory; concatenation copies each input into a window of the output
// through the shared strided-copy path. Dynamic offsets resolve on the
// host behind a stream synchronize: the start-indices array is small and
// the value feeds a strided copy as a scalar item offset, so this is a
// synchronized host read of device memory, not a CPU tensor kernel.

#include <numeric>

#include "mlx/backend/omarchy/unsupported.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/encoder.h"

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

  if (out.nbytes() > 0) {
    out.set_data(omarchy::allocator().malloc(out.nbytes()));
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

array compute_dynamic_offset(
    const array& indices,
    const Strides& strides,
    const std::vector<int>& axes,
    const Stream& s) {
  auto is_supported_index_dtype = [](Dtype dt) {
    return dt == int8 || dt == uint8 || dt == int16 || dt == uint16 ||
        dt == int32 || dt == uint32 || dt == int64 || dt == uint64;
  };
  if (!is_supported_index_dtype(indices.dtype())) {
    omarchy::unsupported("dynamic slice offset dtype", indices);
  }
  if (indices.ndim() > 1 || indices.size() < axes.size()) {
    omarchy::unsupported("dynamic slice offset shape", indices);
  }
  auto& encoder = omarchy::get_command_encoder(s);
  // Drain the stream so the start indices are current in host-visible
  // storage, then read them. This is the same host-read-behind-
  // synchronize contract the reduce bounds checks use.
  array live_indices = indices;
  live_indices.eval();
  encoder.synchronize();
  const int64_t elem_stride =
      live_indices.ndim() == 0 ? 0 : live_indices.strides()[0];
  int64_t offset = 0;
  auto accumulate = [&](const auto* words) {
    for (size_t i = 0; i < axes.size(); ++i) {
      offset += static_cast<int64_t>(words[static_cast<int64_t>(i) * elem_stride]) *
          strides[axes[i]];
    }
  };
  if (!axes.empty()) {
    switch (live_indices.dtype()) {
      case int8:
        accumulate(live_indices.data<int8_t>());
        break;
      case uint8:
        accumulate(live_indices.data<uint8_t>());
        break;
      case int16:
        accumulate(live_indices.data<int16_t>());
        break;
      case uint16:
        accumulate(live_indices.data<uint16_t>());
        break;
      case int32:
        accumulate(live_indices.data<int32_t>());
        break;
      case uint32:
        accumulate(live_indices.data<uint32_t>());
        break;
      case int64:
        accumulate(live_indices.data<int64_t>());
        break;
      case uint64:
        accumulate(live_indices.data<uint64_t>());
        break;
      default:
        omarchy::unsupported("dynamic slice offset dtype", live_indices);
    }
  }
  array result({1}, int64, nullptr, {});
  result.set_data(omarchy::allocator().malloc(result.nbytes()));
  *static_cast<int64_t*>(result.buffer().raw_ptr()) = offset;
  return result;
}

} // namespace mlx::core
