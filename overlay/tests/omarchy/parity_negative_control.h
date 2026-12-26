// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Deliberate-breakage path of the kernel numerics spec gate
// (.github/workflows/kernel-numerics.yml, scripts/ci/fused_parity_gate.py
// run --negative-control).
//
// A gate that has never been broken is unverified. The control runs each
// bit-exact FP16 differential case with MLX_OMARCHY_PARITY_NEGATIVE_CONTROL
// set. The differential comparators call break_parity() on one side, so the
// two float32-widened values under comparison differ by the low mantissa
// bit. That step is smaller than one bit of the FP16 value the kernel wrote,
// so a comparator that rejects it rejects any one-bit FP16 miss. The case
// must then fail at an assertion.
//
// Without the variable both functions are no-ops, so an honest case compares
// what the kernels wrote.

#pragma once

#include <cstdint>
#include <cstdlib>

#include "mlx/array.h"

namespace parity_control {

// True only in the process the gate starts with the control armed.
inline bool armed() {
  static const bool on =
      std::getenv("MLX_OMARCHY_PARITY_NEGATIVE_CONTROL") != nullptr;
  return on;
}

// Flip the low mantissa bit of the first element of an evaluated float32
// array. A float always changes value under that flip: zero becomes the
// smallest subnormal and infinity becomes a NaN.
inline void break_parity(mlx::core::array& value) {
  if (armed() && value.size() != 0) {
    *reinterpret_cast<uint32_t*>(value.data<float>()) ^= uint32_t{1};
  }
}

} // namespace parity_control
