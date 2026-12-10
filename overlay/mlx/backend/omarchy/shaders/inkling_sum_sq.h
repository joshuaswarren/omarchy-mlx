// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// One lane's share of an Inkling-2 head's sum of squares, for every kernel
// that forms the q, k or v head norm: InklingQkvrNormSg32 and the self-norm
// decode SDPA must round those norms to the same bf16 values. The order is a
// fused chain from v0.w down to v1.x, the order the driver compiled
// dot(v0, v0) + dot(v1, v1) to in InklingQkvrNormSg32. `precise` fixes it, so
// no shader's other `precise` values or contraction choices can change it.
float inkling_sum_sq8(vec4 v0, vec4 v1) {
  precise float s = v0.w * v0.w;
  s = fma(v0.z, v0.z, s);
  s = fma(v0.y, v0.y, s);
  s = fma(v0.x, v0.x, s);
  s = fma(v1.w, v1.w, s);
  s = fma(v1.z, v1.z, s);
  s = fma(v1.y, v1.y, s);
  s = fma(v1.x, v1.x, s);
  return s;
}
