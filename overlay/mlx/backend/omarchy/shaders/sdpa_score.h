// SPDX-License-Identifier: MIT
// A finite mask or sink can span the full input type. Adding a common
// large bias erases the QK differences even in FP32. Shifting by the
// largest bias is also unsafe when that key loses after adding QK.
//
// FastTwoSum, largest magnitude first. The pair represents half the logit
// to leave a bit of exponent headroom for the sum of two finite FP32s.
// Keep the rounding error until we have found the actual winning logit.
vec2 sdpa_score(float dot_product, float bias) {
  if (isinf(bias)) {
    return vec2(bias, 0.0);
  }
  if (isinf(dot_product)) {
    return vec2(dot_product, 0.0);
  }
  bool dot_first = abs(dot_product) >= abs(bias);
  precise float a = 0.5 * (dot_first ? dot_product : bias);
  precise float b = 0.5 * (dot_first ? bias : dot_product);
  precise float hi = a + b;
  precise float lo = b - (hi - a);
  return vec2(hi, lo);
}

vec2 sdpa_max(vec2 a, vec2 b) {
  return a.x > b.x || (a.x == b.x && a.y >= b.y) ? a : b;
}

float sdpa_delta(vec2 s, vec2 top) {
  // A fully hidden row must remain all -inf for the zero-row normalizer.
  if (s.x == uintBitsToFloat(0xff800000u)) {
    return s.x;
  }
  // Adjacent high words can have residuals of opposite signs. Adding
  // those residuals first may round away the entire difference.
  precise float high = s.x - top.x;
  bool first = abs(s.y) >= abs(top.y);
  precise float a = first ? s.y : -top.y;
  precise float b = first ? -top.y : s.y;
  precise float low = a + b;
  precise float error = b - (low - a);
  precise float diff = (high + low) + error;
  return 2.0 * diff;
}
