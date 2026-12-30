// MIT License
//
// Copyright (c) 2026 David Dalcu
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Expanded softmax arm from ddalcu/mlx-serve@4eca4a8aa01dcbf06d082ec0fe01461567a25d76.
// src/sdk/blocks/moe/router_kernel.zig and src/kernels/moe/router*.metal.
// Wrapper: MLX metal_kernel with BF16 logits/scores and uint32 indices.
constexpr char mlxserve_router_softmax_msl[] = R"MSL(template <typename TOUT, int NE, int NK, int TG, int NORM>
[[kernel]] void custom_kernel_mlxserve_moe_router_softmax_4_TOUT_bfloat16_t_2_NE_256_2_NK_8_2_TG_256_4_NORM_1_bfloat16_t_uint32_t_bfloat16_t(
  const device bfloat16_t* logits [[buffer(0)]],
  device uint32_t* inds [[buffer(1)]],
  device bfloat16_t* scores [[buffer(2)]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 thread_position_in_grid [[thread_position_in_grid]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {
uint row = thread_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;

threadgroup float rk[NE];

threadgroup uint sel[NK];

size_t rbase = (size_t)row * (size_t)NE;
for (uint e = tid; e < NE; e += TG) {
  rk[e] = float(logits[rbase + e]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Selection runs on simdgroup 0 only: K rounds of "max, then mask".
// simd_min over the candidate indices makes the tie-break the LOWEST
// expert id, so the pick is a pure function of the keys.
if (tid < 32) {

  constexpr int VT = (NE + 3) / 4;
  constexpr int SIMDS = (VT + 31) / 32;
  float lane_max = -INFINITY;
  for (int g = 0; g < SIMDS; ++g) {
    int vt = g * 32 + int(lane);
    float m = -INFINITY;
    for (int i = 0; i < 4; ++i) {
      int e = vt * 4 + i;
      if (e < NE) m = metal::max(m, rk[e]);
    }
    float mg = simd_max(m);
    if (int(lane) == g) lane_max = mg;
  }
  float smax = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int g = 0; g < SIMDS; ++g) {
    int vt = g * 32 + int(lane);
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
      int e = vt * 4 + i;
      acc += (e < NE) ? fast::exp(rk[e] - smax) : 0.0f;
    }
    float pg = simd_sum(acc);
    if (int(lane) == g) lane_sum = pg;
  }
  float snorm = 1.0f / simd_sum(lane_sum);
  // The lane's strided slice of the keys lives in registers for the K rounds: a round is
  // a register max, two simd reductions and a register mask, no threadgroup traffic.
  constexpr uint EPL = (NE + 31) / 32;
  float mine[EPL];
  for (uint i = 0; i < EPL; ++i) {
    uint e = lane + 32 * i;
    mine[i] = (e < NE) ? rk[e] : -INFINITY;
  }
  for (uint r = 0; r < NK; ++r) {
    float best = -INFINITY;
    uint bslot = 0xFFFFFFFFu;
    for (uint i = 0; i < EPL; ++i) {
      if (mine[i] > best) { best = mine[i]; bslot = i; }
    }
    float gmax = simd_max(best);
    uint cand = (best == gmax) ? lane + 32 * bslot : 0xFFFFFFFFu;
    uint gidx = metal::min(simd_min(cand), uint(NE - 1));
    if (gidx % 32 == lane) mine[gidx / 32] = -INFINITY;
    if (lane == 0) sel[r] = gidx;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float w = 0.0f;
  uint myidx = 0;
  if (lane < NK) {
    myidx = sel[lane];
    w = float(TOUT(fast::exp(float(logits[rbase + myidx]) - smax) * snorm));
  }
  // MLX's `row_reduce_small` owns an 8-wide row in ONE thread and
  // folds it in ASCENDING order in the reduce's accumulator type —
  // which for a bf16 input is bf16, rounding after every add. A simd
  // butterfly over the same values is a different number.
  float tot = 0.0f;
  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
  w = w / float(TOUT(tot));
  if (lane < NK) {
    inds[(size_t)row * (size_t)NK + lane] = myidx;
    scores[(size_t)row * (size_t)NK + lane] = TOUT(w);
  }
}

}

template [[host_name("custom_kernel_mlxserve_moe_router_softmax_4_TOUT_bfloat16_t_2_NE_256_2_NK_8_2_TG_256_4_NORM_1_bfloat16_t_uint32_t_bfloat16_t")]] [[kernel]] decltype(custom_kernel_mlxserve_moe_router_softmax_4_TOUT_bfloat16_t_2_NE_256_2_NK_8_2_TG_256_4_NORM_1_bfloat16_t_uint32_t_bfloat16_t<bfloat16_t, 256, 8, 256, 1>) custom_kernel_mlxserve_moe_router_softmax_4_TOUT_bfloat16_t_2_NE_256_2_NK_8_2_TG_256_4_NORM_1_bfloat16_t_uint32_t_bfloat16_t<bfloat16_t, 256, 8, 256, 1>;
)MSL";
