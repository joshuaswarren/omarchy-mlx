// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// FuseDecodeChains, 2026-09-02. Counts real Vulkan compute dispatches for
// one Qwen2.5-0.5B-Instruct decode token (batch 1, one new token, fp32
// structure faithful to mlx-lm: fast rms_norm, rope, SDPA; quantization
// lives in the qmm path, so this graph matches the bf16 leg exactly).
//
// The count is host-side bookkeeping in the Omarchy encoder, so it is
// valid on llvmpipe; only the tokens-per-second claim needs m1-test-host.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/compile.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/random.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;
using mlx::core::omarchy::trace::counters;

namespace {

// Qwen2.5-0.5B-Instruct shapes.
constexpr int kHidden = 896;
constexpr int kHeads = 14;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kIntermediate = 4864;
constexpr int kVocab = 151936;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeBase = 1000000.0f;
constexpr float kScaleStd = 0.02f;

struct StepWeights {
  array ln1 = zeros({1}, float32);
  array ln2 = zeros({1}, float32);
  array wq = zeros({1}, float32);
  array wk = zeros({1}, float32);
  array wv = zeros({1}, float32);
  array wo = zeros({1}, float32);
  array gate = zeros({1}, float32);
  array up = zeros({1}, float32);
  array down = zeros({1}, float32);
};

std::vector<StepWeights> make_layers(int n_layers, const Stream& stream) {
  std::vector<StepWeights> layers;
  auto randn = [&](Shape shape) {
    array a = multiply(random::normal(shape, float32, std::nullopt, stream),
                       array(kScaleStd),
                       stream);
    a.eval();
    return a;
  };
  for (int i = 0; i < n_layers; ++i) {
    StepWeights lw;
    lw.ln1 = randn({kHidden});
    lw.ln2 = randn({kHidden});
    lw.wq = randn({kHidden, kHeads * kHeadDim});
    lw.wk = randn({kHidden, kKvHeads * kHeadDim});
    lw.wv = randn({kHidden, kKvHeads * kHeadDim});
    lw.wo = randn({kHeads * kHeadDim, kHidden});
    lw.gate = randn({kHidden, kIntermediate});
    lw.up = randn({kHidden, kIntermediate});
    lw.down = randn({kIntermediate, kHidden});
    layers.push_back(lw);
  }
  return layers;
}

// One decode token through the model: the exact op sequence mlx-lm's
// Qwen2 decoder runs for seq_len 1. mlx-lm's nn.silu decomposes to
// gate * sigmoid(gate) on this pinned mlx, which is what the compiled
// tape actually sees.
array decode_token(
    const std::vector<StepWeights>& layers,
    const array& lm_head,
    const array& x) {
  array h = x;
  for (const auto& lw : layers) {
    array a = fast::rms_norm(h, lw.ln1, kRmsEps);
    array q = matmul(a, lw.wq);
    array k = matmul(a, lw.wk);
    array v = matmul(a, lw.wv);
    q = reshape(q, {1, 1, kHeads, kHeadDim});
    k = reshape(k, {1, 1, kKvHeads, kHeadDim});
    v = reshape(v, {1, 1, kKvHeads, kHeadDim});
    q = transpose(q, {0, 2, 1, 3});
    k = transpose(k, {0, 2, 1, 3});
    v = transpose(v, {0, 2, 1, 3});
    q = fast::rope(q, kHeadDim, false, kRopeBase, 1.0f, 0);
    k = fast::rope(k, kHeadDim, false, kRopeBase, 1.0f, 0);
    array attn = fast::scaled_dot_product_attention(
        q, k, v, 1.0f / std::sqrt(static_cast<float>(kHeadDim)));
    attn = transpose(attn, {0, 2, 1, 3});
    attn = reshape(attn, {1, 1, kHeads * kHeadDim});
    h = h + matmul(attn, lw.wo);
    a = fast::rms_norm(h, lw.ln2, kRmsEps);
    array gate = matmul(a, lw.gate);
    array up = matmul(a, lw.up);
    h = h + matmul(gate * sigmoid(gate) * up, lw.down);
  }
  array out = fast::rms_norm(h, std::nullopt, kRmsEps);
  return matmul(out, lm_head);
}

uint64_t dispatches_for(const std::function<array()>& step, int warmups) {
  for (int i = 0; i < warmups; ++i) {
    array out = step();
    out.eval();
  }
  uint64_t before = counters().vk_compute_dispatches.load();
  array out = step();
  out.eval();
  uint64_t after = counters().vk_compute_dispatches.load();
  return after - before;
}

} // namespace

TEST_CASE("decode step dispatch count") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);
  int n_layers = 24;
  if (const char* env = std::getenv("LAYERS")) {
    n_layers = std::atoi(env);
  }

  auto layers = make_layers(n_layers, stream);
  array lm_head =
      multiply(random::normal(Shape{kHidden, kVocab}, float32, std::nullopt, stream),
               array(kScaleStd),
               stream);
  lm_head.eval();
  array x = multiply(
      random::normal(Shape{1, 1, kHidden}, float32, std::nullopt, stream),
      array(kScaleStd),
      stream);
  x.eval();
  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);

  uint64_t eager =
      dispatches_for([&] { return decode_token(layers, lm_head, x); }, 1);

  std::function<std::vector<array>(const std::vector<array>&)> fn =
      [&](const std::vector<array>& in) {
        return std::vector<array>{decode_token(layers, lm_head, in[0])};
      };
  // Explicitly disabled fusion preserves the per-node tape stream and must
  // equal eager exactly.
  set_compile_mode(CompileMode::enabled);
  auto compiled_fn = compile(fn);
  uint64_t compiled =
      dispatches_for([&] { return compiled_fn({x})[0]; }, 1);
  set_compile_mode(CompileMode::disabled);

  // The default-on path collapses each layer's SwiGLU chain from three
  // dispatches to one and touches no other decode operation.
  unsetenv("MLX_OMARCHY_FUSED_CHAIN");
  set_compile_mode(CompileMode::enabled);
  auto fused_fn = compile(fn);
  uint64_t compiled_fused =
      dispatches_for([&] { return fused_fn({x})[0]; }, 1);
  set_compile_mode(CompileMode::disabled);
  unsetenv("MLX_OMARCHY_FUSED_CHAIN");

  CHECK_EQ(compiled, eager);
  CHECK_EQ(compiled_fused, compiled - 2ull * n_layers);

  printf(
      "decode dispatches/token (layers=%d): eager=%llu"
      " compiled_pernode=%llu compiled_fused=%llu\n",
      n_layers,
      static_cast<unsigned long long>(eager),
      static_cast<unsigned long long>(compiled),
      static_cast<unsigned long long>(compiled_fused));
}

TEST_CASE("deferred commits collapse eval boundaries into one submission") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);
  constexpr int kTestLayers = 4;

  auto layers = make_layers(kTestLayers, stream);
  array lm_head =
      multiply(random::normal(Shape{kHidden, kVocab}, float32, std::nullopt, stream),
               array(kScaleStd),
               stream);
  lm_head.eval();
  array x = multiply(
      random::normal(Shape{1, 1, kHidden}, float32, std::nullopt, stream),
      array(kScaleStd),
      stream);
  x.eval();

  // The work budget is a device-calibrated flush boundary this test does
  // not exercise; hold the node and byte budgets out of the way so the
  // only commit point left is the event signal.
  omarchy::batch_work_budget_test_override().store(0);
  constexpr int kTokens = 4;

  // Defer on: every async_eval boundary queues its event signal onto the
  // open batch; the only submission is the one the final wait flushes.
  omarchy::defer_commits_test_override().store(1);
  array cur = x;
  {
    array warm = decode_token(layers, lm_head, cur);
    warm.eval();
  }
  uint64_t subs_before = counters().vk_submissions.load();
  for (int i = 0; i < kTokens; ++i) {
    cur = decode_token(layers, lm_head, cur);
    async_eval(cur);
  }
  uint64_t subs_mid = counters().vk_submissions.load();
  cur.eval();
  uint64_t subs_after = counters().vk_submissions.load();

  CHECK_EQ(subs_mid, subs_before);
  CHECK_EQ(subs_after - subs_before, 1);

  // Defer off: the same boundaries self-submit once each.
  omarchy::defer_commits_test_override().store(0);
  cur = x;
  {
    array warm = decode_token(layers, lm_head, cur);
    warm.eval();
  }
  subs_before = counters().vk_submissions.load();
  for (int i = 0; i < kTokens; ++i) {
    cur = decode_token(layers, lm_head, cur);
    async_eval(cur);
  }
  subs_mid = counters().vk_submissions.load();
  cur.eval();
  subs_after = counters().vk_submissions.load();

  CHECK_EQ(subs_mid - subs_before, kTokens);
  CHECK_EQ(subs_after - subs_before, kTokens);

  omarchy::defer_commits_test_override().store(-1);
  omarchy::batch_work_budget_test_override().store(-1);
}

TEST_CASE("pure memo aliases identical pure ops instead of dispatching") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);

  // The Inkling-2 decode pattern: identical index aranges rebuilt once per
  // layer per token. Nine nodes but only two distinct (params, dtype, size)
  // tuples, so the memo allows exactly two compute dispatches.
  std::vector<array> xs;
  for (int i = 0; i < 8; ++i) {
    xs.push_back(arange(0.0, 8.0, 1.0, uint32, stream));
  }
  xs.push_back(arange(0.0, 4.0, 1.0, uint32, stream));
  xs.push_back(arange(0.0, 8.0, 1.0, float32, stream));

  const uint64_t before = counters().vk_compute_dispatches.load();
  for (auto& x : xs) {
    x.eval();
  }
  const uint64_t after = counters().vk_compute_dispatches.load();

  CHECK_EQ(after - before, 3);

  // Aliased outputs still carry the right values.
  array expected = arange(0.0, 8.0, 1.0, uint32, stream);
  expected.eval();
  for (int i = 0; i < 8; ++i) {
    CHECK_EQ(all(equal(xs[i], expected, stream), stream).item<bool>(), true);
  }
  CHECK_EQ(all(equal(xs[8], arange(0.0, 4.0, 1.0, uint32, stream), stream),
                 stream)
               .item<bool>(),
           true);
}

TEST_CASE("pure memo does not retain oversized outputs") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);

  // 2048 float32 elements = 8 KiB, above the 4 KiB per-entry byte cap:
  // every identical node must dispatch, nothing is pinned by the memo.
  std::vector<array> xs;
  for (int i = 0; i < 3; ++i) {
    xs.push_back(arange(0.0, 2048.0, 1.0, float32, stream));
  }
  const uint64_t before = counters().vk_compute_dispatches.load();
  for (auto& x : xs) {
    x.eval();
  }
  const uint64_t after = counters().vk_compute_dispatches.load();
  CHECK_EQ(after - before, 3);

  array expected = arange(0.0, 2048.0, 1.0, float32, stream);
  expected.eval();
  for (auto& x : xs) {
    CHECK_EQ(all(equal(x, expected, stream), stream).item<bool>(), true);
  }
}

TEST_CASE("nvfp4 gather + moe combine fold is bit-identical to the pair") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream stream = new_stream(Device::gpu);

  // Single decode token (m=1), top_k=4 experts, n=8 output columns,
  // k=64 (exactly one 64-element lanes iteration).
  std::vector<float> xv(64);
  for (int i = 0; i < 64; ++i) {
    xv[i] = 0.01f * static_cast<float>((i * 13) % 17) - 0.07f;
  }
  std::vector<uint32_t> wv(4 * 8 * 8);
  for (size_t i = 0; i < wv.size(); ++i) {
    wv[i] = static_cast<uint32_t>(0x1234567u + i * 2654435761u);
  }
  std::vector<uint8_t> sv(4 * 8 * 4);
  for (size_t i = 0; i < sv.size(); ++i) {
    sv[i] = static_cast<uint8_t>(120u + (i * 7u) % 16u);
  }
  float gsv[4] = {1.0f, 0.5f, 2.0f, 0.25f};
  uint32_t lv[4] = {0u, 0u, 0u, 0u};
  uint32_t rv[4] = {0u, 1u, 2u, 3u};
  float wtv[4] = {0.5f, 0.25f, 0.125f, 0.125f};

  auto gather_only = [&](Stream s) {
    array x(xv.begin(), Shape{1, 64}, bfloat16);
    array w(wv.begin(), Shape{4, 8, 8}, uint32);
    array scales(sv.begin(), Shape{4, 8, 4}, uint8);
    array gs(gsv, Shape{4}, float32);
    array lhs(lv, Shape{4}, uint32);
    array rhs(rv, Shape{4}, uint32);
    return gather_qmm(
        x,
        w,
        scales,
        std::nullopt,
        lhs,
        rhs,
        true,
        16,
        4,
        "nvfp4",
        gs,
        false,
        s);
  };
  auto build = [&](Stream s) {
    array wt(wtv, Shape{4}, float32);
    // Inkling's experts call squeezes the m == 1 dim before the combine:
    // [K,1,D] -> [K,D]. Without it inkling_moe_combine takes the composed
    // fallback (weights.ndim() != experts.ndim() - 1) and this test would
    // compare fallback against itself.
    return fast::inkling_moe_combine(
        reshape(gather_only(s), {4, 8}, s), wt, s);
  };

  // A real InklingMoeCombine prim is one dispatch on a capable device;
  // the composed fallback is a ~5-op astype/multiply/sum chain. Pin the
  // count so the fold below can never compare two fallback graphs.
  {
    array exp_probe = reshape(gather_only(stream), {4, 8}, stream);
    exp_probe.eval();
    array wt_probe(wtv, Shape{4}, float32);
    wt_probe.eval();
    const uint64_t c0 = counters().vk_compute_dispatches.load();
    array c = fast::inkling_moe_combine(exp_probe, wt_probe, stream);
    c.eval();
    CHECK_EQ(counters().vk_compute_dispatches.load() - c0, 1);
  }

  setenv("MLX_OMARCHY_FUSED_CHAIN", "0", 1);
  const uint64_t u0 = counters().vk_compute_dispatches.load();
  array ref = build(stream);
  ref.eval();
  const uint64_t unfused =
      counters().vk_compute_dispatches.load() - u0;
  setenv("MLX_OMARCHY_FUSED_CHAIN", "1", 1);
  const uint64_t f0 = counters().vk_compute_dispatches.load();
  array folded = build(stream);
  folded.eval();
  const uint64_t fused = counters().vk_compute_dispatches.load() - f0;
  unsetenv("MLX_OMARCHY_FUSED_CHAIN");

  CHECK_EQ(all(equal(folded, ref, stream), stream).item<bool>(), true);
  // The unfused pair is gather + combine; where the device admits the
  // combine-epilogue kernel (G17C lanes) the fold replaces it with one
  // dispatch, elsewhere the same pair runs.
  CHECK_LE(fused, unfused);
}

// InklingRmsNormCast feeding dense affine Q4 g64 decode matvecs (the
// Inkling-2-Mini attention input): the ink-norm fold rebuilds the normed row
// inside each matvec, so the norm dispatch disappears and the outputs keep
// their bits. One norm, `consumers` projections of n columns each, and an
// optional reader that is not a matvec, which must keep the norm.
namespace {
struct InkNormRun {
  std::vector<array> outs;
  uint64_t dispatches;
};

InkNormRun ink_norm_run(
    int d,
    int n,
    int consumers,
    bool extra_reader,
    const char* fused_chain,
    Stream s) {
  setenv("MLX_OMARCHY_FUSED_CHAIN", fused_chain, 1);
  random::seed(7);
  array x = multiply(random::normal({1, 1, d}, float32), array(3.0f));
  array gamma = astype(random::uniform(0.5, 1.5, {d}), bfloat16);
  std::vector<std::vector<array>> qws;
  for (int c = 0; c < consumers; ++c) {
    array w = astype(multiply(random::normal({n, d}), array(0.05f)), bfloat16);
    qws.push_back(quantize(w, 64, 4, "affine"));
  }
  eval({x, gamma});
  for (auto& q : qws) {
    eval(q);
  }
  const uint64_t c0 = counters().vk_compute_dispatches.load();
  array normed = fast::inkling_rms_norm_cast(x, gamma, 1e-6f, s);
  std::vector<array> outs;
  for (auto& q : qws) {
    outs.push_back(quantized_matmul(
        normed, q[0], q[1], q[2], true, 64, 4, "affine", s));
  }
  if (extra_reader) {
    outs.push_back(astype(normed, float32, s));
  }
  eval(outs);
  const uint64_t used = counters().vk_compute_dispatches.load() - c0;
  unsetenv("MLX_OMARCHY_FUSED_CHAIN");
  return {outs, used};
}

bool ink_bits_equal(const array& a, const array& b, Stream s) {
  return all(equal(view(a, uint16), view(b, uint16), s), s).item<bool>();
}
} // namespace

TEST_CASE("ink-norm fold keeps the bits and drops the norm dispatch") {
  if (!gpu::is_available()) {
    printf("Skipping: no Vulkan device\n");
    return;
  }
  // InklingRmsNormCast itself runs only on 32-lane subgroups (it refuses
  // elsewhere), so there is no unfused pair to compare against on other
  // devices.
  const auto& caps = omarchy::device(0).capabilities();
  if (!(caps.subgroup_size == 32u || caps.subgroup_size_32_wide_admitted ||
        caps.subgroup_size_32_admitted_max_wg >= 256u)) {
    printf("Skipping: InklingRmsNormCast needs 32-lane subgroups\n");
    return;
  }
  set_default_device(Device::gpu);
  Stream s = new_stream(Device::gpu);
  // The Inkling-2-Mini shapes (hidden 2304; 2048, 1024 and 16 columns) and a
  // small row.
  struct Case {
    int d, n, consumers;
  };
  for (const Case c : {Case{2304, 2048, 1}, Case{2304, 1024, 3},
                       Case{2304, 16, 2}, Case{512, 64, 1}}) {
    CAPTURE(c.d);
    CAPTURE(c.n);
    CAPTURE(c.consumers);
    const InkNormRun ref = ink_norm_run(c.d, c.n, c.consumers, false, "0", s);
    const InkNormRun fold = ink_norm_run(c.d, c.n, c.consumers, false, "1", s);
    for (size_t i = 0; i < ref.outs.size(); ++i) {
      CHECK(ink_bits_equal(fold.outs[i], ref.outs[i], s));
    }
    // One norm and `consumers` matvecs unfused; where the device admits the
    // fold (subgroup 32 with arithmetic) the matvecs run alone.
    CHECK_EQ(ref.dispatches, static_cast<uint64_t>(c.consumers + 1));
    CHECK_LE(fold.dispatches, ref.dispatches);
    // On hardware that admits the fold the run asserts it fired.
    if (std::getenv("MLX_OMARCHY_EXPECT_INK_NORM_FOLD") != nullptr) {
      CHECK_EQ(fold.dispatches, static_cast<uint64_t>(c.consumers));
    }
    printf(
        "ink-norm d=%d n=%d consumers=%d: unfused %llu, fused %llu dispatches\n",
        c.d,
        c.n,
        c.consumers,
        static_cast<unsigned long long>(ref.dispatches),
        static_cast<unsigned long long>(fold.dispatches));
  }
  // A reader of the normed row that is not a matvec keeps the norm: no fold,
  // same bits.
  const InkNormRun ref = ink_norm_run(2304, 1024, 2, true, "0", s);
  const InkNormRun kept = ink_norm_run(2304, 1024, 2, true, "1", s);
  for (size_t i = 0; i < ref.outs.size(); ++i) {
    CHECK(all(equal(kept.outs[i], ref.outs[i], s), s).item<bool>());
  }
  CHECK_EQ(kept.dispatches, ref.dispatches);
}
