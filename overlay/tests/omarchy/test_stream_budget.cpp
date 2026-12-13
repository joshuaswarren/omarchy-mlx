// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Standalone unit tests for omarchy::StreamBudget (ml-explore/mlx#5133 port):
//   - Chebyshev upper bound & EMA warmup/steady-state pacing
//   - Overrun debt carry-forward across windows and reset()
//   - Overlapping GPU execution interval deduplication
//   - Wrap-safe Vulkan GPU timestamp unwrapping (32/36/48/64-bit counters)
//   - Wait-tainted submissions excluded from EMA (charged by estimate)
//   - Pause (budget=0) + cross-thread clear()/set() wakeup
//   - wait_for_ops() poll callback invocation when inflight_ > 0
//   - Stream registry lookup, destruction cleanup, and any_stream_budget()

#include "mlx/backend/omarchy/stream_budget.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <thread>

using mlx::core::omarchy::StreamBudget;
using mlx::core::omarchy::any_stream_budget;
using mlx::core::omarchy::get_stream_budget;
using mlx::core::omarchy::make_stream_budget;

namespace {

int fail(int code, const char* msg) {
  std::fprintf(stderr, "test_stream_budget FAIL (%d): %s\n", code, msg);
  return code;
}

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps;
}

int test_registry_and_any_flag() {
  if (any_stream_budget()) {
    return fail(1, "expected any_stream_budget() false initially");
  }
  {
    auto b1 = make_stream_budget(401);
    auto b2 = make_stream_budget(402);
    if (get_stream_budget(401).get() != b1.get()) {
      return fail(2, "get_stream_budget(401) mismatch");
    }
    if (any_stream_budget()) {
      return fail(3, "expected false before set()");
    }
    b1->set(0.05, 0.1);
    if (!any_stream_budget()) {
      return fail(4, "expected true after b1->set()");
    }
    b2->set(0.05, 0.1);
    b1->clear();
    if (!any_stream_budget()) {
      return fail(5, "expected still true while b2 limited");
    }
    // b2 destroyed while still limited -> destructor decrements n_limited.
  }
  if (any_stream_budget()) {
    return fail(6, "expected false after limited StreamBudget destroyed");
  }
  bool threw = false;
  try {
    (void)get_stream_budget(401);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    return fail(7, "expected invalid_argument for destroyed stream");
  }
  return 0;
}

int test_warmup_ema_chebyshev_and_overlap() {
  StreamBudget b;
  // Unbudgeted stream still records cumulative usage and returns kNoLimit.
  if (b.max_ops() != StreamBudget::kNoLimit) {
    return fail(10, "unbudgeted max_ops should be kNoLimit");
  }
  // Use exact binary fractions (1/1024 s per op) so EMA variance is identically
  // 0.0 without IEEE-754 decimal rounding jitter.
  constexpr double kOp = 1.0 / 1024.0;
  constexpr double kBuf = 8.0 * kOp;
  double t = 0.0;
  for (int i = 0; i < 6; ++i) {
    double r = b.commit(8);
    b.complete(r, 8, t, t + kBuf, true);
    t += kBuf;
  }
  if (!near(b.usage(), 6.0 * kBuf, 1e-12)) {
    return fail(11, "cumulative usage should equal 6 buffers");
  }
  // Overlapping execution: starts half a buffer before previous end ->
  // only the non-overlapping half (4 * kOp) should be charged.
  double r_ov = b.commit(8);
  b.complete(r_ov, 8, t - 4.0 * kOp, t + 4.0 * kOp, true);
  if (!near(b.usage(), 6.0 * kBuf + 4.0 * kOp, 1e-12)) {
    return fail(12, "overlapping interval must be charged once");
  }

  // Enable a 10*kOp / 100*kOp budget -> exact zero variance gives 10 ops.
  b.set(10.0 * kOp, 100.0 * kOp);
  if (b.max_ops() != 10) {
    return fail(13, "expected 10 ops for 10*kOp budget at kOp/op zero-variance");
  }

  // Wait-tainted completion (measured=false) must charge reserved estimate,
  // not touch EMA variance, and not corrupt last_gpu_end_.
  double r_wait = b.commit(5); // reserves 5 * kOp
  b.complete(r_wait, 5, 100.0, 200.0, false);
  if (!near(b.usage(), 6.0 * kBuf + 9.0 * kOp, 1e-12)) {
    return fail(14, "unmeasured completion must charge reserved estimate");
  }
  if (b.max_ops() != 5) {
    return fail(15, "expected 5 ops remaining after 5*kOp charged");
  }

  // High-variance sample widens Chebyshev bound (mean + 4.36*std) and shrinks
  // admitted ops strictly below floor(free / mean).
  StreamBudget noisy;
  double nt = 0.0;
  for (int i = 0; i < 6; ++i) {
    double dur = (i % 2 == 0) ? 0.001 : 0.003;
    double rn = noisy.commit(1);
    noisy.complete(rn, 1, nt, nt + dur, true);
    nt += dur;
  }
  noisy.set(0.020, 0.100);
  int noisy_ops = noisy.max_ops();
  if (noisy_ops <= 0 || noisy_ops >= 10) {
    return fail(16, "Chebyshev variance bound should tighten ops below naive mean");
  }
  return 0;
}

int test_overrun_debt_and_reset() {
  StreamBudget b;
  // Warm up with 1 ms/op.
  double t = 0.0;
  for (int i = 0; i < StreamBudget::kWarmupSamples; ++i) {
    double r = b.commit(1);
    b.complete(r, 1, t, t + 0.001, true);
    t += 0.001;
  }
  // Budget 5 ms / 100 ms; overrun by 12 ms (total used = 12 ms -> 7 ms debt).
  b.set(0.005, 0.100);
  double r = b.commit(1);
  b.complete(r, 1, t, t + 0.012, true);
  if (b.max_ops() != 0) {
    return fail(20, "stream with overrun debt must wait (max_ops == 0)");
  }
  // First reset subtracts one budget (5 ms): used_ = 7 ms still >= 5 ms.
  b.reset();
  if (b.max_ops() != 0) {
    return fail(21, "after 1 reset, 7ms debt still exceeds 5ms budget");
  }
  // Second reset subtracts another 5 ms: used_ = 2 ms < 5 ms -> can run!
  b.reset();
  if (b.max_ops() <= 0) {
    return fail(22, "after 2 resets, 2ms debt < 5ms budget should admit ops");
  }
  return 0;
}

int test_gpu_tick_unwrap_wraparound() {
  StreamBudget b;
  // 36-bit counter wrapping across 2^36 boundary, 1 ns/tick.
  constexpr uint32_t kBits = 36;
  constexpr uint64_t kMask = (uint64_t{1} << kBits) - 1u;
  constexpr double kPeriod = 1e-9;

  // Sample 1: near wrap boundary (2^36 - 1000 .. 2^36 - 500) -> 500 ns.
  auto [s1, e1] = b.unwrap_gpu_ticks(kMask - 999u, kMask - 499u, kBits, kPeriod);
  if (!near(s1, 0.0, 1e-12) || !near(e1 - s1, 500e-9, 1e-12)) {
    return fail(30, "first unwrapped tick span wrong");
  }
  // Sample 2: wraps past 0 (start = 2^36 - 100, end = +300) -> 400 ns, starts
  // 400 ns after e1.
  auto [s2, e2] = b.unwrap_gpu_ticks(kMask - 99u, 300u, kBits, kPeriod);
  if (!near(s2, 900e-9, 1e-12) || !near(e2, 1300e-9, 1e-12)) {
    return fail(31, "wraparound across 2^36 boundary failed");
  }
  // Sample 3: slight overlap starting 100 ns before e2 (end=300 -> start=200,
  // end=600) -> starts at 1200 ns, ends at 1600 ns.
  auto [s3, e3] = b.unwrap_gpu_ticks(200u, 600u, kBits, kPeriod);
  if (!near(s3, 1200e-9, 1e-12) || !near(e3, 1600e-9, 1e-12)) {
    return fail(32, "overlapping tick unwrap failed");
  }
  // 64-bit wrap check as well.
  StreamBudget b64;
  auto [a0, a1] = b64.unwrap_gpu_ticks(~uint64_t{0} - 99u, 100u, 64u, 1e-9);
  if (!near(a0, 0.0, 1e-12) || !near(a1, 200e-9, 1e-12)) {
    return fail(33, "64-bit wraparound failed");
  }
  return 0;
}

int test_pause_and_inflight_poll_wakeup() {
  StreamBudget b;
  b.set(0.0, 1.0); // paused indefinitely
  std::atomic<bool> woke{false};
  int got_ops = 0;
  std::thread waiter([&] {
    got_ops = b.wait_for_ops();
    woke.store(true);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (woke.load()) {
    b.clear();
    waiter.join();
    return fail(40, "budget=0 stream woke up before clear()");
  }
  b.clear();
  waiter.join();
  if (!woke.load() || got_ops != StreamBudget::kNoLimit) {
    return fail(41, "clear() must wake paused waiter with kNoLimit");
  }

  // Test inflight cap + poll_fn wakeup: fill kMaxInflight slots, then have
  // poll_fn complete one slot on its first call.
  StreamBudget b2;
  b2.set(0.500, 1.000);
  double r[StreamBudget::kMaxInflight];
  for (int i = 0; i < StreamBudget::kMaxInflight; ++i) {
    r[i] = b2.commit(1);
  }
  if (b2.max_ops() != 0) {
    return fail(42, "expected max_ops == 0 when inflight == kMaxInflight");
  }
  std::atomic<int> polls{0};
  int ops = b2.wait_for_ops([&] {
    if (polls.fetch_add(1) == 0) {
      b2.complete(r[0], 1, 0.0, 0.001, true);
    }
  });
  if (polls.load() < 1 || ops <= 0) {
    return fail(43, "wait_for_ops must invoke poll_fn to drain inflight work");
  }
  for (int i = 1; i < StreamBudget::kMaxInflight; ++i) {
    b2.complete(r[i], 1, 0.001 * i, 0.001 * (i + 1), true);
  }
  return 0;
}

} // namespace

int main() {
  if (int rc = test_registry_and_any_flag()) return rc;
  if (int rc = test_warmup_ema_chebyshev_and_overlap()) return rc;
  if (int rc = test_overrun_debt_and_reset()) return rc;
  if (int rc = test_gpu_tick_unwrap_wraparound()) return rc;
  if (int rc = test_pause_and_inflight_poll_wakeup()) return rc;
  std::printf("test_stream_budget: ALL 5 SUITES PASSED\n");
  return 0;
}
