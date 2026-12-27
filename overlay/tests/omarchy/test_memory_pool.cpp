// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/memory.h"

using namespace mlx::core;

namespace {

constexpr size_t kPage = 4096;

// Run in a dedicated process: unrelated GPU completions must not add bytes
// to the cache between checks. Exercise the public counters on the real pool.
struct MemoryPool {
  omarchy::VulkanAllocator& pool = omarchy::allocator();
  const size_t baseline = get_active_memory();
  const size_t saved_limit = set_cache_limit(4 * kPage);

  MemoryPool() {
    clear_cache();
    reset_peak_memory();
  }

  ~MemoryPool() {
    clear_cache();
    set_cache_limit(saved_limit);
  }
};

TEST_CASE_FIXTURE(
    MemoryPool, "allocation and reuse charge the full backing block") {
  REQUIRE(gpu::is_available());
  auto small = pool.malloc(1);
  auto large = pool.malloc(2 * kPage + 1);
  CHECK(pool.size(small) == kPage);
  CHECK(pool.size(large) == 3 * kPage);
  CHECK(get_active_memory() == baseline + 4 * kPage);
  CHECK(get_peak_memory() == baseline + 4 * kPage);
  CHECK(get_cache_memory() == 0);

  pool.free(large);
  CHECK(get_active_memory() == baseline + kPage);
  CHECK(get_cache_memory() == 3 * kPage);
  CHECK(get_peak_memory() == baseline + 4 * kPage);

  // A two-page request can reuse the three-page block. A cache hit must
  // update the peak too, even though it allocated no new device memory.
  reset_peak_memory();
  CHECK(get_peak_memory() == 0);
  auto reused = pool.malloc(2 * kPage);
  CHECK(reused.ptr() == large.ptr());
  CHECK(get_active_memory() == baseline + 4 * kPage);
  CHECK(get_peak_memory() == baseline + 4 * kPage);
  CHECK(get_cache_memory() == 0);

  pool.free(small);
  pool.free(reused);
  CHECK(get_active_memory() == baseline);
  CHECK(get_cache_memory() == 4 * kPage);
  clear_cache();
  CHECK(get_cache_memory() == 0);
  CHECK(get_active_memory() == baseline);
  CHECK(get_peak_memory() == baseline + 4 * kPage);
}

TEST_CASE_FIXTURE(
    MemoryPool, "free destroys a block that exceeds the cache limit") {
  REQUIRE(gpu::is_available());
  set_cache_limit(kPage);
  auto retained = pool.malloc(kPage);
  auto excess = pool.malloc(kPage);
  auto* block = static_cast<omarchy::VulkanBuffer*>(excess.ptr());
  const auto handle = block->buffer;
  CHECK(pool.lookup_buffer_handle(handle) == block);
  pool.free(retained);
  CHECK(get_cache_memory() == kPage);
  CHECK(get_active_memory() == baseline + kPage);
  pool.free(excess);
  CHECK(get_active_memory() == baseline);
  CHECK(get_cache_memory() == kPage);
  CHECK(pool.lookup_buffer_handle(handle) == nullptr);
  set_cache_limit(0);
  CHECK(get_cache_memory() == 0);
}

TEST_CASE_FIXTURE(
    MemoryPool, "pending frees enter the cache only after completion") {
  REQUIRE(gpu::is_available());
  auto buffer = pool.malloc(1);
  auto* block = static_cast<omarchy::VulkanBuffer*>(buffer.ptr());
  // Drive the allocator's batch transitions directly, without a queue or
  // timing-dependent waits. No GPU work refers to this block.
  pool.note_batch_buffer(block);
  pool.free(buffer);
  CHECK(get_active_memory() == baseline);
  CHECK(pool.pending_quarantine_bytes() == kPage);
  pool.release_quarantine(1);
  REQUIRE(pool.has_quarantined());
  CHECK(get_cache_memory() == 0);

  pool.stamp_batch({block}, 2);
  CHECK(pool.pending_quarantine_bytes() == 0);
  pool.release_quarantine(1);
  CHECK(pool.has_quarantined());
  CHECK(get_cache_memory() == 0);
  pool.release_quarantine(2);
  CHECK_FALSE(pool.has_quarantined());
  CHECK(get_cache_memory() == kPage);
  CHECK(get_active_memory() == baseline);
}

TEST_CASE_FIXTURE(
    MemoryPool, "zero-byte allocation and null free leave counters unchanged") {
  REQUIRE(gpu::is_available());
  auto empty = pool.malloc(0);
  CHECK(pool.size(empty) == 0);
  CHECK(get_active_memory() == baseline);
  pool.free(empty);
  pool.free(allocator::Buffer{nullptr});
  CHECK(get_active_memory() == baseline);
  CHECK(get_peak_memory() == 0);
  CHECK(get_cache_memory() == 0);
}

} // namespace
