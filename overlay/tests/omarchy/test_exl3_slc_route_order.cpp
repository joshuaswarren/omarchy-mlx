// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// The EXL3 SLC combine's route-order selection: a host reference for the
// shader's nibble-pack selection sort (shaders/exl3_slc_combine.comp,
// route_order). The test pins the selection sort's contract: the routed
// slots walk ascending by expert id, unrouted ids (>= experts) stop the
// walk, the order nibbles are 0xf-terminated, and the function is pure.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdint>
#include <vector>

namespace {

// The exact shader logic from exl3_slc_combine.comp (route_order).
uint32_t route_order_ref(const std::vector<uint32_t>& ids, uint32_t topk,
                         uint32_t experts) {
  uint32_t order = 0xffffffffu;
  uint32_t remaining = topk == 0u ? 0u : (1u << topk) - 1u;
  uint32_t shift = 0u;
  while (remaining != 0u) {
    uint32_t expert = experts;
    uint32_t slot = 0u;
    for (uint32_t slots = remaining; slots != 0u; slots &= slots - 1u) {
      const uint32_t j = __builtin_ctz(slots);
      const uint32_t id = ids[j];
      if (id < expert) {
        expert = id;
        slot = j;
      }
    }
    if (expert == experts) break;
    order ^= (0xfu ^ slot) << shift;
    shift += 4u;
    remaining &= ~(1u << slot);
  }
  return order;
}

std::vector<uint32_t> nibbles(uint32_t order, uint32_t limit) {
  std::vector<uint32_t> out;
  for (uint32_t rank = 0u; rank < limit; ++rank) {
    const uint32_t slot = (order >> (4u * rank)) & 0xfu;
    if (slot == 0xfu) break;
    out.push_back(slot);
  }
  return out;
}

}  // namespace

TEST_CASE("route order walks ascending expert ids") {
  // ids[0]=5, ids[1]=2, ids[2]=9: the ascending walk = slots 1, 0, 2.
  const std::vector<uint32_t> ids = {5u, 2u, 9u};
  const uint32_t order = route_order_ref(ids, 3u, 16u);
  const auto slots = nibbles(order, 8u);
  REQUIRE(slots.size() == 3u);
  CHECK(slots[0] == 1u);
  CHECK(slots[1] == 0u);
  CHECK(slots[2] == 2u);
}

TEST_CASE("the unrouted sentinel is skipped, routed slots continue") {
  // ids[1] = the sentinel (>= experts): the walk skips it and keeps the
  // routed pairs in ascending id order (slots 0 and 2).
  const std::vector<uint32_t> ids = {3u, 16u, 9u};
  const uint32_t order = route_order_ref(ids, 3u, 16u);
  const auto slots = nibbles(order, 8u);
  REQUIRE(slots.size() == 2u);
  CHECK(slots[0] == 0u);
  CHECK(slots[1] == 2u);
}

TEST_CASE("all eight routed slots fill one nibble word") {
  const std::vector<uint32_t> ids = {8u, 7u, 6u, 5u, 4u, 3u, 2u, 1u};
  const uint32_t order = route_order_ref(ids, 8u, 16u);
  const auto slots = nibbles(order, 8u);
  REQUIRE(slots.size() == 8u);
  for (uint32_t r = 0u; r < 8u; ++r) CHECK(slots[r] == 7u - r);
}

TEST_CASE("topk zero yields the empty order") {
  const std::vector<uint32_t> ids = {1u};
  const uint32_t order = route_order_ref(ids, 0u, 16u);
  CHECK(nibbles(order, 8u).empty());
}

TEST_CASE("the selection is stable and pure across calls") {
  const std::vector<uint32_t> ids = {4u, 1u, 4u, 1u, 2u, 3u, 2u, 3u};
  const uint32_t a = route_order_ref(ids, 8u, 16u);
  const uint32_t b = route_order_ref(ids, 8u, 16u);
  CHECK(a == b);
  // the duplicate ids keep the lowest-slot-first selection: the walk picks
  // the first remaining slot with the minimum id each rank.
  const auto slots = nibbles(a, 8u);
  REQUIRE(slots.size() == 8u);
  CHECK(ids[slots[0]] <= ids[slots[1]]);
  CHECK(ids[slots[1]] <= ids[slots[2]]);
}
