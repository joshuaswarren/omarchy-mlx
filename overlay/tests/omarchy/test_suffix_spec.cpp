// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Bit-exact verification of the native Vulkan 36 MiB GPU-resident suffix
// speculator primitives (fast::suffix_ingest -> SuffixIngestU32,
// fast::suffix_propose -> SuffixProposeU32) against an independent C++ CPU
// reference oracle and the composed MLX fallback.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/array.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/device.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

constexpr uint32_t kMaxDepth = 24u;
constexpr uint32_t kMaxDraft = 7u;
constexpr uint32_t kWays = 8u;
constexpr uint32_t kSlots = 16u;
constexpr uint32_t kBoundary = 0xFFFFFFFFu;
constexpr uint32_t kFnvPrime = 16777619u;
constexpr uint32_t kVoteScale = 720720u;

struct RefPropose {
  std::vector<uint32_t> draft;
  int32_t source;
  int32_t match;
  int32_t avail;
};

void ref_ingest(
    std::vector<uint32_t>& ring,
    std::vector<uint32_t>& table,
    const std::vector<uint32_t>& data,
    uint32_t start,
    uint32_t way) {
  const uint32_t ring_mask = static_cast<uint32_t>(ring.size() - 1);
  const uint32_t buckets = static_cast<uint32_t>(table.size() / 16);
  const uint32_t bucket_mask = buckets - 1u;
  const uint32_t tier1_base = buckets * kWays;
  for (uint32_t idx = 0; idx < data.size(); ++idx) {
    uint32_t pos = start + idx;
    ring[pos & ring_mask] = data[idx];
    if (idx >= 2u && idx + 1u < data.size()) {
      uint32_t h = data[idx - 1u] * kFnvPrime;
      h = (h ^ data[idx - 2u]) * kFnvPrime;
      uint32_t slot0 = (h & bucket_mask) * kWays + way;
      table[slot0] = std::max(table[slot0], pos);
      if (idx >= 4u) {
        h = (h ^ data[idx - 3u]) * kFnvPrime;
        h = (h ^ data[idx - 4u]) * kFnvPrime;
        uint32_t slot1 = tier1_base + (h & bucket_mask) * kWays + way;
        table[slot1] = std::max(table[slot1], pos);
      }
    }
  }
}

RefPropose ref_propose(
    const std::vector<uint32_t>& history,
    uint32_t length,
    const std::vector<uint32_t>& ring,
    const std::vector<uint32_t>& table,
    uint32_t first,
    uint32_t stop,
    bool include_corpus) {
  uint32_t tail[kMaxDepth];
  for (uint32_t d = 0; d < kMaxDepth; ++d) {
    tail[d] = (d < length) ? history[length - 1u - d] : kBoundary;
  }

  // Local scan
  uint32_t lmatch = 0u;
  uint32_t lend = 0u;
  for (uint32_t end = 0; end < length; ++end) {
    uint32_t cnt = 0u;
    for (uint32_t d = 0; d < kMaxDepth && end > d; ++d) {
      if (history[end - 1u - d] == tail[d]) {
        cnt++;
      } else {
        break;
      }
    }
    if (cnt >= 2u && (cnt > lmatch || (cnt == lmatch && end > lend))) {
      lmatch = cnt;
      lend = end;
    }
  }
  uint32_t ln = lmatch > 0u ? std::min(kMaxDraft, length - lend) : 0u;
  std::vector<uint32_t> local_draft(kMaxDraft);
  for (uint32_t r = 0; r < kMaxDraft; ++r) {
    uint32_t idx = std::min(lend + r, static_cast<uint32_t>(history.size() - 1));
    local_draft[r] = history[idx];
  }
  if (!include_corpus) {
    return {local_draft, 0, static_cast<int32_t>(lmatch), static_cast<int32_t>(ln)};
  }

  // Corpus lookup + exact vote
  const uint32_t ring_mask = static_cast<uint32_t>(ring.size() - 1);
  const uint32_t buckets = static_cast<uint32_t>(table.size() / 16);
  const uint32_t bucket_mask = buckets - 1u;
  uint32_t h2 = (tail[0] * kFnvPrime ^ tail[1]) * kFnvPrime;
  uint32_t h4 = ((h2 ^ tail[2]) * kFnvPrime ^ tail[3]) * kFnvPrime;

  uint32_t pos[kSlots];
  for (uint32_t w = 0; w < kWays; ++w) {
    pos[w] = table[(h2 & bucket_mask) * kWays + w];
    pos[kWays + w] = table[((h4 & bucket_mask) + buckets) * kWays + w];
  }

  uint32_t cmatch_slot[kSlots];
  uint32_t cont[kSlots][kMaxDraft];
  bool vis[kSlots][kMaxDraft];
  for (uint32_t s = 0; s < kSlots; ++s) {
    bool dup = false;
    for (uint32_t j = 0; j < s; ++j) {
      if (pos[j] == pos[s]) {
        dup = true;
        break;
      }
    }
    uint32_t m = 0u;
    if (!dup && pos[s] >= first && pos[s] < stop) {
      for (uint32_t d = 0; d < kMaxDepth; ++d) {
        if (tail[d] == kBoundary) break;
        uint32_t left = pos[s] - (d + 1u);
        if (left < first || left >= pos[s]) break;
        uint32_t earlier = ring[left & ring_mask];
        if (earlier == kBoundary || earlier != tail[d]) break;
        m++;
      }
      if (m < (s < kWays ? 2u : 4u)) m = 0u;
    }
    cmatch_slot[s] = m;
    bool ok = true;
    for (uint32_t r = 0; r < kMaxDraft; ++r) {
      uint32_t rhs = pos[s] + r;
      uint32_t tok = ring[rhs & ring_mask];
      ok = ok && (rhs < stop) && (tok != kBoundary);
      cont[s][r] = tok;
      vis[s][r] = ok;
    }
  }

  uint32_t max_pos_slot = 0u;
  for (uint32_t j = 1u; j < kSlots; ++j) {
    if (pos[j] > pos[max_pos_slot]) {
      max_pos_slot = j;
    }
  }

  uint32_t best_key = 0u;
  uint32_t best_row = 0u;
  uint32_t best_cnt = 0u;
  std::vector<uint32_t> best_chain(kMaxDraft, 0u);
  bool have_row = false;
  for (uint32_t t = 0; t < kSlots; ++t) {
    bool active[kSlots];
    for (uint32_t j = 0; j < kSlots; ++j) {
      active[j] = (cmatch_slot[t] > 0u) && (cmatch_slot[j] >= cmatch_slot[t]);
    }
    uint32_t score = 0u;
    uint32_t cnt = 0u;
    std::vector<uint32_t> chain(kMaxDraft);
    for (uint32_t i = 0; i < kMaxDraft; ++i) {
      uint32_t pop = 0u;
      for (uint32_t j = 0; j < kSlots; ++j) {
        active[j] = active[j] && vis[j][i];
        pop += active[j] ? 1u : 0u;
      }
      if (pop == 0u) {
        chain[i] = cont[max_pos_slot][i];
        continue;
      }
      uint32_t win_v = 0u;
      uint32_t win_p = 0u;
      uint32_t win_tok = cont[0][i];
      for (uint32_t j = 0; j < kSlots; ++j) {
        if (!active[j]) continue;
        uint32_t v = 0u;
        for (uint32_t k = 0; k < kSlots; ++k) {
          if (active[k] && cont[k][i] == cont[j][i]) v++;
        }
        if (v > win_v || (v == win_v && pos[j] > win_p)) {
          win_v = v;
          win_p = pos[j];
          win_tok = cont[j][i];
        }
      }
      score += win_v * (kVoteScale / pop);
      cnt++;
      chain[i] = win_tok;
      for (uint32_t j = 0; j < kSlots; ++j) {
        active[j] = active[j] && (cont[j][i] == win_tok);
      }
    }
    uint32_t key = score * (kMaxDepth + 1u) + cmatch_slot[t];
    if (!have_row || key > best_key) {
      have_row = true;
      best_key = key;
      best_row = t;
      best_cnt = cnt;
      best_chain = chain;
    }
  }

  uint32_t cmatch = cmatch_slot[best_row];
  uint32_t cn = best_cnt;
  bool use_corpus = (cn > 0u) && ((ln == 0u) || (cmatch > lmatch));
  if (use_corpus) {
    return {best_chain, 1, static_cast<int32_t>(cmatch), static_cast<int32_t>(cn)};
  }
  return {local_draft, 0, static_cast<int32_t>(lmatch), static_cast<int32_t>(ln)};
}

std::vector<uint32_t> to_u32(array a) {
  eval(a);
  const auto* p = a.data<uint32_t>();
  return std::vector<uint32_t>(p, p + a.size());
}

std::vector<int32_t> to_i32(array a) {
  eval(a);
  const auto* p = a.data<int32_t>();
  return std::vector<int32_t>(p, p + a.size());
}

} // namespace

TEST_CASE("SuffixIngest and SuffixPropose match CPU oracle bit-for-bit across corpus, voting, wrap, and local") {
  if (!omarchy::is_available()) {
    MESSAGE("Skipping: Omarchy Vulkan device unavailable");
    return;
  }
  Stream gpu = default_stream(Device::gpu);
  Stream cpu = default_stream(Device::cpu);

  constexpr uint32_t kRing = 64;
  constexpr uint32_t kBuckets = 64;
  std::vector<uint32_t> ref_ring(kRing, 0u);
  std::vector<uint32_t> ref_table(2u * kBuckets * kWays, 0u);
  array ring = zeros({static_cast<int>(kRing)}, uint32, gpu);
  array table = zeros({static_cast<int>(2u * kBuckets * kWays)}, uint32, gpu);
  eval({ring, table});

  const std::vector<std::vector<uint32_t>> docs = {
      {30, 8, 9, 10, 11, kBoundary},
      {31, 8, 9, 10, 12, kBoundary},
      {32, 8, 9, 5, 6, kBoundary},
      {101, 102, 103, kBoundary},
      {40, 41, 42, 43, 8, 9, 80, 81, 82, 83, 84, 85, 86, 87, kBoundary},
  };

  uint32_t cursor = 1u;
  uint32_t way = 0u;
  for (const auto& doc : docs) {
    ref_ingest(ref_ring, ref_table, doc, cursor, way);
    array data(doc.data(), {static_cast<int>(doc.size())}, uint32);
    auto out = fast::suffix_ingest(ring, table, data, cursor, static_cast<int>(way), gpu);
    ring = out[0];
    table = out[1];
    eval({ring, table});

    CHECK(to_u32(ring) == ref_ring);
    CHECK(to_u32(table) == ref_table);

    cursor += static_cast<uint32_t>(doc.size());
    way = (way + 1u) % kWays;
  }

  const std::vector<std::pair<std::vector<uint32_t>, bool>> queries = {
      {{100, 8, 9}, true},
      {{8, 9}, true},
      {{100, 40, 41, 42, 43, 8, 9}, true},
      {{8, 9, 1, 8, 9, 2, 8, 9}, false},
      {{8, 9, 1, 8, 9, 2, 8, 9}, true},
      {{7, 7, 7, 7}, false},
      {{999, 998, 997}, true},
      {{5}, true},
  };

  const uint32_t first = cursor > kRing ? cursor - kRing : 1u;
  for (const auto& [hist_vec, inc_corpus] : queries) {
    std::vector<uint32_t> padded = hist_vec;
    padded.resize(64, 0u);
    uint32_t len = static_cast<uint32_t>(hist_vec.size());
    array hist(padded.data(), {static_cast<int>(padded.size())}, uint32);
    auto got_gpu = fast::suffix_propose(
        hist, static_cast<int>(len), ring, table, first, cursor, inc_corpus, gpu);
    auto got_cpu = fast::suffix_propose(
        hist, static_cast<int>(len), ring, table, first, cursor, inc_corpus, cpu);
    auto want = ref_propose(padded, len, ref_ring, ref_table, first, cursor, inc_corpus);

    auto gpu_draft = to_u32(got_gpu[0]);
    auto gpu_meta = to_i32(got_gpu[1]);
    auto cpu_draft = to_u32(got_cpu[0]);
    auto cpu_meta = to_i32(got_cpu[1]);

    CHECK(gpu_meta == std::vector<int32_t>{want.source, want.match, want.avail});
    CHECK(gpu_draft == want.draft);
    CHECK(cpu_meta == gpu_meta);
    CHECK(cpu_draft == gpu_draft);
  }
}

TEST_CASE("SuffixIngest donates uniquely owned buffers in place and copies when shared") {
  if (!omarchy::is_available()) {
    MESSAGE("Skipping: Omarchy Vulkan device unavailable");
    return;
  }
  Stream gpu = default_stream(Device::gpu);
  array ring = zeros({64}, uint32, gpu);
  array table = zeros({16 * 64}, uint32, gpu);
  eval({ring, table});
  const void* orig_ring_ptr = ring.buffer().ptr();
  const void* orig_table_ptr = table.buffer().ptr();

  std::vector<uint32_t> doc = {1, 2, 3, 4, 5, kBoundary};
  array data(doc.data(), {static_cast<int>(doc.size())}, uint32);

  // Retained snapshot forces copy without mutating snapshot.
  array ring_snap = ring;
  array table_snap = table;
  auto copied = fast::suffix_ingest(ring, table, data, 1u, 0, gpu);
  eval(copied);
  CHECK(copied[0].buffer().ptr() != orig_ring_ptr);
  CHECK(copied[1].buffer().ptr() != orig_table_ptr);
  auto snap_vals = to_u32(ring_snap);
  CHECK(std::all_of(snap_vals.begin(), snap_vals.end(), [](uint32_t v) { return v == 0u; }));

  // Unique ownership donates buffers in place (zero 36 MiB copy).
  ring = copied[0];
  table = copied[1];
  copied.clear();
  const void* donated_ring_ptr = ring.buffer().ptr();
  const void* donated_table_ptr = table.buffer().ptr();
  std::vector<uint32_t> doc2 = {10, 11, 12, 13, 14, kBoundary};
  array data2(doc2.data(), {static_cast<int>(doc2.size())}, uint32);
  {
    auto next = fast::suffix_ingest(ring, table, data2, 7u, 1, gpu);
    ring = next[0];
    table = next[1];
  }
  eval({ring, table});
  CHECK(ring.buffer().ptr() == donated_ring_ptr);
  CHECK(table.buffer().ptr() == donated_table_ptr);
}

TEST_CASE("SuffixPropose handles 32K agentic coding context, wrap-around, and hash collisions") {
  if (!omarchy::is_available()) {
    MESSAGE("Skipping: Omarchy Vulkan device unavailable");
    return;
  }
  Stream gpu = default_stream(Device::gpu);

  // Stress local scan at REQUEST_TOKENS = 32768 with deep 24-token suffix match.
  constexpr uint32_t kLen = 32768;
  std::vector<uint32_t> hist_vec(kLen);
  std::mt19937 rng(42);
  for (uint32_t i = 0; i < kLen; ++i) {
    hist_vec[i] = 100u + (rng() % 50000u);
  }
  // Plant a 10-token match earlier and a 24-token match later (longest wins).
  for (uint32_t k = 0; k < 24; ++k) {
    hist_vec[12000 + k] = hist_vec[kLen - 24 + k];
  }
  for (uint32_t k = 0; k < 10; ++k) {
    hist_vec[28000 + k] = hist_vec[kLen - 10 + k];
  }

  // Test ring wrap and single-bucket collision resistance simultaneously.
  constexpr uint32_t kRing = 16;
  constexpr uint32_t kBuckets = 1;
  std::vector<uint32_t> ref_ring(kRing, 0u);
  std::vector<uint32_t> ref_table(2u * kBuckets * kWays, 0u);
  array ring = zeros({static_cast<int>(kRing)}, uint32, gpu);
  array table = zeros({static_cast<int>(2u * kBuckets * kWays)}, uint32, gpu);
  eval({ring, table});

  uint32_t cursor = 1u;
  for (uint32_t d = 0; d < 6; ++d) {
    std::vector<uint32_t> doc = {
        200u + d, 300u + d, 400u + d, 500u + d, 600u + d, kBoundary};
    ref_ingest(ref_ring, ref_table, doc, cursor, d % kWays);
    array da(doc.data(), {static_cast<int>(doc.size())}, uint32);
    auto out = fast::suffix_ingest(ring, table, da, cursor, static_cast<int>(d % kWays), gpu);
    ring = out[0];
    table = out[1];
    eval({ring, table});
    cursor += static_cast<uint32_t>(doc.size());
  }

  array hist(hist_vec.data(), {static_cast<int>(kLen)}, uint32);
  uint32_t first = cursor > kRing ? cursor - kRing : 1u;
  auto got = fast::suffix_propose(
      hist, static_cast<int>(kLen), ring, table, first, cursor, true, gpu);
  auto want = ref_propose(hist_vec, kLen, ref_ring, ref_table, first, cursor, true);

  CHECK(to_i32(got[1]) == std::vector<int32_t>{want.source, want.match, want.avail});
  CHECK(to_u32(got[0]) == want.draft);
  CHECK(want.source == 0);
  CHECK(want.match == 24);
  CHECK(want.avail == 7);
}
