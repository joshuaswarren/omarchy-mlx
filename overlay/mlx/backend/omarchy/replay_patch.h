// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

// Affine parameter patching for replayed decode recipes.
//
// A decode tape whose KV length grows by one each token records the same
// dispatches every time; only some words move (a k_len push constant, a
// dispatch group count, a binding window end, a copy offset). Two captures
// taken at consecutive KV lengths expose exactly those words: replay_diff
// compares them node by node and returns, for every moving field, the
// value at the first capture and its change per +1 of KV length. Apply
// writes base + slope * delta into a COPY of the recipe's nodes before
// replay emits them. Anything that is not an affine word move (a different
// pipeline, a different buffer topology, a data payload, a float word)
// makes the diff refuse, and the caller keeps the tape eager.
//
// The check that the fields really are affine is a third capture:
// replay_diff(apply(first, 2), third) must report no moving fields.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "mlx/backend/omarchy/encoder.h"

namespace mlx::core::omarchy {

struct ReplayAffineField {
  enum class Kind : uint8_t {
    ParamWord,
    GroupX,
    GroupY,
    GroupZ,
    BindingOffset,
    BindingRange,
    BindingTrackedOffset,
    BindingTrackedEnd,
    ReadOffset,
    ReadEnd,
    WriteOffset,
    WriteEnd,
    CopySize,
    CopySrcOffset,
    CopyDstOffset,
    CopyWriteOffset,
  };
  uint32_t node{0};
  Kind kind{Kind::ParamWord};
  // Param word index, binding slot or rd/wr slot, depending on kind.
  uint32_t index{0};
  // Value in the first capture (delta 0) and its change per +1 delta.
  int64_t base{0};
  int64_t slope{0};
};

struct ReplayAffinePlan {
  std::vector<ReplayAffineField> fields;
};

namespace replay_patch_detail {

using Node = CommandEncoder::PendingNode;

inline constexpr size_t kParamWords = sizeof(ComputeParams) / sizeof(uint32_t);
static_assert(
    sizeof(ComputeParams) % sizeof(uint32_t) == 0,
    "ComputeParams must be a whole number of 32-bit words");
static_assert(
    std::is_trivially_copyable_v<ComputeParams>,
    "ComputeParams is compared and patched as raw words");

inline void params_words(const ComputeParams& p, uint32_t* out) {
  std::memcpy(out, &p, sizeof(ComputeParams));
}

// Float parameters (alpha, beta) are not affine in KV length; a change
// there is a different kernel configuration, not a position update.
inline bool param_word_is_float(size_t word) {
  return word == offsetof(ComputeParams, alpha) / sizeof(uint32_t) ||
      word == offsetof(ComputeParams, beta) / sizeof(uint32_t);
}

inline void set_why(std::string* why, const std::string& text) {
  if (why) {
    *why = text;
  }
}

// One VkBuffer in capture A must correspond to exactly one VkBuffer in
// capture B across every node (a bijection): intermediates are freshly
// allocated per capture, so identity cannot be compared, but the sharing
// pattern between bindings must be identical.
struct BufferMap {
  std::unordered_map<VkBuffer, VkBuffer> fwd;
  std::unordered_map<VkBuffer, VkBuffer> rev;
  bool pair(VkBuffer a, VkBuffer b) {
    auto f = fwd.emplace(a, b);
    if (!f.second && f.first->second != b) {
      return false;
    }
    auto r = rev.emplace(b, a);
    return r.second || r.first->second == a;
  }
};

inline void note_field(
    ReplayAffinePlan& plan,
    uint32_t node,
    ReplayAffineField::Kind kind,
    uint32_t index,
    int64_t a,
    int64_t b) {
  if (a != b) {
    plan.fields.push_back({node, kind, index, a, b - a});
  }
}

inline std::string node_text(const char* what, size_t node) {
  return std::string(what) + " at node " + std::to_string(node);
}

}  // namespace replay_patch_detail

// Compares two captures of the same tape taken one KV step apart. Returns
// the moving fields, or nullopt (with |why| set) when the captures differ
// in anything but affine word values.
inline std::optional<ReplayAffinePlan> replay_diff(
    const std::vector<CommandEncoder::PendingNode>& a,
    const std::vector<CommandEncoder::PendingNode>& b,
    std::string* why = nullptr) {
  using namespace replay_patch_detail;
  using Kind = ReplayAffineField::Kind;
  if (a.size() != b.size()) {
    set_why(why, "node count differs");
    return std::nullopt;
  }
  ReplayAffinePlan plan;
  BufferMap buffers;
  for (size_t i = 0; i < a.size(); ++i) {
    const Node& x = a[i];
    const Node& y = b[i];
    const uint32_t ni = static_cast<uint32_t>(i);
    if (x.kind != y.kind || x.prim != y.prim) {
      set_why(why, node_text("kind or primitive differs", i));
      return std::nullopt;
    }
    if (x.nr != y.nr || x.nw != y.nw) {
      set_why(why, node_text("hazard set size differs", i));
      return std::nullopt;
    }
    for (uint32_t r = 0; r < x.nr; ++r) {
      if (!buffers.pair(x.rd[r].buffer, y.rd[r].buffer)) {
        set_why(why, node_text("read buffer topology differs", i));
        return std::nullopt;
      }
      note_field(plan, ni, Kind::ReadOffset, r, x.rd[r].offset, y.rd[r].offset);
      note_field(plan, ni, Kind::ReadEnd, r, x.rd[r].end, y.rd[r].end);
    }
    for (uint32_t w = 0; w < x.nw; ++w) {
      if (!buffers.pair(x.wr[w].buffer, y.wr[w].buffer)) {
        set_why(why, node_text("write buffer topology differs", i));
        return std::nullopt;
      }
      note_field(plan, ni, Kind::WriteOffset, w, x.wr[w].offset, y.wr[w].offset);
      note_field(plan, ni, Kind::WriteEnd, w, x.wr[w].end, y.wr[w].end);
    }
    if (x.kind == Node::Kind::Dispatch) {
      if (x.pipeline != y.pipeline) {
        set_why(why, node_text("pipeline differs", i));
        return std::nullopt;
      }
      if (x.binding_count != y.binding_count) {
        set_why(why, node_text("binding count differs", i));
        return std::nullopt;
      }
      for (uint32_t s = 0; s < x.binding_count; ++s) {
        const auto& bx = x.bindings[s];
        const auto& by = y.bindings[s];
        if (!buffers.pair(bx.buffer, by.buffer)) {
          set_why(why, node_text("binding buffer topology differs", i));
          return std::nullopt;
        }
        note_field(plan, ni, Kind::BindingOffset, s, bx.offset, by.offset);
        note_field(plan, ni, Kind::BindingRange, s, bx.range, by.range);
        note_field(
            plan, ni, Kind::BindingTrackedOffset, s, bx.tracked_offset,
            by.tracked_offset);
        note_field(
            plan, ni, Kind::BindingTrackedEnd, s, bx.tracked_end,
            by.tracked_end);
      }
      uint32_t wx[kParamWords];
      uint32_t wy[kParamWords];
      params_words(x.params, wx);
      params_words(y.params, wy);
      for (size_t k = 0; k < kParamWords; ++k) {
        if (wx[k] == wy[k]) {
          continue;
        }
        if (param_word_is_float(k)) {
          set_why(why, node_text("float parameter differs", i));
          return std::nullopt;
        }
        note_field(
            plan, ni, Kind::ParamWord, static_cast<uint32_t>(k), wx[k], wy[k]);
      }
      note_field(plan, ni, Kind::GroupX, 0, x.group_count_x, y.group_count_x);
      note_field(plan, ni, Kind::GroupY, 0, x.group_count_y, y.group_count_y);
      note_field(plan, ni, Kind::GroupZ, 0, x.group_count_z, y.group_count_z);
    } else {
      if (!buffers.pair(x.src, y.src) || !buffers.pair(x.dst, y.dst)) {
        set_why(why, node_text("copy buffer topology differs", i));
        return std::nullopt;
      }
      if (x.value != y.value || x.update_data != y.update_data) {
        set_why(why, node_text("copy payload differs", i));
        return std::nullopt;
      }
      note_field(plan, ni, Kind::CopySize, 0, x.size, y.size);
      note_field(plan, ni, Kind::CopySrcOffset, 0, x.src_offset, y.src_offset);
      note_field(plan, ni, Kind::CopyDstOffset, 0, x.dst_offset, y.dst_offset);
      note_field(
          plan, ni, Kind::CopyWriteOffset, 0, x.write_offset, y.write_offset);
    }
  }
  return plan;
}

// Writes base + slope * delta into |nodes| (a copy of the first capture's
// nodes). Returns false, leaving |nodes| partly written, when a field
// indexes past the node list or lands outside its unsigned range; the
// caller then discards the copy and runs eager.
inline bool replay_apply(
    std::vector<CommandEncoder::PendingNode>& nodes,
    const ReplayAffinePlan& plan,
    int64_t delta) {
  using namespace replay_patch_detail;
  using Kind = ReplayAffineField::Kind;
  constexpr int64_t kMax32 = std::numeric_limits<uint32_t>::max();
  for (const auto& f : plan.fields) {
    if (f.node >= nodes.size()) {
      return false;
    }
    // Overflow-safe: slope and delta are both small in practice, but a
    // corrupt plan must not wrap into a plausible value.
    int64_t v = 0;
    if (__builtin_mul_overflow(f.slope, delta, &v) ||
        __builtin_add_overflow(f.base, v, &v) || v < 0) {
      return false;
    }
    Node& n = nodes[f.node];
    switch (f.kind) {
      case Kind::ParamWord: {
        if (v > kMax32 || f.index >= kParamWords) {
          return false;
        }
        uint32_t w[kParamWords];
        params_words(n.params, w);
        w[f.index] = static_cast<uint32_t>(v);
        std::memcpy(&n.params, w, sizeof(ComputeParams));
        break;
      }
      case Kind::GroupX:
      case Kind::GroupY:
      case Kind::GroupZ: {
        if (v < 1 || v > kMax32) {
          return false;
        }
        (f.kind == Kind::GroupX   ? n.group_count_x
             : f.kind == Kind::GroupY ? n.group_count_y
                                      : n.group_count_z) =
            static_cast<uint32_t>(v);
        break;
      }
      case Kind::BindingOffset:
      case Kind::BindingRange:
      case Kind::BindingTrackedOffset:
      case Kind::BindingTrackedEnd: {
        if (f.index >= n.binding_count) {
          return false;
        }
        auto& b = n.bindings[f.index];
        (f.kind == Kind::BindingOffset          ? b.offset
             : f.kind == Kind::BindingRange     ? b.range
             : f.kind == Kind::BindingTrackedOffset ? b.tracked_offset
                                                    : b.tracked_end) =
            static_cast<VkDeviceSize>(v);
        break;
      }
      case Kind::ReadOffset:
      case Kind::ReadEnd: {
        if (f.index >= n.nr) {
          return false;
        }
        (f.kind == Kind::ReadOffset ? n.rd[f.index].offset
                                    : n.rd[f.index].end) =
            static_cast<VkDeviceSize>(v);
        break;
      }
      case Kind::WriteOffset:
      case Kind::WriteEnd: {
        if (f.index >= n.nw) {
          return false;
        }
        (f.kind == Kind::WriteOffset ? n.wr[f.index].offset
                                     : n.wr[f.index].end) =
            static_cast<VkDeviceSize>(v);
        break;
      }
      case Kind::CopySize:
        n.size = static_cast<VkDeviceSize>(v);
        break;
      case Kind::CopySrcOffset:
        n.src_offset = static_cast<VkDeviceSize>(v);
        break;
      case Kind::CopyDstOffset:
        n.dst_offset = static_cast<VkDeviceSize>(v);
        break;
      case Kind::CopyWriteOffset:
        n.write_offset = static_cast<VkDeviceSize>(v);
        break;
    }
  }
  return true;
}

// True when |plan| applied to |first| at |delta| reproduces |third|, a
// capture taken |delta| KV steps after |first|: the affine model holds at
// a point it was not derived from. Rebuilds the plan from the patched
// copy and the third capture and requires it to be empty.
inline bool replay_verify(
    const std::vector<CommandEncoder::PendingNode>& first,
    const ReplayAffinePlan& plan,
    int64_t delta,
    const std::vector<CommandEncoder::PendingNode>& third,
    std::string* why = nullptr) {
  std::vector<CommandEncoder::PendingNode> predicted = first;
  if (!replay_apply(predicted, plan, delta)) {
    replay_patch_detail::set_why(why, "prediction left the unsigned range");
    return false;
  }
  auto residual = replay_diff(predicted, third, why);
  if (!residual) {
    return false;
  }
  if (!residual->fields.empty()) {
    replay_patch_detail::set_why(
        why,
        "field not affine: node " + std::to_string(residual->fields[0].node) +
            " kind " +
            std::to_string(static_cast<int>(residual->fields[0].kind)));
    return false;
  }
  return true;
}

}  // namespace mlx::core::omarchy
