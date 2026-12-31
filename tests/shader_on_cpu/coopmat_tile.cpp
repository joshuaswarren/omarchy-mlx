// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Runs one build of qmm_coopmat.comp on the CPU for tests/test_qmm_coopmat_tiles_on_cpu.py and compares
// every output with a scalar matmul written here. shader.inc is the shipped source after its own
// preprocessor flags and as_cxx().
//
// A cooperative matrix is modelled as 32 lanes that own two neighbouring cells of a row each. A lane
// reads the cells that its own cells need and stores only its own cells, so a missing barrier shows. The
// products of one 8x8 multiply are added in ascending k with fma, and so are those of the reference. A
// driver may choose otherwise; this checks which numbers are used and where they go.
//
// The A_AHEAD builds fill a matrix cell by cell, so there each lane holds only its own two cells and the
// lanes exchange them in the multiply: that is the model in coopmat_on_cpu.h.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

#include "glsl_on_cpu.h"

#ifdef A_AHEAD
#include "coopmat_on_cpu.h"
#else
struct vec2 {
  float x, y;
};
using std::min;

enum { gl_ScopeSubgroup, gl_MatrixUseA, gl_MatrixUseB, gl_MatrixUseAccumulator };
constexpr int gl_CooperativeMatrixLayoutRowMajor = 0;

template <typename T, int Scope, uint Rows, uint Cols, int Use>
struct coopmat {
  static_assert(Rows == 8 && Cols == 8);
  T cell[Rows][Cols];
  coopmat() = default;
  explicit coopmat(T value) {
    for (auto& row : cell) {
      for (T& c : row) {
        c = value;
      }
    }
  }
};
inline uint lane_row() {
  return gl_SubgroupInvocationID / 4;
}
inline uint lane_col() {
  return gl_SubgroupInvocationID % 4 * 2;
}

template <typename T, int Use, typename Memory>
void coopMatLoad(
    coopmat<T, gl_ScopeSubgroup, 8, 8, Use>& to, Memory& from, uint offset, uint stride, int) {
  static_assert(Use == gl_MatrixUseA || Use == gl_MatrixUseB);
  for (uint i = 0; i < 8; ++i) {
    if (Use == gl_MatrixUseA) {
      to.cell[lane_row()][i] = from[offset + lane_row() * stride + i];
    } else {
      to.cell[i][lane_col()] = from[offset + i * stride + lane_col()];
      to.cell[i][lane_col() + 1] = from[offset + i * stride + lane_col() + 1];
    }
  }
}
template <typename T, int Use, typename Memory>
void coopMatStore(
    const coopmat<T, gl_ScopeSubgroup, 8, 8, Use>& from, Memory& to, uint offset, uint stride, int) {
  for (uint c = lane_col(); c < lane_col() + 2; ++c) {
    to[offset + lane_row() * stride + c] = from.cell[lane_row()][c];
  }
}
template <typename A, typename B, typename C>
C coopMatMulAdd(const A& a, const B& b, C sum) {
  for (uint c = lane_col(); c < lane_col() + 2; ++c) {
    for (uint k = 0; k < 8; ++k) {
      sum.cell[lane_row()][c] = std::fma(a.cell[lane_row()][k], b.cell[k][c], sum.cell[lane_row()][c]);
    }
  }
  return sum;
}
#endif

namespace tile {
#include "shader.inc"
} // namespace tile

namespace {

// Every number is a function of its place, so that two places never agree by design.
uint16_t bf16_at(uint tag, uint64_t i) {
  const uint32_t bits = cpu::mix((uint64_t{tag} << 48) ^ i);
  const float value = static_cast<float>(static_cast<int32_t>(bits)) * 0x1p-31f;
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
}
float widen(uint16_t value) {
  return std::bit_cast<float>(uint32_t{value} << 16);
}
uint16_t round_to_bf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t low = bits & 0xffffu, kept = bits >> 16;
  return static_cast<uint16_t>(kept + (low > 0x8000u || (low == 0x8000u && (kept & 1u))));
}

enum Tag : uint { kX = 1, kW, kScale, kBias, kOther };

template <typename Value>
cpu::array make(uint64_t first, uint64_t count, size_t item, Value value) {
  // A page of other numbers on both sides: reading them is a fault, and would also change the result.
  const uint64_t bytes = (first + count) * item + 4096;
  auto memory = std::make_shared<cpu::Memory>();
  memory->words.resize(bytes / 4 + 1);
  memory->writes.resize(memory->words.size() * 2);
  for (size_t i = 0; i < memory->words.size(); ++i) {
    memory->words[i] = cpu::mix((uint64_t{kOther} << 48) ^ i);
  }
  for (uint64_t i = 0; i < count; ++i) {
    const auto v = value(i);
    std::memcpy(reinterpret_cast<char*>(memory->words.data()) + (first + i) * item, &v, item);
  }
  return {memory, count, item, first};
}

} // namespace

// One dispatch for each line: bits, group, batch, own weights, M, N, K of the whole call, first element
// of x, w, scales and biases, first output row of this dispatch, grid x and y, push constant words.
// Prints "ok", or what is wrong.
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream in(line);
    uint64_t bits, group, batch, own, m, n, k, x_first, w_first, s_first, b_first, row0;
    uint grid_x, grid_y;
    in >> bits >> group >> batch >> own >> m >> n >> k >> x_first >> w_first >> s_first >> b_first >> row0 >>
        grid_x >> grid_y;
    std::vector<uint32_t> push;
    for (uint32_t word; in >> word;) {
      push.push_back(word);
    }
    const uint64_t sets = own ? batch : 1, per_word = 32 / bits;
    auto x_at = [&](uint64_t row, uint64_t j) { return widen(bf16_at(kX, row * k + j)); };
    auto word_at = [](uint64_t i) { return cpu::mix((uint64_t{kW} << 48) ^ i); };
#ifdef X_F32
    const cpu::array x = make(x_first, batch * m * k, 4, [](uint64_t i) { return widen(bf16_at(kX, i)); });
#else
    const cpu::array x = make(x_first, batch * m * k, 2, [](uint64_t i) { return bf16_at(kX, i); });
#endif
    const cpu::array w = make(w_first, sets * n * k / per_word, 4, word_at);
    const cpu::array s = make(s_first, sets * n * k / group, 2, [](uint64_t i) { return bf16_at(kScale, i); });
    const cpu::array b = make(b_first, sets * n * k / group, 2, [](uint64_t i) { return bf16_at(kBias, i); });

    decltype(tile::params) p;
    std::memcpy(&p, push.data(), std::min(sizeof(p), push.size() * 4));
    const uint64_t rows = uint64_t{p.shape[0]} * p.matrix_m;
    const cpu::array out = make(p.output_offset, rows * n, 2, [](uint64_t) { return uint16_t{0x7fff}; });

    cpu::faults.clear();
    const cpu::array* arrays[] = {&x, &w, &s, &b, &out};
    tile::shader.dispatch(arrays, push.data(), push.size() * 4, grid_x, {}, grid_y);

    uint64_t wrong = 0, not_once = 0, first_wrong = 0;
    const auto* got = reinterpret_cast<const uint16_t*>(out.memory->words.data()) + p.output_offset;
    std::vector<uint16_t> reference(rows * n);
    for (uint64_t r = 0; r < rows; ++r) {
      const uint64_t row = row0 + r, set = own ? row / m : 0;
      for (uint64_t c = 0; c < n; ++c) {
        const uint64_t weights = (set * n + c) * k;
        float sum = 0.0f;
        for (uint64_t j = 0; j < k; ++j) {
          const uint64_t at = weights + j;
          const uint32_t code = (word_at(at / per_word) >> (at % per_word * bits)) & ((1u << bits) - 1u);
          const float scaled = widen(bf16_at(kScale, at / group)) * static_cast<float>(code);
          sum = std::fma(x_at(row, j), scaled + widen(bf16_at(kBias, at / group)), sum);
        }
        reference[r * n + c] = round_to_bf16(sum);
        if (got[r * n + c] != reference[r * n + c]) {
          first_wrong = wrong == 0 ? r * n + c : first_wrong;
          ++wrong;
        }
        not_once += out.memory->writes[p.output_offset + r * n + c] != 1;
      }
    }
    for (const auto& what : cpu::faults) {
      std::cout << what << "; ";
    }
    if (wrong != 0) {
      std::cout << wrong << " of " << rows * n << " outputs wrong, first row " << first_wrong / n << " column "
                << first_wrong % n << "; ";
    }
    if (not_once != 0) {
      std::cout << not_once << " outputs not written once; ";
    }
    std::cout << (cpu::faults.empty() && wrong == 0 && not_once == 0 ? "ok" : "") << std::endl;
    // Numerics evidence can ask for the exact measured output words without
    // changing the test contract: opt in per process, never by default.
    if (const char* dump = std::getenv("CPU_TILE_DUMP")) {
      std::ofstream out_file(dump, std::ios::binary | std::ios::trunc);
      out_file.write(reinterpret_cast<const char*>(got), rows * n * sizeof(uint16_t));
    }
    if (const char* dump = std::getenv("CPU_TILE_REFERENCE_DUMP")) {
      std::ofstream out_file(dump, std::ios::binary | std::ios::trunc);
      out_file.write(reinterpret_cast<const char*>(reference.data()), reference.size() * sizeof(uint16_t));
    }
  }
}
