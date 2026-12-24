// Runs one build of qmm_coopmat.comp on the CPU, for test_qmm_coopmat_lanes.py.
//
// The test turns the shader into tile.inc (buffer blocks and per-lane globals
// renamed, nothing else) and compiles this file once per set of build flags.
// Every lane of a workgroup is a fiber. barrier(), subgroupBarrier() and each
// matrix multiply switch to the next lane, so all lanes reach a sync point
// before any passes it. Buffer reads are bounds-checked.
//
// It checks values and addresses. It says nothing about speed, and it models
// the lane layout A_AHEAD expects: a lane holds two neighbours of one row.
#include <ucontext.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using uint = uint32_t;
constexpr uint LANES = 256, SUBGROUP = 32;

struct Lane {
  uint g_lid, g_sub_rb, g_wcol, g_wpart, g_k_chunks, g_words_per_row, g_groups_per_row;
  float a[2], b[2];
  ucontext_t context;
  std::vector<char> stack;
  bool done;
};
static Lane lanes[LANES];
static uint current;
static ucontext_t scheduler;
static void sync() {
  swapcontext(&lanes[current].context, &scheduler);
}

struct uvec3 {
  uint x, y, z;
};
struct vec2 {
  float x, y;
  vec2(float x, float y) : x(x), y(y) {}
};
static uvec3 gl_WorkGroupID, gl_NumWorkGroups;
constexpr uvec3 gl_WorkGroupSize{LANES, 1, 1};
#define gl_LocalInvocationID (uvec3{current, 0, 0})
#define gl_SubgroupID (current / SUBGROUP)
#define gl_SubgroupInvocationID (current % SUBGROUP)
static void barrier() {
  sync();
}
static void subgroupBarrier() {
  sync();
}
static void subgroupMemoryBarrierShared() {}
static uint floatBitsToUint(float v) {
  uint u;
  std::memcpy(&u, &v, 4);
  return u;
}
static float uintBitsToFloat(uint v) {
  float f;
  std::memcpy(&f, &v, 4);
  return f;
}
using std::isnan;
static uint min(uint a, uint b) {
  return a < b ? a : b;
}

template <typename T>
struct Checked {
  std::vector<T> data;
  const char* name = "";
  T& operator[](size_t i) {
    if (i >= data.size()) {
      std::printf("out of range: %s[%zu], size %zu\n", name, i, data.size());
      std::exit(3);
    }
    return data[i];
  }
};
template <typename T>
struct Buffer {
  Checked<T> values;
};

enum { gl_ScopeSubgroup, gl_MatrixUseA, gl_MatrixUseB, gl_MatrixUseAccumulator };
constexpr int gl_CooperativeMatrixLayoutRowMajor = 0;
template <typename T, int Scope, uint Rows, uint Cols, int Use>
struct coopmat {
  static_assert(Rows == 8 && Cols == 8);
  T cell[2];
  coopmat() = default;
  explicit coopmat(T v) : cell{v, v} {}
  T& operator[](uint i) {
    return cell[i];
  }
  int length() const {
    return 2;
  }
};
template <typename M, typename P>
void coopMatLoad(M& m, P& from, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint c = 2 * gl_SubgroupInvocationID + i;
    m.cell[i] = from[offset + c / 8 * stride + c % 8];
  }
}
template <typename M, typename P>
void coopMatStore(const M& m, P& to, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint c = 2 * gl_SubgroupInvocationID + i;
    to[offset + c / 8 * stride + c % 8] = m.cell[i];
  }
}
template <typename A, typename B, typename C>
C coopMatMulAdd(const A& a, const B& b, C acc) {
  Lane* group = &lanes[gl_SubgroupID * SUBGROUP];
  std::memcpy(lanes[current].a, a.cell, sizeof a.cell);
  std::memcpy(lanes[current].b, b.cell, sizeof b.cell);
  sync();
  for (uint i = 0; i < 2; ++i) {
    const uint c = 2 * gl_SubgroupInvocationID + i;
    for (uint k = 0; k < 8; ++k) {
      const uint ak = c / 8 * 8 + k, kb = k * 8 + c % 8;
      acc.cell[i] = std::fma(group[ak / 2].a[ak % 2], group[kb / 2].b[kb % 2], acc.cell[i]);
    }
  }
  sync();
  return acc;
}

#define shared static
#define main shader_main
#include "tile.inc"
#undef main

static void run_lane() {
  shader_main();
  lanes[current].done = true;
}

// usage: lanes M N K BATCH -> output words on stdout
int main(int argc, char** argv) {
  if (argc != 5) {
    return 2;
  }
  const uint m = std::atoi(argv[1]), n = std::atoi(argv[2]), k = std::atoi(argv[3]), batch = std::atoi(argv[4]);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto bf16 = [&] { return uint16_t(floatBitsToUint(dist(gen)) >> 16); };
  // Exactly the sizes the host binds: one element past any of them is an error.
  input_x.values = {std::vector<float>(size_t(batch) * m * k), "x"};
  for (auto& v : input_x.values.data) v = uintBitsToFloat(uint(bf16()) << 16);
  input_w.values = {std::vector<uint>(size_t(n) * k / 8), "w"};
  for (auto& v : input_w.values.data) v = gen();
  scales.values = {std::vector<uint16_t>(size_t(n) * k / 64), "scales"};
  for (auto& v : scales.values.data) v = bf16();
  biases.values = {std::vector<uint16_t>(size_t(n) * k / 64), "biases"};
  for (auto& v : biases.values.data) v = bf16();
  output_data.values = {std::vector<uint16_t>(size_t(batch) * m * n), "out"};
  params = {};
  params.matrix_m = m;
  params.matrix_n = n;
  params.matrix_k = k;
  params.shape[0] = batch;

  const uint gm = RASTER_GM, rows = (m + 127) / 128;
  gl_NumWorkGroups = {n / 32 * gm * ((rows + gm - 1) / gm), 1, 1};
  for (uint g = 0; g < gl_NumWorkGroups.x; ++g) {
    gl_WorkGroupID = {g, 0, 0};
    for (auto& lane : lanes) {
      lane.done = false;
      lane.stack.resize(64 << 10);
      getcontext(&lane.context);
      lane.context.uc_stack.ss_sp = lane.stack.data();
      lane.context.uc_stack.ss_size = lane.stack.size();
      lane.context.uc_link = &scheduler;
      makecontext(&lane.context, run_lane, 0);
    }
    for (bool running = true; running;) {
      uint finished = 0;
      for (current = 0; current < LANES; ++current) {
        if (!lanes[current].done) {
          swapcontext(&scheduler, &lanes[current].context);
        }
        finished += lanes[current].done;
      }
      if (finished != 0 && finished != LANES) {
        std::printf("lanes reached different sync points\n");
        return 4;
      }
      running = finished == 0;
    }
  }
  std::fwrite(output_data.values.data.data(), 2, output_data.values.data.size(), stdout);
  return 0;
}
