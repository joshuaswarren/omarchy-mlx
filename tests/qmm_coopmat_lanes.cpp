// Runs one build of qmm_coopmat.comp on the CPU, for test_qmm_coopmat_lanes.py.
//
// The test turns the shader into tile.inc (buffer blocks and per-lane globals
// renamed, nothing else) and compiles this file once per set of build flags.
// Every lane of a workgroup is a fiber. barrier(), subgroupBarrier() and each
// matrix multiply switch to the next lane, so all lanes reach a sync point
// before any passes it.
//
// It checks values and addresses, and stops at the first fault (exit code):
//   3  an index past the end of a buffer or a shared array
//   4  lanes that reach different sync points
//   5  two lanes on one shared word, one writing, with no barrier between them
//   6  a shared word read before this workgroup wrote it
//   7  an output word written twice, or never
// It says nothing about speed. A lane holds two neighbours of one row, the
// layout A_AHEAD expects, unless the run asks for two neighbours of one column.
#include <ucontext.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using uint = uint32_t;
constexpr uint LANES = 2 * TILE_ROWS, SUBGROUP = 32, NOBODY = ~0u;

struct Lane {
  uint g_lid, g_sub_rb, g_wcol, g_wpart, g_k_chunks, g_words_per_row, g_groups_per_row;
  float a[2], b[2];
  uint group_barriers, barriers; // passed so far: barrier() alone, and with subgroupBarrier()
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
// Each barrier of the shader is known by its line. The one on skipped_line still
// switches lanes, so values stay right, but it no longer orders shared memory.
static int skipped_line = 0;
static std::map<int, uint> barrier_calls; // by lane 0
static void barrier_at(int line, bool group) {
  if (current == 0) {
    ++barrier_calls[line];
  }
  if (line != skipped_line) {
    lanes[current].group_barriers += group;
    ++lanes[current].barriers;
  }
  sync();
}
#define barrier() barrier_at(__LINE__, true)
#define subgroupBarrier() barrier_at(__LINE__, false)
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
using std::exp;
using std::isnan;
static uint min(uint a, uint b) {
  return a < b ? a : b;
}

static void check_range(const char* name, size_t i, size_t size) {
  if (i >= size) {
    std::printf("out of range: %s[%zu], size %zu\n", name, i, size);
    std::exit(3);
  }
}
template <typename T>
struct Checked {
  std::vector<T> data;
  const char* name = "";
  T& operator[](size_t i) {
    check_range(name, i, data.size());
    return data[i];
  }
};
template <typename T>
struct Buffer {
  Checked<T> values;
};
template <typename T>
struct Output {
  struct {
    std::vector<T> data;
    std::vector<bool> written;
    T& operator[](size_t i) {
      check_range("out", i, data.size());
      if (written[i]) {
        std::printf("out[%zu] is written twice\n", i);
        std::exit(7);
      }
      written[i] = true;
      return data[i];
    }
  } values;
};

struct Access {
  uint lane, group_barriers, barriers;
};
static Access access_now() {
  return {current, lanes[current].group_barriers, lanes[current].barriers};
}
// All lanes pass the same barriers, so a different count means one lies between.
static bool ordered(const Access& x, const Access& y) {
  return x.lane == y.lane || x.group_barriers != y.group_barriers ||
      (x.lane / SUBGROUP == y.lane / SUBGROUP && x.barriers != y.barriers);
}
struct SharedWords {
  struct Word {
    Access write{NOBODY, 0, 0};
    std::vector<Access> reads; // since the last barrier()
  };
  const char* name;
  std::vector<Word> words;
  static inline std::vector<SharedWords*> all;
  SharedWords(const char* name, size_t size) : name(name), words(size) {
    all.push_back(this);
  }
  void check(size_t i, const Access& before, const Access& now, const char* what) {
    if (!ordered(before, now)) {
      std::printf("race: %s[%zu], lanes %u and %u, %s\n", name, i, before.lane, now.lane, what);
      std::exit(5);
    }
  }
  void read(size_t i) {
    Word& word = words[i];
    const Access now = access_now();
    if (word.write.lane == NOBODY) {
      std::printf("%s[%zu] is read before it is written\n", name, i);
      std::exit(6);
    }
    check(i, word.write, now, "write then read");
    if (!word.reads.empty() && word.reads.back().group_barriers != now.group_barriers) {
      word.reads.clear();
    }
    word.reads.push_back(now);
  }
  void write(size_t i) {
    Word& word = words[i];
    const Access now = access_now();
    if (word.write.lane != NOBODY) {
      check(i, word.write, now, "write then write");
    }
    for (const Access& read : word.reads) {
      check(i, read, now, "read then write");
    }
    word = {now, {}};
  }
};
template <typename T, size_t N>
struct Shared : SharedWords {
  T data[N];
  struct Ref {
    Shared& array;
    size_t i;
    operator T() const {
      array.read(i);
      return array.data[i];
    }
    void operator=(T value) const {
      array.write(i);
      array.data[i] = value;
    }
  };
  explicit Shared(const char* name) : SharedWords(name, N) {}
  Ref operator[](size_t i) {
    check_range(name, i, N);
    return {*this, i};
  }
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
// Which cell a lane's i-th value is, and (its own inverse) which value a cell is.
static bool column_pairs = false;
static uint placed(uint c) {
  return column_pairs ? c % 8 * 8 + c / 8 : c;
}
template <typename M, typename P>
void coopMatLoad(M& m, P& from, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint c = placed(2 * gl_SubgroupInvocationID + i);
    m.cell[i] = from[offset + c / 8 * stride + c % 8];
  }
}
template <typename M, typename P>
void coopMatStore(const M& m, P& to, uint offset, uint stride, int) {
  for (uint i = 0; i < 2; ++i) {
    const uint c = placed(2 * gl_SubgroupInvocationID + i);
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
    const uint c = placed(2 * gl_SubgroupInvocationID + i);
    for (uint k = 0; k < 8; ++k) {
      const uint ak = placed(c / 8 * 8 + k), kb = placed(k * 8 + c % 8);
      acc.cell[i] = std::fma(group[ak / 2].a[ak % 2], group[kb / 2].b[kb % 2], acc.cell[i]);
    }
  }
  sync();
  return acc;
}

#define main shader_main
#include "tile.inc"
#undef main

static void run_lane() {
  shader_main();
  lanes[current].done = true;
}

// usage: lanes M N K BATCH [SKIPPED_LINE [COLUMN_PAIRS]]
// Output words on stdout; "line:calls" of every barrier that lane 0 passed on stderr.
int main(int argc, char** argv) {
  if (argc < 5) {
    return 2;
  }
  skipped_line = argc > 5 ? std::atoi(argv[5]) : 0;
  column_pairs = argc > 6 && std::atoi(argv[6]) != 0;
  const uint m = std::atoi(argv[1]), n = std::atoi(argv[2]), k = std::atoi(argv[3]), batch = std::atoi(argv[4]);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto bf16 = [&] { return uint16_t(floatBitsToUint(dist(gen)) >> 16); };
  // Exactly the sizes the host binds: one element past any of them is an error.
  input_x.values = {std::vector<float>(size_t(batch) * m * k), "x"};
  for (auto& v : input_x.values.data) v = uintBitsToFloat(uint(bf16()) << 16);
  auto weights = [&](auto& w, auto& scale, auto& bias) {
    w.values = {std::vector<uint>(size_t(n) * k / 8), "w"};
    for (auto& v : w.values.data) v = gen();
    scale.values = {std::vector<uint16_t>(size_t(n) * k / 64), "scales"};
    for (auto& v : scale.values.data) v = bf16();
    bias.values = {std::vector<uint16_t>(size_t(n) * k / 64), "biases"};
    for (auto& v : bias.values.data) v = bf16();
  };
  weights(input_w, scales, biases);
#ifdef FUSED_SWIGLU
  weights(input_up, up_scales, up_biases);
#endif
  output_data.values = {std::vector<uint16_t>(size_t(batch) * m * n), std::vector<bool>(size_t(batch) * m * n)};
  params = {};
  params.matrix_m = m;
  params.matrix_n = n;
  params.matrix_k = k;
  params.shape[0] = batch;

  const uint gm = RASTER_GM, rows = (m + TILE_ROWS - 1) / TILE_ROWS;
  gl_NumWorkGroups = {n / 32 * gm * ((rows + gm - 1) / gm), 1, 1};
  for (uint g = 0; g < gl_NumWorkGroups.x; ++g) {
    gl_WorkGroupID = {g, 0, 0};
    for (SharedWords* array : SharedWords::all) {
      array->words.assign(array->words.size(), {});
    }
    for (auto& lane : lanes) {
      lane.done = false;
      lane.group_barriers = lane.barriers = 0;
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
  for (size_t i = 0; i < output_data.values.written.size(); ++i) {
    if (!output_data.values.written[i]) {
      std::printf("out[%zu] is never written\n", i);
      return 7;
    }
  }
  for (const auto& [line, calls] : barrier_calls) {
    std::fprintf(stderr, "%d:%u ", line, calls);
  }
  std::fwrite(output_data.values.data.data(), 2, output_data.values.data.size(), stdout);
  return 0;
}
