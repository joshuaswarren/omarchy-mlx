// Runs one 4-bit build of qmm_coopmat.comp, or one f16 build of the 16x16x16
// prefill shaders of the M5 and RDNA4, on the CPU for test_qmm_coopmat_lanes.py.
//
// The test turns the shader into tile.inc (buffer blocks and per-lane globals
// renamed, nothing else) and compiles this file once per set of build flags.
// Every lane of a workgroup is a fiber. It waits at barrier() for the workgroup,
// and at subgroupBarrier() and each matrix multiply for its subgroup.
//
// It checks values and addresses, and stops at the first fault (exit code):
//   3  an index past the end of a buffer or a shared array
//   4  lanes that reach different sync points
//   5  two lanes on one shared word, one writing, with no barrier between them
//   6  a shared word read before this workgroup wrote it
//   7  an output word written twice, never, or outside the result
//   8  an output value that is not the dot product, worked out here from the inputs
// It says nothing about speed. A lane holds two neighbours of one row, the
// layout A_AHEAD expects, unless the run asks for two neighbours of one column.
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <vector>

using uint = uint32_t;
#ifdef USE_FP16 // the 16x16x16 shaders
constexpr uint LANES = 256;
#else
constexpr uint LANES = 2 * TILE_ROWS;
#endif
constexpr uint SUBGROUP = 32, NOBODY = ~0u;
enum Gate { OPEN, SUBGROUP_GATE, WORKGROUP_GATE };

struct Lane {
  uint g_lid, g_sub_rb, g_wcol, g_wpart, g_k_chunks, g_words_per_row, g_groups_per_row;
  float a[8], b[8];
  Gate waits_at;
  uint group_barriers, barriers; // passed so far: barrier() alone, and with subgroupBarrier()
  ucontext_t context;
  std::vector<char> stack;
  bool done;
};
static Lane lanes[LANES];
// Runs on a lane's own stack, so it must not destroy the lanes.
[[noreturn]] static void stop(int code) {
  std::fflush(stdout);
  std::_Exit(code);
}
static uint current;
static ucontext_t scheduler;
static void sync(Gate gate) {
  lanes[current].waits_at = gate;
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
  sync(group ? WORKGROUP_GATE : SUBGROUP_GATE);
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
using std::fma;
using std::isnan;
static uint min(uint a, uint b) {
  return a < b ? a : b;
}

// IEEE half, rounded to nearest even.
struct float16_t {
  uint16_t bits;
  float16_t() = default;
  explicit float16_t(float v) {
    if (!(std::fabs(v) < 65520.0f)) {
      bits = (std::signbit(v) ? 0x8000 : 0) | (std::isnan(v) ? 0x7e00 : 0x7c00);
      return;
    }
    int e;
    std::frexp(v, &e);
    e = std::max(e, -13);
    bits = (std::signbit(v) ? 0x8000 : 0) + ((e + 13) << 10) + std::lrint(std::ldexp(std::fabs(v), 11 - e));
  }
  operator float() const {
    const int e = bits >> 10 & 31, m = bits & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024.0f + m, e - 25) : std::ldexp(float(m), -24);
    return bits >> 15 ? -v : v;
  }
};
struct f16vec4 {
  float16_t x, y, z, w;
};
struct uvec2 {
  uint x, y;
};
struct uvec4 {
  uint x, y, z, w;
};
struct u16vec2 {
  uint16_t x, y;
  u16vec2(uint16_t x, uint16_t y) : x(x), y(y) {}
};
static uint packUint2x16(u16vec2 v) {
  return v.x | uint(v.y) << 16;
}
static uint16_t float16BitsToUint16(float16_t v) {
  return v.bits;
}
static uint bitfieldExtract(uint v, int offset, int bits) {
  return v >> offset & ((1u << bits) - 1u);
}
static int findLSB(uint v) {
  return __builtin_ctz(v);
}

static void check_range(const char* name, size_t i, size_t size) {
  if (i >= size) {
    std::printf("out of range: %s[%zu], size %zu\n", name, i, size);
    stop(3);
  }
}
template <typename T>
struct Checked {
  using Value = T;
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
        std::printf("out[%zu] is written twice, or lies before the result\n", i);
        stop(7);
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
      stop(5);
    }
  }
  void read(size_t i) {
    Word& word = words[i];
    const Access now = access_now();
    if (word.write.lane == NOBODY) {
      std::printf("%s[%zu] is read before it is written\n", name, i);
      stop(6);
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
  using Value = T;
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
enum { gl_CooperativeMatrixLayoutRowMajor, gl_CooperativeMatrixLayoutColumnMajor };
template <typename T, int Scope, uint Rows, uint Cols, int Use>
struct coopmat {
  static_assert(Rows == Cols);
  static constexpr uint MAT = Rows, CELLS = Rows * Cols / SUBGROUP;
  T cell[CELLS];
  coopmat() = default;
  explicit coopmat(T v) {
    std::fill_n(cell, CELLS, v);
  }
  T& operator[](uint i) {
    return cell[i];
  }
  int length() const {
    return CELLS;
  }
};
// Which cell a lane's i-th value is, and (its own inverse) which value a cell is.
static bool column_pairs = false;
static uint placed(uint c) {
  return column_pairs ? c % 8 * 8 + c / 8 : c;
}
template <typename M, typename P>
void coopMatLoad(M& m, P& from, uint offset, uint stride, int layout) {
  for (uint i = 0; i < M::CELLS; ++i) {
    const uint c = placed(M::CELLS * gl_SubgroupInvocationID + i);
    uint row = c / M::MAT, col = c % M::MAT;
    if (layout == gl_CooperativeMatrixLayoutColumnMajor) {
      std::swap(row, col);
    }
    if constexpr (sizeof(m.cell[i]) < sizeof(typename P::Value)) { // two f16 in a word
      m.cell[i].bits = uint16_t(uint(from[offset + row * stride + col / 2]) >> 16 * (col % 2));
    } else {
      m.cell[i] = from[offset + row * stride + col];
    }
  }
}
template <typename M, typename P>
void coopMatStore(const M& m, P& to, uint offset, uint stride, int) {
  for (uint i = 0; i < M::CELLS; ++i) {
    const uint c = placed(M::CELLS * gl_SubgroupInvocationID + i);
    to[offset + c / M::MAT * stride + c % M::MAT] = m.cell[i];
  }
}
template <typename A, typename B, typename C>
C coopMatMulAdd(const A& a, const B& b, C acc) {
  constexpr uint MAT = C::MAT, CELLS = C::CELLS;
  Lane* group = &lanes[gl_SubgroupID * SUBGROUP];
  std::copy_n(a.cell, CELLS, lanes[current].a);
  std::copy_n(b.cell, CELLS, lanes[current].b);
  sync(SUBGROUP_GATE);
  for (uint i = 0; i < CELLS; ++i) {
    const uint c = placed(CELLS * gl_SubgroupInvocationID + i);
    for (uint k = 0; k < MAT; ++k) {
      const uint ak = placed(c / MAT * MAT + k), kb = placed(k * MAT + c % MAT);
      acc.cell[i] = fma(group[ak / CELLS].a[ak % CELLS], group[kb / CELLS].b[kb % CELLS], acc.cell[i]);
    }
  }
  sync(SUBGROUP_GATE);
  return acc;
}

#define main shader_main
#include "tile.inc"
#undef main

static void run_lane() {
  shader_main();
  lanes[current].done = true;
}

#ifdef USE_FP16
#ifndef QMM_BITS
#define QMM_BITS 4
#endif
using Element = float16_t;
constexpr uint BITS = QMM_BITS;
static float dequantized(uint q, float scale, float bias) {
  return float16_t(fma(float(q), scale, bias));
}
#else
struct Element { // bf16
  uint16_t bits;
  explicit Element(float v) : bits(floatBitsToUint(v) >> 16) {}
  operator float() const {
    return uintBitsToFloat(uint(bits) << 16);
  }
};
constexpr uint BITS = 4;
static float dequantized(uint q, float scale, float bias) {
  return scale * float(q) + bias;
}
#endif

// What the host binds (QuantizedMatmul::eval_gpu). Every array starts some way into its buffer, after noise
// or NaN. A batch has its own weights: with shared ones the host sends one tall matrix (qmm_pack_batch_rows).
#ifdef FUSED_SWIGLU // whole buffers only (dispatch_sg8_swiglu)
constexpr uint X_ROW = 0, W_AT = 0, SCALE_AT = 0, BIAS_AT = 0, OUT_AT = 0;
#else
constexpr uint X_ROW = 3, W_AT = 4, SCALE_AT = 3, BIAS_AT = 5, OUT_AT = 7;
#endif
struct Weights {
  std::vector<uint> words;
  std::vector<Element> scales, biases;
};
template <typename T, typename V>
static void bind_values(Buffer<T>& to, const char* name, const std::vector<V>& data) {
  to.values = {std::vector<T>(data.size() * sizeof(V) / sizeof(T)), name};
  if (!data.empty()) { // K = 0 has no activation
    std::memcpy(static_cast<void*>(to.values.data.data()), data.data(), to.values.data.size() * sizeof(T));
  }
}

// usage: lanes M N K BATCH GROUP_SIZE MAX_GROUPS SKIPPED_LINE COLUMN_PAIRS
// MAX_GROUPS caps each axis of the dispatch, as kMaxComputeGroupCountX does on the host.
// Output words on stdout; "line:calls" of every barrier that lane 0 passed on stderr.
int main(int argc, char** argv) {
  if (argc != 9) {
    return 2;
  }
  uint arg[9];
  std::transform(argv + 1, argv + argc, arg + 1, [](const char* v) { return uint(std::atoi(v)); });
  const uint m = arg[1], n = arg[2], k = arg[3], batch = arg[4], group_size = arg[5], max_groups = arg[6];
  skipped_line = arg[7];
  column_pairs = arg[8] != 0;
  const uint row_words = k * BITS / 32, row_groups = k / group_size;
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto values = [&](size_t before, size_t count) {
    std::vector<Element> v(before, Element(NAN));
    std::generate_n(std::back_inserter(v), count, [&] { return Element(dist(gen)); });
    return v;
  };
  auto weights = [&](auto& w, auto& scale, auto& bias) {
    Weights v{std::vector<uint>(W_AT + size_t(batch) * n * row_words),
              values(SCALE_AT, size_t(batch) * n * row_groups), values(BIAS_AT, size_t(batch) * n * row_groups)};
    std::generate(v.words.begin(), v.words.end(), gen);
    bind_values(w, "w", v.words);
    bind_values(scale, "scales", v.scales);
    bind_values(bias, "biases", v.biases);
    return v;
  };
  const std::vector<Element> x = values(size_t(X_ROW) * k, size_t(batch) * m * k);
#ifdef USE_FP16
  bind_values(input_x, "x", x);
#else
  bind_values(input_x, "x", std::vector<float>(x.begin(), x.end()));
#endif
  const Weights gate = weights(input_w, scales, biases);
#ifdef FUSED_SWIGLU
  const Weights up = weights(input_up, up_scales, up_biases);
#endif
  const size_t out_size = size_t(batch) * m * n;
  auto& out = output_data.values;
  out.data.resize(OUT_AT + out_size);
  out.written.assign(OUT_AT, true);
  out.written.resize(OUT_AT + out_size);
  params = {};
  params.reduce_size = group_size;
  params.rhs_offset = W_AT;
  params.aux_offset = SCALE_AT;
  params.aux_size = BIAS_AT;
  params.output_offset = OUT_AT;
  params.matrix_m = m;
  params.matrix_n = n;
  params.matrix_k = k;
  params.shape[0] = batch;
  params.shape[1] = batch > 1 ? n * row_words : 0;
  params.shape[2] = batch > 1 ? n * row_groups : 0;
#ifdef USE_FP16
  params.lhs_offset = X_ROW * k;
  gl_NumWorkGroups = {(n + TN - 1) / TN, (m + TM - 1) / TM, batch};
#else
  params.lhs_offset = 2 * X_ROW * k; // in 2-byte units, though x is f32
  const uint gm = RASTER_GM, rows = (m + TILE_ROWS - 1) / TILE_ROWS;
  gl_NumWorkGroups = {n / 32 * gm * ((rows + gm - 1) / gm), 1, 1};
#endif
  gl_NumWorkGroups = {
      min(gl_NumWorkGroups.x, max_groups), min(gl_NumWorkGroups.y, max_groups), min(gl_NumWorkGroups.z, max_groups)};

  const uint group_count = gl_NumWorkGroups.x * gl_NumWorkGroups.y * gl_NumWorkGroups.z;
  for (uint g = 0; g < group_count; ++g) {
    gl_WorkGroupID = {g % gl_NumWorkGroups.x, g / gl_NumWorkGroups.x % gl_NumWorkGroups.y,
                      g / gl_NumWorkGroups.x / gl_NumWorkGroups.y};
    for (SharedWords* array : SharedWords::all) {
      array->words.assign(array->words.size(), {});
    }
    for (auto& lane : lanes) {
      lane.done = false;
      lane.waits_at = OPEN;
      lane.group_barriers = lane.barriers = 0;
      lane.stack.resize(64 << 10);
      getcontext(&lane.context);
      lane.context.uc_stack.ss_sp = lane.stack.data();
      lane.context.uc_stack.ss_size = lane.stack.size();
      lane.context.uc_link = &scheduler;
      makecontext(&lane.context, run_lane, 0);
    }
    auto all_wait = [](Lane* from, uint count, Gate gate) {
      return std::all_of(from, from + count, [&](const Lane& lane) { return !lane.done && lane.waits_at == gate; });
    };
    auto open = [](Lane* from, uint count) {
      std::for_each(from, from + count, [](Lane& lane) { lane.waits_at = OPEN; });
    };
    while (!std::all_of(lanes, lanes + LANES, [](const Lane& lane) { return lane.done; })) {
      for (current = 0; current < LANES; ++current) {
        if (!lanes[current].done && lanes[current].waits_at == OPEN) {
          swapcontext(&scheduler, &lanes[current].context);
        }
      }
      bool opened = false;
      for (Lane* group = lanes; group < lanes + LANES; group += SUBGROUP) {
        if (all_wait(group, SUBGROUP, SUBGROUP_GATE)) {
          open(group, SUBGROUP);
          opened = true;
        }
      }
      if (all_wait(lanes, LANES, WORKGROUP_GATE)) {
        open(lanes, LANES);
      } else if (!opened && !std::all_of(lanes, lanes + LANES, [](const Lane& lane) { return lane.done; })) {
        std::printf("lanes reached different sync points\n");
        return 4;
      }
    }
  }

  auto dot = [&](const Weights& w, uint b, uint row, uint col) {
    const Element* xs = &x[(X_ROW + size_t(b) * m + row) * k];
    const size_t w_row = size_t(b) * n + col;
    float acc = 0;
    for (uint i = 0; i < k; ++i) {
      const uint* word = &w.words[W_AT + w_row * row_words + i * BITS / 32];
      const uint shift = i * BITS % 32;
      const uint q = (word[0] >> shift | (shift + BITS > 32 ? word[1] << (32 - shift) : 0)) & ((1u << BITS) - 1);
      const size_t group = w_row * row_groups + i / group_size;
      acc = fma(float(xs[i]), dequantized(q, w.scales[SCALE_AT + group], w.biases[BIAS_AT + group]), acc);
    }
    return acc;
  };
  for (size_t i = 0; i < out_size; ++i) {
    const uint b = i / n / m, row = i / n % m, col = i % n;
    if (!out.written[OUT_AT + i]) {
      std::printf("out[%zu] is never written\n", OUT_AT + i);
      return 7;
    }
    float want = k == 0 ? 0 : dot(gate, b, row, col);
#ifdef FUSED_SWIGLU
    const float v = swiglu_round(want);
    want = swiglu_round(v * swiglu_round(1.0f / (1.0f + exp(-v)))) * swiglu_round(dot(up, b, row, col));
#endif
    const auto stored = OUT_STORE(want);
    // Any other layout than the one above is meant to give NaN.
    if (!column_pairs && std::memcmp(&stored, &out.data[OUT_AT + i], 2) != 0) {
      std::printf("batch %u, row %u, column %u is not the dot product\n", b, row, col);
      return 8;
    }
  }
  for (const auto& [line, calls] : barrier_calls) {
    std::fprintf(stderr, "%d:%u ", line, calls);
  }
  std::fwrite(&out.data[OUT_AT], 2, out_size, stdout);
  return 0;
}
