// SPDX-License-Identifier: MIT
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace {

struct Shape { unsigned batch, heads, dim; };
enum class Type { F16, BF16, F32 };

const char* name(Type type) {
  switch (type) {
    case Type::F16: return "float16";
    case Type::BF16: return "bfloat16";
    case Type::F32: return "float32";
  }
  throw std::invalid_argument("unknown type");
}

id<MTLBuffer> buffer(id<MTLDevice> dev, size_t bytes) {
  auto buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("cannot allocate Metal test buffer");
  return buf;
}

struct Fixture {
  Shape s;
  unsigned stride;
  id<MTLBuffer> x, a, b, offsets;

  Fixture(id<MTLDevice> dev, Shape shape, Type type, unsigned offset_stride)
      : s(shape), stride(offset_stride), x(buffer(dev, bytes(type))),
        a(buffer(dev, bytes(type))), b(buffer(dev, bytes(type))),
        offsets(buffer(dev, size_t(s.batch) * stride * sizeof(int))) {
    auto* positions = static_cast<int*>(offsets.contents);
    for (unsigned j = 0; j < s.batch * stride; ++j) positions[j] = 19999;
    for (unsigned j = 0; j < s.batch; ++j) positions[j * stride] = int(j * 117);
    uint32_t state = 0x5b16;
    for (size_t i = 0; i < size_t(s.batch) * s.heads * s.dim; ++i) {
      state = state * 1664525u + 1013904223u;
      const float v = float(int(state >> 20) - 2048) * 0x1p-11f;
      if (type == Type::F32) {
        static_cast<float*>(x.contents)[i] = v;
      } else {
        uint16_t bits;
        if (type == Type::F16) bits = std::bit_cast<uint16_t>(static_cast<_Float16>(v));
        else {
          const uint32_t raw = std::bit_cast<uint32_t>(v);
          bits = uint16_t((raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16);
        }
        static_cast<uint16_t*>(x.contents)[i] = bits;
      }
    }
  }

  size_t bytes(Type type) const {
    return size_t(s.batch) * s.heads * s.dim * (type == Type::F32 ? 4 : 2);
  }

  void poison_outputs() const {
    std::memset(a.contents, 0x55, a.length);
    std::memset(b.contents, 0x77, b.length);
  }
};

id<MTLLibrary> library(id<MTLDevice> dev, const char* path) {
  NSError* err = nil;
  NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
  auto lib = [dev newLibraryWithURL:url error:&err];
  if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
  return lib;
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                     Type type, bool tiled, bool traditional) {
  NSString* kname = [NSString stringWithFormat:@"%s%s", tiled ? "rope_decode_batch16_" : "rope_", name(type)];
  auto constants = [[MTLFunctionConstantValues alloc] init];
  bool forward = true, transpose = false;
  [constants setConstantValue:&forward type:MTLDataTypeBool atIndex:1];
  [constants setConstantValue:&traditional type:MTLDataTypeBool atIndex:2];
  [constants setConstantValue:&transpose type:MTLDataTypeBool atIndex:3];
  NSError* err = nil;
  auto fn = [lib newFunctionWithName:kname constantValues:constants error:&err];
  if (!fn) throw std::runtime_error(err.localizedDescription.UTF8String);
  auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) throw std::runtime_error(err.localizedDescription.UTF8String);
  return pso;
}

// Match MLX's default power-of-two balancing on the legacy route, with no
// more than 1024 threads. The tiled route uses its real pair-only group.
MTLSize legacy_group(MTLSize grid) {
  const std::array<NSUInteger, 3> limits{grid.width, grid.height, grid.depth};
  std::array<NSUInteger, 3> group{1, 1, 1};
  unsigned threads = 1;
  for (unsigned round = 0; round < 10 && threads < 1024; ++round) {
    const unsigned before = threads;
    for (unsigned axis = 0; axis < group.size() && threads < 1024; ++axis) {
      if (2 * group[axis] <= limits[axis]) {
        group[axis] *= 2;
        threads *= 2;
      }
    }
    if (before == threads) break;
  }
  return MTLSizeMake(group[0], group[1], group[2]);
}

double submit(id<MTLCommandQueue> q, id<MTLComputePipelineState> p, const Fixture& f,
              bool tiled, unsigned repeats = 1, bool in_place = false) {
  @autoreleasepool {
    auto cmd = [q commandBuffer];
    auto enc = [cmd computeCommandEncoder];
    auto out = tiled ? f.b : f.a;
    [enc setComputePipelineState:p];
    [enc setBuffer:(in_place ? out : f.x) offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc setBuffer:f.offsets offset:0 atIndex:2];
    const float scale = 0.75f, log_base = std::log2(10000.0f);
    const int64_t strides[3] = {f.s.dim, f.s.dim, 1}, offset_stride = f.stride;
    const int heads = static_cast<int>(f.s.heads);
    [enc setBytes:&scale length:sizeof(scale) atIndex:3];
    [enc setBytes:strides length:sizeof(strides) atIndex:4];
    [enc setBytes:strides length:sizeof(strides) atIndex:5];
    [enc setBytes:&offset_stride length:sizeof(offset_stride) atIndex:6];
    [enc setBytes:&heads length:sizeof(heads) atIndex:7];
    [enc setBytes:&log_base length:sizeof(log_base) atIndex:10];
    MTLSize grid = tiled ? MTLSizeMake(f.s.dim / 2, (f.s.heads + 15) / 16, f.s.batch)
                         : MTLSizeMake(f.s.dim / 2, 1, f.s.batch * ((f.s.heads + 3) / 4));
    MTLSize group = tiled ? MTLSizeMake(std::min(grid.width, NSUInteger(64)), 1, 1) : legacy_group(grid);
    for (unsigned i = 0; i < repeats; ++i)
      [enc dispatchThreads:grid threadsPerThreadgroup:group];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    if (!(cmd.GPUStartTime > 0 && cmd.GPUEndTime > cmd.GPUStartTime))
      throw std::runtime_error("Metal GPU timestamps unavailable");
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / repeats;
  }
}

void parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> base,
            id<MTLComputePipelineState> tiled, Type type) {
  for (Shape s : {Shape{8, 16, 64}, Shape{9, 17, 96}, Shape{13, 31, 128}, Shape{16, 32, 256}}) {
    const Fixture f(dev, s, type, 2);  // one position per sequence, with holes
    for (bool alias : {false, true}) {
      if (alias) {
        std::memcpy(f.a.contents, f.x.contents, f.x.length);
        std::memcpy(f.b.contents, f.x.contents, f.x.length);
      } else {
        f.poison_outputs();
      }
      submit(q, base, f, false, 1, alias);
      submit(q, tiled, f, true, 1, alias);
      if (std::memcmp(f.a.contents, f.b.contents, f.a.length))
        throw std::runtime_error("batched RoPE bit parity failed");
      // Sequence zero has position zero, while every later sequence has its
      // own nonzero position. Tighten the sequence mapping oracle.
      const size_t row_bytes = f.a.length / s.batch;
      if (std::memcmp(f.b.contents, f.x.contents, row_bytes) ||
          !std::memcmp(static_cast<char*>(f.b.contents) + row_bytes,
                       static_cast<char*>(f.x.contents) + row_bytes, row_bytes))
        throw std::runtime_error("zero-position identity or independent offset failed");
    }
  }
}

double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return (x[(x.size() - 1) / 2] + x[x.size() / 2]) * 0.5;
}

void benchmark(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> base,
               id<MTLComputePipelineState> tiled, Type type) {
  for (Shape s : {Shape{8, 32, 128}, Shape{16, 32, 128}, Shape{32, 64, 128}}) {
    const Fixture f(dev, s, type, 1);
    constexpr unsigned repeats = 24, pairs = 12;
    submit(q, base, f, false, repeats);
    submit(q, tiled, f, true, repeats);
    std::vector<double> ratios;
    for (unsigned i = 0; i < pairs; ++i) {
      double a, b;
      if (i % 2 == 0) {
        a = submit(q, base, f, false, repeats);
        b = submit(q, tiled, f, true, repeats);
      } else {
        b = submit(q, tiled, f, true, repeats);
        a = submit(q, base, f, false, repeats);
      }
      ratios.push_back(a / b);
      std::printf("%s,%u,%u,%u,%u,%.5f,%.5f,%.5f\n", name(type), s.batch, s.heads, s.dim, i + 1, a, b, a / b);
    }
    const unsigned phases = s.batch * (s.dim / 2);
    std::fprintf(stderr, "%s B=%u H=%u D=%u: %.3fx paired median; phase groups %u -> %u\n",
                 name(type), s.batch, s.heads, s.dim, median(ratios),
                 phases * ((s.heads + 3) / 4), phases * ((s.heads + 15) / 16));
  }
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc != 4 || (std::strcmp(argv[3], "--test") && std::strcmp(argv[3], "--benchmark"))) {
      std::fprintf(stderr, "usage: %s base.metallib head.metallib --test|--benchmark\n", argv[0]);
      return 2;
    }
    try {
      auto dev = MTLCreateSystemDefaultDevice();
      if (!dev) dev = MTLCopyAllDevices().firstObject;
      if (!dev) throw std::runtime_error("no Metal GPU");
      auto q = [dev newCommandQueue];
      if (!q) throw std::runtime_error("cannot create Metal queue");
      auto base = library(dev, argv[1]);
      auto head = library(dev, argv[2]);
      const bool bench = !std::strcmp(argv[3], "--benchmark");
      std::fprintf(stderr, "Metal device: %s; thermal start: %ld\n", dev.name.UTF8String,
                   static_cast<long>(NSProcessInfo.processInfo.thermalState));
      if (bench) std::puts("dtype,batch,heads,dim,pair,base_gpu_us,head_gpu_us,speedup");
      for (auto type : {Type::F16, Type::BF16, Type::F32}) {
        for (bool traditional : {false, true}) {
          auto a = pipeline(dev, base, type, false, traditional);
          auto b = pipeline(dev, head, type, true, traditional);
          parity(dev, q, a, b, type);
          if (bench && !traditional && type != Type::F32) benchmark(dev, q, a, b, type);
        }
      }
      std::fprintf(stderr, "48 bit-exact cases; thermal end: %ld\n",
                   static_cast<long>(NSProcessInfo.processInfo.thermalState));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
  }
}
