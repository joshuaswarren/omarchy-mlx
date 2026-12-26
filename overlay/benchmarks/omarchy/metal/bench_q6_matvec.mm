// SPDX-License-Identifier: MIT
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace {

struct Shape { int k, n, batch; };
enum class Type { fp16, bf16 };

const char* label(Type t) { return t == Type::fp16 ? "fp16" : "bf16"; }

uint16_t encode(float x, Type t) {
  if (t == Type::fp16) return std::bit_cast<uint16_t>(static_cast<_Float16>(x));
  const auto bits = std::bit_cast<uint32_t>(x);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
float decode(uint16_t x, Type t) {
  if (t == Type::fp16) return float(std::bit_cast<_Float16>(x));
  return std::bit_cast<float>(uint32_t(x) << 16);
}

id<MTLBuffer> alloc(id<MTLDevice> device, size_t bytes) {
  auto buffer = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buffer) throw std::runtime_error("unable to allocate Metal buffer");
  return buffer;
}

struct Fixture {
  Shape shape;
  id<MTLBuffer> w, scales, biases, x, y;

  Fixture(id<MTLDevice> dev, Shape s, Type t) : shape(s),
      w(alloc(dev, size_t(s.n) * s.k * 3 / 4)),
      scales(alloc(dev, size_t(s.n) * (s.k / 64) * 2)),
      biases(alloc(dev, scales.length)), x(alloc(dev, size_t(s.batch) * s.k * 2)),
      y(alloc(dev, (size_t(s.batch) * s.n + 8) * 2)) {
    uint32_t state = 77;
    auto rng = [&] { return state = state * 1664525u + 1013904223u; };
    auto* wp = static_cast<uint8_t*>(w.contents);
    for (size_t i = 0; i < w.length; ++i) wp[i] = uint8_t(rng() >> 24);
    auto* sp = static_cast<uint16_t*>(scales.contents);
    auto* bp = static_cast<uint16_t*>(biases.contents);
    for (size_t i = 0; i < scales.length / 2; ++i) {
      sp[i] = encode(float(1 + (rng() >> 29)) / 512.0f, t);
      bp[i] = encode(float(int(rng() >> 27) - 16) / 128.0f, t);
    }
    auto* xp = static_cast<uint16_t*>(x.contents);
    for (size_t i = 0; i < x.length / 2; ++i)
      xp[i] = encode(float(int(rng() >> 24) - 128) / 128.0f, t);
  }

  void clear_output() const { std::memset(y.contents, 0x5a, y.length); }
  std::vector<uint16_t> output() const {
    const auto* p = static_cast<const uint16_t*>(y.contents);
    if (!std::all_of(p + size_t(shape.batch) * shape.n, p + y.length / 2,
                     [](auto word) { return word == 0x5a5a; }))
      throw std::runtime_error("write past the output row range");
    return {p, p + size_t(shape.batch) * shape.n};
  }

  std::vector<uint16_t> one_hot(Type type, const std::vector<unsigned>& indices) const {
    auto* xp = static_cast<uint16_t*>(x.contents);
    std::fill_n(xp, x.length / 2, uint16_t(0));
    const auto* wp = static_cast<const uint8_t*>(w.contents);
    const auto* sp = static_cast<const uint16_t*>(scales.contents);
    const auto* bp = static_cast<const uint16_t*>(biases.contents);
    std::vector<uint16_t> expected;
    for (unsigned b = 0; b < indices.size(); ++b) {
      const unsigned j = indices[b];
      xp[size_t(b) * shape.k + j] = encode(1, type);
      const auto bit = j * 6;
      for (int row = 0; row < shape.n; ++row) {
        const auto* packed = wp + size_t(row) * shape.k * 3 / 4;
        const auto shift = bit % 8;
        unsigned q = packed[bit / 8] >> shift;
        if (shift + 6 > 8) q |= unsigned(packed[bit / 8 + 1]) << (8 - shift);
        const auto group = size_t(row) * (shape.k / 64) + j / 64;
        expected.push_back(encode(decode(sp[group], type) * float(q & 63) + decode(bp[group], type), type));
      }
    }
    return expected;
  }
};

id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, const char* path, Type type) {
  NSError* err = nil;
  const auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
  auto lib = [dev newLibraryWithURL:url error:&err];
  if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
  const auto fn = [lib newFunctionWithName:type == Type::fp16 ? @"q6_matvec_fp16" : @"q6_matvec_bf16"];
  if (!fn) throw std::runtime_error("missing Q6 matvec in metallib");
  auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) throw std::runtime_error(err.localizedDescription.UTF8String);
  if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 64)
    throw std::runtime_error("affine matvec needs SIMD32 and two subgroups");
  return pso;
}

double run(id<MTLCommandQueue> q, id<MTLComputePipelineState> p, const Fixture& f) {
  @autoreleasepool {
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:f.w offset:0 atIndex:0];
    [enc setBuffer:f.scales offset:0 atIndex:1];
    [enc setBuffer:f.biases offset:0 atIndex:2];
    [enc setBuffer:f.x offset:0 atIndex:3];
    [enc setBuffer:f.y offset:0 atIndex:4];
    [enc setBytes:&f.shape.k length:sizeof(int) atIndex:5];
    [enc setBytes:&f.shape.n length:sizeof(int) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(f.shape.batch, (f.shape.n + 7) / 8, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    if (!(cmd.GPUStartTime > 0 && cmd.GPUEndTime > cmd.GPUStartTime))
      throw std::runtime_error("Metal GPU timestamps unavailable");
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
  }
}

void parity(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> a,
            id<MTLComputePipelineState> b, Type type) {
  const Shape shapes[] = {{256, 3, 1}, {512, 8, 2}, {768, 17, 3}, {4096, 129, 8}};
  for (auto s : shapes) {
    Fixture f(dev, s, type);
    f.clear_output();
    run(q, a, f);
    const auto ref = f.output();
    f.clear_output();
    run(q, b, f);
    if (f.output() != ref) {
      std::fprintf(stderr, "%s K=%d N=%d B=%d: bit parity failed\n", label(type), s.k, s.n, s.batch);
      throw std::runtime_error("base and head differ");
    }
  }
  // Probe both 24-bit packs, the scale/bias boundary and the 256-value tile
  // boundary with independent CPU integer unpacking and one-hot inputs.
  const Fixture f(dev, {768, 19, 8}, type);
  const auto expected = f.one_hot(type, {0, 1, 5, 7, 63, 64, 256, 767});
  for (auto p : {a, b}) {
    f.clear_output();
    run(q, p, f);
    if (f.output() != expected) throw std::runtime_error("independent affine Q6 one-hot parity failed");
  }
  std::fprintf(stderr, "%s: 5 bit-exact parity cases (includes independent Q6 one-hot reference)\n", label(type));
}

double median(std::vector<double> x) {
  std::sort(x.begin(), x.end());
  return (x[(x.size() - 1) / 2] + x[x.size() / 2]) / 2.0;
}

void bench(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> a,
           id<MTLComputePipelineState> b, Type type) {
  const Shape cases[] = {{4096, 4096, 1}, {4096, 8192, 1}, {4096, 4096, 4}};
  constexpr int pairs = 12;
  for (auto s : cases) {
    const Fixture f(dev, s, type);
    for (int warmup = 0; warmup < 3; ++warmup) {
      run(q, a, f);
      run(q, b, f);
    }
    std::vector<double> before, after, ratios;
    for (int i = 0; i < pairs; ++i) {
      if (i % 2 == 0) {
        before.push_back(run(q, a, f));
        after.push_back(run(q, b, f));
      } else {
        after.push_back(run(q, b, f));
        before.push_back(run(q, a, f));
      }
      ratios.push_back(before.back() / after.back());
      std::printf("%s,%d,%d,%d,%d,%.6f,%.6f,%.5f\n", label(type), s.k, s.n, s.batch, i + 1,
                  before.back(), after.back(), ratios.back());
    }
    std::fprintf(stderr, "%s K=%d N=%d B=%d %.5f -> %.5f GPU ms, %.3fx paired median (%d pairs)\n",
                 label(type), s.k, s.n, s.batch, median(before), median(after), median(ratios), pairs);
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
      std::fprintf(stderr, "Metal device: %s; thermal start: %ld\n", dev.name.UTF8String,
                   static_cast<long>(NSProcessInfo.processInfo.thermalState));
      auto q = [dev newCommandQueue];
      if (!q) throw std::runtime_error("cannot create Metal queue");
      const bool benchmark = !std::strcmp(argv[3], "--benchmark");
      if (benchmark) std::puts("dtype,k,n,batch,pair,base_gpu_ms,head_gpu_ms,speedup");
      for (auto type : {Type::fp16, Type::bf16}) {
        auto a = pipeline(dev, argv[1], type);
        auto b = pipeline(dev, argv[2], type);
        parity(dev, q, a, b, type);
        if (benchmark) bench(dev, q, a, b, type);
      }
      std::fprintf(stderr, "thermal end: %ld\n", static_cast<long>(NSProcessInfo.processInfo.thermalState));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s\n", e.what());
      return 1;
    }
  }
}
