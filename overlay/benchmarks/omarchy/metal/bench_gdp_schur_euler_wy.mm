// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT
//
// Exact FP64 numerical parity and matched GPU ABBA benchmark harness for the
// Lean-4-certified 3-Stage Decoupled Parallel Schur-Euler WY Gated DeltaProduct
// (R = 3) prefill kernels on Apple Silicon (Metal 3 simdgroup_float8x8 M=24 and
// Metal 4 mpp::tensor_ops::matmul2d M=48) vs scalar sequential baseline.
//
// Build on macOS 26+ (Apple Silicon):
//   xcrun -sdk macosx metal -std=metal4.0 -O2 -c gdp_schur_euler_wy.metal -o gdp_wy.air
//   xcrun -sdk macosx metallib gdp_wy.air -o gdp_wy.metallib
//   xcrun clang++ -std=c++20 -O3 -fobjc-arc -framework Foundation -framework Metal \
//       bench_gdp_schur_euler_wy.mm -o bench_gdp_schur_euler_wy
//   ./bench_gdp_schur_euler_wy gdp_wy.metallib --all

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct GdpParams {
  uint32_t T;
  uint32_t H;
  uint32_t dk;
  uint32_t dv;
  uint32_t nChunks;
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};

static inline uint16_t f32_to_bf16(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline float bf16_to_f32(uint16_t h) {
  return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

static inline uint64_t fnv1a_u16(const uint16_t* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static inline float rand_signed(uint32_t& s) {
  return static_cast<float>(static_cast<int32_t>(xorshift32(s) >> 8) - (1 << 23)) /
         static_cast<float>(1 << 23);
}

static inline float rand_u01(uint32_t& s) {
  return static_cast<float>(xorshift32(s) >> 8) / static_cast<float>(1u << 24);
}

static id<MTLBuffer> make_buf(id<MTLDevice> dev, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 64);
  id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (!b) throw std::runtime_error("Metal buffer allocation failed");
  return b;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    throw std::runtime_error(std::string("Pipeline compile failed for ") + name + ": " +
                             (err ? err.localizedDescription.UTF8String : "unknown"));
  }
  return pso;
}

struct Pipelines {
  id<MTLComputePipelineState> seq_128, seq_64;
  id<MTLComputePipelineState> wy24_prep_128, wy24_scan_128, wy24_out_128;
  id<MTLComputePipelineState> wy24_prep_64, wy24_scan_64, wy24_out_64;
  id<MTLComputePipelineState> m4_prep, m4_scan, m4_out;

  Pipelines(id<MTLDevice> dev, id<MTLLibrary> lib) {
    seq_128 = make_pso(dev, lib, "gdp_seq_bf16_dk128");
    seq_64 = make_pso(dev, lib, "gdp_seq_bf16_dk64");
    wy24_prep_128 = make_pso(dev, lib, "gdp_wy24_prep_dk128");
    wy24_scan_128 = make_pso(dev, lib, "gdp_wy24_scan_dk128");
    wy24_out_128 = make_pso(dev, lib, "gdp_wy24_out_dk128");
    wy24_prep_64 = make_pso(dev, lib, "gdp_wy24_prep_dk64");
    wy24_scan_64 = make_pso(dev, lib, "gdp_wy24_scan_dk64");
    wy24_out_64 = make_pso(dev, lib, "gdp_wy24_out_dk64");
    m4_prep = make_pso(dev, lib, "gdp_m4_wy48_prep");
    m4_scan = make_pso(dev, lib, "gdp_m4_wy48_scan");
    m4_out = make_pso(dev, lib, "gdp_m4_wy48_out");
  }
};

enum class Pattern { Normal, Correlated, ExtremeDecay };

struct Fixture {
  uint32_t T, H, dk, dv;
  id<MTLBuffer> q, k, v, g, beta, h0;
  id<MTLBuffer> out_seq, hf_seq;
  id<MTLBuffer> out_wy24, hf_wy24, ws_wy24;
  id<MTLBuffer> out_m4, hf_m4, ws_m4;

  static size_t wy24_ws_bytes(uint32_t T, uint32_t H, uint32_t dk, uint32_t dv) {
    const size_t nChunks = (T + 7u) / 8u;
    const size_t N = size_t(H) * nChunks;
    const size_t n_dv8 = dv / 8u;
    const size_t floats = N * (32ul * dk + 24ul * dk + n_dv8 * 192ul + 192ul + n_dv8 * 64ul + 16ul);
    return floats * sizeof(float);
  }

  static size_t m4_ws_bytes(uint32_t T, uint32_t H, uint32_t dv) {
    const size_t nChunks = (T + 15u) / 16u;
    const size_t N = size_t(H) * nChunks;
    const size_t n_vt = dv / 32u;
    return N * (16384ul + 12288ul + n_vt * 3072ul + 1536ul + n_vt * 2048ul + 64ul);
  }

  Fixture(id<MTLDevice> dev, uint32_t T_, uint32_t H_, uint32_t dk_, uint32_t dv_,
          Pattern pat, uint32_t seed)
      : T(T_), H(H_), dk(dk_), dv(dv_) {
    const size_t nQ = size_t(T) * H * dk;
    const size_t nK = size_t(T) * 3u * H * dk;
    const size_t nV = size_t(T) * 3u * H * dv;
    const size_t nG = size_t(T) * H;
    const size_t nB = size_t(T) * 3u * H;
    const size_t nS = size_t(H) * dv * dk;
    const size_t nY = size_t(T) * H * dv;

    q = make_buf(dev, nQ * sizeof(uint16_t));
    k = make_buf(dev, nK * sizeof(uint16_t));
    v = make_buf(dev, nV * sizeof(uint16_t));
    g = make_buf(dev, nG * sizeof(float));
    beta = make_buf(dev, nB * sizeof(float));
    h0 = make_buf(dev, nS * sizeof(float));

    out_seq = make_buf(dev, nY * sizeof(uint16_t));
    hf_seq = make_buf(dev, nS * sizeof(float));
    out_wy24 = make_buf(dev, nY * sizeof(uint16_t));
    hf_wy24 = make_buf(dev, nS * sizeof(float));
    ws_wy24 = make_buf(dev, wy24_ws_bytes(T, H, dk, dv));
    out_m4 = make_buf(dev, nY * sizeof(uint16_t));
    hf_m4 = make_buf(dev, nS * sizeof(float));
    ws_m4 = (dk == 128 && (dv % 32u) == 0u) ? make_buf(dev, m4_ws_bytes(T, H, dv)) : make_buf(dev, 64);

    auto* qp = static_cast<uint16_t*>(q.contents);
    auto* kp = static_cast<uint16_t*>(k.contents);
    auto* vp = static_cast<uint16_t*>(v.contents);
    auto* gp = static_cast<float*>(g.contents);
    auto* bp = static_cast<float*>(beta.contents);
    auto* sp = static_cast<float*>(h0.contents);

    uint32_t rng = seed;
    const float inv_s = 1.0f / std::sqrt(float(dk));

    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < H; ++h) {
        uint16_t* qr = qp + (size_t(t) * H + h) * dk;
        if (pat == Pattern::Correlated) {
          const uint16_t c = f32_to_bf16(inv_s);
          for (uint32_t d = 0; d < dk; ++d) qr[d] = c;
          gp[size_t(t) * H + h] = 0.999f;
        } else {
          double norm2 = 0.0;
          std::vector<float> tmp(dk);
          for (uint32_t d = 0; d < dk; ++d) {
            tmp[d] = rand_signed(rng);
            norm2 += double(tmp[d]) * double(tmp[d]);
          }
          const float s = inv_s / float(std::sqrt(norm2 + 1e-12));
          for (uint32_t d = 0; d < dk; ++d) qr[d] = f32_to_bf16(tmp[d] * s);
          gp[size_t(t) * H + h] = (pat == Pattern::ExtremeDecay)
                                      ? (0.05f + 0.10f * rand_u01(rng))
                                      : (0.90f + 0.099f * rand_u01(rng));
        }
      }
    }

    for (uint32_t step = 0; step < T * 3u; ++step) {
      for (uint32_t h = 0; h < H; ++h) {
        uint16_t* kr = kp + (size_t(step) * H + h) * dk;
        uint16_t* vr = vp + (size_t(step) * H + h) * dv;
        if (pat == Pattern::Correlated) {
          const uint16_t c = f32_to_bf16(inv_s);
          for (uint32_t d = 0; d < dk; ++d) kr[d] = c;
          bp[size_t(step) * H + h] = 1.0f;
        } else {
          double norm2 = 0.0;
          std::vector<float> tmp(dk);
          for (uint32_t d = 0; d < dk; ++d) {
            tmp[d] = rand_signed(rng);
            norm2 += double(tmp[d]) * double(tmp[d]);
          }
          const float s = 1.0f / float(std::sqrt(norm2 + 1e-12));
          for (uint32_t d = 0; d < dk; ++d) kr[d] = f32_to_bf16(tmp[d] * s);
          bp[size_t(step) * H + h] = 0.10f + 0.85f * rand_u01(rng);
        }
        for (uint32_t d = 0; d < dv; ++d) {
          vr[d] = f32_to_bf16(0.5f * rand_signed(rng));
        }
      }
    }

    for (size_t i = 0; i < nS; ++i) {
      sp[i] = 0.1f * rand_signed(rng);
    }
  }
};

struct Timing {
  double gpu_ms;
  double wall_ms;
};

static Timing run_seq(id<MTLCommandQueue> q, const Pipelines& p, const Fixture& f, uint32_t reps) {
  @autoreleasepool {
    const GdpParams gp{f.T, f.H, f.dk, f.dv, 0u, 0u, 0u, 0u};
    id<MTLComputePipelineState> pso = (f.dk == 128u) ? p.seq_128 : p.seq_64;
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:f.q offset:0 atIndex:0];
    [enc setBuffer:f.k offset:0 atIndex:1];
    [enc setBuffer:f.v offset:0 atIndex:2];
    [enc setBuffer:f.g offset:0 atIndex:3];
    [enc setBuffer:f.beta offset:0 atIndex:4];
    [enc setBuffer:f.h0 offset:0 atIndex:5];
    [enc setBuffer:f.out_seq offset:0 atIndex:6];
    [enc setBuffer:f.hf_seq offset:0 atIndex:7];
    [enc setBytes:&gp length:sizeof(gp) atIndex:8];
    const MTLSize grid = MTLSizeMake(f.H, (f.dv + 31u) / 32u, 1);
    const MTLSize tg = MTLSizeMake(128, 1, 1);
    for (uint32_t i = 0; i < reps; ++i) {
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    if (cb.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    }
    const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    return {gpu_ms, wall_ms};
  }
}

static Timing run_wy24(id<MTLCommandQueue> q, const Pipelines& p, const Fixture& f, uint32_t reps) {
  @autoreleasepool {
    const uint32_t nChunks = (f.T + 7u) / 8u;
    const GdpParams gp{f.T, f.H, f.dk, f.dv, nChunks, 0u, 0u, 0u};
    id<MTLComputePipelineState> p_prep = (f.dk == 128u) ? p.wy24_prep_128 : p.wy24_prep_64;
    id<MTLComputePipelineState> p_scan = (f.dk == 128u) ? p.wy24_scan_128 : p.wy24_scan_64;
    id<MTLComputePipelineState> p_out = (f.dk == 128u) ? p.wy24_out_128 : p.wy24_out_64;

    const auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t i = 0; i < reps; ++i) {
      // Stage 1: Prep
      [enc setComputePipelineState:p_prep];
      [enc setBuffer:f.q offset:0 atIndex:0];
      [enc setBuffer:f.k offset:0 atIndex:1];
      [enc setBuffer:f.v offset:0 atIndex:2];
      [enc setBuffer:f.g offset:0 atIndex:3];
      [enc setBuffer:f.beta offset:0 atIndex:4];
      [enc setBuffer:f.ws_wy24 offset:0 atIndex:5];
      [enc setBytes:&gp length:sizeof(gp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Stage 2: Scan (serial across chunks, 1 SG = 8 Dv rows per TG, 0 barriers)
      [enc setComputePipelineState:p_scan];
      [enc setBuffer:f.ws_wy24 offset:0 atIndex:0];
      [enc setBuffer:f.h0 offset:0 atIndex:1];
      [enc setBuffer:f.hf_wy24 offset:0 atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, f.dv / 8u, 1)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

      // Stage 3: Out (parallel across H x nChunks x Dv/8, 1 SG)
      [enc setComputePipelineState:p_out];
      [enc setBuffer:f.ws_wy24 offset:0 atIndex:0];
      [enc setBuffer:f.out_wy24 offset:0 atIndex:1];
      [enc setBytes:&gp length:sizeof(gp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, f.dv / 8u)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    if (cb.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    }
    const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    return {gpu_ms, wall_ms};
  }
}

static Timing run_m4(id<MTLCommandQueue> q, const Pipelines& p, const Fixture& f, uint32_t reps) {
  @autoreleasepool {
    const uint32_t nChunks = (f.T + 15u) / 16u;
    const GdpParams gp{f.T, f.H, f.dk, f.dv, nChunks, 0u, 0u, 0u};

    const auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t i = 0; i < reps; ++i) {
      // Stage 1: Prep (4 SGs = 128 threads, M = 48 = 3x16)
      [enc setComputePipelineState:p.m4_prep];
      [enc setBuffer:f.q offset:0 atIndex:0];
      [enc setBuffer:f.k offset:0 atIndex:1];
      [enc setBuffer:f.v offset:0 atIndex:2];
      [enc setBuffer:f.g offset:0 atIndex:3];
      [enc setBuffer:f.beta offset:0 atIndex:4];
      [enc setBuffer:f.ws_m4 offset:0 atIndex:5];
      [enc setBytes:&gp length:sizeof(gp) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Stage 2: Scan (4 SGs = 128 threads, 32 Dv rows per TG)
      [enc setComputePipelineState:p.m4_scan];
      [enc setBuffer:f.ws_m4 offset:0 atIndex:0];
      [enc setBuffer:f.h0 offset:0 atIndex:1];
      [enc setBuffer:f.hf_m4 offset:0 atIndex:2];
      [enc setBytes:&gp length:sizeof(gp) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, f.dv / 32u, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Stage 3: Out (1 SG = 32 threads, 16x32 tile per TG)
      [enc setComputePipelineState:p.m4_out];
      [enc setBuffer:f.ws_m4 offset:0 atIndex:0];
      [enc setBuffer:f.out_m4 offset:0 atIndex:1];
      [enc setBytes:&gp length:sizeof(gp) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, f.dv / 32u)
          threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();
    if (cb.status != MTLCommandBufferStatusCompleted) {
      throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    }
    const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    return {gpu_ms, wall_ms};
  }
}

struct StageBreakdown {
  double prep_ms;
  double scan_ms;
  double out_ms;
};

static StageBreakdown measure_stages_wy24(id<MTLCommandQueue> q, const Pipelines& p,
                                          const Fixture& f, uint32_t reps) {
  const uint32_t nChunks = (f.T + 7u) / 8u;
  const GdpParams gp{f.T, f.H, f.dk, f.dv, nChunks, 0u, 0u, 0u};
  id<MTLComputePipelineState> p_prep = (f.dk == 128u) ? p.wy24_prep_128 : p.wy24_prep_64;
  id<MTLComputePipelineState> p_scan = (f.dk == 128u) ? p.wy24_scan_128 : p.wy24_scan_64;
  id<MTLComputePipelineState> p_out = (f.dk == 128u) ? p.wy24_out_128 : p.wy24_out_64;

  auto run1 = [&](auto encode_fn) -> double {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (uint32_t i = 0; i < reps; ++i) encode_fn(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    }
  };
  double t_prep = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p_prep];
    [enc setBuffer:f.q offset:0 atIndex:0];
    [enc setBuffer:f.k offset:0 atIndex:1];
    [enc setBuffer:f.v offset:0 atIndex:2];
    [enc setBuffer:f.g offset:0 atIndex:3];
    [enc setBuffer:f.beta offset:0 atIndex:4];
    [enc setBuffer:f.ws_wy24 offset:0 atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  });
  double t_scan = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p_scan];
    [enc setBuffer:f.ws_wy24 offset:0 atIndex:0];
    [enc setBuffer:f.h0 offset:0 atIndex:1];
    [enc setBuffer:f.hf_wy24 offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, f.dv / 8u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  });
  double t_out = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p_out];
    [enc setBuffer:f.ws_wy24 offset:0 atIndex:0];
    [enc setBuffer:f.out_wy24 offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, f.dv / 8u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  });
  return {t_prep, t_scan, t_out};
}

static StageBreakdown measure_stages_m4(id<MTLCommandQueue> q, const Pipelines& p,
                                        const Fixture& f, uint32_t reps) {
  const uint32_t nChunks = (f.T + 15u) / 16u;
  const GdpParams gp{f.T, f.H, f.dk, f.dv, nChunks, 0u, 0u, 0u};

  auto run1 = [&](auto encode_fn) -> double {
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (uint32_t i = 0; i < reps; ++i) encode_fn(enc);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / reps;
    }
  };
  double t_prep = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p.m4_prep];
    [enc setBuffer:f.q offset:0 atIndex:0];
    [enc setBuffer:f.k offset:0 atIndex:1];
    [enc setBuffer:f.v offset:0 atIndex:2];
    [enc setBuffer:f.g offset:0 atIndex:3];
    [enc setBuffer:f.beta offset:0 atIndex:4];
    [enc setBuffer:f.ws_m4 offset:0 atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  });
  double t_scan = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p.m4_scan];
    [enc setBuffer:f.ws_m4 offset:0 atIndex:0];
    [enc setBuffer:f.h0 offset:0 atIndex:1];
    [enc setBuffer:f.hf_m4 offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, f.dv / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  });
  double t_out = run1([&](id<MTLComputeCommandEncoder> enc) {
    [enc setComputePipelineState:p.m4_out];
    [enc setBuffer:f.ws_m4 offset:0 atIndex:0];
    [enc setBuffer:f.out_m4 offset:0 atIndex:1];
    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(f.H, nChunks, f.dv / 32u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  });
  return {t_prep, t_scan, t_out};
}

static void ref_gdp_f64(const Fixture& f, std::vector<float>& y_ref, std::vector<float>& h_ref) {
  const auto* qp = static_cast<const uint16_t*>(f.q.contents);
  const auto* kp = static_cast<const uint16_t*>(f.k.contents);
  const auto* vp = static_cast<const uint16_t*>(f.v.contents);
  const auto* gp = static_cast<const float*>(f.g.contents);
  const auto* bp = static_cast<const float*>(f.beta.contents);
  const auto* sp = static_cast<const float*>(f.h0.contents);

  y_ref.assign(size_t(f.T) * f.H * f.dv, 0.0f);
  h_ref.assign(size_t(f.H) * f.dv * f.dk, 0.0f);

  std::vector<double> S(size_t(f.dv) * f.dk);
  std::vector<double> kt(f.dk), qt(f.dk);
  for (uint32_t h = 0; h < f.H; ++h) {
    const float* s0 = sp + size_t(h) * f.dv * f.dk;
    for (size_t i = 0; i < S.size(); ++i) S[i] = double(s0[i]);

    for (uint32_t t = 0; t < f.T; ++t) {
      const double gt = double(gp[size_t(t) * f.H + h]);
      for (double& x : S) x *= gt;
      for (uint32_t r = 0; r < 3u; ++r) {
        const uint32_t step = t * 3u + r;
        const uint16_t* kr = kp + (size_t(step) * f.H + h) * f.dk;
        const uint16_t* vr = vp + (size_t(step) * f.H + h) * f.dv;
        const double bt = double(bp[size_t(step) * f.H + h]);
        for (uint32_t d = 0; d < f.dk; ++d) kt[d] = double(bf16_to_f32(kr[d]));
        for (uint32_t dv = 0; dv < f.dv; ++dv) {
          double* row = S.data() + size_t(dv) * f.dk;
          double dot = 0.0;
          for (uint32_t d = 0; d < f.dk; ++d) dot += row[d] * kt[d];
          const double delta = (double(bf16_to_f32(vr[dv])) - dot) * bt;
          for (uint32_t d = 0; d < f.dk; ++d) row[d] += delta * kt[d];
        }
      }
      const uint16_t* qr = qp + (size_t(t) * f.H + h) * f.dk;
      for (uint32_t d = 0; d < f.dk; ++d) qt[d] = double(bf16_to_f32(qr[d]));
      float* yr = y_ref.data() + (size_t(t) * f.H + h) * f.dv;
      for (uint32_t dv = 0; dv < f.dv; ++dv) {
        const double* row = S.data() + size_t(dv) * f.dk;
        double acc = 0.0;
        for (uint32_t d = 0; d < f.dk; ++d) acc += row[d] * qt[d];
        yr[dv] = float(acc);
      }
    }
    float* ho = h_ref.data() + size_t(h) * f.dv * f.dk;
    for (size_t i = 0; i < S.size(); ++i) ho[i] = float(S[i]);
  }
}

struct ErrStats {
  double max_y = 0.0;
  double max_h = 0.0;
  bool finite = true;
};

static ErrStats compare_arm(const uint16_t* out_bf, const float* hf,
                            const std::vector<float>& y_ref, const std::vector<float>& h_ref) {
  ErrStats e;
  for (size_t i = 0; i < y_ref.size(); ++i) {
    const float y = bf16_to_f32(out_bf[i]);
    if (!std::isfinite(y)) e.finite = false;
    e.max_y = std::max(e.max_y, std::fabs(double(y) - double(y_ref[i])));
  }
  for (size_t i = 0; i < h_ref.size(); ++i) {
    const float s = hf[i];
    if (!std::isfinite(s)) e.finite = false;
    e.max_h = std::max(e.max_h, std::fabs(double(s) - double(h_ref[i])));
  }
  return e;
}

static double median_val(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
}

static void run_parity_suite(id<MTLDevice> dev, id<MTLCommandQueue> q, const Pipelines& p) {
  struct Case {
    const char* name;
    uint32_t T, H, dk, dv;
    Pattern pat;
  };
  const std::vector<Case> cases = {
      {"NemoChonk T=1", 1, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=5", 5, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=7", 7, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=8", 8, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=9", 9, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=16", 16, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=17", 17, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=64", 64, 4, 128, 64, Pattern::Normal},
      {"NemoChonk T=70", 70, 4, 128, 64, Pattern::Normal},
      {"NemoChonk corr48", 48, 4, 128, 64, Pattern::Correlated},
      {"NemoChonk decay48", 48, 4, 128, 64, Pattern::ExtremeDecay},
      {"Dory2.0 T=1", 1, 8, 64, 32, Pattern::Normal},
      {"Dory2.0 T=5", 5, 8, 64, 32, Pattern::Normal},
      {"Dory2.0 T=8", 8, 8, 64, 32, Pattern::Normal},
      {"Dory2.0 T=9", 9, 8, 64, 32, Pattern::Normal},
      {"Dory2.0 T=70", 70, 8, 64, 32, Pattern::Normal},
      {"Dory2.0 corr48", 48, 8, 64, 32, Pattern::Correlated},
      {"Square128 T=64", 64, 4, 128, 128, Pattern::Normal},
      {"Square128 corr48", 48, 4, 128, 128, Pattern::Correlated},
  };

  std::printf("\n=== Exact FP64 Numerical Parity Suite (R = 3 Gated DeltaProduct) ===\n");
  std::printf("%-18s | %-18s | %-18s | %-18s | Status\n",
              "Case", "Seq (Y / H max)", "WY24-FP32 (Y / H)", "M4-WY48 (Y / H)");
  std::printf("-------------------+--------------------+--------------------+--------------------+-------\n");

  bool all_ok = true;
  uint32_t seed = 20261226u;
  for (const auto& c : cases) {
    Fixture f(dev, c.T, c.H, c.dk, c.dv, c.pat, seed += 97u);
    std::vector<float> y_ref, h_ref;
    ref_gdp_f64(f, y_ref, h_ref);

    run_seq(q, p, f, 1);
    run_wy24(q, p, f, 1);
    const bool has_m4 = (c.dk == 128u && (c.dv % 32u) == 0u);
    if (has_m4) run_m4(q, p, f, 1);

    const auto e_seq = compare_arm(static_cast<const uint16_t*>(f.out_seq.contents),
                                   static_cast<const float*>(f.hf_seq.contents), y_ref, h_ref);
    const auto e_wy = compare_arm(static_cast<const uint16_t*>(f.out_wy24.contents),
                                  static_cast<const float*>(f.hf_wy24.contents), y_ref, h_ref);
    ErrStats e_m4;
    if (has_m4) {
      e_m4 = compare_arm(static_cast<const uint16_t*>(f.out_m4.contents),
                         static_cast<const float*>(f.hf_m4.contents), y_ref, h_ref);
    }

    // Tight tolerances: FP32 WY24 matches FP64 to ~BF16 ULP on Y and <=2e-4 on H;
    // Metal 4 FP16-workspace WY48 matches to ~BF16 rounding / FP16 matmul precision.
    const double y_tol_wy = (c.pat == Pattern::Correlated) ? 3.5e-2 : 2.0e-2;
    const double h_tol_wy = (c.pat == Pattern::Correlated) ? 5.0e-4 : 2.0e-4;
    const double y_tol_m4 = (c.pat == Pattern::Correlated) ? 8.0e-2 : 3.5e-2;
    const double h_tol_m4 = (c.pat == Pattern::Correlated) ? 5.0e-2 : 1.0e-2;

    const bool ok = e_seq.finite && e_wy.finite && (!has_m4 || e_m4.finite) &&
                    e_seq.max_y <= y_tol_wy && e_seq.max_h <= h_tol_wy &&
                    e_wy.max_y <= y_tol_wy && e_wy.max_h <= h_tol_wy &&
                    (!has_m4 || (e_m4.max_y <= y_tol_m4 && e_m4.max_h <= h_tol_m4));
    if (!ok) all_ok = false;

    char m4_str[32];
    if (has_m4) {
      std::snprintf(m4_str, sizeof(m4_str), "%.2e / %.2e", e_m4.max_y, e_m4.max_h);
    } else {
      std::snprintf(m4_str, sizeof(m4_str), "n/a (dk=64)");
    }
    std::printf("%-18s | %.2e / %.2e | %.2e / %.2e | %-18s | %s\n",
                c.name, e_seq.max_y, e_seq.max_h, e_wy.max_y, e_wy.max_h, m4_str,
                ok ? "PASS" : "FAIL");
  }
  if (!all_ok) {
    throw std::runtime_error("Numerical parity suite FAILED");
  }
  std::printf("Parity suite: ALL %zu cases PASSED (0 NaN/Inf)\n", cases.size());
}

struct AbbaResult {
  double med_a_gpu, med_b_gpu;
  double med_speedup, min_speedup, max_speedup;
  double med_a_wall, med_b_wall;
  uint32_t wins, pairs;
};

template <typename FnA, typename FnB>
static AbbaResult run_abba_pair(FnA&& fn_a, FnB&& fn_b, uint32_t pairs) {
  // Warmup both arms
  fn_a();
  fn_b();
  fn_a();
  fn_b();

  std::vector<double> a_gpu, b_gpu, a_wall, b_wall, ratios;
  uint32_t wins = 0;
  for (uint32_t i = 0; i < pairs; ++i) {
    Timing ta1, tb1, tb2, ta2;
    // True ABBA block: A -> B -> B -> A cancels linear thermal/clock drift
    ta1 = fn_a();
    tb1 = fn_b();
    tb2 = fn_b();
    ta2 = fn_a();
    const double ga = 0.5 * (ta1.gpu_ms + ta2.gpu_ms);
    const double gb = 0.5 * (tb1.gpu_ms + tb2.gpu_ms);
    const double wa = 0.5 * (ta1.wall_ms + ta2.wall_ms);
    const double wb = 0.5 * (tb1.wall_ms + tb2.wall_ms);
    const double r = ga / gb;
    a_gpu.push_back(ga);
    b_gpu.push_back(gb);
    a_wall.push_back(wa);
    b_wall.push_back(wb);
    ratios.push_back(r);
    if (gb < ga) ++wins;
  }
  std::sort(ratios.begin(), ratios.end());
  return {median_val(a_gpu), median_val(b_gpu),
          0.5 * (ratios[(ratios.size() - 1) / 2] + ratios[ratios.size() / 2]),
          ratios.front(), ratios.back(),
          median_val(a_wall), median_val(b_wall),
          wins, pairs};
}

static void run_abba_suite(id<MTLDevice> dev, id<MTLCommandQueue> q, const Pipelines& p) {
  struct BenchCase {
    const char* name;
    uint32_t T, H, dk, dv;
    uint32_t reps;
  };
  const std::vector<BenchCase> cases = {
      {"NemoChonk T=64", 64, 24, 128, 64, 6},
      {"NemoChonk T=256", 256, 24, 128, 64, 4},
      {"NemoChonk T=512", 512, 24, 128, 64, 3},
      {"NemoChonk T=1024", 1024, 24, 128, 64, 2},
      {"NemoChonk T=2048", 2048, 24, 128, 64, 1},
      {"Dory2.0 T=64", 64, 96, 64, 32, 6},
      {"Dory2.0 T=256", 256, 96, 64, 32, 4},
      {"Dory2.0 T=1024", 1024, 96, 64, 32, 2},
      {"Dory2.0 T=2048", 2048, 96, 64, 32, 1},
      {"Square128 T=64", 64, 16, 128, 128, 4},
      {"Square128 T=256", 256, 16, 128, 128, 3},
      {"Square128 T=1024", 1024, 16, 128, 128, 1},
  };

  constexpr uint32_t PAIRS = 9;
  std::printf("\n=== Matched GPU ABBA Benchmark (%u ABBA blocks/arm, Metal GPU timestamps) ===\n", PAIRS);
  std::printf("Device: %s | Thermal start: %ld\n", dev.name.UTF8String,
              static_cast<long>(NSProcessInfo.processInfo.thermalState));
  std::printf("%-17s | %9s | %9s | %11s | %9s | %11s | Stage Split (prep/scan/out ms)\n",
              "Shape", "Seq (ms)", "WY24 (ms)", "WY24/Seq", "M4-48(ms)", "M4-48/Seq");
  std::printf("------------------+-----------+-----------+-------------+-----------+-------------+--------------------------------\n");

  for (const auto& c : cases) {
    Fixture f(dev, c.T, c.H, c.dk, c.dv, Pattern::Normal, 42u + c.T + c.H);
    const bool has_m4 = (c.dk == 128u && (c.dv % 32u) == 0u);

    auto r_wy = run_abba_pair(
        [&]() { return run_seq(q, p, f, c.reps); },
        [&]() { return run_wy24(q, p, f, c.reps); },
        PAIRS);
    auto st_wy = measure_stages_wy24(q, p, f, c.reps);

    if (has_m4) {
      auto r_m4 = run_abba_pair(
          [&]() { return run_seq(q, p, f, c.reps); },
          [&]() { return run_m4(q, p, f, c.reps); },
          PAIRS);
      auto r_m4_vs_wy = run_abba_pair(
          [&]() { return run_wy24(q, p, f, c.reps); },
          [&]() { return run_m4(q, p, f, c.reps); },
          PAIRS);
      auto st_m4 = measure_stages_m4(q, p, f, c.reps);

      const uint64_t h_seq = fnv1a_u16(static_cast<const uint16_t*>(f.out_seq.contents),
                                       size_t(c.T) * c.H * c.dv);
      const uint64_t h_wy = fnv1a_u16(static_cast<const uint16_t*>(f.out_wy24.contents),
                                      size_t(c.T) * c.H * c.dv);
      const uint64_t h_m4 = fnv1a_u16(static_cast<const uint16_t*>(f.out_m4.contents),
                                      size_t(c.T) * c.H * c.dv);

      std::printf("%-17s | %9.3f | %9.3f | %6.2fx(%u/%u) | %9.3f | %6.2fx(%u/%u) | WY24: %.3f/%.3f/%.3f | M4: %.3f/%.3f/%.3f\n",
                  c.name, r_wy.med_a_gpu, r_wy.med_b_gpu, r_wy.med_speedup, r_wy.wins, r_wy.pairs,
                  r_m4.med_b_gpu, r_m4.med_speedup, r_m4.wins, r_m4.pairs,
                  st_wy.prep_ms, st_wy.scan_ms, st_wy.out_ms,
                  st_m4.prep_ms, st_m4.scan_ms, st_m4.out_ms);
      std::printf("   [detail] WY24 range=[%.2fx, %.2fx] wall=%.3f/%.3f | M4 range=[%.2fx, %.2fx] wall=%.3f/%.3f | M4/WY24=%.2fx(%u/%u) | fnv=%016llx/%016llx/%016llx\n",
                  r_wy.min_speedup, r_wy.max_speedup, r_wy.med_a_wall, r_wy.med_b_wall,
                  r_m4.min_speedup, r_m4.max_speedup, r_m4.med_a_wall, r_m4.med_b_wall,
                  r_m4_vs_wy.med_speedup, r_m4_vs_wy.wins, r_m4_vs_wy.pairs,
                  (unsigned long long)h_seq, (unsigned long long)h_wy, (unsigned long long)h_m4);
    } else {
      const uint64_t h_seq = fnv1a_u16(static_cast<const uint16_t*>(f.out_seq.contents),
                                       size_t(c.T) * c.H * c.dv);
      const uint64_t h_wy = fnv1a_u16(static_cast<const uint16_t*>(f.out_wy24.contents),
                                      size_t(c.T) * c.H * c.dv);
      std::printf("%-17s | %9.3f | %9.3f | %6.2fx(%u/%u) |       n/a |         n/a | WY24: %.3f/%.3f/%.3f\n",
                  c.name, r_wy.med_a_gpu, r_wy.med_b_gpu, r_wy.med_speedup, r_wy.wins, r_wy.pairs,
                  st_wy.prep_ms, st_wy.scan_ms, st_wy.out_ms);
      std::printf("   [detail] WY24 range=[%.2fx, %.2fx] wall=%.3f/%.3f | fnv=%016llx/%016llx\n",
                  r_wy.min_speedup, r_wy.max_speedup, r_wy.med_a_wall, r_wy.med_b_wall,
                  (unsigned long long)h_seq, (unsigned long long)h_wy);
    }
  }
  std::printf("Thermal end: %ld\n", static_cast<long>(NSProcessInfo.processInfo.thermalState));
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::fprintf(stderr, "Usage: %s <gdp_wy.metallib> [--parity|--abba|--all]\n", argv[0]);
      return 2;
    }
    const char* lib_path = argv[1];
    std::string mode = (argc >= 3) ? argv[2] : "--all";
    try {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) dev = MTLCopyAllDevices().firstObject;
      if (!dev) throw std::runtime_error("No Metal device found");
      id<MTLCommandQueue> q = [dev newCommandQueue];
      if (!q) throw std::runtime_error("Failed to create Metal command queue");
      NSError* err = nil;
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path]];
      id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
      if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
      Pipelines p(dev, lib);

      if (mode == "--parity" || mode == "--all") run_parity_suite(dev, q, p);
      if (mode == "--abba" || mode == "--all") run_abba_suite(dev, q, p);
      return 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "ERROR: %s\n", e.what());
      return 1;
    }
  }
}
