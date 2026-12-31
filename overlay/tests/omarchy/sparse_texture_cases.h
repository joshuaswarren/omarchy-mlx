// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Inputs and receipt format shared by the Vulkan sparse texture parity suite
// (test_sparse_texture_parity.cpp) and its Metal baseline
// (metal/sparse_texture_baseline.mm). scripts/ci/sparse_texture_parity.py
// pins the SHA-256 of every page, so a change here fails the gate until the
// pins change with it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sparse_texture {

struct Extent {
  uint32_t width;
  uint32_t height;
};

// Single texels, odd row strides, one 128x128 R8 tile and its neighbours,
// the widest Apple GPU image, and the 4 MiB upload limit.
inline constexpr Extent kExtents[] = {
    {1, 1},
    {3, 1},
    {127, 129},
    {128, 128},
    {257, 255},
    {1024, 1024},
    {16384, 64},
    {2048, 2048},
};

// Readback buffers start with this byte so a copy that never ran is visible.
inline constexpr uint8_t kSentinel = 0xA5;

inline std::vector<uint8_t> texels(Extent e) {
  std::vector<uint8_t> out(size_t(e.width) * e.height);
  const uint32_t seed = e.width * 65537u ^ e.height;
  for (size_t i = 0; i < out.size(); ++i) {
    uint32_t x = uint32_t(i) * 0x9E3779B1u + seed;
    x ^= x >> 15;
    x *= 0x85EBCA77u;
    x ^= x >> 13;
    out[i] = uint8_t(x >> 24);
  }
  return out;
}

struct Result {
  Extent extent;
  bool requested_sparse;
  // What the driver was actually asked for, never what the test requested.
  bool sparse_image;
  int sparse_binds;
  std::vector<uint8_t> readback;
};

inline std::string case_name(const Result& r) {
  return std::string(r.requested_sparse ? "sparse-" : "dense-") +
      std::to_string(r.extent.width) + "x" + std::to_string(r.extent.height);
}

inline std::string quoted(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
    }
    out += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
  }
  return out + "\"";
}

// Writes <dir>/<case>.bin for each page and <dir>/result.json. Returns the
// number of cases whose readback differs from the uploaded texels.
inline int write_results(
    const std::string& dir,
    const std::string& backend,
    const std::string& device,
    const std::string& driver,
    bool apple_gpu,
    const std::vector<Result>& results) {
  int failures = 0;
  std::string json = "{\n  \"schema\": \"sparse-texture-parity-v1\",\n";
  json += "  \"backend\": " + quoted(backend) + ",\n";
  json += "  \"device\": " + quoted(device) + ",\n";
  json += "  \"driver\": " + quoted(driver) + ",\n";
  json += std::string("  \"apple_gpu\": ") + (apple_gpu ? "true" : "false");
  json += ",\n  \"cases\": [\n";
  for (size_t n = 0; n < results.size(); ++n) {
    const auto& r = results[n];
    const auto expected = texels(r.extent);
    size_t mismatches = r.readback.size() == expected.size() ? 0 : 1;
    for (size_t i = 0; i < expected.size() && i < r.readback.size(); ++i) {
      mismatches += r.readback[i] != expected[i];
    }
    failures += mismatches != 0;
    const auto name = case_name(r);
    std::ofstream bin(dir + "/" + name + ".bin", std::ios::binary);
    bin.write(
        reinterpret_cast<const char*>(r.readback.data()),
        std::streamsize(r.readback.size()));
    bin.close();
    if (!bin) {
      throw std::runtime_error("cannot write " + dir + "/" + name + ".bin");
    }
    json += "    {\"name\": " + quoted(name) +
        ", \"sparse_image\": " + (r.sparse_image ? "true" : "false") +
        ", \"sparse_binds\": " + std::to_string(r.sparse_binds) +
        ", \"upload_mismatches\": " + std::to_string(mismatches) + "}" +
        (n + 1 < results.size() ? ",\n" : "\n");
    std::printf(
        "%-4s %-6s %-18s texels=%zu mismatches=%zu sparse_binds=%d\n",
        mismatches ? "FAIL" : "ok",
        backend.c_str(),
        name.c_str(),
        expected.size(),
        mismatches,
        r.sparse_binds);
  }
  json += "  ]\n}\n";
  std::ofstream out(dir + "/result.json");
  out << json;
  out.close();
  if (!out) {
    throw std::runtime_error("cannot write " + dir + "/result.json");
  }
  return failures;
}

} // namespace sparse_texture
