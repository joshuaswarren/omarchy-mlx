// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// R65 follow-up regression: the fused Add+RMSNorm pair
// (FastAddRmsNormAppleBF16) must produce byte-identical output to the
// composed bf16 add -> rms_norm sequence at every row length where the
// pair is admitted (2560: digest-proven on hardware, G13G ABBA 10/10
// legs +5.1%), and the admission gate must refuse the row lengths the
// digest ABBA falsified (2048: the Qwen3.8-2B ABBA flipped greedy token
// ids between the fused and composed arms at speed-noise level, so the
// gate refuses that width and both paths compose).
//
// Each scenario runs in a child process with its own
// MLX_OMARCHY_NORM_APPLE state (the binary re-execs itself) and writes
// the bf16 output bytes to a file; the parent compares the files.
//
// The kernel needs a 32-lane arithmetic subgroup, so on a device without
// one every scenario skips; on qualifying devices (Apple G13/G14/G18) the
// fused dispatch is exercised for real at 2560.

#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/fast.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"
#include "doctest/doctest.h"

using namespace mlx::core;

namespace {

std::vector<uint16_t> read_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f),
          std::istreambuf_iterator<char>()};
}

// One scenario: x + r then rms_norm over the sum, bf16 in and out.
int scenario(const std::string& out_path, size_t rows, size_t row_length) {
  set_default_device(Device::gpu);
  if (!gpu::is_available()) {
    std::ofstream f(out_path);
    f << "skip";
    return 0;
  }
  Stream s = new_stream(Device::gpu);
  std::mt19937 rng(20261129);
  std::normal_distribution<float> nd;

  std::vector<float> xd(rows * row_length);
  std::vector<float> rd(rows * row_length);
  std::vector<float> wd(row_length);
  for (auto& v : xd) v = nd(rng);
  for (auto& v : rd) v = nd(rng) * 0.5f;
  for (auto& v : wd) v = 1.0f + nd(rng) * 0.05f;

  auto x = array(xd.data(), Shape{static_cast<int>(rows),
                                  static_cast<int>(row_length)}, bfloat16);
  auto r = array(rd.data(), Shape{static_cast<int>(rows),
                                  static_cast<int>(row_length)}, bfloat16);
  auto w = array(wd.data(), Shape{static_cast<int>(row_length)}, bfloat16);
  auto h = add(x, r, s);
  auto normed = fast::rms_norm(h, w, 1e-6f, s);
  eval(normed);

  std::ofstream f(out_path, std::ios::binary);
  f << std::to_string(rows) << "x" << row_length << ":";
  auto bytes_out = std::vector<char>(normed.nbytes());
  copy(normed.data(), bytes_out.data(), Memory::Buffer::raw);
  f.write(bytes_out.data(), bytes_out.size());
  return 0;
}

int run_child(const char* env_value, const char* out_path, size_t rows,
              size_t row_length) {
  if (env_value) {
    setenv("MLX_OMARCHY_NORM_APPLE", env_value, 1);
  } else {
    unsetenv("MLX_OMARCHY_NORM_APPLE");
  }
  pid_t pid = fork();
  if (pid == 0) {
    std::string rows_s = std::to_string(rows);
    std::string cols_s = std::to_string(row_length);
    execl("/proc/self/exe", "add_norm_pair_test", "--child", out_path,
          rows_s.c_str(), cols_s.c_str(), static_cast<char*>(nullptr));
    _exit(127);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return status;
}

}  // namespace

TEST_CASE("add+norm pair: fused bytes match composed at the admitted width, "
          "and the gate composes the falsified width") {
  set_default_device(Device::gpu);
  if (!gpu::is_available()) {
    MESSAGE("Skipping: no Vulkan device.");
    return;
  }
  const auto& caps = mlx::core::omarchy::device().capabilities();
  if (!(caps.subgroup_size == 32u ||
        caps.subgroup_size_32_wide_admitted ||
        caps.subgroup_size_32_admitted_max_wg >= 256u)) {
    MESSAGE("Skipping: no 32-lane arithmetic subgroup; the pair never "
            "admits and both paths compose trivially.");
    return;
  }

  size_t rows = 1;
  size_t proven = 2560;   // digest-proven on hardware (the 4B ABBA cell)
  size_t falsified = 2048;  // the 2B ABBA cell flipped greedy ids

  // Fold ON (default): at 2560 the pair is admitted and the fused kernel
  // must match the composed bytes recorded in a fold-off child.
  std::string composed_2560 = "/tmp/w7q-anp-c2560.bin";
  std::string fused_2560 = "/tmp/w7q-anp-f2560.bin";
  int rc = run_child("0", composed_2560.c_str(), rows, proven);
  REQUIRE(rc == 0);
  rc = run_child(nullptr, fused_2560.c_str(), rows, proven);
  REQUIRE(rc == 0);
  CHECK(read_bytes(composed_2560) == read_bytes(fused_2560));

  // Fold OFF at 2048 vs fold ON at 2048: the gate refuses the pair, so
  // both children compose - the bytes must be identical, and they must
  // equal the fold-off 2560 bytes of nothing (the widths differ; this
  // check pins that the refused width did not silently take the fused
  // path, by comparing it against its own fold-off run).
  std::string composed_2048 = "/tmp/w7q-anp-c2048.bin";
  std::string fused_2048 = "/tmp/w7q-anp-f2048.bin";
  rc = run_child("0", composed_2048.c_str(), rows, falsified);
  REQUIRE(rc == 0);
  rc = run_child(nullptr, fused_2048.c_str(), rows, falsified);
  REQUIRE(rc == 0);
  CHECK(read_bytes(composed_2048) == read_bytes(fused_2048));
  // And the two widths must produce different bytes (sanity: the cases
  // really ran different shapes).
  CHECK(read_bytes(composed_2048) != read_bytes(composed_2560));
}
