// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Pipeline warmset file contract (MLX_OMARCHY_PIPELINE_PREWARM): the
// first-use kernel-order file round-trips intact, ids past the current
// ComputeKernel enum are dropped, and any corruption degrades to an
// empty replay set — a stale or torn file must never produce a wrong
// pipeline, only no replay. No GPU: pure file I/O.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

#include "warmset.h"

using mlx::core::omarchy::kWarmsetMagic;
using mlx::core::omarchy::kWarmsetMaxCount;
using mlx::core::omarchy::warmset_read;
using mlx::core::omarchy::warmset_write;

namespace {

std::string temp_path(const char* name) {
  std::string dir = std::string("/tmp/omarchy-warmset-test-") +
      std::to_string(::getpid());
  return dir + "/" + name;
}

} // namespace

TEST_CASE("warmset write/read round-trips the id order") {
  const std::string path = temp_path("rt.bin");
  const std::vector<uint16_t> ids{900, 5, 42, 42, 1100, 0};
  REQUIRE(warmset_write(path, ids));
  const auto back = warmset_read(path, 2048);
  REQUIRE(back == ids);
}

TEST_CASE("warmset read drops ids past the kernel count") {
  const std::string path = temp_path("trim.bin");
  REQUIRE(warmset_write(path, {3, 4000, 9}));
  const auto back = warmset_read(path, 10);
  REQUIRE(back == std::vector<uint16_t>({3, 9}));
}

TEST_CASE("warmset read rejects bad magic, truncation, and missing files") {
  const std::string base = temp_path("bad.bin");
  // Missing file: empty, not an error.
  REQUIRE(warmset_read(base + ".absent", 2048).empty());
  // Bad magic.
  {
    int fd = ::open(base.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    REQUIRE(fd >= 0);
    uint32_t header[2] = {0xdeadbeef, 2};
    uint16_t ids[2] = {1, 2};
    REQUIRE(::write(fd, header, sizeof(header)) == sizeof(header));
    REQUIRE(::write(fd, ids, sizeof(ids)) == sizeof(ids));
    ::close(fd);
    REQUIRE(warmset_read(base, 2048).empty());
  }
  // Truncated payload.
  {
    int fd = ::open(base.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    REQUIRE(fd >= 0);
    uint32_t header[2] = {kWarmsetMagic, 4};
    uint16_t ids[1] = {7};
    REQUIRE(::write(fd, header, sizeof(header)) == sizeof(header));
    REQUIRE(::write(fd, ids, sizeof(ids)) == sizeof(ids));
    ::close(fd);
    REQUIRE(warmset_read(base, 2048).empty());
  }
}

TEST_CASE("warmset write refuses an empty set and over-cap sets") {
  REQUIRE_FALSE(warmset_write(temp_path("empty.bin"), {}));
  REQUIRE_FALSE(
      warmset_write(
          temp_path("cap.bin"),
          std::vector<uint16_t>(kWarmsetMaxCount + 1, 1)));
}
