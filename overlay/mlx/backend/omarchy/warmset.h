// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace mlx::core::omarchy {

// Warmset file format for the pipeline prewarm replay: a magic+count
// header followed by ComputeKernel ids in first-use order. Reads
// validate the magic, cap the count, and drop ids past the current
// enum; any deviation returns an empty list (no replay, never wrong).
inline constexpr uint32_t kWarmsetMagic = 0x3157504b; // "KPW1"
inline constexpr uint32_t kWarmsetMaxCount = 4096;

inline std::vector<uint16_t> warmset_read(
    const std::string& path,
    size_t kernel_count) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return {};
  }
  uint32_t header[2] = {0, 0};
  const ssize_t got = ::read(fd, header, sizeof(header));
  if (got != static_cast<ssize_t>(sizeof(header)) ||
      header[0] != kWarmsetMagic || header[1] == 0 ||
      header[1] > kWarmsetMaxCount) {
    ::close(fd);
    return {};
  }
  std::vector<uint16_t> ids(header[1]);
  const ssize_t want = static_cast<ssize_t>(ids.size() * sizeof(uint16_t));
  if (::read(fd, ids.data(), want) != want) {
    ::close(fd);
    return {};
  }
  ::close(fd);
  ids.erase(
      std::remove_if(
          ids.begin(),
          ids.end(),
          [kernel_count](uint16_t id) { return id >= kernel_count; }),
      ids.end());
  return ids;
}

inline bool warmset_make_dirs(const std::string& path) {
  for (size_t index = 1; index <= path.size(); ++index) {
    if (index != path.size() && path[index] != '/') {
      continue;
    }
    const std::string prefix = path.substr(0, index);
    if (::mkdir(prefix.c_str(), 0700) != 0 && errno != EEXIST) {
      return false;
    }
  }
  return true;
}

inline bool warmset_write(
    const std::string& path,
    const std::vector<uint16_t>& ids) {
  if (ids.empty() || ids.size() > kWarmsetMaxCount) {
    return false;
  }
  const std::string dir = path.substr(0, path.rfind('/'));
  if (!warmset_make_dirs(dir)) {
    return false;
  }
  const std::string tmp = path + ".tmp";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) {
    return false;
  }
  uint32_t header[2] = {kWarmsetMagic, static_cast<uint32_t>(ids.size())};
  const bool ok =
      ::write(fd, header, sizeof(header)) ==
          static_cast<ssize_t>(sizeof(header)) &&
      ::write(fd, ids.data(), ids.size() * sizeof(uint16_t)) ==
          static_cast<ssize_t>(ids.size() * sizeof(uint16_t));
  ::close(fd);
  if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

} // namespace mlx::core::omarchy
