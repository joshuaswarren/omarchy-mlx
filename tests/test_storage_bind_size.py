"""The range that binding() gives an array near maxStorageBufferRange, without a GPU or 2 GiB of memory.

binding() (encoder.h), round_size() and storage_bind_size() (allocator) and view_hazard_window()
(dep_tracker.h) are cut out of the backend and run on sizes around every limit that matters: 2^31 - 1
(Apple), 2^32 - 1 (RADV) and the simulated 2^27 - 1. Only sizes are computed, nothing is allocated.
Needs a C++ compiler.
"""

import shutil
import subprocess

import pytest

from tests.test_prefill_decode_kernel_contracts import ROOT, block

BACKEND = ROOT / "overlay/mlx/backend/omarchy"

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="requires a C++ compiler")

DRIVER = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

using VkDeviceSize = uint64_t;
struct VulkanBuffer {
  int buffer{0};
  size_t size{0}, bind_size{0};
};
struct ComputeBinding {
  int buffer;
  VkDeviceSize offset, range;
  const void* owner{nullptr};
  VkDeviceSize tracked_offset{0}, tracked_end{0};
};
struct array {
  VulkanBuffer* block;
  int64_t start; // bytes
  std::vector<int32_t> dims;
  std::vector<int64_t> steps;
  size_t item;
  struct Handle {
    VulkanBuffer* block;
    void* ptr() const { return block; }
  };
  Handle buffer() const { return {block}; }
  int64_t offset() const { return start; }
  int ndim() const { return static_cast<int>(dims.size()); }
  const std::vector<int32_t>& shape() const { return dims; }
  const std::vector<int64_t>& strides() const { return steps; }
  size_t itemsize() const { return item; }
};

#include "backend.inc"

std::map<std::string, uint64_t> broken;

void check(uint64_t limit, size_t asked, size_t allocated) {
  VulkanBuffer block{0, allocated, storage_bind_size(asked, allocated, limit)};
  const size_t item = asked % 4 == 0 ? 4 : 1;
  const int64_t items = asked / item;
  // Two rows that overlap or leave a gap, so that no dimension passes 2^31 - 1. They reach every end exactly.
  const int32_t row = static_cast<int32_t>(std::min<int64_t>(items, 1 << 30));
  const array whole{&block, 0, {2, row}, {items - row, 1}, item};
  const array first{&block, 0, {1}, {1}, item};
  const array last{&block, static_cast<int64_t>(asked - item), {1}, {1}, item};
  const uint64_t loads_end = (asked + 15) / 16 * 16;
  for (const array& view : {whole, first, last}) {
    const ComputeBinding b = binding(view);
    const bool bound = b.range <= limit; // dispatch_compute_pipeline refuses the rest
    broken["range past the block"] += b.range > allocated;
    broken["range is no whole number of words"] += b.range % 4 != 0;
    broken["a block that fits is not bound whole"] += allocated <= limit && b.range != allocated;
    broken["array over the limit is bound"] += asked > limit && bound;
    broken["array that fits is refused"] += asked <= limit / 16 * 16 && !bound;
    broken["array is cut"] += bound && b.range < asked;
    broken["a 16-byte load at the end of the array is cut"] += bound && b.range < loads_end;
    broken["tracked bytes are not bound"] += bound && b.tracked_end > b.range;
  }
  // A block that still carries the decision made for a smaller array.
  block.bind_size = storage_bind_size(limit / 2, allocated, limit);
  broken["array over the limit is bound in a recycled block"] += asked > limit && binding(whole).range <= limit;
}

int main() {
  uint64_t cases = 0;
  for (uint64_t limit : {(1ull << 27) - 1, 1ull << 27, (1ull << 31) - 1, (1ull << 32) - 1, 1ull << 32}) {
    for (uint64_t sixteenth = 1; sixteenth <= 20; ++sixteenth) {
      for (int64_t near = -40; near <= 40; ++near) {
        const size_t asked = (limit + 1) / 16 * sixteenth + near;
        const size_t fresh = round_size(asked);
        // Its own bin, and larger blocks that the cache can hand out again.
        for (size_t allocated : {fresh, round_size(fresh + fresh / 4), round_size(2 * fresh)}) {
          check(limit, asked, allocated);
          ++cases;
        }
      }
    }
  }
  std::cout << cases << "\n";
  for (const auto& [what, count] : broken) {
    if (count) {
      std::cout << what << ": " << count << "\n";
    }
  }
}
"""


def pieces():
    """The backend code that the driver runs."""
    allocator = (BACKEND / "allocator.cpp").read_text(encoding="utf-8")
    header = (BACKEND / "allocator.h").read_text(encoding="utf-8")
    encoder = (BACKEND / "encoder.h").read_text(encoding="utf-8")
    tracker = (BACKEND / "dep_tracker.h").read_text(encoding="utf-8")
    sizes = [line for line in allocator.splitlines() if line.startswith("constexpr size_t k") and line.endswith(";")]
    return "\n".join([
        *sizes,
        block(allocator, "size_t round_size(size_t size) {"),
        block(header, "constexpr size_t storage_bind_size("),
        block(tracker, "inline std::pair<VkDeviceSize, VkDeviceSize> view_hazard_window("),
        block(encoder, "inline ComputeBinding binding(const array& value) {"),
    ])


def broken(directory, code):
    """What does not hold, with the number of bindings where it does not."""
    (directory / "backend.inc").write_text(code, encoding="utf-8")
    (directory / "driver.cpp").write_text(DRIVER, encoding="utf-8")
    subprocess.run(["c++", "-std=c++20", "-O1", "driver.cpp", "-o", "driver"], cwd=directory, check=True)
    ran = subprocess.run([directory / "driver"], capture_output=True, text=True, check=True)
    cases, *problems = ran.stdout.splitlines()
    assert int(cases) == 5 * 20 * 81 * 3
    return dict(problem.split(": ") for problem in problems)


def test_every_array_that_fits_is_bound_with_the_loads_at_its_end(tmp_path):
    assert broken(tmp_path, pieces()) == {}


FAULTS = {
    # The bug that #711 fixed. Software Vulkan does not enforce the range, so only this test sees it.
    "only the view": ("hi > buffer->bind_size ? buffer->size : buffer->bind_size",
                      "buffer->size > buffer->bind_size ? hi : buffer->bind_size", "array is cut"),
    "whole block": ("? most : allocated;", "? allocated : allocated;", "array that fits is refused"),
    "only the request": ("? most : allocated;", "? requested : allocated;", "a 16-byte load at the end of the array is cut"),
    "request ignored": ("allocated > limit && requested <= most", "allocated > limit", "array over the limit is bound"),
    "always the limit": ("allocated > limit && requested <= most", "requested <= most", "range past the block"),
    "hazard check dropped": ("hi > buffer->bind_size ? buffer->size : buffer->bind_size", "buffer->bind_size",
                             "array over the limit is bound in a recycled block"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_is_seen(tmp_path, fault):
    old, new, seen = FAULTS[fault]
    code = pieces()
    assert code.count(old) == 1, f"stale fault: {old!r}"
    assert seen in broken(tmp_path, code.replace(old, new))
