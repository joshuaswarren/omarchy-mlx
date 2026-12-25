"""The 16-byte grid that binding() and storage_bind_size() keep at the 2 GiB binding boundary, without a GPU or 2 GiB of memory.

Kernels issue vec4 loads: through an array's last byte the widest load ends one 16-byte unit past
it. So the bind limit is counted in whole 16-byte units — on Honeykrisp maxStorageBufferRange is
2^31 - 1, so the last whole unit ends at 2^31 - 16 — and the contract is:

- an array that ends at or before that unit is bound exactly to it, and its last 16-byte load fits;
- an array or a view whose last 16-byte load crosses that unit takes the whole block, so
  dispatch_compute_pipeline refuses it by name; nothing short is ever accepted;
- a block at or under the limit is bound whole;
- allocator round_size()'s bin over the boundary never leaks into the binding: the PR's 4,054-row
  bf16 logits block (2,013,378,560 bytes) bins to exactly 2 GiB, over the limit while the array and
  its last 16-byte load are not.

binding() (encoder.h), storage_bind_size() and round_size() (allocator) and view_hazard_window()
(dep_tracker.h) are cut out of the backend and run on sizes one page below and +/-48 bytes around
the last whole unit for limits 2^31 - 1 (Apple), 2^32 - 1 (RADV) and the simulated 2^27 - 1. Only
sizes are computed, nothing is allocated. Needs a C++ compiler.
"""

import shutil
import subprocess

import pytest

from tests.test_storage_bind_size import pieces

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

// The whole contract lives on 16-byte units: the widest load the kernels issue
// is a vec4, and through an array's last byte it ends one unit past it.
constexpr size_t kUnit = 16;

size_t loads_end(size_t bytes) { return (bytes + kUnit - 1) / kUnit * kUnit; }

void check(uint64_t limit, size_t asked, size_t allocated) {
  // The last whole 16-byte unit the limit allows, recomputed here so that a
  // fault in storage_bind_size's own grid cannot hide from this driver.
  const size_t most = limit & ~size_t{kUnit - 1};
  VulkanBuffer block{0, allocated, storage_bind_size(asked, allocated, limit)};
  const size_t item = asked % 4 == 0 ? 4 : 1;
  const int64_t items = asked / item;
  // Two rows that overlap or leave a gap, so that no dimension passes 2^31 - 1. They reach every end exactly.
  const int32_t row = static_cast<int32_t>(std::min<int64_t>(items, 1 << 29));
  const array whole{&block, 0, {2, row}, {items - row, 1}, item};
  const array first{&block, 0, {1}, {1}, item};
  const array last{&block, static_cast<int64_t>(asked - item), {1}, {1}, item};
  const size_t end = loads_end(asked);
  // One 16-byte unit ending exactly at the clipped limit, and the same unit
  // shifted one byte later: its load crosses the limit.
  const array at_limit{&block, static_cast<int64_t>(most - kUnit), {kUnit}, {1}, size_t{1}};
  const array straddle{&block, static_cast<int64_t>(most - kUnit + 1), {kUnit}, {1}, size_t{1}};
  // The widest load through the array's last byte.
  const array tail{&block, static_cast<int64_t>(end - kUnit), {kUnit}, {1}, size_t{1}};

  std::vector<const array*> views = {&whole, &first, &last, &tail};
  if (most <= allocated) {
    views.push_back(&at_limit);
  }
  if (most + 1 <= allocated) {
    views.push_back(&straddle);
  }
  for (const array* view : views) {
    const ComputeBinding b = binding(*view);
    const bool accepted = b.range <= limit; // what dispatch_compute_pipeline accepts
    broken["range past the block"] += b.range > allocated;
    broken["a block that fits is not bound whole"] += allocated <= limit && b.range != allocated;
    broken["tracked bytes are not bound"] += accepted && b.tracked_end > b.range;
    // A view whose last byte sits on the clipped limit is bound; one whose
    // last 16-byte load crosses it takes the whole block and is refused.
    broken["a view at the clipped limit is refused"]
        += allocated > limit && asked <= most && b.tracked_end == most && !accepted;
    broken["a view past the clipped limit is accepted"]
        += allocated > limit && b.tracked_end > most && accepted;
    // An accepted binding over an over-limit block is exactly on the grid.
    broken["an accepted binding leaves the 16-byte grid"]
        += allocated > limit && accepted && b.range % kUnit != 0;
  }

  const ComputeBinding wb = binding(whole);
  const bool wbound = wb.range <= limit;
  broken["array that fits the 16-byte grid is refused"] += asked <= most && !wbound;
  broken["array over the limit is bound"] += asked > limit && wbound;
  // The gray zone: the array ends in the last 15 bytes below the limit, where
  // its last 16-byte load would cross it. The whole block is bound, so the
  // dispatch refuses it by name; no short range is ever accepted.
  broken["a gray-zone array is accepted"]
      += allocated > limit && asked > most && asked <= limit && wbound;
  broken["a gray-zone array is not bound whole"]
      += allocated > limit && asked > most && asked <= limit && wb.range != allocated;
  // The fitting side ends exactly at the last whole unit: never a unit less,
  // never a byte more.
  broken["the clipped binding is not the last whole unit"]
      += allocated > limit && asked <= most && wb.range != most;
  broken["a 16-byte load at the end of the array is cut"] += wbound && wb.range < end;
  broken["array is cut"] += wbound && wb.range < asked;

  // A block that still carries the decision made for a smaller array:
  // binding() must notice the array reaches past it and refuse whole instead.
  block.bind_size = storage_bind_size(most / 2, allocated, limit);
  broken["a stale small decision binds an over-limit array"]
      += asked > limit && binding(whole).range <= limit;
}

int main() {
  uint64_t cases = 0;
  // 2^31 - 1: Honeykrisp reports this maxStorageBufferRange (32-bit storage
  // offsets). 2^32 - 1: RADV. 2^27 - 1: the simulator's storage-range-below-bin
  // profile, the same edge one bin wide, without 2 GiB.
  for (uint64_t limit : {(1ull << 27) - 1, (1ull << 31) - 1, (1ull << 32) - 1}) {
    const size_t most = limit & ~size_t{15};
    // A page below the boundary: the last place where a realistic block — the
    // page round of the request — still fits the limit, so the fitting side of
    // the contract is exercised on real allocator shapes too.
    auto for_near = [&](int64_t near) {
      const size_t asked = static_cast<size_t>(static_cast<int64_t>(most) + near);
      const size_t fresh = round_size(asked);
      // Blocks the allocator really hands out: its own bin of the request, the
      // page round, a larger bin, and larger blocks that the cache can hand
      // out again — including the last whole unit and one past it. Not the
      // limit itself: no round_size output is 2^31 - 1, and there an array in
      // the last 15 bytes would load past its own allocation.
      for (size_t allocated :
           {fresh, (asked + 4095) / 4096 * 4096, round_size(fresh + fresh / 4),
            round_size(2 * fresh), most, static_cast<size_t>(limit) + 16,
            static_cast<size_t>((1ull << 31) + (1ull << 20))}) {
        if (allocated < asked) {
          continue; // the allocator never hands out a block smaller than the request
        }
        check(limit, asked, allocated);
        ++cases;
      }
    };
    for (int64_t near : {-4097, -4096, -4095}) {
      for_near(near);
    }
    for (int64_t near = -48; near <= 48; ++near) {
      for_near(near);
    }
  }

  // The case the PR fixes: 4,054 rows of bf16 logits at vocabulary 248,320 —
  // 2,013,378,560 bytes — whose allocator bin is exactly 2 GiB: over the
  // 2^31 - 1 binding limit, while the array and its last 16-byte load are not.
  {
    const uint64_t limit = (1ull << 31) - 1;
    const size_t most = limit & ~size_t{15};
    const size_t asked = size_t{4054} * 248320 * 2;
    const size_t allocated = round_size(asked);
    broken["the logits bin is not 2 GiB"] += allocated != (1ull << 31);
    VulkanBuffer block{0, allocated, storage_bind_size(asked, allocated, limit)};
    const array whole{&block, 0, {4054, 248320}, {248320, 1}, size_t{2}};
    const array tail{&block, static_cast<int64_t>(loads_end(asked) - kUnit), {kUnit}, {1}, size_t{1}};
    const array at_limit{&block, static_cast<int64_t>(most - kUnit), {kUnit}, {1}, size_t{1}};
    const array straddle{&block, static_cast<int64_t>(most - kUnit + 1), {kUnit}, {1}, size_t{1}};
    for (const array* view : {&whole, &tail, &at_limit, &straddle}) {
      const ComputeBinding b = binding(*view);
      const bool accepted = b.range <= limit;
      broken["the logits array is refused"] += view == &whole && !accepted;
      broken["the logits binding is not the last whole unit"]
          += view == &whole && b.range != (1ull << 31) - 16;
      broken["the logits array's last 16-byte load is cut"]
          += view == &whole && accepted && b.range < loads_end(asked);
      broken["the logits tail vec4 is cut"] += view == &tail && accepted && b.range < loads_end(asked);
      broken["the logits unit at the limit is refused"] += view == &at_limit && !accepted;
      broken["the logits straddling unit is accepted"] += view == &straddle && accepted;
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

_PAGE = 4096
_BIN_THRESHOLD = 1 << 20
_SUB_BINS_PER_OCTAVE = 8


def _round_size(size):
    """The allocator's bin, as allocator.cpp computes it — for the case grid only."""
    if size <= _PAGE:
        return _PAGE
    if size > _BIN_THRESHOLD:
        octave = 1 << (size.bit_length() - 1)
        step = octave // _SUB_BINS_PER_OCTAVE
        return step * ((size + step - 1) // step)
    return _PAGE * ((size + _PAGE - 1) // _PAGE)


def _expected_cases():
    """The driver's grid: three limits, sizes one page below and +/-48 bytes around the last whole unit, the blocks the allocator hands out."""
    cases = 0
    for limit in ((1 << 27) - 1, (1 << 31) - 1, (1 << 32) - 1):
        most = limit & ~15
        for near in (-4097, -4096, -4095, *range(-48, 49)):
            asked = most + near
            fresh = _round_size(asked)
            for allocated in (
                fresh,
                (asked + _PAGE - 1) // _PAGE * _PAGE,
                _round_size(fresh + fresh // 4),
                _round_size(2 * fresh),
                most,
                limit + 16,
                (1 << 31) + (1 << 20),
            ):
                cases += allocated >= asked
    return cases


def broken(directory, code):
    """What does not hold, with the number of bindings where it does not."""
    (directory / "backend.inc").write_text(code, encoding="utf-8")
    (directory / "driver.cpp").write_text(DRIVER, encoding="utf-8")
    subprocess.run(["c++", "-std=c++20", "-O1", "driver.cpp", "-o", "driver"], cwd=directory, check=True)
    ran = subprocess.run([directory / "driver"], capture_output=True, text=True, check=True)
    cases, *problems = ran.stdout.splitlines()
    assert int(cases) == _expected_cases()
    return dict(problem.split(": ") for problem in problems)


def test_the_16_byte_grid_holds_at_every_binding_limit(tmp_path):
    assert broken(tmp_path, pieces()) == {}


FAULTS = {
    # The grid must clip to whole 16-byte units, not to the raw limit: a range
    # ending inside the last unit cuts the vec4 load through it.
    "raw limit": (
        "const size_t most = limit & ~uint64_t{15};",
        "const size_t most = limit;",
        "a gray-zone array is accepted",
    ),
    # The unit is 16 bytes: a 32-byte grid refuses arrays that fit.
    "doubled unit": (
        "const size_t most = limit & ~uint64_t{15};",
        "const size_t most = limit & ~uint64_t{31};",
        "array that fits the 16-byte grid is refused",
    ),
    # One unit low: the clipped binding stops a unit before the last whole one.
    "unit short": (
        "const size_t most = limit & ~uint64_t{15};",
        "const size_t most = (limit & ~uint64_t{15}) - 16;",
        "the clipped binding is not the last whole unit",
    ),
    # The fitting side is inclusive: an array of exactly the last whole unit binds.
    "exclusive fit": (
        "allocated > limit && requested <= most",
        "allocated > limit && requested < most",
        "array that fits the 16-byte grid is refused",
    ),
    # A block at or under the limit is bound whole, never clipped to the grid.
    "fits check dropped": (
        "allocated > limit && requested <= most",
        "requested <= most",
        "a block that fits is not bound whole",
    ),
    # The bug that #711 fixed. Software Vulkan does not enforce the range, so only this test sees it.
    "only the view": (
        "hi > buffer->bind_size ? buffer->size : buffer->bind_size",
        "buffer->size > buffer->bind_size ? hi : buffer->bind_size",
        "the clipped binding is not the last whole unit",
    ),
    # binding() must refuse whole when the array reaches past a stale bind_size.
    "hazard check dropped": (
        "hi > buffer->bind_size ? buffer->size : buffer->bind_size",
        "buffer->bind_size",
        "a view past the clipped limit is accepted",
    ),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_planted_fault_is_seen(tmp_path, fault):
    old, new, seen = FAULTS[fault]
    code = pieces()
    assert code.count(old) == 1, f"stale fault: {old!r}"
    assert seen in broken(tmp_path, code.replace(old, new))
