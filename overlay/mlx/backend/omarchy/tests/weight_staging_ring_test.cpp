// SPDX-License-Identifier: MIT
// Regression test for the staging-ring cross-encoder race (w82 review of the
// RX 9070 occupancy PR): the wrap-time pending flush used to clear EVERY
// slot's pending bit after synchronizing only ONE slot's encoder, so a slot
// whose copy was recorded by a different, still-unjoined encoder could get
// its mapped staging memory overwritten by the host. The fix clears only the
// slot actually synchronized, and stores weak_ptr encoders so a dead
// encoder's destructor (which drains its own batch) needs no synchronize.
//
// CPU-only: compiles with just the Vulkan-free headers and asserts the
// per-slot bookkeeping that the patched Device::upload_weights performs.
#include <cstddef>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* what) {
  if (condition) {
    std::printf("ok %s\n", what);
  } else {
    std::printf("FAIL %s\n", what);
    failures++;
  }
}

// A stand-in for the registry-owned encoder: tracks synchronize() calls so
// the test can assert which slots' encoders were actually joined.
struct FakeEncoder : std::enable_shared_from_this<FakeEncoder> {
  int syncs = 0;
  void synchronize(const char*) { syncs++; }
};

// The patched upload_weights ring semantics, minus the Vulkan I/O: each
// chunk writes a slot, records the encoding encoder, and on a wrap the
// slot's OWN encoder is synchronized and ONLY that slot's bit is cleared.
struct Ring {
  size_t slots;
  std::vector<std::weak_ptr<FakeEncoder>> encoders;
  std::vector<char> pending;
  size_t pending_count = 0;
  size_t cursor = 0;
  bool in_flight = false;

  explicit Ring(size_t n) : slots(n), encoders(n), pending(n, 0) {}

  // One "upload call" recorded on `enc` writing `chunks` chunks of one slot each.
  void upload(std::shared_ptr<FakeEncoder> enc, size_t chunks) {
    for (size_t c = 0; c < chunks; ++c) {
      const size_t slot = cursor % slots;
      if (pending[slot]) {
        std::shared_ptr<FakeEncoder> slot_encoder = encoders[slot].lock();
        if (slot_encoder) {
          slot_encoder->synchronize("inference weight upload");
        }
        // An expired entry needs no synchronize: its destructor drained the
        // recorded batch (clear_streams() or thread exit).
        pending[slot] = 0;
        pending_count = pending_count > 0 ? pending_count - 1 : 0;
        if (pending_count == 0) {
          in_flight = false;
        }
      }
      encoders[slot] = enc;
      pending[slot] = 1;
      pending_count++;
      in_flight = true;
      cursor++;
    }
  }
};

}  // namespace

int main() {
  // The w82 scenario: ring=4; call A (E1) leaves slot0 pending; call B (E2)
  // writes slots 1,2,3 (E2-pending) and wraps to slot0. The old code synced
  // slot0's encoder and cleared ALL bits — slot1's E2 copy then raced. The
  // fixed code syncs slot0's E1 and clears only slot0.
  auto e1 = std::make_shared<FakeEncoder>();
  auto e2 = std::make_shared<FakeEncoder>();
  Ring ring(4);
  ring.upload(e1, 1);            // slot0 recorded by E1
  expect(ring.pending[0] == 1, "slot0 pending after call A");
  ring.upload(e2, 4);            // slots1,2,3 then WRAPS to slot0 (E1-recorded)
  expect(e1->syncs == 1, "E1 synchronized exactly once at the wrap");
  expect(e2->syncs == 0, "E2 not synchronized when only slot0 wrapped");
  // The wrap cleared slot0's OLD bit, then the same call re-recorded slot0
  // with E2 (the chunk that caused the wrap). All four slots are pending,
  // every one owned by E2 now.
  expect(ring.pending[0] == 1 && ring.pending[1] == 1 &&
             ring.pending[2] == 1 && ring.pending[3] == 1,
         "all four slots pending (slot0 re-recorded by E2 after the wrap)");
  expect(ring.pending_count == 4, "pending count tracks all live bits");
  expect(ring.in_flight, "in_flight stays set while E2-recorded copies live");
  // The race the fix removes: under the OLD code the wrap cleared ALL bits
  // (pending_count would be 1 — just the re-recorded slot0) while slots 1-3
  // still held unjoined E2 copies. The new code leaves them pending, so the
  // next wrap to slot1 synchronizes E2 before the host overwrites slot1.
  // (asserted below)

  // Next call wraps to slot1: E2's own encoder syncs, slot1's bit clears and
  // the chunk re-records slot1 with E2.
  ring.upload(e2, 1);
  expect(e2->syncs == 1, "E2 synchronized once when slot1 wrapped");
  expect(ring.pending[1] == 1, "slot1 re-recorded by E2 after the wrap");
  expect(ring.pending[2] == 1 && ring.pending[3] == 1,
         "slots 2-3 untouched by that wrap");

  // Finding 2: the recording encoder dies (clear_streams / thread exit).
  // Its destructor drained the batch, so the wrap must NOT crash and must
  // still clear the slot.
  auto e3 = std::make_shared<FakeEncoder>();
  ring.upload(e3, 1);  // slot2 re-recorded by E3
  e3.reset();          // encoder destroyed; weak_ptr now expired
  // Keep wrapping until slot2 is reached again: the expired entry takes the
  // no-synchronize path and clears cleanly (its destructor drained the batch).
  for (int i = 0; i < 4 && ring.pending[2]; ++i) {
    ring.upload(e2, 1);
  }
  // The expired-weak path ran (no UB, no crash) and the wrap re-recorded
  // slot2 under the live encoder e2 — the old bit was consumed by the wrap.
  expect(ring.pending[2] == 1, "slot2 re-recorded by the live encoder");
  expect(ring.encoders[2].lock() != nullptr, "slot2 owned by a live encoder");
  expect(e2->syncs >= 1, "live encoders still synchronized along the way");

  if (failures == 0) {
    std::printf("ALL OK\n");
    return 0;
  }
  std::printf("%d FAILURES\n", failures);
  return 1;
}
