// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Focused runtime tests for the Omarchy Vulkan backend slice:
//   1. discovery classification (supported / unsupported hardware),
//   2. device selection through the MLX device model,
//   3. a real Vulkan buffer round trip through the encoder,
//   4. event lifetime, cross-stream ordering, handler-only commits, and
//      the completion-wait drain join when the dispatcher thread wins the
//      pending_ race,
//   5. temporary ownership across asynchronous (handler-free) completion,
//   6. device_info reference stability under concurrent access,
//   7. measured concurrency of independent streams on a hardware GPU,
//   8. fresh-process device reopen and bounded failed-submit errors,
//      proven in process-isolated child runs,
// 10. safe command-buffer reuse across many asynchronous commits.
// 11. in-order-stream contract: a small eager output crosses deep
//     submit boundaries into a later consumer dispatch.
// 12. a no-progress watchdog throw unwinds through FULL process teardown
//     (encoder and device destruction) without crashing, in a
//     process-isolated child run.
// 13. dependency-gated barriers (MLX_OMARCHY_GATED_BARRIERS): RAW, WAW,
//     and WAR chains on one buffer hold their values with the gate on,
//     hazard pairs emit, disjoint pairs skip.
//
// The suite needs MLX_BUILD_OMARCHY=ON and compiles against Vulkan 1.3
// headers (the Honeykrisp driver id is pinned in device.h). Round-trip and
// device-selection tests need a qualifying Vulkan device; on non-Omarchy
// machines set MLX_OMARCHY_ALLOW_NON_APPLE=1 to exercise them against a
// development driver (reported as dev-only by mlx-omarchy-info).

#define DOCTEST_CONFIG_IMPLEMENT
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include "doctest/doctest.h"
#include "mlx/backend/cpu/device_info.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/allocator.h"
#include "mlx/backend/omarchy/cpu_pd_hold.h"
#include "mlx/backend/omarchy/cpu_uclamp.h"
#include "mlx/backend/omarchy/honeykrisp_identity.h"
#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/gather_tile_policy.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/fused_chain.h"
#include "mlx/backend/omarchy/sdpa_verify_rows.h"
#include "mlx/backend/omarchy/trace.h"
#include "mlx/backend/omarchy/vulkan.h"
#include "mlx/device.h"
#include "mlx/export.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/scheduler.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

omarchy::DeviceSupport classify(
    const char* name,
    uint32_t vendor_id,
    uint32_t api_version,
    int32_t driver_id,
    bool allow_non_apple) {
  VkPhysicalDeviceProperties props{};
  std::strncpy(props.deviceName, name, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
  props.vendorID = vendor_id;
  props.deviceID = 0x6001;
  props.apiVersion = api_version;
  return omarchy::classify_physical_device(props, driver_id, allow_non_apple);
}

void skip(const char* reason) {
  std::cout << "Skipping: " << reason << "\n";
}

// --- Process-isolated failure-mode scenarios ------------------------------
//
// The parent test re-execs this same binary with MLX_OMARCHY_TEST_CHILD set.
// The child runs one scenario from a fresh process (fresh Vulkan discovery
// and a fresh VkDevice) and exits with a code the parent asserts on. This
// isolates wedged queues and device teardown from the test process, per the
// hardware-safety rules in AGENTS.md.

int run_child_scenario(const std::string& mode) {
  if (!gpu::is_available()) {
    return 77;
  }
  if (mode == "reopen") {
    // Fresh process: discovery, VkDevice creation, work, and full teardown.
    auto& dev = omarchy::device(0);
    if (dev.handle() == VK_NULL_HANDLE || dev.queue() == VK_NULL_HANDLE) {
      return 1;
    }
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buf = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    enc.fill_buffer(p->buffer, 0x2a, 4096);
    enc.commit();
    enc.synchronize();
    auto* words = static_cast<uint32_t*>(p->data);
    for (size_t i = 0; i < 4096 / sizeof(uint32_t); ++i) {
      if (words[i] != 0x2a) {
        omarchy::allocator().free(buf);
        return 2;
      }
    }
    omarchy::allocator().free(buf);
    std::cout << "[child/reopen] fresh process device reopen ok\n";
    return 0;
  }
  if (mode == "poll_env") {
    // Initialize the device, then report HK_SUBMIT_POLL_US as the process sees it.
    const char* out_path = std::getenv("MLX_OMARCHY_TEST_OUT");
    if (out_path == nullptr) {
      return 2;
    }
    bool ok = gpu::is_available();
    const char* v = std::getenv("HK_SUBMIT_POLL_US");
    std::ofstream f(out_path);
    f << "available=" << (ok ? 1 : 0) << "\n" << "poll=" << (v == nullptr ? "(unset)" : v) << "\n";
    return 0;
  }
  if (mode == "cache_limit_env") {
    // Construct the allocator under whatever MLX_OMARCHY_CACHE_LIMIT_MB
    // the parent exported, then report the resulting host-route limit.
    const char* out_path = std::getenv("MLX_OMARCHY_TEST_OUT");
    if (out_path == nullptr) {
      return 2;
    }
    auto& alloc = omarchy::allocator();
    std::ofstream f(out_path);
    f << "cache_limit=" << alloc.get_cache_limit() << "\n";
    return 0;
  }
  if (mode == "bounded_submit") {
    // Queue a wait that can never be satisfied, then block on completion.
    // The submit must return control with a typed Omarchy error instead of
    // hanging forever (plan R16). No CPU rescue is attempted for a hung GPU.
    Stream a = new_stream(Device::gpu);
    Stream b = new_stream(Device::gpu);
    Event e{a};
    e.set_value(42);
    auto& enc = omarchy::get_command_encoder(b);
    e.wait(b);
    auto buf = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    enc.fill_buffer(p->buffer, 1, 4096);
    enc.commit();
    auto t0 = std::chrono::steady_clock::now();
    try {
      enc.synchronize();
      std::cout << "[child/bounded_submit] ERROR: hung submit never threw\n";
      omarchy::allocator().free(buf);
      return 3;
    } catch (const std::exception& ex) {
      auto elapsed = std::chrono::steady_clock::now() - t0;
      std::string msg = ex.what();
      std::cout << "[child/bounded_submit] typed error: " << msg << "\n";
      if (msg.find("[omarchy]") == std::string::npos) {
        omarchy::allocator().free(buf);
        return 4;
      }
      if (msg.find("no CPU fallback") == std::string::npos) {
        omarchy::allocator().free(buf);
        return 5;
      }
      // The recovery ladder spends up to two full no-progress windows
      // (kick+resubmit rounds) before the budget-exhausted throw, so the
      // designed worst case at the default 10 s window is ~30 s; the
      // bounded-error contract this child tests is that the error EXISTS
      // and is typed, not that it races the old single-window latency.
      if (elapsed > std::chrono::seconds(60)) {
        omarchy::allocator().free(buf);
        return 6;
      }
      // _Exit skips destruction on purpose: the queue keeps the wedged
      // submission, so teardown would block. The parent bounds this child.
      std::_Exit(0);
    }
  }
  if (mode == "progressing_long") {
    // Run a submission long enough to exceed the no-progress interval
    // while keeping the timeline counter advancing. Old behavior with
    // the 10 s wall cap failed by name after exactly 10 s regardless
    // of counter motion; new behavior completes successfully because
    // the watchdog only fires when no progress is observed. To force a
    // multi-second-but-progressing submission on a software renderer
    // we issue a sequence of batches whose combined wall time crosses
    // the watchdog interval; the per-batch signal keeps the counter
    // moving, so the watchdog never trips.
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "500000000", 1); // 500 ms
    auto buf = omarchy::allocator().malloc(64u << 20); // 64 MiB
    auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    auto t0 = std::chrono::steady_clock::now();
    try {
      // Issue several batches so the per-batch signal keeps the
      // counter advancing while the total wall crosses 2 s. Each
      // fill is large enough to keep the GPU busy for a measurable
      // interval even on llvmpipe.
      // 36 batches at 64 MiB each cross the 2 s no-progress interval
      // on llvmpipe while keeping the per-batch signal moving the
      // counter; the watchdog therefore must not fire even though the
      // total wall time exceeds the interval.
      for (int i = 0; i < 36; ++i) {
        enc.fill_buffer(p->buffer, static_cast<uint32_t>(i + 1), 64u << 20);
        enc.commit();
      }
      enc.synchronize();
      auto elapsed = std::chrono::steady_clock::now() - t0;
      std::cout << "[child/progressing_long] completed in "
                << std::chrono::duration<double>(elapsed).count()
                << " s with no hang\n";
      omarchy::allocator().free(buf);
      std::_Exit(0);
    } catch (const std::exception& ex) {
      std::cout << "[child/progressing_long] FAILED: " << ex.what() << "\n";
      omarchy::allocator().free(buf);
      std::_Exit(7);
    }
  }
  if (mode == "watchdog_teardown") {
    // Fire the no-progress watchdog on a genuinely slow dispatch, catch
    // the typed error, and then exit through FULL process teardown. The
    // setenv lands before any completion wait in this fresh child, so
    // the 1 ns interval is what wait_for_timeline_progress caches. One
    // batch of 64 MiB fills takes well over the 100 ms poll interval on
    // llvmpipe, so the watchdog fires on real in-flight work (the same
    // misclassification a jumbo prefill hits); on fast hardware the
    // fills complete inside the first poll and the child still asserts
    // clean teardown after a successful join. A
    // process that hit a wedge must be restarted before its output is
    // trusted, so the contract under test is exit 0 through teardown,
    // not same-device recovery. The allocation is leaked on purpose:
    // the fill is still executing, and a cache-free would hand that
    // memory back while the queue is writing it.
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "1", 1);
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buf = omarchy::allocator().malloc(64u << 20);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    for (int i = 0; i < 16; ++i) {
      enc.fill_buffer(p->buffer, static_cast<uint32_t>(i + 1), 64u << 20);
    }
    enc.commit();
    try {
      enc.synchronize();
      std::cout << "[child/watchdog_teardown] submit completed before the"
                   " watchdog fired; teardown is the assertion\n";
      return 0;
    } catch (const std::exception& ex) {
      std::string msg = ex.what();
      std::cout << "[child/watchdog_teardown] typed error: " << msg << "\n";
      if (msg.find("[omarchy]") == std::string::npos) {
        return 8;
      }
      if (msg.find("no CPU fallback") == std::string::npos) {
        return 9;
      }
      return 0;
    }
  }
  if (mode == "cpu_event_signal_first" || mode == "cpu_event_wait_first") {
    if (!cpu::is_available()) {
      return 77;
    }
    const bool wait_first = mode == "cpu_event_wait_first";
    const uint32_t expected = wait_first ? 0xa5a5a5a5u : 0x5a5a5a5au;
    Stream producer = new_stream(Device::cpu);
    Stream consumer = new_stream(Device::gpu);
    auto src = omarchy::allocator().malloc(4096);
    auto dst = omarchy::allocator().malloc(4096);
    auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
    auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());
    std::memset(src_buf->data, 0, 4096);
    std::memset(dst_buf->data, 0, 4096);

    std::promise<void> release_producer;
    std::shared_future<void> released = release_producer.get_future().share();
    scheduler::enqueue(producer, [src_buf, released, expected]() {
      released.wait();
      std::fill_n(static_cast<uint32_t*>(src_buf->data), 1024, expected);
    });

    auto& encoder = omarchy::get_command_encoder(consumer);
    {
      Event produced{producer};
      produced.set_value(1);
      if (!wait_first) {
        produced.signal(producer);
      }
      produced.wait(consumer);
      if (wait_first) {
        produced.signal(producer);
      }
      encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, 4096);
    }
    encoder.commit();

    std::atomic<bool> consumer_returned{false};
    std::thread waiter([&]() {
      encoder.synchronize();
      consumer_returned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool returned_before_release = consumer_returned.load();
    release_producer.set_value();
    waiter.join();
    synchronize(producer);

    auto* words = static_cast<uint32_t*>(dst_buf->data);
    const bool correct = words[0] == expected && words[1023] == expected;
    omarchy::allocator().free(src);
    omarchy::allocator().free(dst);
    if (returned_before_release) {
      return 20;
    }
    if (!consumer_returned.load()) {
      return 21;
    }
    return correct ? 0 : 22;
  }
  if (mode == "reused_slot_blocked_dependency") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "200000000", 1);
    setenv("MLX_OMARCHY_MAX_WALL_NS", "5000000000", 1);
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buffer = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buffer.ptr());
    for (int i = 0; i < 8; ++i) {
      enc.fill_buffer(p->buffer, static_cast<uint32_t>(i), 4096);
      enc.commit();
    }
    enc.synchronize();

    Event unsignaled{new_stream(Device::gpu)};
    unsignaled.set_value(42);
    unsignaled.wait(s);
    enc.fill_buffer(p->buffer, 99, 4096);
    try {
      enc.synchronize();
      std::_Exit(33);
    } catch (const std::exception& ex) {
      std::string message = ex.what();
      std::cout << "[child/reused_slot_blocked_dependency] " << message
                << std::endl;
      std::_Exit(
          message.find("failed to advance") != std::string::npos ? 0 : 34);
    }
  }
  if (mode == "late_reused_event_publication") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "1", 1);
    setenv("MLX_OMARCHY_MAX_WALL_NS", "30000000000", 1);
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buffer = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buffer.ptr());
    Event event{s};
    event.set_value(1);
    enc.fill_buffer(p->buffer, 1, 4096);
    event.signal(s);
    event.wait();

    constexpr int kSize = 1024;
    auto x = ones({kSize, kSize}, float32, s);
    auto y = matmul(x, x, s);
    y.eval();

    event.set_value(2);
    std::atomic<bool> waiter_started{false};
    std::string wait_error;
    std::thread waiter([&]() {
      waiter_started.store(true, std::memory_order_release);
      try {
        event.wait();
      } catch (const std::exception& ex) {
        wait_error = ex.what();
      }
    });
    while (!waiter_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    event.signal(s);
    waiter.join();
    enc.synchronize();
    const auto* values = y.data<float>();
    const bool correct =
        values[0] == kSize && values[y.size() - 1] == kSize;
    omarchy::allocator().free(buffer);
    if (!wait_error.empty()) {
      std::cout << "[child/late_reused_event_publication] " << wait_error
                << std::endl;
      std::_Exit(35);
    }
    std::_Exit(correct ? 0 : 36);
  }
  if (mode == "unrelated_work_event_wait") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "100000000", 1);
    setenv("MLX_OMARCHY_MAX_WALL_NS", "30000000000", 1);
    Stream busy = new_stream(Device::gpu);
    constexpr int kSize = 1024;
    auto x = ones({kSize, kSize}, float32, busy);
    auto y = matmul(x, x, busy);
    y.eval();

    Event unsignaled{new_stream(Device::gpu)};
    unsignaled.set_value(1);
    const auto start = std::chrono::steady_clock::now();
    std::string message;
    try {
      unsignaled.wait();
      std::_Exit(37);
    } catch (const std::exception& ex) {
      message = ex.what();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    omarchy::get_command_encoder(busy).synchronize();
    const auto* values = y.data<float>();
    const bool correct =
        values[0] == kSize && values[y.size() - 1] == kSize;
    const bool bounded = elapsed < std::chrono::milliseconds(600);
    std::cout << "[child/unrelated_work_event_wait] " << message << std::endl;
    std::_Exit(
        correct && bounded &&
                message.find("failed to advance") != std::string::npos
            ? 0
            : 38);
  }
  if (mode == "completed_marker_behind_handler") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "100000000", 1);
    setenv("MLX_OMARCHY_MAX_WALL_NS", "1000000000", 1);
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buffer = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buffer.ptr());
    std::promise<void> handler_started;
    auto started = handler_started.get_future();
    std::promise<void> release_handler;
    auto release = release_handler.get_future().share();
    enc.add_completed_handler([&handler_started, release]() {
      handler_started.set_value();
      release.wait();
    });
    enc.fill_buffer(p->buffer, 1, 4096);
    enc.commit();
    if (started.wait_for(std::chrono::seconds(2)) !=
        std::future_status::ready) {
      std::_Exit(39);
    }

    enc.fill_buffer(p->buffer, 2, 4096);
    enc.commit();
    const uint64_t completed_value = enc.last_submitted_completion();
    auto& device = omarchy::device(s.device.index);
    auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    uint64_t reached = 0;
    while (reached < completed_value &&
           std::chrono::steady_clock::now() < deadline) {
      VKX_CHECK(omarchy::vk::device_table().GetSemaphoreCounterValue(
          device.handle(), device.completions().semaphore(), &reached));
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (reached < completed_value) {
      release_handler.set_value();
      std::_Exit(40);
    }

    Event unsignaled{new_stream(Device::gpu)};
    unsignaled.set_value(42);
    unsignaled.wait(s);
    enc.fill_buffer(p->buffer, 3, 4096);
    const auto start = std::chrono::steady_clock::now();
    std::string message;
    try {
      enc.synchronize();
      release_handler.set_value();
      std::_Exit(41);
    } catch (const std::exception& ex) {
      message = ex.what();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    release_handler.set_value();
    std::cout << "[child/completed_marker_behind_handler] " << message
              << std::endl;
    std::_Exit(
        elapsed < std::chrono::milliseconds(700) &&
                message.find("failed to advance") != std::string::npos
            ? 0
            : 42);
  }
  if (mode == "gpu_event_cpu_signal_progress") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "1", 1);
    setenv("MLX_OMARCHY_MAX_WALL_NS", "30000000000", 1);
    if (!cpu::is_available()) {
      std::_Exit(77);
    }
    Stream gpu_stream = new_stream(Device::gpu);
    Stream cpu_stream = new_stream(Device::cpu);
    Event event{gpu_stream};
    event.wait();

    constexpr int kSize = 1024;
    auto x = ones({kSize, kSize}, float32, gpu_stream);
    auto y = x;
    for (int i = 0; i < 3; ++i) {
      y = matmul(y, x, gpu_stream) / static_cast<float>(kSize);
    }
    y.eval();
    event.set_value(1);
    event.signal(cpu_stream);
    std::string wait_error;
    try {
      event.wait();
    } catch (const std::exception& ex) {
      wait_error = ex.what();
    }
    omarchy::get_command_encoder(gpu_stream).synchronize();
    const auto* values = y.data<float>();
    const bool correct =
        values[0] == 1.0f && values[y.size() - 1] == 1.0f;
    if (!wait_error.empty()) {
      std::cout << "[child/gpu_event_cpu_signal_progress] " << wait_error
                << std::endl;
      std::_Exit(43);
    }
    std::_Exit(correct ? 0 : 44);
  }
  if (mode == "long_matmul_progress") {
    setenv("MLX_OMARCHY_HANG_NO_PROGRESS_NS", "1", 1);
    Stream s = new_stream(Device::gpu);
    set_default_device(Device::gpu);
    set_default_stream(s);
    try {
      constexpr int kSize = 1024;
      auto x = ones({kSize, kSize}, float32, s);
      auto y = matmul(x, x, s);
      y.eval();
      omarchy::get_command_encoder(s).synchronize();
      const auto* values = y.data<float>();
      if (values[0] != kSize || values[y.size() - 1] != kSize) {
        std::_Exit(31);
      }
      std::cout << "[child/long_matmul_progress] valid matmul completed"
                << std::endl;
      std::_Exit(0);
    } catch (const std::exception& ex) {
      std::cout << "[child/long_matmul_progress] " << ex.what()
                << std::endl;
      std::_Exit(32);
    }
  }
  if (mode == "stuck_warning") {
    // Fresh process: the two env knobs are read lazily on this child's
    // first wait, so the 1 s stuck interval and the 3 s wall deadline are
    // what wait_for_timeline_progress caches. The waited value sits above
    // the newest reservation - nothing will ever signal it - which is the
    // silent shape the 2026-10-08 sushi first-forward park hid inside
    // 30-minute tickets: no counter motion, no watchdog STALL line, only
    // a waiter holding the timeline. The stuck-submit diagnostic must
    // fire its named warning (submit_stuck_warnings) BEFORE the wall
    // typed error arrives.
    ::setenv("MLX_OMARCHY_SUBMIT_STUCK_S", "1", 1);
    ::setenv("MLX_OMARCHY_MAX_WALL_NS", "3000000000", 1); // 3 s
    auto& dev = omarchy::device(0);
    Stream s = new_stream(Device::gpu);
    auto& enc = omarchy::get_command_encoder(s);
    auto buf = omarchy::allocator().malloc(4096);
    auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    enc.fill_buffer(p->buffer, 0x2a, 4096);
    enc.commit();
    enc.synchronize(); // healthy wait; must not warn (default interval)
    const uint64_t healthy =
        omarchy::trace::counters().submit_stuck_warnings.load();
    const uint64_t target = dev.completions().last_reserved() + 1000;
    bool threw = false;
    try {
      omarchy::wait_for_timeline_progress(
          dev.handle(),
          dev.completions().semaphore(),
          target,
          &dev.completions(),
          {},
          nullptr);
    } catch (const std::exception& ex) {
      threw = std::string(ex.what()).find("[omarchy]") !=
          std::string::npos;
    }
    omarchy::allocator().free(buf);
    if (!threw) {
      std::cout << "[child/stuck_warning] wall typed error missing\n";
      return 31;
    }
    const uint64_t warned =
        omarchy::trace::counters().submit_stuck_warnings.load();
    if (healthy != 0 || warned < 1) {
      std::cout << "[child/stuck_warning] warned=" << warned
                << " healthy=" << healthy << "\n";
      return 32;
    }
    std::cout << "[child/stuck_warning] warning fired before the wall"
                 " typed error\n";
    return 0;
  }
  if (mode == "staging_pending_shutdown") {
    // Exercise full Runtime::teardown() (via atexit on clean return 0) while a
    // staging transfer fence is still pending, without hanging real hardware.
    // Run a real compute op first so ComputeRuntime has live pipelines and
    // CompletionDispatcher has live timeline semaphore activity.
    set_default_device(Device::gpu);
    Stream s = new_stream(Device::gpu);
    auto x = add(ones({4}, float32, s), ones({4}, float32, s), s);
    x.eval();
    synchronize(s);

    auto& dev = omarchy::device(0);
    auto& alloc = omarchy::allocator();
    constexpr size_t kBytes = 4096;
    std::vector<uint8_t> src(kBytes, 0x5au);

    auto buf = alloc.malloc(kBytes);
    auto* vb = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    if (vb == nullptr) {
      return 51;
    }

    ::setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
    ::setenv("MLX_OMARCHY_TEST_STAGING_FENCE_BUSY", "1", 1);
    std::string msg;
    try {
      dev.upload_host_to_device(vb->buffer, src.data(), kBytes);
      return 52;
    } catch (const std::exception& ex) {
      msg = ex.what();
    }
    if (msg.find("Timeout") == std::string::npos) {
      return 53;
    }

    // Freeing while pinned must quarantine and keep the buffer alive.
    alloc.free(buf);
    alloc.release_quarantine(UINT64_MAX);
    if (!alloc.has_quarantined()) {
      return 54;
    }

    // A follow-up transfer while the fence is still pending must refuse reuse.
    auto buf2 = alloc.malloc(kBytes);
    auto* vb2 = static_cast<omarchy::VulkanBuffer*>(buf2.ptr());
    if (vb2 == nullptr) {
      return 55;
    }
    std::string busy_msg;
    try {
      dev.upload_host_to_device(vb2->buffer, src.data(), kBytes);
      alloc.free(buf2);
      return 56;
    } catch (const std::exception& ex) {
      busy_msg = ex.what();
    }
    alloc.free(buf2);
    if (busy_msg.find("still in flight") == std::string::npos) {
      return 57;
    }

    // Return cleanly (not _Exit) with MLX_OMARCHY_TEST_STAGING_FENCE_BUSY=1
    // still armed so Runtime::teardown() runs via atexit with a still-pending
    // transfer fence and must preserve VkDevice, dependent handles, and
    // VkInstance together without hanging or crashing.
    return 0;
  }
  return 126;
}

struct ChildRun {
  int code;
  bool timed_out;
  bool signaled;
};

ChildRun run_child(const char* mode, int timeout_s) {
  char self[4096];
  ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
  if (n <= 0) {
    return {127, false, false};
  }
  self[n] = '\0';
  pid_t pid = ::fork();
  if (pid == 0) {
    ::setenv("MLX_OMARCHY_TEST_CHILD", mode, 1);
    ::execl(self, self, static_cast<char*>(nullptr));
    ::_exit(127);
  }
  auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
  int status = 0;
  for (;;) {
    pid_t done = ::waitpid(pid, &status, WNOHANG);
    if (done == pid) {
      break;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      return {-1, true, false};
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (WIFEXITED(status)) {
    return {WEXITSTATUS(status), false, false};
  }
  return {-2, false, true};
}

} // namespace

int main(int argc, char** argv) {
  if (const char* mode = std::getenv("MLX_OMARCHY_TEST_CHILD")) {
    return run_child_scenario(mode);
  }
  doctest::Context ctx;
  ctx.applyCommandLine(argc, argv);
  return ctx.run();
}

TEST_CASE("quantized SDPA verify batches rows within the scratch budget") {
  using omarchy::quantized_sdpa_verify_rows;
  constexpr uint64_t range = 1ull << 30;
  CHECK(quantized_sdpa_verify_rows(1, 32, 16, 128, range, true) == 1);
  CHECK(quantized_sdpa_verify_rows(7, 32, 16, 128, range, false) == 7);
  CHECK(quantized_sdpa_verify_rows(64, 32, 16, 128, range, false) == 8);
  CHECK(quantized_sdpa_verify_rows(64, 32, 16, 128, range, true) == 64);

  // A whole row must fit both the descriptor limit and the widening budget.
  constexpr uint64_t row = 32ull * 65 * (256 + 4) * sizeof(float);
  CHECK(quantized_sdpa_verify_rows(19, 32, 65, 256, 10 * row - 1, true) == 8);
  CHECK(quantized_sdpa_verify_rows(19, 32, 65, 256, 10 * row, true) == 10);
  CHECK(quantized_sdpa_verify_rows(19, 32, 65, 256, range, true) == 10);
  CHECK(quantized_sdpa_verify_rows(15, 32, 65, 256, 14 * row, true) == 8);
  CHECK(quantized_sdpa_verify_rows(64, 32, 8192, 256, range, true) == 8);
}

TEST_CASE("discovery classifies supported and unsupported hardware") {
  // kMesaHoneykrispDriverId is pinned in device.h so the suite compiles
  // against Vulkan 1.3 headers that predate the enum entry.
  constexpr auto honeykrisp_id = omarchy::kMesaHoneykrispDriverId;

  SUBCASE("Apple GPU with Honeykrisp driver is supported") {
    auto s = classify(
        "Apple M1 (G13G B1)", 0x106b, VK_API_VERSION_1_3, honeykrisp_id, false);
    CHECK(s.supported);
    CHECK_FALSE(s.non_apple_dev);
    CHECK(s.reason.empty());
  }

  SUBCASE("M1 target is supported by driver identity alone") {
    // Real M1 receipt: vendor 0x10005, name "Apple M1",
    // driverID MESA_HONEYKRISP. Driver id is the authoritative signal.
    auto s =
        classify("Apple M1", 0x10005, VK_API_VERSION_1_3, honeykrisp_id, false);
    CHECK(s.supported);
    CHECK_FALSE(s.non_apple_dev);
  }

  SUBCASE("M4 under Aurora Borealis is supported by driver identity") {
    // aurora-silicon/mesa aurora-wip on the Mac mini M4: vendor 0x10005,
    // name "Apple M4 (G16G 10)", driverID AURORA_BOREALIS (35).
    auto s = classify(
        "Apple M4 (G16G 10)",
        0x10005,
        VK_MAKE_API_VERSION(0, 1, 4, 0),
        omarchy::kAuroraBorealisDriverId,
        false);
    CHECK(s.supported);
    CHECK_FALSE(s.non_apple_dev);
  }

  SUBCASE("both Apple driver ids are accepted, and any other id is not") {
    // Aurora renames the driver to Borealis and keeps the Khronos enum
    // entry for id 26; both spellings must stay admitted (Ryan 2026-11-20).
    CHECK(omarchy::is_apple_driver_id(omarchy::kMesaHoneykrispDriverId));
    CHECK(omarchy::is_apple_driver_id(omarchy::kAuroraBorealisDriverId));
    CHECK_FALSE(omarchy::is_apple_driver_id(26 + 1));
    CHECK_FALSE(omarchy::is_apple_driver_id(9999));
  }

  SUBCASE("M5 Max under Aurora's packaged Mesa is supported by device name") {
    // The packaged Mesa on the M5 Max names the device "Apple M5 Max (G17C B1)"
    // under Mesa's vendor id; the driver id it reports is not one this build
    // lists, so the Apple chip name is the signal (the guard refused it with
    // "is not an Apple GPU running Omarchy Honeykrisp").
    constexpr int32_t unlisted_driver_id = 9999;
    auto s = classify(
        "Apple M5 Max (G17C B1)",
        0x10005,
        VK_MAKE_API_VERSION(0, 1, 4, 0),
        unlisted_driver_id,
        false);
    CHECK(s.supported);
    CHECK_FALSE(s.non_apple_dev);
  }

  SUBCASE("a name that only contains Apple, or a non-Apple device, is still refused") {
    constexpr int32_t unlisted_driver_id = 9999;
    for (const char* name :
         {"Pineapple M5 Max (G17C B1)",
          "NVIDIA GeForce RTX 4090 (Apple M5 emulation)",
          "Apple Display",
          "Apple Metal Device",  // "Apple M" alone is not a chip name
          "llvmpipe (LLVM 19.1.0, 256 bits)"}) {
      auto s = classify(
          name,
          0x10005,
          VK_MAKE_API_VERSION(0, 1, 4, 0),
          unlisted_driver_id,
          false);
      CHECK_FALSE(s.supported);
      CHECK(s.reason.find("not an Apple GPU") != std::string::npos);
    }
  }

  SUBCASE("Apple vendor remains an alternate signal") {
    auto s = classify(
        "Apple M1 (G13G B1)",
        0x106b,
        VK_MAKE_API_VERSION(0, 1, 4, 0),
        -1,
        false);
    CHECK(s.supported);
  }
  SUBCASE("llvmpipe is refused without the development override") {
    auto s = classify(
        "llvmpipe (LLVM 19.1.0, 256 bits)",
        0x10005,
        VK_API_VERSION_1_3,
        VK_DRIVER_ID_MESA_LLVMPIPE,
        false);
    CHECK_FALSE(s.supported);
    CHECK(s.reason.find("MLX_OMARCHY_ALLOW_NON_APPLE") != std::string::npos);
  }

  SUBCASE("llvmpipe is accepted only as a development device") {
    auto s = classify(
        "llvmpipe (LLVM 19.1.0, 256 bits)",
        0x10005,
        VK_API_VERSION_1_3,
        VK_DRIVER_ID_MESA_LLVMPIPE,
        true);
    CHECK(s.supported);
    CHECK(s.non_apple_dev);
  }

  SUBCASE("devices below Vulkan 1.3 are refused") {
    auto s = classify(
        "Apple M1 (G13G B1)", 0x106b, VK_API_VERSION_1_2, honeykrisp_id, false);
    CHECK_FALSE(s.supported);
    CHECK(s.reason.find("Vulkan 1.3") != std::string::npos);
  }

  SUBCASE("non-Apple 1.3 device without override is refused") {
    auto s = classify(
        "NVIDIA GeForce RTX 4090", 0x10de, VK_API_VERSION_1_3, -1, false);
    CHECK_FALSE(s.supported);
  }
}

TEST_CASE("submission-cap default resolves per calibrated board") {
  // The G14C row ships calibrated: 200000 keeps one whole Qwen3.8-9B
  // decode step in a single submission (the 100000 row split it mid-eval
  // into two; receipts/2026-11-24-g14c-batch-work-200000).
  CHECK(omarchy::calibrated_batch_work("Apple M2 Max (G14C)") == 200000);
  // ... and moe_decode_budget=80000 for nvfp4 gather-MoE decode batches
  // (Inkling-2-Mini +4.2% med, ids identical); the unset q4 field
  // inherits it, which measured flat on Qwen1.5-MoE
  // (receipts/2026-12-12-w82-g14c-moe-decode-budget-80000.md).
  CHECK(omarchy::calibrated_moe_decode_batch_work("Apple M2 Max (G14C)") == 80000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M2 Max (G14C)") == 80000);

  // The G13C row (16-inch M1 Max) takes 80000
  // (receipts/2026-11-26-g13c-batch-work-80000.md): the 40000 row split every
  // Qwen3-4B decode token mid-eval at layer 29 (~60k WG, 2 submits/tok);
  // 80000 keeps one decode step in one submit (decode p50 10.61 ms) while
  // holding all-submissions (incl. ctx=2048 prefill) at p99 32.05 ms / max
  // 32.09 ms (under 33.3 ms; 200000 reached 63.72 ms).
  // The 13-inch M1 (G13G) takes 35000
  // (receipts/2026-11-27-g13g-batch-work-35000.md): 20000 split every
  // Qwen3.8-2B decode token across 2 submits; 35000 keeps 2B@512 and
  // 2B@2048 decode in 1 submit/tok while holding Qwen3-4B decode p99
  // at 20.58 ms (ctx=512) and 23.05 ms (ctx=2048), well under 33 ms,
  // with bit-identical greedy ids.
  CHECK(omarchy::calibrated_batch_work("Apple M1 Max (G13C)") == 80000);
  CHECK(omarchy::calibrated_batch_work("Apple M1 (G13G B1)") == 35000);
  CHECK(omarchy::calibrated_batch_work("Apple M1 (G13G)") == 35000);
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M1 (G13G B1)") == 20000);
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M1 (G13G)") == 20000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M1 (G13G B1)") == 60000);  // row carries moe_q4_decode_budget=60000, synthetic gather_qmm calibration (receipts/2026-12-12-w94-g13g-moe-q4-decode-budget.md)
  // Boards without a separate prefill cap reuse their decode budget.
  // receipts/2026-12-05-w9D-g13c-prefill-budget-15000.md: the G13C prefill
  // knee sits at 15000 (Qwen3-4B-4bit prefill512 +3.7% / prefill2048 +1.9%
  // against the shared 80000 row, greedy text_sha identical in every arm).
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M1 Max (G13C)") == 15000);
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M2 Max (G14C)") == 50000);  // row carries prefill_budget=50000 (receipts/2026-12-05-w7x-g14c-prefill-budget-50000.md)
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M2 (G14G B0)") == 30000);  // row carries prefill_budget=30000 (receipts/2026-12-12-w95-g14g-capability-sweep/RECEIPT.md)
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M5 Max (G17C B1)") == 60000);  // row carries prefill_budget=60000 (receipts/2026-12-17-g17c-prefill-budget-60000.md)
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M4 (G16G B1)") == 15000);  // row carries prefill_budget=15000 (receipts/2026-12-11-w82-g16g-prefill-budget-15000.md)
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M4 (G16G B1)") == 40000);  // row carries moe_q4_decode_budget=40000 (receipts/2026-12-11-w7z-g16g-moe-q4-decode-budget-40000.md)
  CHECK(omarchy::calibrated_prefill_batch_work("llvmpipe (LLVM 19.1.0, 256 bits)") == 0);

  // receipts/2026-11-13-batch-work-g13s-g14g-g16s-g17p (tail/ rework): the
  // largest swept budget that keeps the Qwen3-4B submission p50 at or under
  // 6 ms AND the p99 at or under ~40 ms (half the ~78 ms #19 stutter) on
  // each board. G13S lands 10000 (p99 36.2 ms; 20000 reached p99 72.3 ms),
  // G14G 8000 (p99 37.9 ms; 10000 reached 48.3 ms) and G17P keeps 5000
  // (= fallback; 8000 reached p99 48.9 ms). The names are the deviceName
  // strings the Borealis driver reports. The G13S row replaces the old
  // uncalibrated 0 placeholder.
  CHECK(omarchy::calibrated_batch_work("Apple M1 Pro (G13S C0)") == 10000);
  CHECK(omarchy::calibrated_batch_work("Apple M1 Pro (G13S)") == 10000);
  CHECK(omarchy::calibrated_batch_work("Apple M2 (G14G B0)") == 8000);
  CHECK(omarchy::calibrated_batch_work("Apple A18 Pro (G17P B1)") == 5000);

  // The G17S row (M5 Pro) equals the fallback: batch-work, prefill-budget,
  // defer-commit, and synthetic gather-MoE sweeps all measured flat on the
  // real board, so the smallest submissions stay (the G17C values do not
  // transfer — receipts/2026-12-11-w80-g17s-batch-work-5000.md).
  CHECK(omarchy::calibrated_batch_work("Apple M5 Pro (G17S B1)") == 5000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M5 Pro (G17S B1)") == 30000);  // row carries moe_q4_decode_budget=30000 (receipts/2026-12-12-w7x-g17s-moe-q4-decode-budget.md)

  // The M2 base row does not shadow the M2 Max row, nor the reverse.
  CHECK(omarchy::calibrated_batch_work("Apple M2 Max (G14C B1)") == 200000);

  // The G18G row (M6) resolves to its own calibrated budget, not the
  // 5000 fallback. The budget is uncapped (UINT64_MAX): on the 4096e
  // module the former 40000 row mid-token submit boundary cost ~10% of
  // 2B decode (receipts/2026-11-23-g621-batch-budget-submits).
  CHECK(omarchy::calibrated_batch_work("Apple M6 (G18G B1)") == UINT64_MAX);
  CHECK(omarchy::calibrated_batch_work("Apple M6 (G18G B1)") !=
        omarchy::batch_work_fallback());

  // The G15G (M3, 10 GPU cores) and G15S (M3 Pro, 14 GPU cores) rows.
  // G15G takes 8000 (receipts/2026-12-09-g15g-batch-work: patched unset=8000
  // all-submissions p99 34.922 ms / max 37.364 ms on Qwen3-4B, base @8000
  // 36.200 / 37.066 ms, <= 40 ms; 28.328 ms / 28.565 ms on Llama-3.2-3B;
  // 10000 pushes all p99 to 51.732 ms on Qwen3-4B and 42.118 ms on
  // Llama-3.2-3B).
  // G15S takes 15000 (receipts/2026-11-22-m3-pro-g15s-batch-work): Qwen3-4B
  // decode p50 3.98 ms / p99 4.31 ms, all-submissions tail stays at the 5000
  // single-dispatch prefill floor (p99 45.17 ms / max 45.52 ms vs
  // 44.80 / 44.89 ms; 20000 raised 4B p99 to 65.14 ms and 30000
  // reached 80.08 ms with 7.40 ms decode p50).
  CHECK(omarchy::calibrated_batch_work("Apple M3 (G15G B1)") == 8000);
  CHECK(omarchy::calibrated_batch_work("Apple M3 (G15G C0)") == 8000);
  CHECK(omarchy::calibrated_batch_work("Apple M3 Pro (G15S B1)") == 15000);
  CHECK(omarchy::calibrated_batch_work("Apple M3 Max (G15C B1)") == 0);

  // The G16S row (M4 Pro) takes 15000 (receipts/2026-11-15-m4-pro-g16s-batch-work):
  // the largest swept budget whose submission tail stays at the 5000 level
  // (Qwen3-4B p99 27.8 ms, Qwen3-8B max 54.7 ms); 20000 raised the 4B
  // tail to 49.7 ms and 30000 the 8B tail to 94.6 ms.
  CHECK(omarchy::calibrated_batch_work("Apple M4 Pro (G16S B1)") == 15000);

  // The G16G row (M4) takes 60000 (receipts/2026-11-24-m4-g16g-batch-work):
  // time per token is linear in the submission count, so the row keeps a
  // decode submission near 4.9 ms of GPU time (34 -> 4 submissions per
  // Qwen3.5 2B token, +35% decode, identical ids, all submissions under 18.5 ms).
  CHECK(omarchy::calibrated_batch_work("Apple M4 (G16G B1)") == 60000);
  CHECK(omarchy::calibrated_batch_work("Apple M4 (G16G 10)") == 60000);

  // The G16C row (M4 Max) takes {5000, 0, 80000, 40000}: dense decode and
  // prefill stay at the 5000 floor (every swept dose regressed on this
  // board) while MoE-gather decode widens — nvfp4 batches to 80000
  // (Inkling-2-Mini +29% decode) and affine-Q4 GatherQmmQ4* batches to
  // 40000 (Qwen1.5-MoE-A2.7B +7.6%), ids identical
  // (receipts/2026-12-11-w82-g16c-batch-work-row.md).
  CHECK(omarchy::calibrated_batch_work("Apple M4 Max (G16C B1)") == 5000);
  CHECK(omarchy::calibrated_prefill_batch_work("Apple M4 Max (G16C B1)") == 5000);
  CHECK(omarchy::calibrated_moe_decode_batch_work("Apple M4 Max (G16C B1)") == 80000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M4 Max (G16C B1)") == 40000);

  // The G17C row (M5 Max) takes {100000, 60000, 60000}: decode budget
  // calibrated mid-band at 100000; the 60000 prefill cap cuts the per-submission
  // idle that 15000 left once prefill ran past ~700 tok/s (Inkling-2-Mini step
  // 1024 +8.7%, identical ids — receipts/2026-12-17-g17c-prefill-budget-60000.md);
  // MoE-gather decode batches use 60000 (pinned below).
  CHECK(omarchy::calibrated_batch_work("Apple M5 Max (G17C B1)") == 100000);
  // The fp coopmat16 gather tile takes over from the per-row route at 12 rows
  // per expert on G17C (8 elsewhere): 8 rows/expert measured 1.206x for the
  // per-row route, 16 rows/expert the tile wins.
  CHECK(omarchy::gather_qmm_tile_coopmat16_fp_min_rows_per_expert("Apple M5 Max (G17C B1)") == 12);
  CHECK(omarchy::gather_qmm_tile_coopmat16_fp_min_rows_per_expert("Apple M2 Max (G14C)") == 8);
  // A prefill step keeps the fused MessageGate pre-down (token kernel) on G17C
  // only: pre + GEMM is a single-workgroup K loop there (receipts in the PR).
  CHECK(omarchy::inkling_predown_prefill_fused_part("Apple M5 Max (G17C B1)"));
  CHECK(!omarchy::inkling_predown_prefill_fused_part("Apple M1 Max (G13C)"));
  // The nvfp4 V2 gather tile takes the 64-row build on G17C only (bit-identical
  // output, 175 vs 239 registers per thread).
  CHECK(omarchy::gather_qmm_fp_tile_m64_part("Apple M5 Max (G17C B1)"));
  CHECK(!omarchy::gather_qmm_fp_tile_m64_part("Apple M2 Max (G14C)"));
  // ...and its K=64 build (same output, 0.845x time) on G17C only.
  CHECK(omarchy::gather_qmm_fp_tile_k64_part("Apple M5 Max (G17C B1)"));
  CHECK(!omarchy::gather_qmm_fp_tile_k64_part("Apple M2 Max (G14C)"));
  // Sorted nvfp4 prefill at up to 8 rows per expert runs the grouped W2 route on
  // G17C only (0-ULP to the per-row kernel); other parts keep it off.
  CHECK(omarchy::gather_qmm_fp4_group4_prefill_max_rows_per_expert("Apple M5 Max (G17C B1)") == 8);
  CHECK(omarchy::gather_qmm_fp4_group4_prefill_max_rows_per_expert("Apple M2 Max (G14C)") == 0);
  // The Inkling router's prefill scores GEMM starts at 64 rows on G17C (the
  // scalar ScoresTile kernel is 5x slower per dispatch there), 128 elsewhere.
  CHECK(omarchy::inkling_router_coopmat_min_rows("Apple M5 Max (G17C B1)") == 64);
  CHECK(omarchy::inkling_router_coopmat_min_rows("Apple M2 Max (G14C)") == 128);
  // The dense Q4 V2 NAX prefill qmm takes the 64-row build on G17C at <= 128
  // rows (bitwise identical; 2 workgroups per core instead of 1).
  CHECK(omarchy::qmm_prefill_q4_tile_m64_part("Apple M5 Max (G17C B1)", 128));
  CHECK(!omarchy::qmm_prefill_q4_tile_m64_part("Apple M5 Max (G17C B1)", 129));
  CHECK(!omarchy::qmm_prefill_q4_tile_m64_part("Apple M2 Max (G14C)", 128));
  // G18G keeps the Apple row reduction for the 4096-wide norm at every row
  // count (a 256-row prefill chunk reduces like a 64-row chunk and like
  // decode); only the measured widths (4096, 2560 and 2048), only that part.
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 4096));
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 2560));
  CHECK(omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 2048));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M6 (G18G B1)", 5120));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 4096));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 2560));
  CHECK(!omarchy::norm_apple_all_rows_part("Apple M5 Max (G17C B1)", 2048));
  CHECK(omarchy::norm_apple_shape_selected(2048, 64, false));
  CHECK(!omarchy::norm_apple_shape_selected(2048, 65, false));
  CHECK(omarchy::norm_apple_shape_selected(2048, 256, true));
  CHECK(omarchy::norm_apple_shape_selected(4096, 64, false));
  CHECK(!omarchy::norm_apple_shape_selected(4096, 65, false));
  CHECK(omarchy::norm_apple_shape_selected(4096, 2048, true));
  CHECK(!omarchy::norm_apple_shape_selected(5120, 8, true));

  // The RTX 5060 Ti row (discrete NVIDIA card on Thunderbolt, opt-in VRAM
  // activations) takes 30000 for dense decode (mid-size submits pipeline host
  // emit against GPU exec on the host-bound eGPU path; +39% Qwen3.8-2B decode
  // at the 20000 dose, then 30000 over the former 15000 on Qwen3-4B, Qwen3.8-9B,
  // Qwen3.5-2B and Qwen3.5-0.8B with the logprob vector unchanged), 3000 for
  // prefill (+63% on ~1024-token prefill at 10000, then +2% to +32% prefill_tps
  // at 3000 across those four models with the logprob vector unchanged), 80000
  // for nvfp4 MoE decode, and 20000 for affine-Q4 MoE decode.
  // The receipts are the 2026-12-12 batch-work-20000 receipt for this card,
  // receipts/2026-12-18-rtx5060ti-batch-work-30000 and
  // receipts/2026-12-18-rtx5060ti-prefill-budget-3000.
  CHECK(omarchy::calibrated_batch_work("NVIDIA GeForce RTX 5060 Ti") == 30000);
  CHECK(omarchy::calibrated_prefill_batch_work("NVIDIA GeForce RTX 5060 Ti") == 3000);
  CHECK(omarchy::calibrated_moe_decode_batch_work("NVIDIA GeForce RTX 5060 Ti") == 80000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("NVIDIA GeForce RTX 5060 Ti") == 20000);
  CHECK(omarchy::calibrated_batch_work("NVIDIA GeForce RTX 4090") == 0);

  // The B60 row (Intel Arc Pro B60, xe, headless 24 GB compute card)
  // takes 120000: the 5000 fallback split one Inkling-2-Mini decode
  // token across ~58 submissions; 120000 folds the step into ~2, +48%
  // decode at identical greedy ids (receipts/2026-12-06-b60-batch-work).
  CHECK(omarchy::calibrated_batch_work(
            "Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)") == 120000);
  CHECK(omarchy::calibrated_batch_work(
            "Intel(R) Arc(tm) B580 Graphics") == 0);

  // AMD Radeon RX 9070 (RADV GFX1201): decode stays at 40000 while
  // prefill_budget=10000 pipelines RADV command recording against GPU
  // execution (+15.52% 4B pf512 4/4 zero-overlap, +2.78% 4B pf2048 4/4,
  // +2.51% 9B pf512, -0.24% 9B pf2048 flat; bit-identical greedy ids;
  // receipts/2026-12-13-wFW-radv-gfx1201-prefill-budget.md).
  CHECK(omarchy::calibrated_batch_work(
            "AMD Radeon RX 9070 (RADV GFX1201)") == 40000);
  CHECK(omarchy::calibrated_prefill_batch_work(
            "AMD Radeon RX 9070 (RADV GFX1201)") == 10000);
  CHECK(omarchy::calibrated_batch_work(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)") == 0);

  // Nothing calibrated matches an unknown device.
  CHECK(omarchy::calibrated_batch_work("llvmpipe (LLVM 19.1.0, 256 bits)") == 0);

  // The default for an uncalibrated board is the fixed fallback (5000):
  // shorter submissions cost a little submit overhead, longer ones are the
  // stutter the cap prevents. It does not follow the table, so
  // recalibrating the 13-inch M1 leaves the unmeasured boards alone.
  CHECK(omarchy::batch_work_fallback() == 5000);

  // Every calibrated row must sit between the off switch and a receipt-
  // bound ceiling: a calibrated value above 40000 would loosen the
  // shipped cap on that board without a receipt saying why. G13C sits at
  // 80000 (receipts/2026-11-26-g13c-batch-work-80000.md); G14C sits at
  // 200000 (receipts/2026-11-24-g14c-batch-work-200000); G16G sits at
  // 60000 (receipts/2026-11-24-m4-g16g-batch-work); G17C keeps the
  // 100000 calibrated mid-band (its prefill cap calibrated at 15000);
  // G18G is uncapped
  // (headless, receipts/2026-11-23-g621-batch-budget-submits) — naming
  // its ceiling here also repairs the stale bound the row introduced;
  // B60 sits at 120000 (headless 24 GB xe card, +48% Inkling decode at
  // identical ids, receipts/2026-12-06-b60-batch-work).
  for (const auto& row : omarchy::kBatchWorkCalibration) {
    if (row.budget > 0) {
      CHECK(row.budget <= ((row.board == "G13C" || row.board == "G13D") ? 80000
                           : row.board == "G14C" ? 200000
                           : row.board == "G16G" ? 60000
                           : row.board == "G17C" ? 100000
                           : row.board == "G18G" ? UINT64_MAX
                           : row.board == "B60" ? 120000
                                                 : 40000));
    }
    if (row.prefill_budget > 0) {
      CHECK(row.prefill_budget <= row.budget);
    }
    // Either direction is legal: MoE decode wants WIDER submissions where
    // its per-expert work-groups are tiny (G16S 60000 > 15000), and a
    // NARROWER cap where a dense step needs a mid-eval submit to keep the
    // GPU fed — the optimum tracks the per-token dispatch count (G13C
    // moved 60000 -> 160000 -> 40000 as decode steps got leaner,
    // receipts/2026-12-12-w7x-g13c-moe-decode-budget-40000.md).
    if (row.moe_decode_budget > 0) {
      CHECK(row.moe_decode_budget >= 5000);
    }
    if (row.moe_q4_decode_budget > 0) {
      CHECK(row.moe_q4_decode_budget >= 5000);
    }
  }
}

TEST_CASE("per-submission timestamps are gated per board") {
  // The M6 (G18G) cannot carry a timestamp-bearing compute submit: the
  // 7.1.12-aurora-m6usb-ARCH G18 compute admission check refuses it
  // ("check d value 0", then "invalid resource metadata"), the submit
  // fails with -EINVAL and the driver reports VK_ERROR_DEVICE_LOST
  // (issue #526). The board has no per-submission timestamp wheel
  // (receipts/2026-11-13-g18g-batch-work), so the GPU profiler runs
  // host-costs-only there and no submit carries a timestamp command.
  CHECK(omarchy::submission_timestamps_supported("Apple M6 (G18G B1)") == false);

  // Every other board keeps the queue's timestamp support, including
  // the boards whose per-submission timestamps are calibrated elsewhere.
  CHECK(omarchy::submission_timestamps_supported("Apple M1 Max (G13C)") == true);
  CHECK(omarchy::submission_timestamps_supported("Apple M1 Ultra (G13D C0)") == true);
  CHECK(omarchy::submission_timestamps_supported("Apple M2 Max (G14C B1)") == true);
  CHECK(omarchy::submission_timestamps_supported("Apple M5 Max (G17C B1)") == true);
  CHECK(omarchy::submission_timestamps_supported("Apple A18 Pro (G17P B1)") == true);
  CHECK(omarchy::submission_timestamps_supported("llvmpipe (LLVM 19.1.0, 256 bits)") == true);
}

TEST_CASE("work budget resolves per device name, not per process") {
  // The override env var replaces the table for every device, so the
  // per-device checks below only mean anything without it.
  if (std::getenv("MLX_OMARCHY_BATCH_WORK") != nullptr) {
    MESSAGE("skipping: MLX_OMARCHY_BATCH_WORK overrides the table");
    return;
  }

  // Two calibrated boards with different rows must observe their own
  // budgets however many devices ran before them: the first caller must
  // not pin the value for the process (issue 207).
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)") == 80000);
  CHECK(omarchy::batch_work_budget("Apple M1 Ultra (G13D C0)") == 80000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)") == 35000);
  CHECK(omarchy::batch_work_budget("Apple M6 (G18G B1)") == UINT64_MAX);
  CHECK(omarchy::batch_work_budget("Apple M3 (G15G C0)") == 8000);
  CHECK(omarchy::batch_work_budget("Apple M3 Pro (G15S B1)") == 15000);
  CHECK(omarchy::batch_work_budget("Apple M3 Max (G15C B1)") == 5000);
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)") == 15000);

  // A third name between repeats: a one-entry cache that returns its
  // stored value without re-keying on the name would surface a stale
  // 80000 or 35000 here.
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)") == 200000);

  // A repeat call for the same name resolves to the same value.
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)") == 80000);
  CHECK(omarchy::batch_work_budget("Apple M1 Ultra (G13D C0)") == 80000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)") == 35000);

  // G13G applies its tighter 20000 prefill cap once a batch records a prefill
  // kernel, while keeping 35000 for single-submit decode and leaving sibling
  // boards unchanged.
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", false) == 35000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", true) == 20000);
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", true) == 15000);
  CHECK(omarchy::batch_work_budget("llvmpipe (LLVM 19.1.0, 256 bits)", true) == 5000);

  // G16S widens decode batches that record MoE gather-QMM kernels to 60000
  // while dense decode and prefill-only batches stay at 15000; a batch
  // holding a gather decode kernel routes to the MoE budget even when a
  // prefill-named kernel shares the batch
  // (receipts/2026-12-11-w7x-g15s-batch-work-row.md).
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)", false, false) == 15000);
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)", false, true) == 60000);
  // G13C widens MoE-gather decode batches to 40000 while dense decode
  // stays at 80000 and prefill batches keep the 15000 cap. A batch
  // holding a 1-token gather decode kernel is decode work even when a
  // tiled prefill-named kernel shares the batch — MoE models dispatch
  // stray QmmPrefillCoopmat* kernels inside decode (shared-expert /
  // router GEMMs on Qwen1.5-MoE), which would otherwise pin the whole
  // eval at the prefill budget through the eval latch
  // (receipts/2026-12-11-w7x-g15s-batch-work-row.md).
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", false, false) == 80000);
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", false, true) == 40000);
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", true, true) == 40000);
  // G13C splits MoE decode budget by gather family: affine-4-bit
  // GatherQmmQ4* batches narrow to 20000 (Qwen4-35B-A3B) while nvfp4
  // gather batches take 40000 (Inkling-2-Mini). A board without the
  // q4 field falls back to its moe_decode budget, and the flag name
  // predicate keeps nvfp4/tile families out.
  CHECK(omarchy::is_moe_gather_q4_decode_kernel_name("GatherQmmQ4W2R4S8BF16"));
  CHECK(!omarchy::is_moe_gather_q4_decode_kernel_name("GatherQmmNbFpBF16"));
  CHECK(!omarchy::is_moe_gather_q4_decode_kernel_name("GatherQmmTileBF16"));
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", false, true, true) == 20000);
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", false, true, false) == 40000);
  CHECK(omarchy::batch_work_budget("Apple M1 Max (G13C)", true, true, true) == 20000);
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)", false, true, true) == 30000);
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M4 Pro (G16S B1)") == 30000);  // row carries moe_q4_decode_budget=30000 (receipts/2026-12-12-w94-g16s-batch-work-row.md)
  CHECK(omarchy::batch_work_budget("llvmpipe (LLVM 19.1.0, 256 bits)", false, true, true) == 5000);
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)", true, false) == 15000);
  CHECK(omarchy::batch_work_budget("Apple M4 Pro (G16S B1)", true, true) == 60000);

  // G17C narrows nvfp4 MoE-gather decode batches to 60000 and affine-Q4
  // GatherQmmQ4* batches to 30000 while dense decode keeps 100000;
  // prefill-only batches cap at 60000, while a batch holding a gather
  // decode kernel routes to its MoE budget even when a prefill-named
  // kernel shares the batch (receipts/2026-12-11-w7x-g15s-batch-work-row.md).
  CHECK(omarchy::calibrated_moe_q4_decode_batch_work("Apple M5 Max (G17C B1)") == 30000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", false, false) == 100000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", false, true) == 60000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", false, true, true) == 30000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", false, true, false) == 60000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", true, false) == 60000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", true, true) == 60000);
  CHECK(omarchy::batch_work_budget("Apple M5 Max (G17C B1)", true, true, true) == 30000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", false, true) == 35000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", true, true) == 35000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", false, true, true) == 60000);
  CHECK(omarchy::batch_work_budget("Apple M1 (G13G B1)", false, true, false) == 35000);
  CHECK(omarchy::batch_work_budget("llvmpipe (LLVM 19.1.0, 256 bits)", false, true) == 5000);

  // G16C widens nvfp4 MoE-gather decode batches to 80000 and affine-Q4
  // GatherQmmQ4* batches to 40000 while dense decode and prefill keep
  // the 5000 floor (receipts/2026-12-11-w82-g16c-batch-work-row.md).
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", false, false) == 5000);
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", false, true) == 80000);
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", false, true, true) == 40000);
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", false, true, false) == 80000);
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", true, false) == 5000);
  CHECK(omarchy::batch_work_budget("Apple M4 Max (G16C B1)", true, true) == 80000);

  // G14C keeps dense decode at 200000 and prefill at 50000 while MoE
  // gather decode batches take moe_decode_budget=80000; the unset q4
  // field inherits it (receipts/2026-12-12-w82-g14c-moe-decode-budget-80000.md).
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)", false, false) == 200000);
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)", false, true) == 80000);
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)", false, true, true) == 80000);
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)", true, false) == 50000);
  CHECK(omarchy::batch_work_budget("Apple M2 Max (G14C)", true, true) == 80000);

  // G15S keeps dense/prefill/nvfp4-MoE at the 15000 row value (moe_decode
  // unset falls back to budget) and widens only affine-Q4 GatherQmmQ4*
  // batches to 30000 — including batches where a stray prefill-named
  // kernel shares the submission
  // (receipts/2026-12-11-w7x-g15s-batch-work-row.md).
  CHECK(omarchy::batch_work_budget("Apple M3 Pro (G15S B1)", false, true) == 15000);
  CHECK(omarchy::batch_work_budget("Apple M3 Pro (G15S B1)", true, false) == 15000);
  CHECK(omarchy::batch_work_budget("Apple M3 Pro (G15S B1)", false, true, true) == 30000);
  CHECK(omarchy::batch_work_budget("Apple M3 Pro (G15S B1)", true, true, true) == 30000);

  // Prefill kernel classifier separates multi-token prefill/tiled-matrix
  // kernels from 1-token decode kernels.
  CHECK(omarchy::is_prefill_work_kernel_name("QmmPrefillCoopmatBF16X32FullN"));
  CHECK(omarchy::is_prefill_work_kernel_name("QmmPrefillFmaF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("GatherQmmTileBF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("GatherQmmTileAffineCoopmat16BF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("SdpaCausalFlashCoopmatBF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("GatedDeltaPrefillCoopmatBF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("QmmBF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("MatmulBF16Coopmat"));
  CHECK(omarchy::is_prefill_work_kernel_name("MatmulDirectF16Nn"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("QmmVecQ4WordSubgroupBF16"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("QmmVecGreedyWordBF16"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("GatherQmmQ4W2R1S8BF16"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("SdpaDecodeOnlineRopeSg32BF16Hd128G13C"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("GatedDeltaDecodeConvNormBF16Sg32"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("MatmulVecBF16"));
  // The un-tiled fallback matmuls also run inside 1-token decode (MLA
  // attention), so they are not prefill work; tiled ones still are.
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("MatmulF32"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("MatmulF16"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("MatmulBF16"));
  CHECK(omarchy::is_prefill_work_kernel_name("MatmulBF16CoopmatXe16T256"));
  CHECK(omarchy::is_prefill_work_kernel_name("MatmulF16Coopmat16Nax"));
  CHECK_FALSE(omarchy::is_prefill_work_kernel_name("FastRmsNormBF16"));

  // MoE gather decode classifier matches 1-token GatherQmm kernels and
  // excludes tiled prefill GatherQmmTile* kernels and dense GEMV kernels.
  CHECK(omarchy::is_moe_gather_decode_kernel_name("GatherQmmQ4W2R1S8BF16"));
  CHECK(omarchy::is_moe_gather_decode_kernel_name("GatherQmmQ4W2R4S8BF16"));
  CHECK(omarchy::is_moe_gather_decode_kernel_name("GatherQmmWordBF16"));
  CHECK(omarchy::is_moe_gather_decode_kernel_name("GatherQmmSubDirectBF16"));
  CHECK_FALSE(omarchy::is_moe_gather_decode_kernel_name("GatherQmmTileBF16"));
  CHECK_FALSE(omarchy::is_moe_gather_decode_kernel_name("GatherQmmTileAffineCoopmat16BF16"));
  CHECK_FALSE(omarchy::is_moe_gather_decode_kernel_name("QmmVecQ4WordSubgroupBF16"));

  // An unknown board keeps the conservative fallback, again per call.
  CHECK(omarchy::batch_work_budget("llvmpipe (LLVM 19.1.0, 256 bits)") == 5000);
}

TEST_CASE("dispatch work flush bounds a submission to budget plus one dispatch") {
  // batch_work_would_exceed is the dispatch-granularity flush predicate in
  // dispatch_compute_pipeline (encoder.h): the node-level check sees a
  // batch only after a node appended all of its dispatches, so one node
  // could carry a submission far past the budget (observed: 148817
  // work-groups against the 120000 B60 row,
  // receipts/2026-12-06-b60-batch-work).
  // A dispatch that fits appends; one that would push the open batch over
  // flushes first.
  CHECK_FALSE(omarchy::batch_work_would_exceed(100000, 20000, 120000));
  CHECK(omarchy::batch_work_would_exceed(100000, 20001, 120000));
  CHECK(omarchy::batch_work_would_exceed(110000, 50000, 120000));
  // A batch already at or over budget flushes before any further
  // dispatch, however small.
  CHECK(omarchy::batch_work_would_exceed(120000, 1, 120000));
  CHECK(omarchy::batch_work_would_exceed(148817, 100, 120000));
  // An empty batch never flushes: a lone oversized dispatch cannot be
  // split and must record somewhere.
  CHECK_FALSE(omarchy::batch_work_would_exceed(0, 200000, 120000));
  // Budget 0 is the uncapped opt-out (MLX_OMARCHY_BATCH_WORK=0): it must
  // not flush on every dispatch.
  CHECK_FALSE(omarchy::batch_work_would_exceed(50000, 50000, 0));
  CHECK_FALSE(omarchy::batch_work_would_exceed(UINT64_MAX - 1000, 2000, 0));
}

TEST_CASE("a variable subgroup size is pinned to the reported size") {
  constexpr VkShaderStageFlags compute = VK_SHADER_STAGE_COMPUTE_BIT;
  // Intel ANV: 8-32 lanes, reports 32.
  CHECK(omarchy::required_subgroup_size(true, compute, 8, 32, 32) == 32);
  // A fixed size (Honeykrisp, NVIDIA) needs no pin.
  CHECK(omarchy::required_subgroup_size(true, compute, 32, 32, 32) == 0);
  CHECK(omarchy::required_subgroup_size(false, compute, 8, 32, 32) == 0);
  CHECK(
      omarchy::required_subgroup_size(
          true, VK_SHADER_STAGE_FRAGMENT_BIT, 8, 32, 32) == 0);
  CHECK(omarchy::required_subgroup_size(true, compute, 8, 16, 32) == 0);
}

TEST_CASE("a 16-lane compute pin needs the full Vulkan admission") {
  constexpr VkShaderStageFlags compute = VK_SHADER_STAGE_COMPUTE_BIT;
  // Intel ANV ([8, 32]) and any range containing 16 admit the pin when
  // the workgroup fits (256 lanes = 16 subgroups of 16).
  CHECK(omarchy::subgroup_size_admitted(true, compute, 8, 32, 16, 16, 256));
  CHECK(omarchy::subgroup_size_admitted(true, compute, 16, 32, 16, 16, 256));
  // min above the target (e.g. RDNA [32, 64]) refuses.
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 32, 64, 32, 16, 256));
  // max below the target refuses (VUID-02761/02762).
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 4, 8, 32, 16, 256));
  // A fixed-32 device is outside the target's range.
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 32, 32, 32, 16, 256));
  // Too few workgroup subgroups breaks VUID-02757 (16 * 8 < 256).
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 8, 32, 8, 16, 256));
  // No size-control feature or no compute stage coverage: no pin.
  CHECK(!omarchy::subgroup_size_admitted(false, compute, 8, 32, 16, 16, 256));
  CHECK(
      !omarchy::subgroup_size_admitted(
          true, VK_SHADER_STAGE_FRAGMENT_BIT, 8, 32, 16, 16, 256));
}

TEST_CASE("a 64-lane compute pin needs the full Vulkan admission") {
  constexpr VkShaderStageFlags compute = VK_SHADER_STAGE_COMPUTE_BIT;
  // RDNA4-class range [32, 64] admits the one-subgroup 64-lane workgroup:
  // the wave32-native device can pin wave64 (VUID-02757: 1 * 1 <= max).
  CHECK(omarchy::subgroup_size_admitted(true, compute, 32, 64, 32, 64, 64));
  // A fixed-64 device admits trivially (64 sits in [64, 64]).
  CHECK(omarchy::subgroup_size_admitted(true, compute, 64, 64, 32, 64, 64));
  // A wave32-only device cannot produce a 64-lane subgroup.
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 32, 32, 32, 64, 64));
  // min above 64 refuses (VUID-02761/02762).
  CHECK(!omarchy::subgroup_size_admitted(true, compute, 128, 128, 64, 64, 64));
  // No size-control feature or no compute stage coverage: no pin.
  CHECK(!omarchy::subgroup_size_admitted(false, compute, 32, 64, 32, 64, 64));
  CHECK(
      !omarchy::subgroup_size_admitted(
          true, VK_SHADER_STAGE_FRAGMENT_BIT, 32, 64, 32, 64, 64));
}

TEST_CASE("discrete GPUs come first, otherwise discovery order") {
  using V = std::vector<VkPhysicalDeviceType>;
  using I = std::vector<size_t>;
  constexpr auto dgpu = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  constexpr auto igpu = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  constexpr auto cpu = VK_PHYSICAL_DEVICE_TYPE_CPU;
  CHECK(omarchy::device_order(V{igpu, dgpu}) == I{1, 0});
  CHECK(omarchy::device_order(V{dgpu, igpu, dgpu}) == I{0, 2, 1});
  CHECK(omarchy::device_order(V{igpu, cpu}) == I{0, 1});
  CHECK(omarchy::device_order(V{}).empty());
}

TEST_CASE("the development override runs without the Honeykrisp ICD") {
  // Run with MLX_OMARCHY_ALLOW_NON_APPLE=1 and VK_DRIVER_FILES naming a
  // non-Honeykrisp driver (e.g. lavapipe or a desktop GPU).
  const char* allow = std::getenv("MLX_OMARCHY_ALLOW_NON_APPLE");
  const char* files = std::getenv("VK_DRIVER_FILES");
  if (allow == nullptr || std::string(allow) != "1" || files == nullptr ||
      !omarchy::find_honeykrisp_icd_in_list(files).empty()) {
    skip("needs the development override and a non-Honeykrisp driver.");
    return;
  }
  CHECK(omarchy::init_error().empty());
  REQUIRE(gpu::is_available());
  CHECK(omarchy::hardware_capability_report(0).icd_path.empty());
}

TEST_CASE("gpu is unavailable reports a reason and refuses selection") {
  if (gpu::is_available()) {
    skip(
        "a qualifying GPU is present; the refusal path is exercised by"
        " the classification tests and this test is meaningless there.");
    return;
  }
  CHECK(omarchy::device_count() == 0);
  CHECK_FALSE(omarchy::init_error().empty());
  CHECK_THROWS(omarchy::device(0));
  CHECK_THROWS(set_default_device(Device::gpu));
  CHECK_THROWS(new_stream(Device::gpu));
}

TEST_CASE("mx.gpu selects the Omarchy device") {
  if (!gpu::is_available()) {
    skip(
        "no qualifying Vulkan device (set MLX_OMARCHY_ALLOW_NON_APPLE=1 on"
        " a development machine).");
    return;
  }

  CHECK(gpu::device_count() >= 1);
  set_default_device(Device::gpu);
  CHECK(default_device() == Device::gpu);
  CHECK(is_available(Device::gpu));

  const auto& info = gpu::device_info(0);
  auto name_it = info.find("device_name");
  REQUIRE(name_it != info.end());
  auto name = std::get<std::string>(name_it->second);
  CHECK_FALSE(name.empty());

  auto& dev = omarchy::device(0);
  CHECK(dev.handle() != VK_NULL_HANDLE);
  CHECK(dev.queue() != VK_NULL_HANDLE);
  std::cout << "[receipt] compute queue families expose "
            << dev.capabilities().queue_count << " queue(s)\n";

  // Stream creation routes through gpu::new_stream and allocates an encoder.
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  CHECK_FALSE(encoder.needs_commit());
  encoder.commit(); // no-op with nothing pending
}

TEST_CASE("allocator tracks buffers and reuses the cache") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  size_t before = alloc.get_active_memory();

  auto* a = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4096).ptr());
  auto* b = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4096).ptr());
  REQUIRE(a->data != nullptr);
  REQUIRE(b->data != nullptr);
  CHECK(alloc.get_active_memory() == before + 2 * 4096);
  alloc.free(allocator::Buffer{a});
  alloc.free(allocator::Buffer{b});
  CHECK(alloc.get_active_memory() == before);

  // A same-size malloc after frees must succeed and keep accounting exact
  // (the page came from cache or the device).
  auto* c = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4096).ptr());
  REQUIRE(c->data != nullptr);
  CHECK(alloc.get_active_memory() == before + 4096);
  alloc.free(allocator::Buffer{c});
  CHECK(alloc.get_active_memory() == before);
}

TEST_CASE("memory and wired limits drive cache release, never fake failures") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();

  // Wired limit round-trips through the allocator (dflash acquire/restore
  // contract).
  CHECK(alloc.set_wired_limit(0) == alloc.get_wired_limit());
  CHECK(alloc.set_wired_limit(1u << 30) == 0);
  CHECK(alloc.set_wired_limit(0) == (1u << 30));

  const size_t saved_limit = alloc.get_memory_limit();
  const size_t saved_cache = alloc.set_cache_limit(64u << 20);
  alloc.clear_cache();
  const size_t before = alloc.get_active_memory();

  // Cache one 4 MiB block, then park the limit just above active memory so
  // any fresh allocation exceeds it.
  auto* blk = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4u << 20).ptr());
  REQUIRE(blk != nullptr);
  alloc.free(allocator::Buffer{blk});
  REQUIRE(alloc.get_cache_memory() == (4u << 20));
  alloc.set_memory_limit(before + 1);

  // Exceeding the limit releases the reuse cache (Metal semantics); the
  // fresh allocation itself still succeeds — the limit never fabricates a
  // driver failure the driver did not report.
  auto* fresh = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(8u << 20).ptr());
  REQUIRE(fresh != nullptr);
  CHECK(alloc.get_cache_memory() == 0);
  alloc.free(allocator::Buffer{fresh});
  alloc.clear_cache();

  // A raised wired limit lifts the effective ceiling: the same fresh
  // allocation no longer forces a cache release.
  auto* blk2 = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4u << 20).ptr());
  REQUIRE(blk2 != nullptr);
  alloc.free(allocator::Buffer{blk2});
  REQUIRE(alloc.get_cache_memory() == (4u << 20));
  alloc.set_memory_limit(before + 1);
  CHECK(alloc.set_wired_limit(64ull << 30) == 0);
  auto* fresh2 =
      static_cast<omarchy::VulkanBuffer*>(alloc.malloc(8u << 20).ptr());
  REQUIRE(fresh2 != nullptr);
  CHECK(alloc.get_cache_memory() == (4u << 20));
  alloc.free(allocator::Buffer{fresh2});

  alloc.clear_cache();
  alloc.set_memory_limit(saved_limit);
  alloc.set_cache_limit(saved_cache);
  CHECK(alloc.set_wired_limit(0) == (64ull << 30));
  CHECK(alloc.get_active_memory() == before);
}

TEST_CASE("memory-pool counters track reuse hits, misses, and reset") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  const bool previous_tracking = set_memory_pool_tracking(true);
  reset_memory_pool_stats();
  alloc.clear_cache();

  auto* first = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(4096).ptr());
  REQUIRE(first != nullptr);
  alloc.free(allocator::Buffer{first});
  auto* second = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(4096).ptr());
  REQUIRE(second != nullptr);
  alloc.free(allocator::Buffer{second});

  const MemoryPoolStats stats = get_memory_pool_stats();
  CHECK(stats.enabled);
  CHECK(stats.misses >= 1);
  CHECK(stats.strict_hits + stats.wide_hits >= 1);
  CHECK(stats.strict_hits + stats.wide_hits + stats.misses >= 2);
  CHECK(stats.driver_allocations >= 1);

  reset_memory_pool_stats();
  const MemoryPoolStats cleared = get_memory_pool_stats();
  CHECK(cleared.enabled);
  CHECK(cleared.strict_hits == 0);
  CHECK(cleared.wide_hits == 0);
  CHECK(cleared.misses == 0);
  CHECK(cleared.driver_allocations == 0);
  CHECK(cleared.releases == 0);
  CHECK(cleared.released_bytes == 0);

  CHECK(set_memory_pool_tracking(previous_tracking) == true);
  alloc.clear_cache();
}

TEST_CASE("get/set cache_limit round-trips and exposes the default") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Default cache limit is non-zero (the constructor sets it to a quarter
  // of the gc ceiling, default_cache_limit).
  CHECK(alloc.get_cache_limit() > 0);
  const size_t prev = alloc.get_cache_limit();
  CHECK(alloc.set_cache_limit(64u << 20) == prev);
  CHECK(alloc.get_cache_limit() == (64u << 20));
  // Restore the prior value.
  alloc.set_cache_limit(prev);
  CHECK(alloc.get_cache_limit() == prev);
}

TEST_CASE("MLX_OMARCHY_CACHE_LIMIT_MB clamps the reuse caches at startup") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  // The env var is read once inside VulkanAllocator's constructor, so
  // each case runs in a fresh child that inherits the exported value.
  auto run = [](const char* value) {
    std::string path =
        "/tmp/mlx_omarchy_cache_env_" + std::to_string(::getpid()) + ".txt";
    ::setenv("MLX_OMARCHY_TEST_OUT", path.c_str(), 1);
    const char* outer = std::getenv("MLX_OMARCHY_CACHE_LIMIT_MB");
    std::string saved = outer == nullptr ? "" : outer;
    bool had = outer != nullptr;
    if (value != nullptr) {
      ::setenv("MLX_OMARCHY_CACHE_LIMIT_MB", value, 1);
    } else {
      ::unsetenv("MLX_OMARCHY_CACHE_LIMIT_MB");
    }
    ChildRun r = run_child("cache_limit_env", 60);
    if (had) {
      ::setenv("MLX_OMARCHY_CACHE_LIMIT_MB", saved.c_str(), 1);
    } else {
      ::unsetenv("MLX_OMARCHY_CACHE_LIMIT_MB");
    }
    ::unsetenv("MLX_OMARCHY_TEST_OUT");
    size_t limit = SIZE_MAX;
    std::ifstream f(path);
    for (std::string line; std::getline(f, line);) {
      if (line.rfind("cache_limit=", 0) == 0) {
        limit = std::stoull(line.substr(12));
      }
    }
    std::remove(path.c_str());
    return std::make_pair(r.code, limit);
  };

  auto mb256 = run("256");
  REQUIRE(mb256.first == 0);
  CHECK(mb256.second == (size_t{256} << 20));

  auto zero = run("0");
  REQUIRE(zero.first == 0);
  CHECK(zero.second == 0);

  auto malformed = run("not-a-number");
  REQUIRE(malformed.first == 0);
  CHECK(malformed.second > 0);

  auto unset = run(nullptr);
  REQUIRE(unset.first == 0);
  CHECK(unset.second > 0);
}

TEST_CASE("freed buffers past the cache limit go back to the driver (#435)") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  const size_t cap = 6u << 20;
  const size_t saved_cache = alloc.set_cache_limit(cap);
  alloc.clear_cache();
  const size_t before = alloc.get_active_memory();

  // Five distinct size classes (1..5 MiB, 15 MiB in total), as KV growth
  // makes: only what fits under the cap stays cached.
  std::vector<omarchy::VulkanBuffer*> bufs;
  for (size_t mib = 1; mib <= 5; ++mib) {
    bufs.push_back(
        static_cast<omarchy::VulkanBuffer*>(alloc.malloc(mib << 20).ptr()));
    REQUIRE(bufs.back() != nullptr);
  }
  for (auto* buf : bufs) {
    alloc.free(allocator::Buffer{buf});
  }
  CHECK(alloc.get_cache_memory() > 0);
  CHECK(alloc.get_cache_memory() <= cap);
  CHECK(alloc.get_active_memory() == before);

  alloc.clear_cache();
  alloc.set_cache_limit(saved_cache);
}

TEST_CASE("malloc releases cache before reaching the working-set ceiling") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Pin strict-size reuse: the checks below assert exact cache
  // accounting that a wider-than-requested block would disturb.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);

  // Bring the working-set ceiling down to a known value so the gate
  // fires on a predictable size. Save and restore the prior value.
  const size_t saved_gc = alloc.get_gc_limit();
  const size_t saved_cache = alloc.get_cache_limit();
  const size_t saved_memory = alloc.get_memory_limit();
  // Pick a small ceiling so we can drive active + cache over it
  // without carving through the device's real heap.
  const size_t ceiling = 8u << 20;
  alloc.set_gc_limit(ceiling);
  alloc.set_cache_limit(ceiling);
  alloc.clear_cache();

  const size_t before = alloc.get_active_memory();
  // Fill the cache with one block.
  auto* blk = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(4u << 20).ptr());
  REQUIRE(blk != nullptr);
  alloc.free(allocator::Buffer{blk});
  REQUIRE(alloc.get_cache_memory() >= (4u << 20));

  // A fresh allocation that would push active + cache + size past
  // the ceiling must release the cache before vkAllocateMemory; the
  // malloc itself still succeeds (the gate only releases, it never
  // fabricates a driver failure).
  auto* fresh = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(8u << 20).ptr());
  REQUIRE(fresh != nullptr);
  CHECK(alloc.get_cache_memory() < (4u << 20));
  alloc.free(allocator::Buffer{fresh});

  alloc.clear_cache();
  alloc.set_cache_limit(saved_cache);
  alloc.set_gc_limit(saved_gc);
  alloc.set_memory_limit(saved_memory);
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
  CHECK(alloc.get_active_memory() == before);
}

TEST_CASE("wide reuse serves a request from any larger cached block") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");

  const size_t saved_memory = alloc.get_memory_limit();
  alloc.clear_cache();
  const size_t before = alloc.get_active_memory();

  // Cache one 8 MiB block, then request 1 MiB. The upstream window
  // (min(2x, size + 2 pages)) rejects the 8 MiB block, so this alloc
  // would reach the driver; wide reuse takes it, and the same
  // VulkanBuffer handle comes back.
  auto* blk = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(8u << 20).ptr());
  REQUIRE(blk != nullptr);
  alloc.free(allocator::Buffer{blk});
  REQUIRE(alloc.get_cache_memory() == (8u << 20));

  auto* fresh = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(1u << 20).ptr());
  REQUIRE(fresh != nullptr);
  CHECK(fresh == blk);
  CHECK(fresh->size == (8u << 20));
  CHECK(alloc.get_cache_memory() == 0);
  alloc.free(allocator::Buffer{fresh});

  alloc.clear_cache();
  alloc.set_memory_limit(saved_memory);
  CHECK(alloc.get_active_memory() == before);
}

TEST_CASE(
    "malloc retries once with a cleared cache on VK_ERROR_OUT_OF_DEVICE_MEMORY") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  alloc.clear_cache();
  auto* cached =
      static_cast<omarchy::VulkanBuffer*>(alloc.malloc(2u << 20).ptr());
  REQUIRE(cached != nullptr);
  alloc.free(allocator::Buffer{cached});
  REQUIRE(alloc.get_cache_memory() >= (2u << 20));

  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  const size_t before_active = alloc.get_active_memory();
  auto* buf =
      static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4u << 20).ptr());
  REQUIRE(buf != nullptr);
  CHECK(buf->memory != VK_NULL_HANDLE);
  CHECK(alloc.get_active_memory() == before_active + (4u << 20));
  CHECK(alloc.get_cache_memory() == 0);
  alloc.free(allocator::Buffer{buf});
  alloc.clear_cache();
  unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  alloc.set_admission_ceiling(0);
}

TEST_CASE("the OOM fallback re-routes to host-visible sysmem and allocates") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  alloc.clear_cache();
  // Simulated OOM on the DEVICE_LOCAL routed request: the allocator must
  // re-select a non-device-local host-visible type (heap[1] sysmem on UMA),
  // clear buf->device_local, and actually re-invoke AllocateMemory.
  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  auto* fallback =
      static_cast<omarchy::VulkanBuffer*>(alloc.malloc(2u << 20).ptr());
  REQUIRE(fallback != nullptr);
  CHECK(fallback->memory != VK_NULL_HANDLE);
  CHECK(fallback->device_local == false);
  CHECK(alloc.get_active_memory() >= (2u << 20));
  alloc.free(allocator::Buffer{fallback});
  alloc.clear_cache();
  unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  alloc.set_admission_ceiling(0);
}

TEST_CASE(
    "malloc retries again after a settle when the first OOM retry also fails") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  alloc.clear_cache();

  // Two consecutive driver OOMs: the kernel may uncharge the freed memory
  // only after vkFreeMemory returns, so an immediate second attempt still
  // fails (#435 reason 2). A short settle and retry must rescue it.
  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "2", 1);
  const size_t before_active = alloc.get_active_memory();
  auto* buf =
      static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4u << 20).ptr());
  unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  alloc.set_admission_ceiling(0);
  REQUIRE(buf != nullptr);
  CHECK(buf->memory != VK_NULL_HANDLE);
  CHECK(alloc.get_active_memory() == before_active + (4u << 20));
  alloc.free(allocator::Buffer{buf});
  alloc.clear_cache();
}

TEST_CASE(
    "a driver refusal teaches malloc the ceiling; later requests trim the cache first") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Pin strict-size reuse: the checks below assert exact cache
  // accounting that a wider-than-requested block would disturb.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);
  alloc.clear_cache();
  alloc.set_admission_ceiling(0);
  alloc.free(alloc.malloc(4u << 20));
  const size_t cache_at_refusal = alloc.get_cache_memory();
  REQUIRE(cache_at_refusal >= (4u << 20));

  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  auto buf = alloc.malloc(8u << 20);
  unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  REQUIRE(buf.ptr() != nullptr);
  // The refusal recorded what was held, cache included, before dropping
  // it (on whichever route this device sends small activations down).
  CHECK(std::max(alloc.get_admission_ceiling(false),
                 alloc.get_admission_ceiling(true)) >= cache_at_refusal);

  // Pin the ceiling just above the live bytes so the check below does not
  // depend on when the drain thread releases other tests' quarantine.
  alloc.free(buf);
  REQUIRE(alloc.get_cache_memory() >= (8u << 20));
  alloc.set_admission_ceiling(alloc.get_active_memory() + (4u << 20));
  auto fresh = alloc.malloc(16u << 20);
  REQUIRE(fresh.ptr() != nullptr);
  // Over the learned ceiling: the cache went before the driver was asked.
  CHECK(alloc.get_cache_memory() == 0);

  // Forgotten: the heap-sized gc ceiling keeps the cache.
  alloc.free(fresh);
  alloc.set_admission_ceiling(0);
  if (alloc.get_gc_limit() > alloc.get_active_memory() + (1u << 30)) {
    auto again = alloc.malloc(32u << 20);
    CHECK(alloc.get_cache_memory() >= (16u << 20));
    alloc.free(again);
  }

  // A stale low ceiling follows the driver up on the next admitted request.
  alloc.clear_cache();
  alloc.set_admission_ceiling(1);
  auto admitted = alloc.malloc(4u << 20);
  CHECK(std::max(alloc.get_admission_ceiling(false),
                 alloc.get_admission_ceiling(true)) >= (4u << 20));
  alloc.free(admitted);
  alloc.set_admission_ceiling(0);
  alloc.clear_cache();
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
}

TEST_CASE("inference weights count toward the working-set ceiling") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  if (omarchy::device().physical_type() ==
      VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
    skip("weights live in VRAM here; the host route does not count them.");
    return;
  }
  auto& alloc = omarchy::allocator();
  alloc.clear_cache();
  alloc.free(alloc.malloc(4u << 20));
  REQUIRE(alloc.get_cache_memory() >= (4u << 20));
  // A ceiling the live bytes fit under with 8 MiB to spare (pinned on
  // both routes): only the 16 MiB weight below can push the next request
  // over it.
  alloc.set_admission_ceiling(
      alloc.get_active_memory() + alloc.get_cache_memory() + (8u << 20));
  allocator::Buffer weight(nullptr);
  try {
    weight = alloc.malloc_weight(16u << 20);
  } catch (const std::runtime_error&) {
    alloc.set_admission_ceiling(0);
    alloc.clear_cache();
    skip("no inference-weight placement on this device.");
    return;
  }
  auto fresh = alloc.malloc(1u << 20);
  CHECK(alloc.get_cache_memory() == 0);
  alloc.set_admission_ceiling(0);
  alloc.free(fresh);
  alloc.free(weight);
  alloc.clear_cache();
}

TEST_CASE("round_size: above 1 MiB at most 12.5% waste, octave sizes exact") {
  using omarchy::round_size;
  CHECK(round_size(1) == 4096);
  CHECK(round_size(4096) == 4096);
  CHECK(round_size(4097) == 8192);
  CHECK(round_size(1u << 20) == (1u << 20));
  // Above 1 MiB there are 8 bins per octave: 128 KiB apart in the first one.
  CHECK(round_size((1u << 20) + 1) == (1u << 20) + (128u << 10));
  // The oMLX expert-offload slot array of Qwen3-30B-A3B at 32 slots is
  // 24 MiB. It must stay 24 MiB; the old power-of-two rule made it 32 MiB
  // (33% more device memory per array) and a 16 GB host ran out of heap.
  CHECK(round_size(24ull << 20) == (24ull << 20));
  CHECK(round_size((24ull << 20) + 1) == (26ull << 20));
  for (int k = 20; k < 40; ++k) {
    CHECK(round_size(1ull << k) == (1ull << k));
  }
  size_t prev = 0;
  for (size_t sz = (1u << 20) + 1; sz < (4ull << 30); sz += 4099ull * 1021) {
    const size_t r = round_size(sz);
    REQUIRE(r >= sz);
    REQUIRE(r % 4096 == 0);
    REQUIRE((r - sz) * 8 <= sz);
    REQUIRE(r >= prev);
    prev = r;
  }
}

TEST_CASE(
    "OOM retry drains submitted batches and releases their quarantined buffers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);

  auto scratch = alloc.malloc(4096);
  auto* scratch_buf = static_cast<omarchy::VulkanBuffer*>(scratch.ptr());
  for (int i = 0; i < 2; ++i) {
    encoder.fill_buffer(scratch_buf->buffer, 0, 4);
    encoder.commit();
    encoder.synchronize();
  }
  for (int i = 0; i < 200 && alloc.has_quarantined(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE_FALSE(alloc.has_quarantined());

  constexpr size_t kBytes = 128u << 20;
  auto src = alloc.malloc(kBytes);
  auto dst = alloc.malloc(kBytes);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());
  array src_view(
      Shape{static_cast<int>(kBytes / sizeof(float))},
      float32,
      nullptr,
      {});
  src_view.set_data(
      allocator::Data(allocator::Buffer{src_buf}, [](allocator::Buffer) {}),
      src_view.size(),
      src_view.strides(),
      src_view.flags(),
      0);
  encoder.add_temporary(src_view);
  for (int i = 0; i < 16; ++i) {
    encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);
  }
  alloc.free(src);
  encoder.commit();
  encoder.fill_buffer(scratch_buf->buffer, 0, 4);
  encoder.commit();
  REQUIRE(alloc.has_quarantined());

  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  auto* buf = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(4u << 20).ptr());
  unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  alloc.set_admission_ceiling(0);
  REQUIRE(buf != nullptr);
  CHECK_FALSE(alloc.has_quarantined());

  alloc.free(allocator::Buffer{buf});
  alloc.clear_cache();
  encoder.synchronize();
  alloc.free(dst);
  alloc.free(scratch);
}

TEST_CASE(
    "cache stays bounded under a shape-changing alloc/free loop") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  const size_t saved_gc = alloc.get_gc_limit();
  const size_t saved_cache = alloc.get_cache_limit();
  const size_t saved_memory = alloc.get_memory_limit();
  const size_t ceiling = 32u << 20;
  alloc.set_gc_limit(ceiling);
  alloc.set_cache_limit(ceiling);
  alloc.clear_cache();

  // Requests grow by 64 KiB per iteration; the size bins reuse storage
  // across neighboring shapes while the GC ceiling bounds the pool.
  std::vector<omarchy::VulkanBuffer*> live;
  for (int i = 0; i < 64; ++i) {
    size_t sz = (1u << 20) + static_cast<size_t>(i) * (64u << 10);
    auto* b = static_cast<omarchy::VulkanBuffer*>(alloc.malloc(sz).ptr());
    REQUIRE(b != nullptr);
    CHECK(b->size == omarchy::round_size(sz));
    if (!live.empty()) {
      alloc.free(allocator::Buffer{live.back()});
      live.pop_back();
    }
    live.push_back(b);
  }
  // Cache must be at or below the cap.
  CHECK(alloc.get_cache_memory() <= ceiling);
  for (auto* b : live) {
    alloc.free(allocator::Buffer{b});
  }
  alloc.clear_cache();
  alloc.set_cache_limit(saved_cache);
  alloc.set_gc_limit(saved_gc);
  alloc.set_memory_limit(saved_memory);
  CHECK(alloc.get_gc_limit() == saved_gc);
}

TEST_CASE(
    "freeing an in-flight buffer drops accounting but quarantines reuse") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);

  constexpr size_t kBytes = 1 << 16;
  auto src = alloc.malloc(kBytes);
  auto dst = alloc.malloc(kBytes);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());
  REQUIRE(src_buf->data != nullptr);
  REQUIRE(dst_buf->data != nullptr);

  // Record (do not submit) a dispatch reading src and register the
  // buffer with the open batch the way primitive eval does: a
  // non-owning array view feeds encoder.add_temporary, which stamps the
  // buffer kPendingCompletion and queues it for the submit-time stamp.
  array src_view(
      Shape{static_cast<int>(kBytes / sizeof(float))},
      float32,
      nullptr,
      {});
  src_view.set_data(
      allocator::Data(allocator::Buffer{src_buf}, [](allocator::Buffer) {}),
      src_view.size(),
      src_view.strides(),
      src_view.flags(),
      0);
  encoder.add_temporary(src_view);
  CHECK(src_buf->completion == omarchy::kPendingCompletion);
  encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);

  size_t active_with_src = alloc.get_active_memory();
  size_t cache_before = alloc.get_cache_memory();
  alloc.free(src);
  // Accounting drops at free() (upstream Metal semantics) even though
  // the recorded dispatch still references the buffer.
  CHECK(alloc.get_active_memory() == active_with_src - kBytes);
  // The buffer is quarantined, not recycled: the reuse cache must not
  // have grown, so the next malloc cannot alias the recorded dispatch.
  CHECK(alloc.get_cache_memory() == cache_before);
  auto* replacement = static_cast<omarchy::VulkanBuffer*>(
      alloc.malloc(kBytes).ptr());
  CHECK(replacement != src_buf);

  // Submit, synchronize (drain V), then push one more submission so the
  // drain runs through V+1: cleanup for the buffer's generation has run
  // and release_quarantine recycles it into the reuse cache.
  encoder.commit();
  encoder.synchronize();
  encoder.fill_buffer(dst_buf->buffer, 0, 4);
  encoder.commit();
  encoder.synchronize();
  CHECK(alloc.get_cache_memory() >= cache_before + kBytes);
  alloc.free(allocator::Buffer{replacement});
  alloc.free(dst);
}

TEST_CASE("the working-set ceiling counts quarantined buffers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Pin strict-size reuse: the checks below assert exact cache
  // accounting that a wider-than-requested block would disturb.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  // Leftover quarantined buffers from other tests drain into the cache
  // mid-check and break the exact accounting below; wait for them first.
  for (int i = 0; i < 200 && alloc.has_quarantined(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE_FALSE(alloc.has_quarantined());
  const size_t saved_gc = alloc.get_gc_limit();
  alloc.clear_cache();

  alloc.free(alloc.malloc(1u << 20));
  REQUIRE(alloc.get_cache_memory() == (1u << 20));

  // A buffer recorded by the open batch and then freed waits in the
  // quarantine: its device memory stays committed to this client.
  constexpr size_t kQuarantined = 16u << 20;
  auto src = alloc.malloc(kQuarantined);
  auto dst = alloc.malloc(4096);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  array src_view(
      Shape{static_cast<int>(kQuarantined / sizeof(float))},
      float32,
      nullptr,
      {});
  src_view.set_data(
      allocator::Data(allocator::Buffer{src_buf}, [](allocator::Buffer) {}),
      src_view.size(),
      src_view.strides(),
      src_view.flags(),
      0);
  encoder.add_temporary(src_view);
  encoder.copy_buffer(
      src_buf->buffer,
      static_cast<omarchy::VulkanBuffer*>(dst.ptr())->buffer,
      4096);
  alloc.free(src);
  REQUIRE(alloc.has_quarantined());
  REQUIRE(alloc.get_cache_memory() == (1u << 20));

  // active + cache + request fits the ceiling with 8 MiB to spare; the
  // 16 MiB quarantine does not, so the malloc must release the cache.
  constexpr size_t kRequest = 4u << 20;
  alloc.set_gc_limit(
      alloc.get_active_memory() + alloc.get_cache_memory() + kRequest +
      (8u << 20));
  auto fresh = alloc.malloc(kRequest);
  alloc.set_gc_limit(saved_gc);
  CHECK(alloc.get_cache_memory() == 0);

  encoder.commit();
  encoder.synchronize();
  alloc.free(fresh);
  alloc.free(dst);
  alloc.clear_cache();
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
}

TEST_CASE("re-recorded buffers stay quarantined until completion") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  constexpr size_t kBytes = 1 << 16;
  constexpr uint32_t kPattern = 0x1234abcd;
  auto src = alloc.malloc(kBytes);
  auto dst = alloc.malloc(kBytes);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());
  array src_view(
      Shape{static_cast<int>(kBytes / sizeof(float))}, float32, nullptr, {});
  src_view.set_data(
      allocator::Data(src, [](allocator::Buffer) {}), src_view.size(), src_view.strides(), src_view.flags(), 0);
  encoder.add_temporary(src_view);
  encoder.fill_buffer(src_buf->buffer, kPattern, kBytes);
  encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);
  encoder.commit();
  encoder.synchronize();

  encoder.add_temporary(src_view);
  encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);
  const size_t cache_before = alloc.get_cache_memory();
  alloc.free(src);
  CHECK(alloc.get_cache_memory() == cache_before);
  auto replacement = alloc.malloc(kBytes);
  CHECK(replacement.ptr() != src.ptr());
  const size_t cache_before_completion = alloc.get_cache_memory();
  encoder.commit();
  encoder.synchronize();
  encoder.fill_buffer(dst_buf->buffer, kPattern, 4);
  encoder.commit();
  encoder.synchronize();
  CHECK(alloc.get_cache_memory() == cache_before_completion + kBytes);
  const auto* words = static_cast<const uint32_t*>(dst_buf->data);
  CHECK(std::all_of(words, words + kBytes / sizeof(uint32_t),
                    [](uint32_t word) { return word == kPattern; }));
  alloc.free(replacement);
  alloc.free(dst);
}

TEST_CASE("dispatch budget rollover tracks writes in the new batch") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& encoder = omarchy::get_command_encoder(new_stream(Device::gpu));
  array first(0.0f);
  array second(0.0f);
  auto fill = [&](array& dst, float value) {
    auto* owner = static_cast<omarchy::VulkanBuffer*>(dst.buffer().ptr());
    const std::array bindings{
        omarchy::ComputeBinding{owner->buffer, 0, sizeof(float), owner}};
    omarchy::ComputeParams params;
    params.count = 1;
    params.output_size = 1;
    params.alpha = value;
    encoder.dispatch_compute(omarchy::ComputeKernel::FillF32, bindings, params, 1);
    return owner->buffer;
  };

  auto& budget = omarchy::batch_work_budget_test_override();
  struct RestoreBudget {
    long long previous;
    ~RestoreBudget() {
      omarchy::batch_work_budget_test_override().store(previous);
    }
  } restore{budget.exchange(1)};
  auto& submits = omarchy::trace::counters().vk_submissions;
  const auto before = submits.load();
  const auto first_buffer = fill(first, 3.0f);
  CHECK(encoder.pending_write_touches(first_buffer));
  const auto second_buffer = fill(second, 7.0f);
  CHECK_EQ(submits.load() - before, 1);
  CHECK_FALSE(encoder.pending_write_touches(first_buffer));
  CHECK(encoder.pending_write_touches(second_buffer));

  encoder.commit();
  encoder.synchronize();
  CHECK_EQ(submits.load() - before, 2);
  CHECK_FALSE(encoder.pending_write_touches(second_buffer));
  CHECK_EQ(first.item<float>(), 3.0f);
  CHECK_EQ(second.item<float>(), 7.0f);
}

TEST_CASE("dispatch bindings stamp their owners against the open batch") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);

  constexpr size_t kBytes = 1 << 16;
  constexpr uint32_t kFloats = kBytes / sizeof(float);
  auto src = alloc.malloc(kBytes);
  auto dst = alloc.malloc(kBytes);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());

  // A dispatch whose binding is the buffer's only reference: no array
  // feeds add_temporary here. dispatch_compute must stamp the binding
  // owner, or a free before submit hands the live VkBuffer handle back
  // to the cache or the destroyer while the batch is still open.
  omarchy::ComputeParams params;
  params.count = kFloats;
  params.output_size = kFloats;
  std::array<omarchy::ComputeBinding, 1> bindings{
      omarchy::ComputeBinding{src_buf->buffer, 0, kBytes, src_buf}};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FillF32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(kFloats));
  CHECK(src_buf->completion == omarchy::kPendingCompletion);

  size_t cache_before = alloc.get_cache_memory();
  alloc.free(src);
  CHECK(alloc.get_cache_memory() == cache_before);

  // Submit (drain V), then push one more submission so the drain runs
  // through V+1 and release_quarantine recycles the buffer.
  encoder.commit();
  encoder.synchronize();
  encoder.fill_buffer(dst_buf->buffer, 0, 4);
  encoder.commit();
  encoder.synchronize();
  CHECK(alloc.get_cache_memory() >= cache_before + kBytes);
  alloc.free(dst);
}

TEST_CASE("an open batch pre-binds each buffer once and submissions pipeline") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  auto& dev = omarchy::device();
  constexpr size_t kBytes = 1 << 16;
  constexpr uint32_t kPattern = 0x00dec0de;
  auto src = alloc.malloc(kBytes);
  auto dst = alloc.malloc(kBytes);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());
  array src_view(
      Shape{static_cast<int>(kBytes / sizeof(float))}, float32, nullptr, {});
  src_view.set_data(
      allocator::Data(src, [](allocator::Buffer) {}), src_view.size(), src_view.strides(), src_view.flags(), 0);

  // The same persistent buffer reaches the open batch three ways - an
  // add_temporary, a dispatch binding owner, and a transfer endpoint -
  // and binds once; dst binds on the copy. Persistent buffers (weights,
  // KV) are the common case, so the batch must not re-list a buffer per
  // binding.
  encoder.add_temporary(src_view);
  omarchy::ComputeParams params;
  params.count = kBytes / sizeof(float);
  params.output_size = kBytes / sizeof(float);
  std::array<omarchy::ComputeBinding, 1> bindings{
      omarchy::ComputeBinding{src_buf->buffer, 0, kBytes, src_buf}};
  encoder.dispatch_compute(
      omarchy::ComputeKernel::FillF32,
      bindings,
      params,
      omarchy::compute_dispatch_group_count(kBytes / sizeof(float)));
  encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);
  CHECK(encoder.open_batch_buffer_count() == 2);

  // Two submissions reserve consecutive completion values back to back:
  // the second queues behind the first without the host joining it - the
  // ring keeps building while earlier submissions execute.
  encoder.commit();
  const uint64_t first = encoder.last_submitted_completion();
  CHECK(first > 0);
  CHECK(encoder.open_batch_buffer_count() == 0);
  encoder.fill_buffer(dst_buf->buffer, kPattern, 4);
  encoder.commit();
  CHECK(encoder.last_submitted_completion() == first + 1);

  encoder.synchronize();
  CHECK(dev.completions().drained_value() >= first + 1);
  const auto* words = static_cast<const uint32_t*>(dst_buf->data);
  CHECK(words[0] == kPattern);
  alloc.free(src);
  alloc.free(dst);
}

TEST_CASE("the OOM retry releases the newest quarantined generation") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Pin strict-size reuse: the checks below assert exact cache and
  // quarantine accounting that a wider-than-requested block disturbs.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  // Leftover quarantined buffers from other tests drain on their own
  // schedule and would fail the empty-quarantine checks below.
  for (int i = 0; i < 200 && alloc.has_quarantined(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE_FALSE(alloc.has_quarantined());

  constexpr size_t kBytes = 1 << 16;
  auto victim = alloc.malloc(kBytes);
  auto scratch = alloc.malloc(kBytes);
  auto* victim_buf = static_cast<omarchy::VulkanBuffer*>(victim.ptr());
  auto* scratch_buf = static_cast<omarchy::VulkanBuffer*>(scratch.ptr());

  // One submitted batch touches victim: at the drain V becomes both the
  // buffer's stamp and the newest drained generation, so the free below
  // parks it in the quarantine (one-generation rule) and no later
  // submission exists whose drain pass would recycle it.
  array victim_view(
      Shape{static_cast<int>(kBytes / sizeof(float))},
      float32,
      nullptr,
      {});
  victim_view.set_data(
      allocator::Data(victim, [](allocator::Buffer) {}),
      victim_view.size(),
      victim_view.strides(),
      victim_view.flags(), 0);
  encoder.add_temporary(victim_view);
  encoder.copy_buffer(victim_buf->buffer, scratch_buf->buffer, kBytes);
  encoder.commit();
  encoder.synchronize();

  const size_t cache_before = alloc.get_cache_memory();
  alloc.free(victim);
  // Newest generation: quarantined, not cached.
  CHECK(alloc.get_cache_memory() == cache_before);

  // Force the OOM retry on a fresh allocation (empty cache so the request
  // really reaches vkAllocateMemory once).
  alloc.clear_cache();
  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  auto retry = alloc.malloc(kBytes + 16);
  alloc.set_admission_ceiling(0);
  // The retry must release the final generation under the dispatcher's
  // own settle rule instead of leaving it parked for the idle tick.
  CHECK(!alloc.has_quarantined());
  alloc.free(retry);
  alloc.free(scratch);
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
}

TEST_CASE("the OOM retry settles on progress, not global idleness") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  // Pin strict-size reuse: the checks below assert exact cache and
  // quarantine accounting that a wider-than-requested block disturbs.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  // Leftover quarantined buffers from other tests drain on their own
  // schedule and would fail the empty-quarantine checks below.
  for (int i = 0; i < 200 && alloc.has_quarantined(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE_FALSE(alloc.has_quarantined());

  constexpr size_t kBytes = 1 << 16;
  auto victim = alloc.malloc(kBytes);
  auto scratch = alloc.malloc(kBytes);
  auto* victim_buf = static_cast<omarchy::VulkanBuffer*>(victim.ptr());
  auto* scratch_buf = static_cast<omarchy::VulkanBuffer*>(scratch.ptr());

  // Quarantine a buffer at the newest drained generation V, then keep a
  // second stream submitting so pending_ never empties and the drain
  // never sits quiet for one poll interval. The OOM retry for a request
  // after V must still settle as soon as a later generation drains -
  // observing V+1 proves cleanup for V - instead of blocking for the
  // whole no-progress budget waiting for unrelated work to stop.
  array victim_view(
      Shape{static_cast<int>(kBytes / sizeof(float))},
      float32,
      nullptr,
      {});
  victim_view.set_data(
      allocator::Data(victim, [](allocator::Buffer) {}),
      victim_view.size(),
      victim_view.strides(),
      victim_view.flags(), 0);
  encoder.add_temporary(victim_view);
  encoder.copy_buffer(victim_buf->buffer, scratch_buf->buffer, kBytes);
  encoder.commit();
  encoder.synchronize();
  alloc.clear_cache();
  alloc.free(victim);

  std::atomic<bool> stop{false};
  std::thread noise([&] {
    Stream b = new_stream(Device::gpu);
    auto& bg_encoder = omarchy::get_command_encoder(b);
    auto chunk = alloc.malloc(64);
    auto* chunk_buf = static_cast<omarchy::VulkanBuffer*>(chunk.ptr());
    while (!stop.load(std::memory_order_relaxed)) {
      bg_encoder.fill_buffer(chunk_buf->buffer, 1, 4);
      bg_encoder.commit();
      bg_encoder.synchronize();
    }
    alloc.free(chunk);
  });

  setenv("MLX_OMARCHY_TEST_OOM_REMAINING", "1", 1);
  const auto t0 = std::chrono::steady_clock::now();
  auto retry = alloc.malloc(kBytes + 16);
  alloc.set_admission_ceiling(0);
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  stop.store(true);
  noise.join();

  // One more submission drains past the noise thread's last generation,
  // releasing its parked buffer, so the quarantine must be empty: the
  // requested generation's buffer sat behind drained generations with
  // signalled fences and had to release across the retry.
  encoder.fill_buffer(scratch_buf->buffer, 0, 4);
  encoder.commit();
  encoder.synchronize();
  CHECK(!alloc.has_quarantined());
  CHECK(elapsed < std::chrono::milliseconds(2000));
  alloc.free(retry);
  alloc.free(scratch);
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
}

// Wave scheduling defaults on for every part (no-gating default); the
// encoder-side capability checks still confine dispatch.
// MLX_OMARCHY_WAVE_SCHED overrides either way.
TEST_CASE("wave scheduling is on for every part") {
  CHECK(omarchy::wave_sched_default_part("Apple M4 Pro (G16S B1)"));
  CHECK(omarchy::wave_sched_default_part("Apple M2 Max (G14C B1)"));
  CHECK(omarchy::wave_sched_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::wave_sched_default_part("Apple M4 (G16G B1)"));
  CHECK(omarchy::wave_sched_default_part("Apple M1 (G13G B1)"));
  CHECK(omarchy::wave_sched_default_part("Apple M1 Max (G13C C0)"));
  CHECK(omarchy::wave_sched_default_part("Apple M6 (G18G B1)"));
  CHECK(omarchy::wave_sched_default_part("llvmpipe (LLVM 15.0.6, 256 bits)"));
}

// The Inkling-2 relative-bias prefill coopmat8 route defaults on for G16S
// and G14C (env-forced +50% med, +42%..+64% per-pair pp2048 e2e on
// M2 Max, bit-identical
// greedy ids — receipts/2026-12-12-w82-g14c-inkling-rel-attn-coopmat8.md);
// every other part keeps the composed f32 route; the 16x16x16 gate admits
// Apple G17C and RADV GFX1201.
TEST_CASE("inkling rel-attention coopmat8 admits G16S and G14C") {
  CHECK(omarchy::inkling_rel_attention_coopmat8_default_part("Apple M4 Pro (G16S B1)"));
  CHECK(omarchy::inkling_rel_attention_coopmat8_default_part("Apple M2 Max (G14C)"));
  CHECK_FALSE(omarchy::inkling_rel_attention_coopmat8_default_part("Apple M4 (G16G B1)"));
  CHECK_FALSE(omarchy::inkling_rel_attention_coopmat8_default_part("Apple M1 Max (G13C)"));
  CHECK(omarchy::inkling_rel_attention_default_part("Apple M5 Max (G17C B1)"));
  CHECK(omarchy::inkling_rel_attention_default_part("AMD Radeon RX 9070 (RADV GFX1201)"));
  CHECK_FALSE(omarchy::inkling_rel_attention_default_part("Apple M2 Max (G14C)"));
  CHECK_FALSE(omarchy::inkling_rel_attention_default_part("AMD Radeon RX 7900 XTX (RADV NAVI31)"));
}

// The fused f16 decode SDPA arm drops its cooperative-matrix clause on G16S at
// every length and on G15S in the one-pass range; MLX_OMARCHY_SDPA_F16_NO_COOPMAT
// overrides either way.
TEST_CASE("f16 decode sdpa without the cooperative matrix defaults on everywhere except G15S two-pass") {
  struct EnvGuard {
    const char* name;
    bool had_value = false;
    std::string value;
    explicit EnvGuard(const char* n) : name(n) {
      if (const char* current = std::getenv(name)) {
        had_value = true;
        value = current;
      }
    }
    ~EnvGuard() {
      if (had_value) {
        setenv(name, value.c_str(), 1);
      } else {
        unsetenv(name);
      }
    }
  } guard("MLX_OMARCHY_SDPA_F16_NO_COOPMAT");

  unsetenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT");
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(1u), 0u);
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(1023u), 0u);
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(1024u), 64u);
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(1025u), 128u);
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(4096u), 128u);
  CHECK_EQ(omarchy::sdpa_decode_f16_two_pass_blocks(8192u), 128u);

  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 1u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 1023u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 1024u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 1025u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 4096u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 8192u));

  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M4 Pro (G16S B1)", 1023u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M4 Pro (G16S B1)", 1024u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M4 Pro (G16S B1)", 8192u));

  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 (G15G B1)", 64u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M4 (G16G B1)", 64u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M2 Max (G14C B1)", 64u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M1 (G13G B1)", 64u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M6 (G18G B1)", 64u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("llvmpipe (LLVM 15.0.6, 256 bits)", 64u));

  // An unlisted part gets the fused kernel only in the one-pass
  // range: two-pass pass 1 can overflow f16 past 1024 keys.
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M6 (G18G B1)", 1023u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M6 (G18G B1)", 1024u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M2 Max (G14C B1)", 2048u));
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("llvmpipe (LLVM 15.0.6, 256 bits)", 4096u));

  setenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT", "1", 1);
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 8192u));
  CHECK(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M1 (G13G B1)", 64u));

  setenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT", "0", 1);
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 64u));
  setenv("MLX_OMARCHY_SDPA_F16_NO_COOPMAT", "", 1);
  CHECK_FALSE(omarchy::sdpa_decode_f16_without_coopmat_part("Apple M3 Pro (G15S B1)", 64u));
}

TEST_CASE("wave levels schedule hazards into strictly ordered waves") {
  using omarchy::TrackedRange;
  using omarchy::WaveNode;
  // The scheduler treats VkBuffer as an opaque key: fake handles suffice.
  auto buf = [](uintptr_t v) {
    return reinterpret_cast<VkBuffer>(v);
  };
  auto rng = [](VkBuffer b, uint64_t off, uint64_t end) {
    return TrackedRange{b, static_cast<VkDeviceSize>(off),
                        static_cast<VkDeviceSize>(end)};
  };
  // Owning node builder: WaveNode holds non-owning spans, so the range
  // vectors must outlive the wave_levels call (same contract as
  // emit_pending, whose spans point into the buffered PendingNodes).
  struct Owned {
    std::vector<TrackedRange> reads;
    std::vector<TrackedRange> writes;
  };
  auto to_nodes = [](std::vector<Owned>& owned) {
    std::vector<WaveNode> nodes;
    nodes.reserve(owned.size());
    for (auto& o : owned) {
      nodes.push_back({o.reads, o.writes});
    }
    return nodes;
  };
  // Property checker: (a) no hazard pair shares a wave, (b) every hazard
  // edge crosses waves (later level > earlier level), (c) each level is
  // the earliest legal wave: 0 without hazard sources, else
  // 1 + max(level of hazard sources).
  auto check = [](std::span<const WaveNode> nodes,
                  std::span<const uint32_t> level) {
    auto overlaps = [](const TrackedRange& a, const TrackedRange& b) {
      return a.buffer == b.buffer && a.offset < b.end && b.offset < a.end;
    };
    for (size_t i = 0; i < nodes.size(); ++i) {
      uint32_t expect = 0;
      for (size_t j = 0; j < i; ++j) {
        bool raw = false, war = false, waw = false;
        for (const auto& r : nodes[i].reads) {
          for (const auto& w : nodes[j].writes) {
            raw = raw || overlaps(r, w);
          }
        }
        for (const auto& w : nodes[i].writes) {
          for (const auto& tw : nodes[j].writes) {
            waw = waw || overlaps(w, tw);
          }
          for (const auto& tr : nodes[j].reads) {
            war = war || overlaps(w, tr);
          }
        }
        bool hazard = raw || waw || war;
        if (hazard) {
          REQUIRE(level[i] > level[j]);
        }
        if (hazard) {
          expect = std::max(expect, level[j] + 1);
        }
      }
      CHECK(level[i] == expect);
      for (size_t k = i + 1; k < nodes.size(); ++k) {
        if (level[i] == level[k]) {
          // Mirror the hazard test on the ordered pair (i earlier).
          bool hazard = false;
          for (const auto& r : nodes[k].reads) {
            for (const auto& w : nodes[i].writes) {
              hazard = hazard || overlaps(r, w);
            }
          }
          for (const auto& w : nodes[k].writes) {
            for (const auto& tw : nodes[i].writes) {
              hazard = hazard || overlaps(w, tw);
            }
            for (const auto& tr : nodes[i].reads) {
              hazard = hazard || overlaps(w, tr);
            }
          }
          CHECK_FALSE(hazard);
        }
      }
    }
  };

  // Grow the slot table mid-node. A range read and written by that node
  // must see earlier nodes, not its own access, even across a rehash.
  {
    const auto a = rng(buf(1), 0, 64);
    const auto b = rng(buf(2), 0, 64);
    std::vector<Owned> owned = {{{a}, {}}, {{b}, {a, b}}, {{a}, {b}}};
    for (uintptr_t i = 3; i <= 80; ++i) {
      owned[1].reads.push_back(rng(buf(i), 0, 64));
    }
    owned.push_back({{}, {owned[1].reads.back()}});
    auto nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    CHECK(level == std::vector<uint32_t>({0, 1, 2, 2}));
    check(nodes, level);
  }

  // Replay a permutation of two equally shaped leaves. The second
  // substitution must not rewrite the result of the first one.
  {
    const auto a = rng(buf(0x1000), 0, 64);
    const auto b = rng(buf(0x2000), 0, 64);
    const std::vector<TrackedRange> captured{a, b};
    auto live = captured;
    for (auto [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
      omarchy::rebind_tracked_ranges(live, captured, from, to);
    }
    std::vector<Owned> owned = {{{}, {b}}, {live, {}}, {{}, {b}}};
    auto nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    CHECK(level == std::vector<uint32_t>({0, 1, 2}));
    CHECK(live[0].buffer == b.buffer);
    CHECK(live[1].buffer == a.buffer);
    check(nodes, level);
  }
  // Read-read sharing stays in one wave.
  {
    VkBuffer b = buf(0x1000);
    std::vector<Owned> owned = {
        {{}, {rng(b, 0, 64)}},   // producer writes b
        {{rng(b, 0, 64)}, {}},   // consumer 1 reads b
        {{rng(b, 0, 64)}, {}},   // consumer 2 reads b
    };
    std::vector<WaveNode> nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    const std::vector<uint32_t> want = {0, 1, 1};
    CHECK(level == want);
    check(nodes, level);
  }
  // RAW, WAR and WAW each force one wave of separation.
  {
    VkBuffer b = buf(0x2000);
    std::vector<Owned> owned = {
        {{rng(b, 0, 64)}, {}},   // reader
        {{}, {rng(b, 0, 64)}},   // WAR writer
        {{}, {rng(b, 0, 64)}},   // WAW writer
        {{rng(b, 0, 64)}, {}},   // RAW reader
    };
    std::vector<WaveNode> nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    const std::vector<uint32_t> want = {0, 1, 2, 3};
    CHECK(level == want);
    check(nodes, level);
  }
  // Disjoint ranges of one buffer do not hazard; independent work hoists
  // ahead of the dependent tail (the wave win: 4 nodes, 2 waves).
  {
    VkBuffer b = buf(0x3000);
    VkBuffer c = buf(0x4000);
    std::vector<Owned> owned = {
        {{}, {rng(b, 0, 100)}},        // A writes b[0,100)
        {{}, {rng(c, 0, 100)}},        // B writes c (independent)
        {{rng(b, 0, 100)}, {}},        // C reads b (needs A)
        {{}, {rng(b, 200, 300)}},      // D writes b[200,300) (independent of A)
    };
    std::vector<WaveNode> nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    const std::vector<uint32_t> want = {0, 0, 1, 0};
    CHECK(level == want);
    check(nodes, level);
  }
  // Diamond: one producer, two consumers, one join writer closes at the
  // wave after both consumers (WAW on the producer, WAR on the reads).
  {
    VkBuffer b = buf(0x5000);
    std::vector<Owned> owned = {
        {{}, {rng(b, 0, 64)}},
        {{rng(b, 0, 64)}, {}},
        {{rng(b, 0, 64)}, {}},
        {{}, {rng(b, 0, 64)}},
    };
    std::vector<WaveNode> nodes = to_nodes(owned);
    auto level = omarchy::wave_levels(nodes);
    const std::vector<uint32_t> want = {0, 1, 1, 2};
    CHECK(level == want);
    check(nodes, level);
  }
}

TEST_CASE("buffer round trip through the Vulkan encoder") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);

  constexpr size_t kBytes = 1 << 16;
  auto src = omarchy::allocator().malloc(kBytes);
  auto dst = omarchy::allocator().malloc(kBytes);
  REQUIRE(src.raw_ptr() != nullptr);
  REQUIRE(dst.raw_ptr() != nullptr);

  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());

  auto* src_bytes = static_cast<uint8_t*>(src_buf->data);
  auto* dst_bytes = static_cast<uint8_t*>(dst_buf->data);
  for (size_t i = 0; i < kBytes; ++i) {
    src_bytes[i] = static_cast<uint8_t>(i % 251);
  }
  std::memset(dst_bytes, 0, kBytes);

  uint64_t submissions_before =
      omarchy::trace::counters().vk_submissions.load();
  uint64_t copies_before = omarchy::trace::counters().vk_buffer_copies.load();

  encoder.copy_buffer(src_buf->buffer, dst_buf->buffer, kBytes);
  encoder.commit();
  encoder.synchronize();

  CHECK(
      omarchy::trace::counters().vk_submissions.load() ==
      submissions_before + 1);
  CHECK(
      omarchy::trace::counters().vk_buffer_copies.load() == copies_before + 1);

  size_t mismatches = 0;
  for (size_t i = 0; i < kBytes; ++i) {
    if (src_bytes[i] != dst_bytes[i]) {
      mismatches++;
    }
  }
  CHECK(mismatches == 0);
}

TEST_CASE("device staging upload and download round trip across 4 MiB chunks") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& dev = omarchy::device();
  // Exercise both a small scalar-sized transfer and a multi-chunk transfer
  // exceeding kWeightStagingBytes (4 MiB).
  for (size_t bytes : {size_t{4}, size_t{4096}, size_t{(4u << 20) + 123}}) {
    auto buf = omarchy::allocator().malloc(bytes);
    auto* vb = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    REQUIRE(vb != nullptr);
    std::vector<uint8_t> src(bytes);
    for (size_t i = 0; i < bytes; ++i) {
      src[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }
    std::vector<uint8_t> dst(bytes, 0u);
    dev.upload_host_to_device(vb->buffer, src.data(), bytes);
    dev.download_device_to_host(vb->buffer, dst.data(), bytes);
    CHECK(dst == src);
    omarchy::allocator().free(buf);
  }
}

TEST_CASE("device staging transfers bound timeout, pin in-flight buffer, and recover") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& dev = omarchy::device();
  auto& alloc = omarchy::allocator();
  constexpr size_t kBytes = 4096;
  std::vector<uint8_t> src(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    src[i] = static_cast<uint8_t>((i * 73u + 9u) & 0xFFu);
  }

  // Upload timeout: throws bounded Timeout, pins target buffer in quarantine on
  // free(), then recovers once the real fence has signalled.
  {
    auto buf = alloc.malloc(kBytes);
    auto* vb = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    REQUIRE(vb != nullptr);
    setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
    std::string msg;
    try {
      dev.upload_host_to_device(vb->buffer, src.data(), kBytes);
    } catch (const std::exception& ex) {
      msg = ex.what();
    }
    unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
    CHECK(msg.find("Timeout") != std::string::npos);
    CHECK(msg.find("upload") != std::string::npos);

    // Freeing while pinned must quarantine (preserve lifetime), never destroy/recycle.
    alloc.free(buf);
    CHECK(alloc.has_quarantined());
    alloc.release_quarantine(UINT64_MAX);
    CHECK(alloc.has_quarantined());

    // Next transfer polls the real fence, clears in-flight + unpins prior buffer,
    // and completes cleanly (retry briefly if software Vulkan is still retiring
    // the real 4 KiB copy; that also verifies in-flight rejection while busy).
    auto buf2 = alloc.malloc(kBytes);
    auto* vb2 = static_cast<omarchy::VulkanBuffer*>(buf2.ptr());
    REQUIRE(vb2 != nullptr);
    std::vector<uint8_t> dst(kBytes, 0u);
    const auto recover_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
      try {
        dev.upload_host_to_device(vb2->buffer, src.data(), kBytes);
        break;
      } catch (const std::exception& ex) {
        if (std::string(ex.what()).find("still in flight") ==
                std::string::npos ||
            std::chrono::steady_clock::now() >= recover_deadline) {
          throw;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    dev.download_device_to_host(vb2->buffer, dst.data(), kBytes);
    CHECK(dst == src);

    // Prior buffer is now unpinned and reclaimable.
    alloc.release_quarantine(dev.completions().drained_value());
    alloc.free(buf2);
  }

  // Download timeout: throws bounded Timeout, preserves resources, and recovers.
  {
    auto buf = alloc.malloc(kBytes);
    auto* vb = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
    REQUIRE(vb != nullptr);
    dev.upload_host_to_device(vb->buffer, src.data(), kBytes);
    std::vector<uint8_t> dst(kBytes, 0u);
    setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
    std::string msg;
    try {
      dev.download_device_to_host(vb->buffer, dst.data(), kBytes);
    } catch (const std::exception& ex) {
      msg = ex.what();
    }
    unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
    CHECK(msg.find("Timeout") != std::string::npos);
    CHECK(msg.find("download") != std::string::npos);

    // Retry recovers once the real fence retires and returns exact bytes.
    std::fill(dst.begin(), dst.end(), 0u);
    const auto recover_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
      try {
        dev.download_device_to_host(vb->buffer, dst.data(), kBytes);
        break;
      } catch (const std::exception& ex) {
        if (std::string(ex.what()).find("still in flight") ==
                std::string::npos ||
            std::chrono::steady_clock::now() >= recover_deadline) {
          throw;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    CHECK(dst == src);
    alloc.free(buf);
  }
}

TEST_CASE("runtime teardown preserves parent instance and child handles when staging transfer is still pending") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto read_teardown_file = [](const std::string& path) {
    std::ifstream f(path);
    std::map<std::string, int> kv;
    std::string line;
    while (std::getline(f, line)) {
      auto eq = line.find('=');
      if (eq != std::string::npos) {
        kv[line.substr(0, eq)] = std::stoi(line.substr(eq + 1));
      }
    }
    return kv;
  };
  const std::string pid_tag = std::to_string(static_cast<long>(::getpid()));

  // Baseline idle shutdown: retires dependent handles, VkDevice, and VkInstance together.
  {
    const std::string out_path =
        "/tmp/omarchy-teardown-idle-" + pid_tag + ".txt";
    ::unlink(out_path.c_str());
    ::setenv("MLX_OMARCHY_TEST_TEARDOWN_OUT", out_path.c_str(), 1);
    ChildRun run = run_child("reopen", 30);
    ::unsetenv("MLX_OMARCHY_TEST_TEARDOWN_OUT");
    CHECK_FALSE(run.timed_out);
    CHECK_FALSE(run.signaled);
    CHECK(run.code == 0);
    auto kv = read_teardown_file(out_path);
    ::unlink(out_path.c_str());
    CHECK(kv["devices_destroyed"] == 1);
    CHECK(kv["devices_preserved"] == 0);
    CHECK(kv["instance_destroyed"] == 1);
    CHECK(kv["completions_handles_destroyed"] == 1);
    CHECK(kv["compute_handles_destroyed"] == 1);
  }

  // Still-pending staging transfer at shutdown: preserves dependent handles,
  // VkDevice, and parent VkInstance together without hanging or crashing.
  {
    const std::string out_path =
        "/tmp/omarchy-teardown-pending-" + pid_tag + ".txt";
    ::unlink(out_path.c_str());
    ::setenv("MLX_OMARCHY_TEST_TEARDOWN_OUT", out_path.c_str(), 1);
    ChildRun run = run_child("staging_pending_shutdown", 30);
    ::unsetenv("MLX_OMARCHY_TEST_TEARDOWN_OUT");
    CHECK_FALSE(run.timed_out);
    CHECK_FALSE(run.signaled);
    CHECK(run.code == 0);
    auto kv = read_teardown_file(out_path);
    ::unlink(out_path.c_str());
    CHECK(kv["devices_destroyed"] == 0);
    CHECK(kv["devices_preserved"] == 1);
    CHECK(kv["instance_destroyed"] == 0);
    CHECK(kv["completions_handles_destroyed"] == 0);
    CHECK(kv["compute_handles_destroyed"] == 0);
  }
}

TEST_CASE("events synchronize between streams") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream a = new_stream(Device::gpu);
  Stream b = new_stream(Device::gpu);

  Event e{a};
  e.set_value(1);
  CHECK_FALSE(e.is_signaled());

  e.signal(a); // asynchronous signal submission
  e.wait(); // host wait on the device timeline semaphore
  CHECK(e.is_signaled());

  // A wait recorded on another stream must not hang and must be honored by
  // that stream's submissions.
  auto& enc_b = omarchy::get_command_encoder(b);
  e.wait(b);
  auto buf = omarchy::allocator().malloc(4096);
  auto* buf_ptr = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
  enc_b.fill_buffer(buf_ptr->buffer, 0, 4096);
  enc_b.commit();
  enc_b.synchronize();
  CHECK(e.is_signaled());
  omarchy::allocator().free(buf);
}

TEST_CASE("queued event wait survives destruction of the Event") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream a = new_stream(Device::gpu);
  Stream b = new_stream(Device::gpu);
  {
    Event e{a};
    e.set_value(1);
    e.signal(a);
    e.wait(b); // queued on encoder b as a raw wait before the fix
  } // e destroyed here: the encoder must keep the semaphore alive
  auto& enc_b = omarchy::get_command_encoder(b);
  auto buf = omarchy::allocator().malloc(4096);
  auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
  enc_b.fill_buffer(p->buffer, 7, 4096);
  enc_b.commit(); // must never submit a destroyed VkSemaphore
  enc_b.synchronize();
  CHECK(*static_cast<uint32_t*>(p->data) == 7u);
  omarchy::allocator().free(buf);
}

TEST_CASE("cross-stream event ordering is preserved") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream a = new_stream(Device::gpu);
  Stream b = new_stream(Device::gpu);

  constexpr size_t kBytes = 1 << 16;
  auto src = omarchy::allocator().malloc(kBytes);
  auto mid = omarchy::allocator().malloc(kBytes);
  auto dst = omarchy::allocator().malloc(kBytes);
  auto* src_bytes = static_cast<uint8_t*>(
      static_cast<omarchy::VulkanBuffer*>(src.ptr())->data);
  auto* mid_bytes = static_cast<uint8_t*>(
      static_cast<omarchy::VulkanBuffer*>(mid.ptr())->data);
  auto* dst_bytes = static_cast<uint8_t*>(
      static_cast<omarchy::VulkanBuffer*>(dst.ptr())->data);
  for (size_t i = 0; i < kBytes; ++i) {
    src_bytes[i] = static_cast<uint8_t>(i % 251);
  }
  std::memset(mid_bytes, 0, kBytes);
  std::memset(dst_bytes, 0, kBytes);

  // MLX order: the consumer records its wait before the producer signals.
  Event e{a};
  e.set_value(1);
  e.wait(b);

  auto& enc_a = omarchy::get_command_encoder(a);
  auto& enc_b = omarchy::get_command_encoder(b);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* mid_buf = static_cast<omarchy::VulkanBuffer*>(mid.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());

  enc_a.copy_buffer(src_buf->buffer, mid_buf->buffer, kBytes);
  e.signal(a); // signal submission follows the copy on stream a
  enc_b.copy_buffer(mid_buf->buffer, dst_buf->buffer, kBytes);
  enc_b.commit(); // gated on the event by the queued timeline wait
  enc_b.synchronize();

  size_t mismatches = 0;
  for (size_t i = 0; i < kBytes; ++i) {
    if (src_bytes[i] != dst_bytes[i]) {
      mismatches++;
    }
  }
  CHECK(mismatches == 0);

  omarchy::allocator().free(src);
  omarchy::allocator().free(mid);
  omarchy::allocator().free(dst);
}

namespace {
// RAII pin for defer_commits_test_override so a failing CHECK cannot leak
// the mode into later cases.
struct DeferOverride {
  explicit DeferOverride(long long v) {
    prev = omarchy::defer_commits_test_override().exchange(v);
  }
  ~DeferOverride() {
    omarchy::defer_commits_test_override().store(prev);
  }
  long long prev;
};
} // namespace

TEST_CASE("wait-before-signal ordering holds under deferred commits") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  DeferOverride defer(1);
  Stream a = new_stream(Device::gpu);
  Stream b = new_stream(Device::gpu);

  constexpr size_t kBytes = 1 << 16;
  auto src = omarchy::allocator().malloc(kBytes);
  auto mid = omarchy::allocator().malloc(kBytes);
  auto dst = omarchy::allocator().malloc(kBytes);
  auto* src_bytes =
      static_cast<uint8_t*>(static_cast<omarchy::VulkanBuffer*>(src.ptr())->data);
  auto* dst_bytes =
      static_cast<uint8_t*>(static_cast<omarchy::VulkanBuffer*>(dst.ptr())->data);
  for (size_t i = 0; i < kBytes; ++i) {
    src_bytes[i] = static_cast<uint8_t>(i % 251);
  }
  std::memset(dst_bytes, 0, kBytes);

  // The consumer queues its wait before the producer signals: a deferred
  // signal must still submit (has_waiters forces it eager, and
  // enc_b.synchronize()'s flush covers any signal that slipped through).
  Event e{a};
  e.set_value(1);
  e.wait(b);

  auto& enc_a = omarchy::get_command_encoder(a);
  auto& enc_b = omarchy::get_command_encoder(b);
  auto* src_buf = static_cast<omarchy::VulkanBuffer*>(src.ptr());
  auto* mid_buf = static_cast<omarchy::VulkanBuffer*>(mid.ptr());
  auto* dst_buf = static_cast<omarchy::VulkanBuffer*>(dst.ptr());

  enc_a.copy_buffer(src_buf->buffer, mid_buf->buffer, kBytes);
  e.signal(a);
  enc_b.copy_buffer(mid_buf->buffer, dst_buf->buffer, kBytes);
  enc_b.commit();
  enc_b.synchronize();

  size_t mismatches = 0;
  for (size_t i = 0; i < kBytes; ++i) {
    if (src_bytes[i] != dst_bytes[i]) {
      mismatches++;
    }
  }
  CHECK(mismatches == 0);

  omarchy::allocator().free(src);
  omarchy::allocator().free(mid);
  omarchy::allocator().free(dst);
}

TEST_CASE("a deferred producer on another thread is flushed by the waiter") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  DeferOverride defer(1);
  Stream host_s = new_stream(Device::gpu);
  Event e{host_s};
  e.set_value(1);

  // The producer stream lives on the worker thread's encoder map: the
  // waiter's flush cannot see it through get_command_encoders() and must
  // reach it through the deferred-signal registry. The worker stays alive
  // until the wait completes so its encoder stays registered.
  std::atomic<bool> signaled{false};
  std::atomic<bool> done{false};
  std::thread producer([&]() {
    Stream a = new_stream(Device::gpu);
    auto& enc_a = omarchy::get_command_encoder(a);
    auto buf = omarchy::allocator().malloc(4096);
    enc_a.fill_buffer(
        static_cast<omarchy::VulkanBuffer*>(buf.ptr())->buffer, 0x11, 4096);
    e.signal(a); // defers: encoder is non-idle, event has no waiters yet
    omarchy::allocator().free(buf);
    signaled.store(true, std::memory_order_release);
    while (!done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  });
  while (!signaled.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  // Without the cross-thread flush this blocks until the watchdog.
  e.wait();
  done.store(true, std::memory_order_release);
  producer.join();
  CHECK(e.is_signaled());
}

TEST_CASE("wait_outstanding_submissions flushes deferred signal producers") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  DeferOverride defer(1);
  Stream a = new_stream(Device::gpu);
  Stream b = new_stream(Device::gpu);
  auto& enc_a = omarchy::get_command_encoder(a);
  auto& enc_b = omarchy::get_command_encoder(b);
  Event e{a};
  e.set_value(1);
  auto buf = omarchy::allocator().malloc(4096);
  enc_a.fill_buffer(
      static_cast<omarchy::VulkanBuffer*>(buf.ptr())->buffer, 0x22, 4096);
  e.signal(a); // non-idle encoder, no waiters yet: the signal defers
  CHECK(enc_a.deferred_signals_pending());
  // The recycled-fill ordering wait rides stream b's next submission, and
  // on a single in-order queue a wait that lands ahead of its producer's
  // submission deadlocks the queue. The wait must therefore flush the
  // deferred producer first, exactly like Event::wait does.
  enc_b.wait_outstanding_submissions();
  CHECK_FALSE(enc_a.deferred_signals_pending());
  CHECK(enc_a.last_submitted_completion() != 0);
  auto buf_b = omarchy::allocator().malloc(4096);
  enc_b.fill_buffer(
      static_cast<omarchy::VulkanBuffer*>(buf_b.ptr())->buffer, 0x33, 4096);
  enc_b.commit();
  enc_b.synchronize();
  CHECK(e.is_signaled());
  omarchy::allocator().free(buf);
  omarchy::allocator().free(buf_b);
}

TEST_CASE("coalesced signals on one event dedup to a single submission") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  DeferOverride defer(1);
  Stream a = new_stream(Device::gpu);
  auto& enc_a = omarchy::get_command_encoder(a);
  auto buf = omarchy::allocator().malloc(4096);
  auto* vb = static_cast<omarchy::VulkanBuffer*>(buf.ptr());

  Event e{a};
  e.set_value(1);
  // Two queued signals for the same semaphore in one batch: the submit
  // must emit the handle once at the max value, and both on_submit hooks
  // still fire. A duplicate pSignalSemaphores entry trips validation (and
  // drivers that reject the submit outright) on real hardware.
  enc_a.fill_buffer(vb->buffer, 0x22, 4096);
  e.signal(a);
  e.set_value(2);
  e.signal(a);
  enc_a.commit();
  enc_a.synchronize();

  CHECK(e.is_signaled());
  omarchy::allocator().free(buf);
}

TEST_CASE("handler-only commit runs handlers after prior queue work") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);
  auto buf = omarchy::allocator().malloc(4096);
  auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());

  // Prior GPU work, submitted asynchronously.
  enc.fill_buffer(p->buffer, 0x5a, 4096);

  // A submission with only a completion handler (the fill_zero edge: no
  // aligned 4-byte word to record). It must still be submitted and ordered
  // after the fill.
  std::atomic<bool> ran{false};
  enc.add_completed_handler([&ran]() { ran.store(true); });
  enc.commit();
  enc.synchronize();
  // synchronize() joins the dispatcher drain: the handler must have run
  // before it returns (pins the drain-join contract).
  CHECK(ran.load());
  CHECK(*static_cast<uint32_t*>(p->data) == 0x5au);
  omarchy::allocator().free(buf);
}

TEST_CASE("wait joins a handler the background drain is still running") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);

  // Race under test: the background dispatcher thread takes a submission
  // out of pending_ and starts its handler while another thread calls
  // wait() for the same value. The caller's inline drain then finds an
  // empty pending_, and wait() must still not return until the handler
  // finishes (the drained_value_ join). Each round blocks the handler
  // until this test releases it, so a wait() that returns first is
  // detected by state, not by timing.
  constexpr int kRaces = 20;
  for (int i = 0; i < kRaces; ++i) {
    std::promise<void> started_promise;
    std::future<void> started = started_promise.get_future();
    std::promise<void> release_promise;
    std::future<void> release = release_promise.get_future();
    std::atomic<bool> handler_finished{false};
    std::atomic<bool> sync_returned{false};
    std::atomic<bool> finished_at_return{false};
    std::string sync_error;

    enc.add_completed_handler([&]() {
      started_promise.set_value();
      release.wait();
      handler_finished.store(true);
    });
    enc.commit();

    // The handler signals only after the dispatcher moved the entry out
    // of pending_, so every synchronize() below is guaranteed to hit the
    // raced path: the caller-side drain finds nothing to run.
    auto started_status = started.wait_for(std::chrono::seconds(10));
    CHECK(started_status == std::future_status::ready);
    if (started_status != std::future_status::ready) {
      release_promise.set_value();
      enc.synchronize();
      continue;
    }

    std::thread waiter([&]() {
      try {
        enc.synchronize();
      } catch (const std::exception& ex) {
        sync_error = ex.what();
      }
      // Handler state at the instant synchronize returned.
      finished_at_return.store(handler_finished.load());
      sync_returned.store(true);
    });

    // Bounded detection window, not the proof: a broken wait() returns
    // immediately once pending_ is empty, so sync_returned lands here
    // within microseconds of the thread starting. The proof is the state
    // check below: synchronize returned while the blocked handler
    // provably had not finished (this thread has not released it yet).
    auto window =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    while (!sync_returned.load() && std::chrono::steady_clock::now() < window) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Unblock the handler and join. On correct code the waiter is still
    // inside the drained_value_ join here; the release is what lets it
    // return.
    release_promise.set_value();
    waiter.join();

    CHECK(sync_error.empty());
    CHECK(finished_at_return.load());
    CHECK(handler_finished.load());
  }
}

TEST_CASE(
    "wait serializes against the background drain to preserve handler order") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);
  auto buf = omarchy::allocator().malloc(64);
  auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());

  // V1's handler blocks until the test releases it. V2 is enqueued and
  // waited on from a second thread while V1 is still executing on the
  // background dispatcher. drain_through is serialized end to end
  // through drain_mutex_, so the waiter's drain cannot run V2's handler
  // before V1's drain finishes.
  std::promise<void> v1_started_promise;
  std::future<void> v1_started = v1_started_promise.get_future();
  std::promise<void> v1_release_promise;
  std::future<void> v1_release = v1_release_promise.get_future();
  std::atomic<bool> v1_done{false};
  std::atomic<bool> wait_returned{false};
  std::atomic<bool> wait_returned_after_v1{false};
  std::string wait_error;

  enc.fill_buffer(p->buffer, 0xa5, 64);
  enc.add_completed_handler([&]() {
    v1_started_promise.set_value();
    v1_release.wait();
    v1_done.store(true);
  });
  // This test targets the CompletionDispatcher's drain serialization, so
  // the submission must be on the queue immediately: commit_now() (plain
  // commit() defers into the open batch by design).
  enc.commit();

  auto v1_status = v1_started.wait_for(std::chrono::seconds(10));
  CHECK(v1_status == std::future_status::ready);
  if (v1_status != std::future_status::ready) {
    v1_release_promise.set_value();
    enc.synchronize();
    omarchy::allocator().free(buf);
    return;
  }

  // Submit V2 (handler-only) on this thread, then synchronize it from a
  // second thread. The waiter enters drain_through(V2) and must block
  // until V1's drain releases drain_mutex_.
  enc.add_completed_handler([]() {});
  enc.commit();

  std::thread waiter([&]() {
    try {
      enc.synchronize();
    } catch (const std::exception& ex) {
      wait_error = ex.what();
    }
    wait_returned_after_v1.store(v1_done.load());
    wait_returned.store(true);
  });

  // Bounded window for the waiter to reach drain_through. A broken
  // serializer returns here within microseconds: V2 was enqueued, the
  // GPU signaled it, and the waiter's drain_through would find nothing
  // blocking it.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK_FALSE(wait_returned.load());

  // Release V1; the waiter now makes progress and synchronize returns.
  v1_release_promise.set_value();
  waiter.join();

  CHECK(wait_error.empty());
  CHECK(wait_returned.load());
  CHECK(wait_returned_after_v1.load());
  omarchy::allocator().free(buf);
}

TEST_CASE(
    "freed arrays release promptly while buffers stay quarantined in"
    " flight") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);
  auto& alloc = omarchy::allocator();

  auto arr = zeros({1024}, float32);
  arr.eval();
  std::weak_ptr<void> observed = arr.data_shared_ptr();
  auto* arr_buf = static_cast<omarchy::VulkanBuffer*>(arr.buffer().ptr());

  // A large fill stretches execution so the submission is still running
  // while the checks below run. (Gating via an unsatisfied timeline wait
  // would stall the queue: the satisfying signal itself travels on the
  // same single queue.)
  constexpr VkDeviceSize kBigBytes = 256ull << 20;
  auto scratch = alloc.malloc(kBigBytes);
  auto* scratch_buf = static_cast<omarchy::VulkanBuffer*>(scratch.ptr());
  enc.fill_buffer(scratch_buf->buffer, 0x11, kBigBytes);
  enc.fill_buffer(arr_buf->buffer, 0x33, 4096);
  enc.add_temporary(arr); // register the buffer with the open batch
  enc.commit(); // in flight

  size_t cache_before = alloc.get_cache_memory();
  // Drop the caller's reference while work is queued (arrays have no
  // default ctor: reassign to a fresh array). Array lifetime is
  // independent of in-flight work: the Data releases immediately, while
  // the raw buffer is quarantined out of the reuse cache until a
  // generation after its submission drains.
  arr = zeros({1}, float32);
  CHECK(observed.expired());
  CHECK(alloc.get_cache_memory() == cache_before);

  enc.synchronize(); // bounded completion wait; joins handler execution
  // The submission's execution fence gates the release now: the block
  // recycles on the first drain after the fence signals (the timeline
  // semaphore alone does not prove the batch's writes are done). Poll
  // briefly for that release instead of demanding it synchronously.
  bool released = false;
  for (int i = 0; i < 200 && !released; ++i) {
    released = alloc.get_cache_memory() >= cache_before + 4096;
    if (!released) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  CHECK(released);

  alloc.free(scratch);
}

TEST_CASE(
    "eager per-node commits reuse ring slots without host joins") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);
  constexpr size_t kBytes = 16u << 20;
  auto buf = omarchy::allocator().malloc(kBytes);
  auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());

  // Explicit-commit contract: every commit submits. The in-flight ring does
  // not host-join the previous submission as the pre-ring encoder did
  // (that join was the dominant decode cost in the 2026-09-02 profile).
  // Ordering still holds end to end (each node carries its full barrier
  // pair), so the final bytes carry the last iteration's value.
  constexpr int kIters = 8;
  uint64_t submissions_before =
      omarchy::trace::counters().vk_submissions.load();
  for (int i = 0; i < kIters; ++i) {
    enc.fill_buffer(p->buffer, (i % 2) ? 0x5a5a5a5au : 0xa5a5a5a5u, kBytes);
    enc.commit();
  }
  CHECK(
      omarchy::trace::counters().vk_submissions.load() ==
      submissions_before + kIters);
  enc.synchronize();
  CHECK(enc.synchronized());
  const uint32_t expected = ((kIters - 1) % 2) ? 0x5a5a5a5au : 0xa5a5a5a5u;
  const auto* words = static_cast<const uint32_t*>(p->data);
  size_t mismatches = 0;
  for (size_t i = 0; i < kBytes / sizeof(uint32_t); ++i) {
    if (words[i] != expected) {
      mismatches++;
    }
  }
  CHECK(mismatches == 0);
  omarchy::allocator().free(buf);
}

TEST_CASE("Event::wait joins completion handlers without polling") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto buf = omarchy::allocator().malloc(8);
  auto* p = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
  std::memset(p->data, 0, 8);
  auto& enc = omarchy::get_command_encoder(s);
  enc.fill_buffer(p->buffer, 0x2a, 8);
  uint8_t* bytes = static_cast<uint8_t*>(p->data);
  enc.add_completed_handler([&bytes]() { bytes[0] = 0x5a; });
  enc.commit();
  Event e{s};
  e.set_value(1);
  e.signal(s);
  e.wait(); // direct host wait; must join the handler boundary
  CHECK(bytes[0] == 0x5a);
  omarchy::allocator().free(buf);
}

TEST_CASE("sub-word zero fill then copy stays zero without syncs") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  set_default_device(Device::gpu);
  // 3 bytes: sub-word, so fill_zero writes host-side edges; the follow-up
  // copy must never observe stale bytes despite no intermediate sync.
  auto a = zeros({3}, uint8);
  a.eval();
  auto b = copy(a);
  b.eval();
  synchronize(default_stream(default_device()));
  const auto* d = b.data<uint8_t>();
  for (int i = 0; i < 3; ++i) {
    CHECK_EQ(d[i], uint8_t(0));
  }
}

TEST_CASE("zero-scalar fast path refuses GPU-produced scalars") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  set_default_device(Device::gpu);
  Stream s = new_stream(Device::gpu);

  auto lit = array(0.0f);
  auto copied = copy(lit, s);
  copied.eval();
  synchronize(s);
  CHECK_EQ(copied.data<float>()[0], 0.0f);

  auto produced = zeros({1}, float32, s);
  array out({1.0f, 1.0f, 1.0f, 1.0f});
  CHECK_THROWS_AS(fill_gpu(produced, out, s), std::runtime_error);
}

TEST_CASE("host event bridges a GPU-stream signal") {
  if (!cpu::is_available()) {
    skip("requires a development build with the CPU backend enabled.");
    return;
  }
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  Stream cs = new_stream(Device::cpu);
  Stream gs = new_stream(Device::gpu);
  auto buf = omarchy::allocator().malloc(16);
  auto* vkbuf = static_cast<omarchy::VulkanBuffer*>(buf.ptr());
  auto& encoder = omarchy::get_command_encoder(gs);
  Event e{cs};
  e.set_value(1);
  e.signal(cs);
  e.wait();
  CHECK(e.is_signaled());

  e.wait(gs);
  encoder.fill_buffer(vkbuf->buffer, 0x11, 16);
  encoder.commit();
  encoder.synchronize();
  CHECK_EQ(static_cast<uint32_t*>(vkbuf->data)[0], 0x11u);

  e.set_value(2);
  encoder.fill_buffer(vkbuf->buffer, 0x22, 16);
  e.signal(gs);
  e.wait(gs);
  encoder.fill_buffer(vkbuf->buffer, 0x33, 16);
  encoder.commit();
  encoder.synchronize();
  e.wait();
  CHECK(e.is_signaled());
  CHECK_EQ(static_cast<uint32_t*>(vkbuf->data)[0], 0x33u);
  omarchy::allocator().free(buf);
}

TEST_CASE("CPU-produced event gates a GPU consumer without blocking eval") {
  if (!cpu::is_available()) {
    skip("requires a development build with the CPU backend enabled.");
    return;
  }
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }

  auto result = run_child("cpu_event_signal_first", 10);
  CHECK_FALSE(result.timed_out);
  CHECK_EQ(result.code, 0);
}

TEST_CASE("GPU wait before CPU signal keeps producer stream order") {
  if (!cpu::is_available()) {
    skip("requires a development build with the CPU backend enabled.");
    return;
  }
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }

  auto result = run_child("cpu_event_wait_first", 10);
  CHECK_FALSE(result.timed_out);
  CHECK_EQ(result.code, 0);
}

TEST_CASE("CPU-only event keeps scheduler errors and needs no GPU") {
  if (!cpu::is_available()) {
    skip("requires a development build with the CPU backend enabled.");
    return;
  }

  Stream producer = new_stream(Device::cpu);
  Event produced{producer};
  produced.set_value(1);
  scheduler::enqueue(producer, []() {
    throw std::runtime_error("cpu producer failed");
  });
  produced.signal(producer);
  CHECK_THROWS_WITH(produced.wait(), "cpu producer failed");
}

TEST_CASE("device_info returns stable references under concurrent access") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  const auto& info0 = gpu::device_info(0);
  auto name_it = info0.find("device_name");
  REQUIRE(name_it != info0.end());
  const auto* name0 = std::get_if<std::string>(&name_it->second);
  REQUIRE(name0 != nullptr);

  std::atomic<bool> stop{false};
  std::vector<std::thread> hammers;
  for (int t = 0; t < 4; ++t) {
    hammers.emplace_back([&stop]() {
      while (!stop.load()) {
        (void)gpu::device_info(0);
      }
    });
  }
  // The same map object and the same entries must come back every time.
  for (int i = 0; i < 2000; ++i) {
    const auto& info = gpu::device_info(0);
    CHECK(&info == &info0);
    auto it = info.find("device_name");
    REQUIRE(it != info.end());
    CHECK(&it->second == &name_it->second);
  }
  stop.store(true);
  for (auto& t : hammers) {
    t.join();
  }
  CHECK_FALSE(name0->empty());
}

TEST_CASE("independent streams measure against the serialized sum") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& dev = omarchy::device(0);
  if (dev.capabilities().driver_id == VK_DRIVER_ID_MESA_LLVMPIPE) {
    skip("software Vulkan has no independent GPU execution.");
    return;
  }
  std::cout << "[receipt] device exposes " << dev.capabilities().queue_count
            << " queue(s); measuring overlap on one VkQueue\n";

  constexpr size_t kBytes = 8 << 20;
  Stream s1 = new_stream(Device::gpu);
  Stream s2 = new_stream(Device::gpu);
  auto a1 = omarchy::allocator().malloc(kBytes);
  auto b1 = omarchy::allocator().malloc(kBytes);
  auto a2 = omarchy::allocator().malloc(kBytes);
  auto b2 = omarchy::allocator().malloc(kBytes);
  auto* x1 = static_cast<omarchy::VulkanBuffer*>(a1.ptr());
  auto* y1 = static_cast<omarchy::VulkanBuffer*>(b1.ptr());
  auto* x2 = static_cast<omarchy::VulkanBuffer*>(a2.ptr());
  auto* y2 = static_cast<omarchy::VulkanBuffer*>(b2.ptr());
  std::memset(x1->data, 0x11, kBytes);
  std::memset(x2->data, 0x22, kBytes);

  auto& enc1 = omarchy::get_command_encoder(s1);
  auto& enc2 = omarchy::get_command_encoder(s2);
  auto clock = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
  };

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 2; ++i) {
    enc1.copy_buffer(x1->buffer, y1->buffer, kBytes);
    enc1.commit();
  }
  enc1.synchronize();
  double per_iter = clock(t0) / 2.0;
  int iters = static_cast<int>(0.35 / per_iter);
  iters = std::max(2, std::min(iters, 400));

  auto run_serialized = [&]() {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      enc1.copy_buffer(x1->buffer, y1->buffer, kBytes);
      enc1.commit();
    }
    enc1.synchronize();
    for (int i = 0; i < iters; ++i) {
      enc2.copy_buffer(x2->buffer, y2->buffer, kBytes);
      enc2.commit();
    }
    enc2.synchronize();
    return clock(start);
  };
  auto run_concurrent = [&]() {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
      enc1.copy_buffer(x1->buffer, y1->buffer, kBytes);
      enc1.commit();
      enc2.copy_buffer(x2->buffer, y2->buffer, kBytes);
      enc2.commit();
    }
    enc1.synchronize();
    enc2.synchronize();
    return clock(start);
  };

  std::array<double, 3> serialized{};
  std::array<double, 3> concurrent{};
  for (size_t trial = 0; trial < serialized.size(); ++trial) {
    if ((trial & 1) == 0) {
      serialized[trial] = run_serialized();
      concurrent[trial] = run_concurrent();
    } else {
      concurrent[trial] = run_concurrent();
      serialized[trial] = run_serialized();
    }
  }
  auto median = [](std::array<double, 3> values) {
    std::sort(values.begin(), values.end());
    return values[1];
  };
  double serialized_median = median(serialized);
  double concurrent_median = median(concurrent);
  double ratio = serialized_median / concurrent_median;
  std::cout << "[receipt] iters=" << iters
            << " serialized_median=" << serialized_median
            << "s concurrent_median=" << concurrent_median
            << "s ratio=" << ratio << "\n";
  // Stream independence: interleaving two streams' batches must not cost
  // more than running them alone; a global serialization lock would push
  // the ratio well below 1, and that is what the lower bound guards. On
  // real async hardware the interleaved run can legitimately FINISH
  // FASTER than serialized: the serialized pattern exposes a host-GPU
  // sync round trip between its two loops that interleaving hides
  // (measured ratio 1.21 on the M1/Honeykrisp device; llvmpipe's
  // synchronous QueueSubmit lands at ratio ~1, which is why this upper
  // direction passed there). The old `ratio < 1.10` upper bound asserted
  // that the overlap win was structurally subsumed, and that assumption
  // is false on the hardware we ship for, so it is not asserted here.
  // Interleaved being faster is only legitimate if every copy actually
  // ran, so the destination buffers are verified byte-for-byte instead.
  // The 0.95 floor is calibrated on Honeykrisp and on Intel ANV; the
  // outside PR #111 report measured 0.78-0.88 on an RTX 5060 Ti (NVIDIA
  // 615.71.09), with every copy still byte-for-byte correct, so the
  // timing loss is not a correctness failure. Until NVIDIA numbers are
  // collected here the floor is asserted on every driver except NVIDIA
  // proprietary; the test still prints its ratio for every run so a
  // per-driver floor can be set from collected numbers.
  // Borealis on the M4 Pro (G16S) measures 0.83-0.93 over repeated runs of
  // this case (the same binary on the M1/Honeykrisp device measures 1.0 and
  // above), with every copy byte-for-byte correct; its floor is 0.80, which a
  // global serialization lock would still fall well below.
  const double floor =
      dev.capabilities().driver_id == omarchy::kAuroraBorealisDriverId ? 0.80
                                                                       : 0.95;
  if (dev.capabilities().driver_id != VK_DRIVER_ID_NVIDIA_PROPRIETARY) {
    CHECK(ratio > floor);
  }
  CHECK(std::memcmp(y1->data, x1->data, kBytes) == 0);
  CHECK(std::memcmp(y2->data, x2->data, kBytes) == 0);

  omarchy::allocator().free(a1);
  omarchy::allocator().free(b1);
  omarchy::allocator().free(a2);
  omarchy::allocator().free(b2);
}

TEST_CASE("a fresh process reopens the Vulkan device") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("reopen", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0, "child reopen scenario failed with code " << r.code);
}

TEST_CASE("a hung submit returns a bounded Omarchy error") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  // The child queues an unsatisfiable timeline wait. The bounded wait must
  // throw a typed Omarchy error (the 10 s bound is the behavior under
  // test); process isolation keeps the wedged queue away from this process.
  auto r = run_child("bounded_submit", 90);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0, "child bounded_submit scenario failed with code " << r.code);
}

TEST_CASE("a long-but-progressing submission completes without a hang") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  // The child lowers the no-progress interval to 2 s and submits a
  // sequence of large fill batches whose combined wall time crosses
  // the interval while the per-batch signals keep the timeline
  // counter advancing. Old behavior (10 s wall cap) would fail by
  // name regardless of progress; new behavior must complete because
  // the watchdog only fires on stalled counter advance.
  auto r = run_child("progressing_long", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child progressing_long scenario failed with code " << r.code);
}

TEST_CASE("slot reuse cannot lend stale progress to a blocked dependency") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("reused_slot_blocked_dependency", 10);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child reused_slot_blocked_dependency failed with code " << r.code);
}

TEST_CASE("a reused Event accepts a later published producer generation") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("late_reused_event_publication", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child late_reused_event_publication failed with code " << r.code);
}

TEST_CASE("the backend leaves HK_SUBMIT_POLL_US unset and keeps a value the user set") {
  // The 2000 us default made the host spin on zero-timeout syncobj waits for most of every wait (about 21000 expired waits per token on a 13-inch M1,
  // 5 s more CPU and 1 W more system power over a 400-token decode, no speed gain). The knob stays available to whoever sets it.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto run = [](const char* value) {
    std::string path = "/tmp/mlx_omarchy_poll_env_" + std::to_string(::getpid()) + ".txt";
    ::setenv("MLX_OMARCHY_TEST_OUT", path.c_str(), 1);
    const char* outer = std::getenv("HK_SUBMIT_POLL_US");
    std::string saved = outer == nullptr ? "" : outer;
    bool had = outer != nullptr;
    if (value != nullptr) {
      ::setenv("HK_SUBMIT_POLL_US", value, 1);
    } else {
      ::unsetenv("HK_SUBMIT_POLL_US");
    }
    ChildRun r = run_child("poll_env", 60);
    if (had) {
      ::setenv("HK_SUBMIT_POLL_US", saved.c_str(), 1);
    } else {
      ::unsetenv("HK_SUBMIT_POLL_US");
    }
    ::unsetenv("MLX_OMARCHY_TEST_OUT");
    std::string poll = "?";
    std::ifstream f(path);
    for (std::string line; std::getline(f, line);) {
      if (line.rfind("poll=", 0) == 0) {
        poll = line.substr(5);
      }
    }
    std::remove(path.c_str());
    return std::make_pair(r.code, poll);
  };
  auto unset = run(nullptr);
  REQUIRE(unset.first == 0);
  CHECK(unset.second == "(unset)");
  auto set = run("500");
  REQUIRE(set.first == 0);
  CHECK(set.second == "500");
  auto zero = run("0");
  REQUIRE(zero.first == 0);
  CHECK(zero.second == "0");
}

TEST_CASE("G14C AGX_HOIST_LOADS launcher gate matches only apple,t6021 and honors overrides") {
  const std::string m2max("apple,j414c\0apple,t6021\0apple,arm-platform\0", 43);
  const std::string m1max("apple,j316c\0apple,t6001\0apple,arm-platform\0", 43);
  const std::string m1("apple,j293\0apple,t8103\0apple,arm-platform\0", 42);
  const std::string prefix_trap("apple,t60210\0apple,arm-platform\0", 32);

  CHECK(omarchy::compatible_has_token(m2max, "apple,t6021"));
  CHECK_FALSE(omarchy::compatible_has_token(m1max, "apple,t6021"));
  CHECK_FALSE(omarchy::compatible_has_token(m1, "apple,t6021"));
  CHECK_FALSE(omarchy::compatible_has_token(prefix_trap, "apple,t6021"));
  CHECK_FALSE(omarchy::compatible_has_token("", "apple,t6021"));
  CHECK_FALSE(omarchy::compatible_has_token(m2max, ""));

  CHECK(omarchy::should_auto_enable_agx_hoist_loads(m2max, nullptr));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(m2max, "0"));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(m2max, "1"));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(m2max, ""));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(m1max, nullptr));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(m1, nullptr));
  CHECK_FALSE(omarchy::should_auto_enable_agx_hoist_loads(prefix_trap, nullptr));
}

TEST_CASE("unrelated active work does not extend an unsignaled Event wait") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("unrelated_work_event_wait", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child unrelated_work_event_wait failed with code " << r.code);
}

TEST_CASE("completed markers behind a blocked handler do not report progress") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("completed_marker_behind_handler", 10);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child completed_marker_behind_handler failed with code " << r.code);
}

TEST_CASE("a CPU signal of a GPU Event tracks earlier GPU work") {
  if (!gpu::is_available() || !cpu::is_available()) {
    skip("GPU and CPU devices are required.");
    return;
  }
  auto r = run_child("gpu_event_cpu_signal_progress", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child gpu_event_cpu_signal_progress failed with code " << r.code);
}

TEST_CASE("an executing long matmul is not mistaken for a stalled queue") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto r = run_child("long_matmul_progress", 60);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child long_matmul_progress scenario failed with code " << r.code);
}

TEST_CASE("a watchdog throw unwinds cleanly through process teardown") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  // The child trips the no-progress watchdog on a dispatch that is still
  // executing, catches the typed error, and returns through FULL teardown
  // (encoder destruction, device destruction). A pre-fix process died
  // here with SIGSEGV (exit 139) or "pure virtual method called"
  // (exit 134): the main-thread encoder destroyed its command and
  // descriptor pools while the last submission was still pending.
  auto r = run_child("watchdog_teardown", 90);
  REQUIRE_FALSE(r.timed_out);
  CHECK_MESSAGE(
      r.code == 0,
      "child watchdog_teardown scenario failed with code " << r.code);
}

TEST_CASE("one storage descriptor write spans exactly the supplied bindings") {
  using namespace mlx::core::omarchy;
  std::array<ComputeBinding, kComputeBindingBudget> bindings{};
  std::array<VkDescriptorBufferInfo, kComputeBindingBudget> info;
  for (size_t i = 0; i < bindings.size(); ++i) {
    bindings[i] = {VkBuffer(i + 1), 16 * i, 32 + i};
  }
  for (size_t n = 1; n <= bindings.size(); ++n) {
    auto set = VkDescriptorSet(n);
    auto write = storage_buffer_write({bindings.data(), n}, set, info);
    CHECK(write.dstSet == set);
    CHECK(write.dstBinding == 0);
    CHECK(write.dstArrayElement == 0);
    CHECK(write.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    REQUIRE(write.descriptorCount == n);
    REQUIRE(write.pBufferInfo == info.data());
    for (size_t i = 0; i < n; ++i) {
      CHECK(info[i].buffer == bindings[i].buffer);
      CHECK(info[i].offset == bindings[i].offset);
      CHECK(info[i].range == bindings[i].range);
    }
  }
}

TEST_CASE("successive storage descriptor writes preserve every selected bit") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto mask = array({true, false}, bool_);
  auto x = array({0x80000000u, 0xffffffffu}, uint32);
  auto y = array({0x12345678u, 0x7fc00001u}, uint32);
  auto first = where(mask, x, y, Device::gpu);
  auto second = where(mask, y, x, Device::gpu);
  eval(first, second);
  CHECK(first.data<uint32_t>()[0] == 0x80000000u);
  CHECK(first.data<uint32_t>()[1] == 0x7fc00001u);
  CHECK(second.data<uint32_t>()[0] == 0x12345678u);
  CHECK(second.data<uint32_t>()[1] == 0xffffffffu);
}

TEST_CASE("tensor ops dispatch on Vulkan and never silently on CPU") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }

  set_default_device(Device::gpu);

  // Default-device work must land on the Vulkan stream. The GPU counters
  // prove the kernel ran there; a silent CPU substitution would leave
  // them flat.
  auto x = array({1.0f, 2.0f}, float32);
  auto y = array({3.0f, 4.0f}, float32);
  auto z = add(x, y);
  uint64_t gpu_dispatches_before =
      omarchy::trace::counters().gpu_primitive_dispatches.load();
  uint64_t compute_dispatches_before =
      omarchy::trace::counters().vk_compute_dispatches.load();
  z.eval();
  synchronize(default_stream(default_device()));
  CHECK_EQ(z.data<float>()[0], 4.0f);
  CHECK_EQ(z.data<float>()[1], 6.0f);
  CHECK(
      omarchy::trace::counters().gpu_primitive_dispatches.load() >
      gpu_dispatches_before);
  CHECK(
      omarchy::trace::counters().vk_compute_dispatches.load() >
      compute_dispatches_before);

  if (cpu::is_available()) {
    // This build carries a CPU tensor backend. The stream boundary is the
    // contract: an op created on an explicit CPU stream runs there and
    // leaves the GPU counters flat. Nothing else may move work onto CPU.
    uint64_t gpu_dispatches_before_cpu =
        omarchy::trace::counters().gpu_primitive_dispatches.load();
    uint64_t compute_dispatches_before_cpu =
        omarchy::trace::counters().vk_compute_dispatches.load();
    Stream cpu_stream = new_stream(Device::cpu);
    auto c = add(x, y, cpu_stream);
    c.eval();
    synchronize(cpu_stream);
    CHECK_EQ(c.data<float>()[0], 4.0f);
    CHECK_EQ(c.data<float>()[1], 6.0f);
    CHECK_EQ(
        omarchy::trace::counters().gpu_primitive_dispatches.load(),
        gpu_dispatches_before_cpu);
    CHECK_EQ(
        omarchy::trace::counters().vk_compute_dispatches.load(),
        compute_dispatches_before_cpu);
  } else {
    // No CPU backend in this build: the CPU device does not exist at all.
    CHECK_FALSE(is_available(Device::cpu));
    CHECK_EQ(device_count(Device::cpu), 0);
  }

  auto zero_array = mlx::core::zeros({2, 3}, float32);
  zero_array.eval();
  synchronize(default_stream(default_device()));
  const auto* data = zero_array.data<float>();
  for (int i = 0; i < 6; ++i) {
    CHECK_EQ(data[i], 0.0f);
  }
}

TEST_CASE("small eager output stays ordered across deep submit boundaries") {
  // Pins the in-order-stream contract: an eager one-element f32 output
  // committed as its own submission must be visible to a consumer
  // dispatch in a LATER submission, even when long work fills the queue
  // in between. This is the shape of the compiled 4-bit decode abort:
  // the RoPE positions chain lost its device write on Honeykrisp when a
  // consumer submission ran without a dependency on the producer
  // submission (Vulkan defines no cross-submission ordering without a
  // wait; encoder submit() now waits on the stream's previous completion
  // value). llvmpipe executes submissions synchronously in order, so
  // this test pins the contract there and guards regressions of the
  // wait itself; the pre-fix failure needs an out-of-order queue and is
  // validated on Honeykrisp hardware.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto s = default_stream(default_device());
  for (int iter = 0; iter < 8; ++iter) {
    // Tiny eager producer: one element, its own submission.
    auto positions = arange(iter, iter + 1, float32, s);
    positions.eval();
    // Long work fills the queue so the consumer below is submitted
    // while earlier submissions are still executing.
    auto heavy = astype(ones({256, 256}, float32, s), float32);
    for (int i = 0; i < 3; ++i) {
      heavy = matmul(heavy, heavy, s);
      heavy.eval();
    }
    // Consumer submission reads the producer's buffer across the queue.
    auto theta = positions * ones({1}, float32, s);
    auto c = cos(theta);
    c.eval();
    synchronize(s);
    CHECK_EQ(theta.item<float>(), static_cast<float>(iter));
    CHECK(std::fabs(c.item<float>() - std::cos(static_cast<float>(iter))) <
          1e-5f);
  }
}

TEST_CASE("workless evals submit nothing and pin nothing") {
  // Pins the temporaries flush contract for evals whose primitive
  // records no GPU work (view rearrangements, host-materialized values):
  // no submission may be issued for them, and their buffers must return
  // to the allocator once dropped, because nothing in flight references
  // them. Before the batch flush contract was explicit, every workless
  // eval boundary issued a signal-only QueueSubmit (measured ~1,645 per
  // decode token) that existed mostly to flush accumulated temporaries.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto s = default_stream(default_device());
  synchronize(s);
  auto& counters = omarchy::trace::counters();
  uint64_t subs0 = counters.vk_submissions.load();
  uint64_t disp0 = counters.vk_compute_dispatches.load();
  size_t active0 = omarchy::allocator().get_active_memory();

  array x = ones({64}, float32, s);
  x.eval();
  synchronize(s);
  subs0 = counters.vk_submissions.load();
  disp0 = counters.vk_compute_dispatches.load();
  active0 = omarchy::allocator().get_active_memory();

  for (int i = 0; i < 200; ++i) {
    array v = transpose(reshape(x, {8, 8}));
    v.eval();
  }
  synchronize(s);
  CHECK_EQ(
      counters.vk_compute_dispatches.load() - disp0,
      static_cast<unsigned long long>(0));
  CHECK(counters.vk_submissions.load() - subs0 <= 4);
  CHECK(omarchy::allocator().get_active_memory() <= active0 + 4096);
}

TEST_CASE("one graph evaluation batches into bounded submissions") {
  // A single eval whose graph records far more nodes than the batch
  // budget must flush at the budget (kBatchNodeBudget) instead of
  // submitting per op, and the batched result must match elementwise.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto s = default_stream(default_device());
  array w = ones({1}, float32, s);
  array y = zeros({8, 8}, float32, s);
  y.eval();
  synchronize(s);
  auto& counters = omarchy::trace::counters();
  uint64_t subs0 = counters.vk_submissions.load();

  constexpr int kAdds = 585;
  for (int i = 0; i < kAdds; ++i) {
    y = y + w;
  }
  y.eval();
  synchronize(s);
  uint64_t subs = counters.vk_submissions.load() - subs0;
  CHECK(subs >= 1);
  CHECK(subs <= 4);
  synchronize(s);
  const auto* data = y.data<float>();
  for (int i = 0; i < 64; ++i) {
    CHECK_EQ(data[i], static_cast<float>(kAdds));
  }
}

TEST_CASE("one graph evaluation flushes when freed intermediates reach the byte budget") {
  // The 2048-token forward of 2026-09-08: intermediates freed under an
  // open batch wait in the allocator quarantine until that batch
  // submits, so a 257-node batch held 8.11 GB against a 7.56 GiB heap
  // and vkAllocateMemory failed. The evaluator must flush the batch
  // once pending quarantine bytes reach memory_limit /
  // kBatchByteBudgetDivisor, well before the node budget, and the
  // batched result must still match elementwise. Shrinking the limit
  // makes the budget reachable with small tensors: 16 MiB / 16 = 1 MiB,
  // and each add frees one 64 KiB intermediate. The transposed input
  // is not donatable, so every add allocates fresh (a plain y + w chain
  // reuses one buffer in place and frees nothing).
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  // Pin strict-size reuse: the byte-budget checks below assert exact
  // quarantine bytes that a wider-than-requested block would disturb.
  setenv("MLX_OMARCHY_NO_CACHE_WIDE", "1", 1);
  auto s = default_stream(default_device());
  array w = ones({1}, float32, s);
  array y = zeros({128, 128}, float32, s);
  y.eval();
  synchronize(s);
  auto& counters = omarchy::trace::counters();
  auto& alloc = omarchy::allocator();
  // The 1 MiB byte budget counts every quarantined byte process-wide:
  // buffers other tests left parked against an open batch would trip the
  // flush early and skew the submission count. Drain them first.
  for (int i = 0; i < 200 && alloc.has_quarantined(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE_FALSE(alloc.has_quarantined());
  size_t limit0 = alloc.set_memory_limit(16u << 20);
  uint64_t subs0 = counters.vk_submissions.load();

  constexpr int kAdds = 585;
  for (int i = 0; i < kAdds; ++i) {
    y = transpose(y) + w;
  }
  y.eval();
  synchronize(s);
  uint64_t subs = counters.vk_submissions.load() - subs0;
  alloc.set_memory_limit(limit0);
  // Node budget alone gives at most ceil(585 / 256) + 1 submissions; the
  // byte budget (16 frees per MiB) forces roughly one every 16 adds.
  CHECK(subs > 4);
  CHECK(subs <= static_cast<uint64_t>(kAdds));
  CHECK_EQ(alloc.pending_quarantine_bytes(), static_cast<size_t>(0));
  const auto* data = y.data<float>();
  for (int i = 0; i < 128 * 128; ++i) {
    CHECK_EQ(data[i], static_cast<float>(kAdds));
  }
  unsetenv("MLX_OMARCHY_NO_CACHE_WIDE");
}

TEST_CASE("dependency-gated barriers keep hazard chains correct") {
  // Pins the MLX_OMARCHY_GATED_BARRIERS contract: RAW, WAW, and WAR
  // chains on ONE buffer across consecutive nodes (fills, copies, and
  // compute dispatches) must hold their values with the gate on, the
  // tracker must emit a barrier for every hazard pair, and a disjoint
  // pair must actually be skipped. Each case runs in a fresh submission,
  // and the tracker is empty at a submission boundary (M2D-6 phase 3:
  // the in-order timeline wait covers earlier work), so the batch head
  // always skips; no other node of a hazard chain may. Value asserts
  // run in both gate modes; the counter asserts are the tracker's
  // observable behavior and are asserted per mode (the default
  // unconditional path records no copy/fill barriers and skips
  // nothing). llvmpipe executes commands in order, so a missed hazard
  // would not always corrupt these values in software - that half of
  // the proof is the counter asserts here plus the Honeykrisp hardware
  // runs in the M1 protocol.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  auto& counters = omarchy::trace::counters();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  const bool gated = []() {
    const char* v = std::getenv("MLX_OMARCHY_GATED_BARRIERS");
    if (v == nullptr) {
      return true;  // default on
    }
    std::string t = v;
    return t == "1" || t == "on" || t == "true" || t == "yes";
  }();
  const uint64_t head_skips = gated ? 1u : 0u;

  constexpr size_t kBytes = 1 << 16;
  constexpr uint32_t kFloats = kBytes / sizeof(float);
  auto handle = [](auto& buf) {
    return static_cast<omarchy::VulkanBuffer*>(buf.ptr())->buffer;
  };
  auto bytes_of = [](auto& buf) {
    return static_cast<uint8_t*>(
        static_cast<omarchy::VulkanBuffer*>(buf.ptr())->data);
  };
  auto all_bytes = [&](auto& buf, uint8_t v) {
    auto* p = bytes_of(buf);
    for (size_t i = 0; i < kBytes; ++i) {
      if (p[i] != v) {
        return false;
      }
    }
    return true;
  };
  auto all_floats = [&](auto& buf, float v) {
    auto* p = reinterpret_cast<float*>(bytes_of(buf));
    for (size_t i = 0; i < kFloats; ++i) {
      if (p[i] != v) {
        return false;
      }
    }
    return true;
  };
  auto fill_dispatch = [&](auto& buf, float value) {
    omarchy::ComputeParams params;
    params.count = kFloats;
    params.output_size = kFloats;
    params.alpha = value;
    std::array<omarchy::ComputeBinding, 1> bindings{
        omarchy::ComputeBinding{
            handle(buf), 0, kBytes, buf.ptr()}};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::FillF32,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(kFloats));
  };
  auto snapshot = [&]() {
    return std::pair<uint64_t, uint64_t>(
        counters.barriers_emitted.load(), counters.barriers_skipped.load());
  };

  // RAW across nodes: a fill writes buf, a following copy reads it.
  auto raw_src = alloc.malloc(kBytes);
  auto raw_dst = alloc.malloc(kBytes);
  auto raw0 = snapshot();
  encoder.fill_buffer(handle(raw_src), 0x2a2a2a2au, kBytes);
  encoder.copy_buffer(handle(raw_src), handle(raw_dst), kBytes);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_bytes(raw_src, 0x2a));
  CHECK(all_bytes(raw_dst, 0x2a));
  CHECK(
      counters.barriers_emitted.load() - raw0.first >=
      (gated ? 1u : 0u));
  CHECK(counters.barriers_skipped.load() - raw0.second == head_skips);

  // WAW: two fills to the same buffer, the later must win.
  auto waw = alloc.malloc(kBytes);
  auto waw0 = snapshot();
  encoder.fill_buffer(handle(waw), 0x01010101u, kBytes);
  encoder.fill_buffer(handle(waw), 0x02020202u, kBytes);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_bytes(waw, 0x02));
  CHECK(
      counters.barriers_emitted.load() - waw0.first >=
      (gated ? 1u : 0u));
  CHECK(counters.barriers_skipped.load() - waw0.second == head_skips);

  // WAR: a copy reads buf, then a fill overwrites it. The copy must
  // keep the pre-fill bytes and the fill must land.
  auto war_src = alloc.malloc(kBytes);
  auto war_dst = alloc.malloc(kBytes);
  encoder.fill_buffer(handle(war_src), 0x03030303u, kBytes);
  encoder.commit();
  encoder.synchronize();
  auto war0 = snapshot();
  encoder.copy_buffer(handle(war_src), handle(war_dst), kBytes);
  encoder.fill_buffer(handle(war_src), 0x5e5e5e5eu, kBytes);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_bytes(war_dst, 0x03));
  CHECK(all_bytes(war_src, 0x5e));
  CHECK(
      counters.barriers_emitted.load() - war0.first >=
      (gated ? 1u : 0u));
  CHECK(counters.barriers_skipped.load() - war0.second == head_skips);

  // Disjoint pair: writes to two separate buffers may skip. Only the
  // gate makes the skip observable; with the gate off nothing records
  // or skips a barrier for fills. Gated, the batch head and the second
  // fill both skip.
  auto dis_a = alloc.malloc(kBytes);
  auto dis_b = alloc.malloc(kBytes);
  auto dis0 = snapshot();
  encoder.fill_buffer(handle(dis_a), 0x11111111u, kBytes);
  encoder.fill_buffer(handle(dis_b), 0x22222222u, kBytes);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_bytes(dis_a, 0x11));
  CHECK(all_bytes(dis_b, 0x22));
  CHECK(counters.barriers_skipped.load() - dis0.second == head_skips * 2u);

  // Dispatch RAW: a compute dispatch writes, a copy reads. The copy
  // must see the dispatched floats, not stale bytes.
  auto dsp_src = alloc.malloc(kBytes);
  auto dsp_dst = alloc.malloc(kBytes);
  auto dsp0 = snapshot();
  fill_dispatch(dsp_src, 6.5f);
  encoder.copy_buffer(handle(dsp_src), handle(dsp_dst), kBytes);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_floats(dsp_src, 6.5f));
  CHECK(all_floats(dsp_dst, 6.5f));
  CHECK(counters.barriers_emitted.load() - dsp0.first >= 1);
  CHECK(counters.barriers_skipped.load() - dsp0.second == head_skips);

  // Dispatch WAR: a copy reads, then a compute dispatch overwrites the
  // same buffer. The copy keeps the old bytes and the dispatch lands.
  auto wr_src = alloc.malloc(kBytes);
  auto wr_dst = alloc.malloc(kBytes);
  encoder.fill_buffer(handle(wr_src), 0x04040404u, kBytes);
  encoder.commit();
  encoder.synchronize();
  auto wr0 = snapshot();
  encoder.copy_buffer(handle(wr_src), handle(wr_dst), kBytes);
  fill_dispatch(wr_src, 2.25f);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_bytes(wr_dst, 0x04));
  CHECK(all_floats(wr_src, 2.25f));
  CHECK(counters.barriers_emitted.load() - wr0.first >= 1);
  CHECK(counters.barriers_skipped.load() - wr0.second == head_skips);

  alloc.free(raw_src);
  alloc.free(raw_dst);
  alloc.free(waw);
  alloc.free(war_src);
  alloc.free(war_dst);
  alloc.free(dis_a);
  alloc.free(dis_b);
  alloc.free(dsp_src);
  alloc.free(dsp_dst);
  alloc.free(wr_src);
  alloc.free(wr_dst);
}

TEST_CASE("dispatch barriers stay compute-scoped unless the hazard touches transfer work") {
  // Pins the barrier-kind contract of record_dispatch_barrier: a copy,
  // fill or inline update recorded since the last full barrier does not
  // by itself promote a later dispatch boundary to the full
  // ALL_COMMANDS barrier. The compute-scoped form is selected when the
  // hazard that fired the boundary does not overlap the recorded
  // transfer accesses (RAW/WAW on a transfer write, WAR on a transfer
  // read); a hazard that does overlap keeps the full barrier. Counted
  // through trace::counters().barriers_compute_scoped, gated to the
  // parts where select_compute_barrier admits the narrow form (discrete
  // GPUs + G18G, or MLX_OMARCHY_COMPUTE_BARRIER=1).
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  const bool gated = []() {
    const char* v = std::getenv("MLX_OMARCHY_GATED_BARRIERS");
    if (v == nullptr) {
      return true;
    }
    std::string t = v;
    return t == "1" || t == "on" || t == "true" || t == "yes";
  }();
  if (!gated) {
    skip("compute-scoped barrier selection only exists on the gated path.");
    return;
  }
  auto& dev = omarchy::device();
  const int cb_env = std::getenv("MLX_OMARCHY_COMPUTE_BARRIER") == nullptr
      ? -1
      : (std::string(std::getenv("MLX_OMARCHY_COMPUTE_BARRIER")) == "1" ? 1
                                                                       : 0);
  const bool compute_on = omarchy::select_compute_barrier(
      dev.capabilities().device_name, dev.physical_type(), cb_env);
  if (!compute_on) {
    skip("this part keeps the full barrier for every dispatch boundary.");
    return;
  }
  // Wave scheduling batches same-level nodes behind one boundary, so the
  // expected counts differ between the replay and direct paths.
  const bool wave_on = []() {
    const char* v = std::getenv("MLX_OMARCHY_WAVE_SCHED");
    if (v != nullptr) {
      std::string t = v;
      return t == "1" || t == "on" || t == "true" || t == "yes";
    }
    return omarchy::wave_sched_default_part(
        omarchy::device().capabilities().device_name);
  }();
  auto& alloc = omarchy::allocator();
  auto& counters = omarchy::trace::counters();
  Stream s = new_stream(Device::gpu);
  auto& encoder = omarchy::get_command_encoder(s);
  constexpr size_t kBytes = 1 << 16;
  constexpr uint32_t kFloats = kBytes / sizeof(float);
  auto handle = [](auto& buf) {
    return static_cast<omarchy::VulkanBuffer*>(buf.ptr())->buffer;
  };
  auto all_floats = [&](auto& buf, float v) {
    auto* p = reinterpret_cast<float*>(
        static_cast<omarchy::VulkanBuffer*>(buf.ptr())->data);
    for (size_t i = 0; i < kFloats; ++i) {
      if (p[i] != v) {
        return false;
      }
    }
    return true;
  };
  auto fill_dispatch = [&](auto& buf, float value) {
    omarchy::ComputeParams params;
    params.count = kFloats;
    params.output_size = kFloats;
    params.alpha = value;
    std::array<omarchy::ComputeBinding, 1> bindings{
        omarchy::ComputeBinding{
            handle(buf), 0, kBytes, buf.ptr()}};
    encoder.dispatch_compute(
        omarchy::ComputeKernel::FillF32,
        bindings,
        params,
        omarchy::compute_dispatch_group_count(kFloats));
  };

  // Hazard excludes the recorded copy: dispatch WAW on an unrelated
  // buffer after a copy takes the compute-scoped barrier.
  auto act = alloc.malloc(kBytes);
  auto tsrc = alloc.malloc(kBytes);
  auto tdst = alloc.malloc(kBytes);
  auto a0 = std::pair<uint64_t, uint64_t>(
      counters.barriers_emitted.load(),
      counters.barriers_compute_scoped.load());
  fill_dispatch(act, 1.5f);
  encoder.copy_buffer(handle(tsrc), handle(tdst), kBytes);
  fill_dispatch(act, 2.5f);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_floats(act, 2.5f));
  // (+1 for submit()'s unconditional readback barrier at commit.)
  CHECK(counters.barriers_emitted.load() - a0.first == 2);
  CHECK(counters.barriers_compute_scoped.load() - a0.second == 1);

  // Hazard touches the transfer write: a dispatch overwriting the copy's
  // destination keeps the full barrier.
  auto b0 = std::pair<uint64_t, uint64_t>(
      counters.barriers_emitted.load(),
      counters.barriers_compute_scoped.load());
  encoder.copy_buffer(handle(tsrc), handle(tdst), kBytes);
  fill_dispatch(tdst, 4.5f);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_floats(tdst, 4.5f));
  CHECK(counters.barriers_emitted.load() - b0.first == 2);
  CHECK(counters.barriers_compute_scoped.load() - b0.second == 0);

  // Hazard touches the transfer read: a dispatch overwriting the copy's
  // source keeps the full barrier (WAR ordering preserved: the copy
  // still lands the pre-fill bytes in tdst).
  fill_dispatch(tsrc, 9.25f);
  encoder.commit();
  encoder.synchronize();
  auto c0 = std::pair<uint64_t, uint64_t>(
      counters.barriers_emitted.load(),
      counters.barriers_compute_scoped.load());
  encoder.copy_buffer(handle(tsrc), handle(tdst), kBytes);
  fill_dispatch(tsrc, 8.5f);
  encoder.commit();
  encoder.synchronize();
  CHECK(all_floats(tdst, 9.25f));
  CHECK(all_floats(tsrc, 8.5f));
  CHECK(counters.barriers_emitted.load() - c0.first == 2);
  CHECK(counters.barriers_compute_scoped.load() - c0.second == 0);

  // A transfer access survives a compute-scoped barrier it did not
  // hazard on: the next boundary that does hazard on it is still full.
  auto act2 = alloc.malloc(kBytes);
  auto d0 = std::pair<uint64_t, uint64_t>(
      counters.barriers_emitted.load(),
      counters.barriers_compute_scoped.load());
  encoder.copy_buffer(handle(tsrc), handle(tdst), kBytes);
  fill_dispatch(act2, 1.0f);  // disjoint from the copy: skips
  fill_dispatch(act2, 3.0f);  // WAW on act2 only
  fill_dispatch(tdst, 6.5f);  // WAW on the copy's dst
  encoder.commit();
  encoder.synchronize();
  CHECK(all_floats(tdst, 6.5f));
  if (wave_on) {
    // One boundary for the shared wave: the hazard touches transfer
    // work, so it takes the full barrier.
    CHECK(counters.barriers_emitted.load() - d0.first == 2);
    CHECK(counters.barriers_compute_scoped.load() - d0.second == 0);
  } else {
    CHECK(counters.barriers_emitted.load() - d0.first == 3);
    CHECK(counters.barriers_compute_scoped.load() - d0.second == 1);
  }

  alloc.free(act);
  alloc.free(act2);
  alloc.free(tsrc);
  alloc.free(tdst);
}

TEST_CASE("CPU PD hold: default on for G13 parts other than G13C, env overrides") {
  using mlx::core::omarchy::cpu_pd_hold_enabled_for;
  // jwm1 / M1 (T8103): the measured part.
  CHECK(cpu_pd_hold_enabled_for(nullptr, "Apple M1 (G13G B1)"));
  CHECK(cpu_pd_hold_enabled_for("", "Apple M1 (G13G B1)"));
  // M1 Max (jw16) showed no effect: off by default.
  CHECK_FALSE(cpu_pd_hold_enabled_for(nullptr, "Apple M1 Max (G13C C0)"));
  // Other generations stay on the previous behavior.
  CHECK_FALSE(cpu_pd_hold_enabled_for(nullptr, "Apple M2 (G14G B1)"));
  CHECK_FALSE(cpu_pd_hold_enabled_for(nullptr, "Apple M2 Max (G14C C0)"));
  // Off switch and force-on.
  CHECK_FALSE(cpu_pd_hold_enabled_for("0", "Apple M1 (G13G B1)"));
  CHECK(cpu_pd_hold_enabled_for("1", "Apple M1 Max (G13C C0)"));
  CHECK(cpu_pd_hold_enabled_for("on", "Apple M2 (G14G B1)"));
}

TEST_CASE("CPU uclamp: on unless MLX_OMARCHY_CPU_UCLAMP is 0") {
  using mlx::core::omarchy::cpu_uclamp_enabled_for;
  CHECK(cpu_uclamp_enabled_for(nullptr));
  CHECK(cpu_uclamp_enabled_for(""));
  CHECK(cpu_uclamp_enabled_for("1"));
  CHECK(cpu_uclamp_enabled_for("00"));
  CHECK_FALSE(cpu_uclamp_enabled_for("0"));
}

TEST_CASE("CPU uclamp: sched_attr keeps policy and sets only the floor") {
  using namespace mlx::core::omarchy;
  SchedAttr a = uclamp_min_attr(1024);
  CHECK(sizeof(a) == 56);
  CHECK(a.size == 56);
  CHECK(a.sched_flags == (0x08u | 0x10u | 0x20u));
  CHECK(a.sched_util_min == 1024);
  CHECK(a.sched_util_max == 1024);
  CHECK(a.sched_policy == 0);
  CHECK(a.sched_nice == 0);
  CHECK(a.sched_priority == 0);
  CHECK(a.sched_runtime == 0);
  CHECK(a.sched_deadline == 0);
  CHECK(a.sched_period == 0);
  // Field offsets are the kernel ABI.
  CHECK(offsetof(SchedAttr, sched_flags) == 8);
  CHECK(offsetof(SchedAttr, sched_util_min) == 48);
  CHECK(offsetof(SchedAttr, sched_util_max) == 52);
}

// sched_getattr that reports a plain thread: no floor, no cap.
static long uclamp_default_get(mlx::core::omarchy::SchedAttr& a) {
  a.sched_util_min = 0;
  a.sched_util_max = 1024;
  return 0;
}

TEST_CASE("CPU uclamp: applied once per thread, failure ignored and not retried") {
  using namespace mlx::core::omarchy;
  int calls = 0;
  uint32_t seen_min = 0;
  auto ok = [&](SchedAttr& a) {
    ++calls;
    seen_min = a.sched_util_min;
    return 0L;
  };
  bool done = false;
  CHECK(apply_cpu_uclamp_once(uclamp_default_get, ok, nullptr, done));
  CHECK(calls == 1);
  CHECK(seen_min == 1024);
  CHECK_FALSE(apply_cpu_uclamp_once(uclamp_default_get, ok, nullptr, done));
  CHECK(calls == 1);

  // The syscall refuses (old kernel, no CONFIG_UCLAMP_TASK): no throw, one try.
  int fails = 0;
  auto refuse = [&](SchedAttr&) {
    ++fails;
    return -1L;
  };
  bool done2 = false;
  CHECK_FALSE(apply_cpu_uclamp_once(uclamp_default_get, refuse, nullptr, done2));
  CHECK_FALSE(apply_cpu_uclamp_once(uclamp_default_get, refuse, nullptr, done2));
  CHECK(fails == 1);

  // Opted out: the syscall is never made.
  bool done3 = false;
  CHECK_FALSE(apply_cpu_uclamp_once(uclamp_default_get, ok, "0", done3));
  CHECK(calls == 1);
}

TEST_CASE("CPU uclamp: a floor or cap the caller already set is kept") {
  using namespace mlx::core::omarchy;
  int sets = 0;
  auto set = [&](SchedAttr&) {
    ++sets;
    return 0L;
  };
  auto get_floor = [](SchedAttr& a) {
    a.sched_util_min = 512;
    a.sched_util_max = 1024;
    return 0L;
  };
  bool d1 = false;
  CHECK_FALSE(apply_cpu_uclamp_once(get_floor, set, nullptr, d1));
  CHECK(sets == 0);

  auto get_cap = [](SchedAttr& a) {
    a.sched_util_min = 0;
    a.sched_util_max = 512;
    return 0L;
  };
  bool d2 = false;
  CHECK_FALSE(apply_cpu_uclamp_once(get_cap, set, nullptr, d2));
  CHECK(sets == 0);

  // A caller that asked for the full range explicitly is not a caller clamp.
  auto get_full = [](SchedAttr& a) {
    a.sched_util_min = 0;
    a.sched_util_max = 1024;
    return 0L;
  };
  bool d3 = false;
  CHECK(apply_cpu_uclamp_once(get_full, set, nullptr, d3));
  CHECK(sets == 1);

  // The read fails: the write is still tried (it refuses harmlessly).
  auto get_fail = [](SchedAttr&) { return -1L; };
  bool d4 = false;
  CHECK(apply_cpu_uclamp_once(get_fail, set, nullptr, d4));
  CHECK(sets == 2);
}

TEST_CASE("CPU uclamp: aarch64 syscall numbers") {
  using namespace mlx::core::omarchy;
  CHECK(kSchedSetattrAarch64 == 274);
  CHECK(kSchedGetattrAarch64 == 275);
}

#if defined(__linux__) && defined(__aarch64__)
// The real syscalls, on a fresh thread so no other test's clamp is inherited.
// Skipped when the kernel has no uclamp (the floor never reads back).
static bool uclamp_read_min(uint32_t& out) {
  mlx::core::omarchy::SchedAttr a{};
  a.size = sizeof(a);
  if (::syscall(mlx::core::omarchy::kSchedGetattrAarch64, 0, &a, sizeof(a), 0u) != 0) {
    return false;
  }
  out = a.sched_util_min;
  return true;
}

static bool uclamp_preset_min(uint32_t v) {
  auto a = mlx::core::omarchy::uclamp_min_attr(v);
  return ::syscall(mlx::core::omarchy::kSchedSetattrAarch64, 0, &a, 0u) == 0;
}

TEST_CASE("CPU uclamp: real syscalls set the floor and keep a caller's floor") {
  if (std::getenv("MLX_OMARCHY_CPU_UCLAMP") != nullptr) {
    skip("MLX_OMARCHY_CPU_UCLAMP is set.");
    return;
  }
  uint32_t plain = 0, kept = 0, via_init = 0;
  bool plain_ok = false, preset_ok = false, kept_ok = false, init_ok = false;
  std::thread([&] {
    mlx::core::omarchy::raise_cpu_clamp_this_thread();
    plain_ok = uclamp_read_min(plain);
  }).join();
  std::thread([&] {
    preset_ok = uclamp_preset_min(512);
    mlx::core::omarchy::raise_cpu_clamp_this_thread();
    kept_ok = uclamp_read_min(kept);
  }).join();
  std::thread([&] {
    gpu::is_available();
    init_ok = uclamp_read_min(via_init);
  }).join();
  CHECK(plain_ok);
  if (plain_ok && plain == 0) {
    skip("the kernel has no uclamp.");
    return;
  }
  CHECK(plain == 1024);
  if (preset_ok) {
    CHECK(kept_ok);
    CHECK(kept == 512);
  }
  // Runtime::init() raises the clamp of the thread that first reaches it.
  CHECK(init_ok);
  CHECK(via_init == 1024);
}
#endif

TEST_CASE("recycled block is not rewritten by the previous owner in flight") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  auto& alloc = omarchy::allocator();
  Stream s1 = new_stream(Device::gpu);
  Stream s2 = new_stream(Device::gpu);
  auto& e1 = omarchy::get_command_encoder(s1);
  auto& e2 = omarchy::get_command_encoder(s2);
  constexpr size_t kBytes = 1 << 26;
  constexpr uint32_t kP1 = 0x11111111u;
  constexpr uint32_t kP2 = 0x22222222u;
  auto a = alloc.malloc(kBytes);
  auto* a_buf = static_cast<omarchy::VulkanBuffer*>(a.ptr());
  array a_view(
      Shape{static_cast<int>(kBytes / sizeof(float))}, float32, nullptr, {});
  a_view.set_data(
      allocator::Data(a, [](allocator::Buffer) {}), a_view.size(), a_view.strides(), a_view.flags(), 0);
  for (int i = 0; i < 96; ++i) {
    e1.fill_buffer(a_buf->buffer, kP1, kBytes);
  }
  e1.commit();
  alloc.free(a);
  auto b = alloc.malloc(kBytes);
  CHECK(b.ptr() != a.ptr());
  auto* b_buf = static_cast<omarchy::VulkanBuffer*>(b.ptr());
  array b_view(
      Shape{static_cast<int>(kBytes / sizeof(float))}, float32, nullptr, {});
  b_view.set_data(
      allocator::Data(b, [](allocator::Buffer) {}), b_view.size(), b_view.strides(), b_view.flags(), 0);
  e2.fill_buffer(b_buf->buffer, kP2, kBytes);
  e2.commit();
  e2.synchronize();
  e1.synchronize();
  const auto* words = static_cast<const uint32_t*>(b_buf->data);
  CHECK(std::all_of(words, words + kBytes / sizeof(uint32_t),
                    [](uint32_t word) { return word == kP2; }));
  alloc.free(b);
}

TEST_CASE("stuck-submit warning fires before the wall typed error") {
  // 2026-10-08 sushi first-forward park: a submission that starts but
  // never retires keeps the no-progress watchdog refreshed forever
  // (has_active_submission), so the only bound was the 30-minute wall
  // deadline - invisible inside 30-minute gpu-turn tickets. The
  // stuck-submit diagnostic must emit its warning (and bump the counter)
  // within its interval, before the wall error; a healthy wait must not
  // warn. The child is process-isolated because both env knobs are
  // cached lazily on the first wait of a process.
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device.");
    return;
  }
  ChildRun run = run_child("stuck_warning", 60);
  CHECK_FALSE(run.timed_out);
  CHECK_FALSE(run.signaled);
  CHECK(run.code == 0);
}

// Wave leveling cost stays linear when every node reads one shared buffer
// (the activation that a batch of independent decode GEMVs all read) and
// writes a disjoint slice of another shared buffer. A
// read never conflicts with an earlier read, so those pairs must not be
// range-checked: before the fix each node checked every earlier reader of
// the shared buffer, and a 2,000-call batch of small 4-bit GEMVs on the
// 14-inch M2 Max (wave scheduling on by default) cost 58.9 us per call
// against 2.8 with MLX_OMARCHY_WAVE_SCHED=0. Also checks that the levels
// stay correct when a later node writes the shared buffer (WAR).
TEST_CASE("wave levels stay linear for nodes sharing buffers without hazards") {
  using omarchy::TrackedRange;
  using omarchy::WaveNode;
  auto build = [](int n, std::vector<std::vector<TrackedRange>>& rd,
                  std::vector<std::vector<TrackedRange>>& wr) {
    rd.assign(n, {});
    wr.assign(n, {});
    std::vector<WaveNode> nodes;
    auto shared = reinterpret_cast<VkBuffer>(uintptr_t{1});
    for (int i = 0; i < n; ++i) {
      rd[i].push_back({reinterpret_cast<VkBuffer>(uintptr_t{100} + i % 72), 0, 4096});
      rd[i].push_back({shared, 0, 4096});
      wr[i].push_back({reinterpret_cast<VkBuffer>(uintptr_t{100000} + i), 0, 4096});
      // Disjoint slices of one shared output buffer: no hazard between nodes.
      const auto slice = static_cast<VkDeviceSize>(i) * 64;
      wr[i].push_back({reinterpret_cast<VkBuffer>(uintptr_t{2}), slice, slice + 64});
    }
    for (int i = 0; i < n; ++i) {
      nodes.push_back({rd[i], wr[i]});
    }
    return nodes;
  };
  auto best_ms = [&](int n) {
    std::vector<std::vector<TrackedRange>> rd, wr;
    auto nodes = build(n, rd, wr);
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      auto level = omarchy::wave_levels(nodes);
      double ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
      best = std::min(best, ms);
      for (auto l : level) {
        REQUIRE(l == 0u);
      }
    }
    return best;
  };
  // Cost per node, best of five, at 1,024 and 4,096 nodes: flat when the
  // leveling is linear, about 4x higher at 4,096 with the quadratic scan.
  const double small = std::max(best_ms(1024), 0.01) / 1024.0;
  const double large = best_ms(4096) / 4096.0;
  INFO("ms per node: 1024 nodes " << small << ", 4096 nodes " << large);
  CHECK(large < 2.0 * small);

  // A writer of the shared buffer still waits for every earlier reader.
  std::vector<std::vector<TrackedRange>> rd, wr;
  auto nodes = build(8, rd, wr);
  std::vector<TrackedRange> war_write{
      {reinterpret_cast<VkBuffer>(uintptr_t{1}), 0, 4096}};
  std::vector<TrackedRange> none;
  nodes.push_back({none, war_write});
  std::vector<TrackedRange> raw_read{
      {reinterpret_cast<VkBuffer>(uintptr_t{1}), 0, 16}};
  nodes.push_back({raw_read, none});
  auto level = omarchy::wave_levels(nodes);
  CHECK(level[7] == 0u);
  CHECK(level[8] == 1u);
  CHECK(level[9] == 2u);
}

TEST_CASE("boundary decision consumes the carried tracker (M2D-6)") {
  using omarchy::BoundaryDecision;
  using omarchy::DependencyTracker;
  using omarchy::TrackedRange;
  // The scheduler treats VkBuffer as an opaque key: fake handles suffice.
  auto buf = [](uintptr_t v) {
    return reinterpret_cast<VkBuffer>(v);
  };
  auto rng = [](VkBuffer b, uint64_t off, uint64_t end) {
    return TrackedRange{b, static_cast<VkDeviceSize>(off),
                        static_cast<VkDeviceSize>(end)};
  };
  VkBuffer b = buf(0x1000);
  VkBuffer c = buf(0x2000);

  // T1: a closed batch that wrote b[0,64) + a fresh head reading
  // disjoint c[0,64) skips the boundary barrier.
  {
    DependencyTracker carried;
    carried.add_write(rng(b, 0, 64));
    TrackedRange head_read{rng(c, 0, 64)};
    CHECK(omarchy::boundary_decision(carried, {&head_read, 1}, {}) ==
          BoundaryDecision::Skip);
  }

  // T2: the same closed batch + a head reading b[0,64) emits the
  // boundary barrier; WAR and WAW heads emit it too.
  {
    DependencyTracker carried;
    carried.add_write(rng(b, 0, 64));
    TrackedRange raw{rng(b, 0, 64)};
    CHECK(omarchy::boundary_decision(carried, {&raw, 1}, {}) ==
          BoundaryDecision::Barrier);
    DependencyTracker carried2;
    carried2.add_read(rng(b, 0, 64));
    TrackedRange war{rng(b, 0, 64)};
    CHECK(omarchy::boundary_decision(carried2, {}, {&war, 1}) ==
          BoundaryDecision::Barrier);
    TrackedRange waw{rng(b, 32, 96)};
    CHECK(omarchy::boundary_decision(carried, {}, {&waw, 1}) ==
          BoundaryDecision::Barrier);
  }

  // T3: the carried set after a SKIP still holds the closed batch's
  // ranges plus the head's, so a later node overlapping either is
  // caught by the mid-batch check.
  {
    DependencyTracker carried;
    carried.add_write(rng(b, 0, 64));
    TrackedRange head_read{rng(c, 0, 64)};
    REQUIRE(omarchy::boundary_decision(carried, {&head_read, 1}, {}) ==
            BoundaryDecision::Skip);
    carried.add_read(head_read);
    TrackedRange probe_b{rng(b, 0, 64)};
    TrackedRange probe_c{rng(c, 0, 64)};
    CHECK(carried.needs_barrier({&probe_b, 1}, {}));
    CHECK(carried.needs_barrier({}, {&probe_c, 1}));
  }

  // T4: the carried set after a real boundary BARRIER is cleared down
  // to the head's ranges: earlier closed-batch ranges no longer hit.
  {
    DependencyTracker carried;
    carried.add_write(rng(b, 0, 64));
    TrackedRange head_read{rng(b, 0, 64)};
    REQUIRE(omarchy::boundary_decision(carried, {&head_read, 1}, {}) ==
            BoundaryDecision::Barrier);
    carried.clear();
    carried.add_read(head_read);
    TrackedRange closed_b{rng(b, 128, 192)};
    TrackedRange war_b{rng(b, 0, 64)};
    CHECK_FALSE(carried.needs_barrier({&closed_b, 1}, {}));
    CHECK(carried.needs_barrier({}, {&war_b, 1}));
  }

  // T5: tracked_accesses() counts every add and resets on clear.
  {
    DependencyTracker carried;
    CHECK(carried.tracked_accesses() == 0u);
    carried.add_write(rng(b, 0, 64));
    carried.add_read(rng(c, 0, 64));
    CHECK(carried.tracked_accesses() == 2u);
    carried.clear();
    CHECK(carried.tracked_accesses() == 0u);
  }

  // T6: a tracker cleared at the submission boundary skips the head
  // decision even when the head re-binds the same ranges on the same
  // VkBuffer handle - the recycled-buffer case. Carried ranges can only
  // alias recycled handles because the submission's in-order wait at
  // ALL_COMMANDS already covers every real hazard the closed batch left
  // behind, so dropping them cannot lose a true positive. This is the
  // 9B decode ResNorm -> Word stall edge: a boundary-forced barrier on
  // provably dead ranges, now impossible.
  {
    DependencyTracker carried;
    carried.add_write(rng(b, 0, 64));
    carried.clear();
    TrackedRange head_read{rng(b, 0, 64)};
    TrackedRange head_write{rng(b, 0, 64)};
    CHECK(omarchy::boundary_decision(carried, {&head_read, 1}, {}) ==
          BoundaryDecision::Skip);
    CHECK(omarchy::boundary_decision(carried, {}, {&head_write, 1}) ==
          BoundaryDecision::Skip);
  }
}

// ---------------------------------------------------------------------------
// Replay recipe robustness: a stale Capture whose leaf/patch indexes land
// outside the live node/input lists — or whose leaf input is lazy — must
// abort cleanly so the caller falls back to eager. Regression coverage for
// the decode_replay segfault on quantized_sdpa_decode tapes (B60): a lazy
// tape input reached inputs[leaf.input_idx].buffer() and dereferenced a
// null Data pointer inside buffer() before the vb==nullptr check.
TEST_CASE("replay refuses a stale recipe instead of dereferencing bad inputs") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device");
    return;
  }
  Stream s = new_stream(Device::gpu);
  auto& enc = omarchy::get_command_encoder(s);
  using Node = omarchy::CommandEncoder::PendingNode;
  using Leaf = omarchy::CommandEncoder::ReplayLeaf;
  using Patch = omarchy::CommandEncoder::ReplayPatch;
  constexpr uint32_t kDst = omarchy::CommandEncoder::kReplayDstSlot;

  array live = mlx::core::zeros({4}, int32);
  live.eval();
  REQUIRE(live.data_shared_ptr() != nullptr);
  array lazy = mlx::core::ones({4}, int32) + mlx::core::ones({4}, int32);
  REQUIRE(lazy.data_shared_ptr() == nullptr);

  // Leaf input_idx past the live inputs: the recipe was built against
  // more caller inputs than this call carries.
  {
    omarchy::CommandEncoder::Capture cap;
    cap.nodes.push_back(Node{});
    cap.leaves.push_back(Leaf{0, kDst, 9, VK_NULL_HANDLE, {}});
    CHECK_FALSE(enc.replay(cap, {live}));
  }
  // Leaf input lazy: no storage yet — buffer() would deref a null Data.
  {
    omarchy::CommandEncoder::Capture cap;
    cap.nodes.push_back(Node{});
    cap.leaves.push_back(Leaf{0, kDst, 0, VK_NULL_HANDLE, {}});
    CHECK_FALSE(enc.replay(cap, {lazy}));
    CHECK_FALSE(enc.replay(cap, {}));
  }
  // Leaf node_idx past the recipe's node list.
  {
    omarchy::CommandEncoder::Capture cap;
    cap.nodes.push_back(Node{});
    cap.leaves.push_back(Leaf{7, kDst, 0, VK_NULL_HANDLE, {}});
    CHECK_FALSE(enc.replay(cap, {live}));
  }
  // A transfer-sentinel slot on a dispatch node is out of contract.
  {
    omarchy::CommandEncoder::Capture cap;
    Node nd;
    nd.kind = Node::Kind::Dispatch;
    nd.binding_count = 1;
    cap.nodes.push_back(nd);
    cap.leaves.push_back(Leaf{0, 1, 0, VK_NULL_HANDLE, {}});
    CHECK_FALSE(enc.replay(cap, {live}));
  }
  // Patch dim input_idx past the live inputs.
  {
    omarchy::CommandEncoder::Capture cap;
    cap.nodes.push_back(Node{});
    Patch p;
    p.node_idx = 0;
    p.dims.push_back({9, 0, 1, 4, 1});
    cap.patches.push_back(p);
    CHECK_FALSE(enc.replay(cap, {live}));
  }
  // Patch node_idx past the recipe's node list (dim itself valid).
  {
    omarchy::CommandEncoder::Capture cap;
    cap.nodes.push_back(Node{});
    Patch p;
    p.node_idx = 9;
    p.dims.push_back({0, 0, 1, 4, 1});
    cap.patches.push_back(p);
    CHECK_FALSE(enc.replay(cap, {live}));
  }
}

TEST_CASE("chain kick follows the flush budget unless the env pins a cadence") {
  using omarchy::import_replay::chain_kick_due;
  // Unset (-1): the eager flush budget alone decides.
  CHECK_FALSE(chain_kick_due(-1, 1, false));
  CHECK_FALSE(chain_kick_due(-1, 100, false));
  CHECK(chain_kick_due(-1, 1, true));
  // 0: never, even over budget (the single-submission baseline arm).
  CHECK_FALSE(chain_kick_due(0, 1, true));
  CHECK_FALSE(chain_kick_due(0, 100, true));
  // N: after N copies, or earlier when the budget is reached.
  CHECK(chain_kick_due(1, 1, false));
  CHECK_FALSE(chain_kick_due(3, 2, false));
  CHECK(chain_kick_due(3, 3, false));
  CHECK(chain_kick_due(3, 1, true));
}

// The eager evaluator flushes on encoder.nodes() and encoder.batch_work().
// A replay that left both untouched hid its whole batch from those budgets.
TEST_CASE("replay counts its nodes and dispatch work in the open batch") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device");
    return;
  }
  Stream s = default_stream(Device::gpu);
  array a = mlx::core::ones({64}, float32, s);
  array b = mlx::core::ones({64}, float32, s);
  a.eval();
  b.eval();
  array c = mlx::core::add(a, b, s);
  auto& enc = omarchy::get_command_encoder(s);
  enc.begin_capture({});
  c.eval();
  auto cap = enc.end_capture();
  REQUIRE(cap != nullptr);
  enc.synchronize();
  REQUIRE(enc.nodes() == 0);
  REQUIRE(enc.batch_work() == 0);

  uint64_t work = 0;
  for (const auto& node : cap->nodes) {
    if (node.kind == omarchy::CommandEncoder::PendingNode::Kind::Dispatch) {
      work += static_cast<uint64_t>(node.group_count_x) * node.group_count_y *
          node.group_count_z;
    }
  }
  REQUIRE(work > 0);
  REQUIRE(enc.replay(*cap, {}));
  CHECK(enc.nodes() == static_cast<int>(cap->nodes.size()));
  CHECK(enc.batch_work() == work);
  enc.synchronize();
  CHECK(enc.nodes() == 0);
  CHECK(c.data<float>()[0] == 2.0f);
}

// A flush in the middle of a submission records a full barrier before its
// wave-0 nodes. barriers_emitted must count it: chained replay flushes once
// per copy, and a barrier census of call_chain read one barrier low per copy.
TEST_CASE("a mid-submission flush counts its head barrier") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device");
    return;
  }
  Stream s = default_stream(Device::gpu);
  array a = mlx::core::ones({64}, float32, s);
  array b = mlx::core::ones({64}, float32, s);
  a.eval();
  b.eval();
  array c = mlx::core::add(a, b, s);
  auto& enc = omarchy::get_command_encoder(s);
  enc.begin_capture({});
  c.eval();
  auto cap = enc.end_capture();
  REQUIRE(cap != nullptr);
  enc.synchronize();

  auto& barriers = omarchy::trace::counters().barriers_emitted;
  REQUIRE(enc.replay(*cap, {}));
  const uint64_t before = barriers.load();
  // One wave, so the only barrier this flush records is its head.
  REQUIRE(enc.replay(*cap, {}));
  CHECK(barriers.load() - before == 1);
  enc.synchronize();
  CHECK(c.data<float>()[0] == 2.0f);
}

// call_chain applies the eager work budget at copy boundaries. With the
// budget at one work-group, every copy but the last ends its submission.
// The split is scheduling only: tokens and state match per-token calls.
TEST_CASE("chained replay kicks at the work budget and keeps its outputs") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device");
    return;
  }
  auto i32v = [](int32_t v) { return array(&v, {1}, int32); };
  auto fresh_state = [] {
    array st = mlx::core::zeros({8}, float32);
    st.eval();
    return st;
  };
  // tok' = tok + pos, state[pos] = tok': token feedback plus a slice
  // update whose index is the per-copy pos leaf.
  auto step = [](const Args& in) -> std::vector<array> {
    array tok = astype(add(in[0], in[1]), int32);
    return {tok, slice_update(in[2], astype(tok, float32), in[1], {0})};
  };
  const std::string path =
      "/tmp/omarchy_chain_kick_" + std::to_string(getpid()) + ".mlxfn";
  export_function(path, step, {i32v(3), i32v(3), fresh_state()}, true);
  auto fn = import_function(path);
  std::remove(path.c_str());
  for (int i = 0; i < 2; ++i) {
    auto warm = fn({i32v(3), i32v(3), fresh_state()});
    warm[0].eval();
    warm[1].eval();
  }

  constexpr int K = 4;
  std::vector<int32_t> want_toks;
  std::vector<float> want_state;
  {
    array tok = i32v(3);
    array st = fresh_state();
    for (int k = 0; k < K; ++k) {
      auto out = fn({tok, i32v(k), st});
      out[0].eval();
      out[1].eval();
      want_toks.push_back(out[0].item<int32_t>());
      tok = out[0];
      st = out[1];
    }
    want_state.assign(st.data<float>(), st.data<float>() + 8);
  }

  auto& commits = omarchy::trace::counters().commit_calls_with_work;
  // Budget 0 is uncapped: one submission. Budget 1: one per copy.
  const std::pair<long long, uint64_t> arms[] = {{0, 1}, {1, K}};
  for (const auto& [budget, submissions] : arms) {
    CAPTURE(budget);
    const std::vector<array> inputs = {i32v(3), i32v(0), fresh_state()};
    omarchy::batch_work_budget_test_override().store(budget);
    const uint64_t before = commits.load();
    auto outs = fn.call_chain(inputs, 0, 1, 0, K);
    const uint64_t made = commits.load() - before;
    omarchy::batch_work_budget_test_override().store(-1);
    REQUIRE(outs.size() == static_cast<size_t>(K + 2));
    CHECK(made == submissions);
    for (auto& o : outs) {
      o.eval();
    }
    for (int k = 0; k < K; ++k) {
      CHECK(outs[k].item<int32_t>() == want_toks[k]);
    }
    const float* st = outs[K + 1].data<float>();
    CHECK(std::vector<float>(st, st + 8) == want_state);
  }
}

// call_chain recycles token snapshots through two alternating pools per
// entry: a pipelined caller holding call N's token arrays must still
// read call N's values after issuing call N+1 (which writes the other
// pool). The probe add forces a fresh GPU read of the held buffer, so
// the check cannot pass on a cached host copy.
TEST_CASE("chained replay token outputs survive the next call") {
  if (!gpu::is_available()) {
    skip("no qualifying Vulkan device");
    return;
  }
  auto i32v = [](int32_t v) { return array(&v, {1}, int32); };
  auto fresh_state = [] {
    array st = mlx::core::zeros({8}, float32);
    st.eval();
    return st;
  };
  auto step = [](const Args& in) -> std::vector<array> {
    array tok = astype(add(in[0], in[1]), int32);
    return {tok, slice_update(in[2], astype(tok, float32), in[1], {0})};
  };
  const std::string path =
      "/tmp/omarchy_chain_pool_" + std::to_string(getpid()) + ".mlxfn";
  export_function(path, step, {i32v(3), i32v(3), fresh_state()}, true);
  auto fn = import_function(path);
  std::remove(path.c_str());
  for (int i = 0; i < 2; ++i) {
    auto warm = fn({i32v(3), i32v(3), fresh_state()});
    warm[0].eval();
    warm[1].eval();
  }

  constexpr int K = 4;
  auto outs1 = fn.call_chain({i32v(3), i32v(0), fresh_state()}, 0, 1, 0, K);
  REQUIRE(outs1.size() == static_cast<size_t>(K + 2));
  for (auto& o : outs1) {
    o.eval();
  }
  std::vector<int32_t> first;
  for (int k = 0; k < K; ++k) {
    first.push_back(outs1[k].item<int32_t>());
  }

  auto outs2 = fn.call_chain(
      {i32v(100), i32v(0), fresh_state()}, 0, 1, 0, K);
  REQUIRE(outs2.size() == static_cast<size_t>(K + 2));
  for (auto& o : outs2) {
    o.eval();
  }
  std::vector<int32_t> second;
  for (int k = 0; k < K; ++k) {
    second.push_back(outs2[k].item<int32_t>());
  }
  REQUIRE(first != second);

  for (int k = 0; k < K; ++k) {
    CAPTURE(k);
    auto probe = astype(add(outs1[k], i32v(0)), int32);
    probe.eval();
    CHECK(probe.item<int32_t>() == first[k]);
  }
}
