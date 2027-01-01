// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/allocator.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

#include <sys/syscall.h>
#include <unistd.h>

#include "mlx/backend/omarchy/device.h"
#include "mlx/backend/omarchy/device_local_activations.h"
#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/inference_weights.h"
#include "mlx/backend/omarchy/vulkan.h"
#include "mlx/io/load.h"
#include "mlx/memory.h"

namespace mlx::core {

namespace omarchy {

constexpr size_t kPageSize = 4096;
// Requests above kBinThreshold round up to one of kSubBinsPerOctave sizes
// per power of two, so a buffer wastes at most 1/kSubBinsPerOctave of its
// size (12.5%) and still lands in a reusable bin. The previous rule rounded
// to the next power of two (up to 100% waste): a 24 MiB offload slot array
// became 32 MiB, 33% more device memory per array, and on a 16 GB host the
// offloaded Qwen3-30B-A3B ran out of the Honeykrisp heap (50% of RAM).
constexpr size_t kBinThreshold = 1u << 20;
constexpr size_t kSubBinsPerOctave = 8;

size_t round_size(size_t size) {
  if (size <= kPageSize) {
    return kPageSize;
  }
  if (size > kBinThreshold && size <= SIZE_MAX / 2) {
    const size_t octave = size_t{1} << (63 - __builtin_clzll(size));
    const size_t step = octave / kSubBinsPerOctave;
    return step * ((size + step - 1) / step);
  }
  return kPageSize * ((size + kPageSize - 1) / kPageSize);
}

// MLX_OMARCHY_POISON_FREED (diagnostic, docs/install-omarchy.md): fill
// recycled storage with the poison word so any stale read of a recycled
// buffer announces itself. The word is float32 123456789.0, chosen so a
// stale read that reaches the Cos trigonometric gate aborts the run with
// exactly this magnitude in the message instead of returning silent
// wrong values, and so no legitimate f16 model tensor can contain it
// (f16 max finite is 65504). The hardware regression check runs the
// France prompt with this armed: correct "Paris" output proves no
// recycled-storage read served the run.
constexpr uint32_t kPoisonFreedWord = 0x4CD6D231u;

bool poison_freed() {
  static const bool enabled = env_flag("MLX_OMARCHY_POISON_FREED");
  return enabled;
}

void poison_freed_buffer(void* data, size_t size) {
  auto* words = static_cast<uint32_t*>(data);
  size_t count = size / sizeof(uint32_t);
  for (size_t i = 0; i < count; ++i) {
    words[i] = kPoisonFreedWord;
  }
}

// MLX_OMARCHY_NO_CACHE_WIDE (diagnostic): kill the second-chance reuse
// that accepts any cached block covering the request, restoring the
// upstream 2x/2-page window. The narrow window misses on tensors that
// grow a row per decode token and every miss is a driver round-trip.
// Read per call so tests can scope it with setenv.
bool cache_wide_disabled() {
  return env_flag("MLX_OMARCHY_NO_CACHE_WIDE");
}

// MLX_OMARCHY_ALLOC_STATS (diagnostic): count reuse hits, misses and
// releases per process; the summary prints to stderr at exit. This is
// the attribution receipt for the wide-reuse work — it shows whether
// misses are a drained pool or a size-window miss.
struct AllocStats {
  bool enabled{false};
  uint64_t strict_hits{0}, wide_hits{0}, misses{0}, driver_allocs{0};
  uint64_t releases{0}, released_bytes{0};
  uint64_t pool_bytes_at_miss{0};
  ~AllocStats() {
    if (enabled) {
      std::fprintf(
          stderr,
          "[omarchy alloc] strict=%llu wide=%llu miss=%llu "
          "driver=%llu releases=%llu released_mb=%.1f "
          "avg_pool_at_miss_mb=%.1f\n",
          (unsigned long long)strict_hits,
          (unsigned long long)wide_hits,
          (unsigned long long)misses,
          (unsigned long long)driver_allocs,
          (unsigned long long)releases,
          released_bytes / 1048576.0,
          misses ? pool_bytes_at_miss / (1048576.0 * misses) : 0.0);
    }
  }
};

AllocStats& alloc_stats() {
  static AllocStats stats{env_flag("MLX_OMARCHY_ALLOC_STATS")};
  return stats;
}

// Retries after the quarantine drain and cache clear when vkAllocateMemory
// reports OOM: spaced attempts give a driver that uncharges closed GEM
// objects asynchronously time to catch up (#435).
constexpr int kOomRetryAttempts = 3;
constexpr auto kOomRetrySettle = std::chrono::seconds(3);

// Test-only hook: simulate one or more vkAllocateMemory OOM results.
bool consume_test_oom() {
  const char* env = omarchy::env_str("MLX_OMARCHY_TEST_OOM_REMAINING");
  if (env == nullptr || *env == '\0') {
    return false;
  }
  char* end = nullptr;
  long remaining = std::strtol(env, &end, 10);
  if (end == env || remaining <= 0) {
    return false;
  }
  if (remaining == 1) {
    unsetenv("MLX_OMARCHY_TEST_OOM_REMAINING");
  } else {
    std::string next = std::to_string(remaining - 1);
    setenv("MLX_OMARCHY_TEST_OOM_REMAINING", next.c_str(), 1);
  }
  return true;
}

// Test-only hook: simulate one or more bounded staging-transfer fence timeouts
// so runtime tests can verify timeout handling, in-flight lifetime
// preservation, and late-completion recovery on real Vulkan drivers.
bool consume_test_staging_timeout() {
  const char* env = omarchy::env_str("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
  if (env == nullptr || *env == '\0') {
    return false;
  }
  char* end = nullptr;
  long remaining = std::strtol(env, &end, 10);
  if (end == env || remaining <= 0) {
    return false;
  }
  if (remaining == 1) {
    unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
  } else {
    std::string next = std::to_string(remaining - 1);
    setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", next.c_str(), 1);
  }
  return true;
}

namespace {

VulkanBuffer make_weight_buffer(
    Device& dev,
    size_t size,
    bool staging,
    size_t live_weight_bytes) {
  auto& dt = vk::device_table();
  const auto handle = dev.handle();
  VulkanBuffer buf{};
  buf.size = size;
  buf.bind_size = size;
  buf.inference_weight = !staging;
  VkBufferCreateInfo create{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  create.size = size;
  create.usage = staging ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                         : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VKX_CHECK(dt.CreateBuffer(handle, &create, nullptr, &buf.buffer));
  try {
    VkMemoryRequirements requirements{};
    dt.GetBufferMemoryRequirements(handle, buf.buffer, &requirements);
    const auto& memory = dev.memory_properties();
    const uint32_t type = staging
        ? staging_memory_type(memory, requirements.memoryTypeBits)
        : weight_memory_type_for_size(
              dev.physical_type(),
              memory,
              requirements.memoryTypeBits,
              requirements.size,
              live_weight_bytes);
    if (type == UINT32_MAX) {
      throw std::runtime_error(staging
          ? "[omarchy] no compatible host memory for weight staging"
          : "[omarchy] no compatible device-local memory for inference weights");
    }
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = type;
    if (staging && allocation.allocationSize > kWeightStagingBytes) {
      throw std::runtime_error("[omarchy] weight staging allocation exceeds 4 MiB");
    }
    const VkResult result = dt.AllocateMemory(handle, &allocation, nullptr, &buf.memory);
    if (result != VK_SUCCESS) {
      throw std::runtime_error(std::string("[omarchy] ") +
          (staging ? "weight staging" : "device-local inference weight") +
          " allocation failed (" + std::to_string(requirements.size) + " bytes): " +
          vk::result_string(result));
    }
    VKX_CHECK(dt.BindBufferMemory(handle, buf.buffer, buf.memory, 0));
    if (!staging) {
      // Weight buffers are unmapped and authoritative on the device: the
      // upload path stages host bytes and copies, synchronizes, and compute
      // only ever reads. Flag them device_local so they use the same tested
      // shadow-coherence machinery as device-local activations: raw_ptr()
      // downloads on first host access, and the encoder uploads host shadow
      // edits before any GPU read, so write-through works.
      buf.device_local = true;
      buf.sync_state.device_dirty = true;
    }
    if (staging) {
      buf.coherent = memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      void* data = nullptr;
      VKX_CHECK(dt.MapMemory(handle, buf.memory, 0, VK_WHOLE_SIZE, 0, &data));
      buf.data = data;
    }
    if (env_flag("MLX_OMARCHY_VRAM_WEIGHTS_LOG")) {
      std::fprintf(stderr, "[omarchy-weights] placement=%s heap=%u bytes=%llu mapped=%d\n",
          staging ? "staging" : "device-local",
          memory.memoryTypes[type].heapIndex,
          static_cast<unsigned long long>(requirements.size),
          staging);
    }
  } catch (...) {
    dt.DestroyBuffer(handle, buf.buffer, nullptr);
    if (buf.memory != VK_NULL_HANDLE) {
      dt.FreeMemory(handle, buf.memory, nullptr);
    }
    throw;
  }
  return buf;
}

} // namespace

void Device::upload_weights(
    CommandEncoder& encoder,
    VkBuffer destination,
    size_t bytes,
    io::Reader& reader,
    size_t file_offset) {
  std::lock_guard lk(weight_upload_mutex_);
  if (weight_staging_in_flight_) {
    throw std::runtime_error("[omarchy] previous weight upload did not complete");
  }
  // Ping-pong staging: the host fills slot A while the device copies out of
  // slot B, so each 4 MiB chunk serializes on max(host fill, device copy)
  // instead of fill + copy + join. A slot is refilled only after its
  // submission's completion value drains.
  uint64_t slot_completion[2] = {0, 0};
  size_t copies = 0;
  uint32_t slot = 0;
  InFlightFlag in_flight(weight_staging_in_flight_);
  try {
    for (size_t offset = 0; offset < bytes;) {
      const auto chunk = weight_upload_chunk(bytes, offset);
      if (weight_staging_[slot] == VK_NULL_HANDLE) {
        const auto staging =
            make_weight_buffer(*this, kWeightStagingBytes, true, 0);
        weight_staging_[slot] = staging.buffer;
        weight_staging_memory_[slot] = staging.memory;
        weight_staging_data_[slot] = staging.data;
        weight_staging_coherent_[slot] = staging.coherent;
      }
      if (slot_completion[slot] != 0) {
        // The device may still be reading this slot's mapped bytes; join
        // that submission before overwriting them. Flush deferred signal
        // producers first so a queued producer cannot stall the wait -
        // the same reason join_last_completion flushes before blocking.
        flush_deferred_signal_encoders();
        completions().wait(slot_completion[slot]);
        slot_completion[slot] = 0;
      }
      auto* data = static_cast<char*>(weight_staging_data_[slot]);
      reader.read(data, chunk.read_bytes, file_offset + offset);
      std::memset(
          data + chunk.read_bytes, 0, chunk.copy_bytes - chunk.read_bytes);
      if (!weight_staging_coherent_[slot]) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = weight_staging_memory_[slot];
        range.size = VK_WHOLE_SIZE;
        VKX_CHECK(
            vk::device_table().FlushMappedMemoryRanges(device_, 1, &range));
      }
      encoder.copy_buffer(
          weight_staging_[slot], destination, chunk.copy_bytes, 0, offset);
      encoder.commit("inference weight upload");
      slot_completion[slot] = encoder.last_submitted_completion();
      slot ^= 1u;
      offset += chunk.read_bytes;
      ++copies;
    }
    if (copies > 0) {
      // One join at the end: drains the newest chunk's copy and runs the
      // scoped invalidation for every destination write through its value.
      encoder.synchronize("inference weight upload");
    }
  } catch (...) {
    // A submitted copy may still read either staging slot. Leave undrained
    // slots unreferenced so the next upload allocates fresh storage instead
    // of overwriting mapped memory the GPU is reading; DestroyDevice
    // reclaims the abandoned allocations at teardown.
    for (uint32_t s = 0; s < 2; ++s) {
      if (slot_completion[s] != 0 &&
          completions().drained_value() < slot_completion[s]) {
        weight_staging_[s] = VK_NULL_HANDLE;
        weight_staging_memory_[s] = VK_NULL_HANDLE;
        weight_staging_data_[s] = nullptr;
        weight_staging_coherent_[s] = false;
      }
    }
    throw;
  }
  if (env_flag("MLX_OMARCHY_VRAM_WEIGHTS_LOG")) {
    std::fprintf(stderr, "[omarchy-weights] uploaded_bytes=%zu copies=%zu\n", bytes, copies);
  }
}

size_t Device::device_local_heap_bytes() const {
  return max_device_local_heap_bytes(mem_props_);
}

void Device::ensure_transfer_resources_locked() {
  if (transfer_staging_ != VK_NULL_HANDLE) {
    return;
  }
  auto& dt = vk::device_table();
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = kWeightStagingBytes;
  bci.usage =
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VKX_CHECK(dt.CreateBuffer(device_, &bci, nullptr, &transfer_staging_));
  try {
    VkMemoryRequirements reqs{};
    dt.GetBufferMemoryRequirements(device_, transfer_staging_, &reqs);
    uint32_t type = staging_memory_type(mem_props_, reqs.memoryTypeBits);
    if (type == UINT32_MAX) {
      // Fallback for UMA/software-Vulkan tests that exercise staging transfers.
      for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((reqs.memoryTypeBits & (1u << i)) &&
            (mem_props_.memoryTypes[i].propertyFlags &
             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
          type = i;
          if (mem_props_.memoryTypes[i].propertyFlags &
              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) {
            break;
          }
        }
      }
    }
    if (type == UINT32_MAX) {
      throw std::runtime_error(
          "[omarchy] no compatible host-visible memory for activation staging");
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = type;
    VKX_CHECK(
        dt.AllocateMemory(device_, &mai, nullptr, &transfer_staging_memory_));
    VKX_CHECK(dt.BindBufferMemory(
        device_, transfer_staging_, transfer_staging_memory_, 0));
    transfer_staging_coherent_ =
        (mem_props_.memoryTypes[type].propertyFlags &
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    VKX_CHECK(dt.MapMemory(
        device_,
        transfer_staging_memory_,
        0,
        VK_WHOLE_SIZE,
        0,
        &transfer_staging_data_));

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
        VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = caps_.queue_family_index;
    VKX_CHECK(dt.CreateCommandPool(device_, &pci, nullptr, &transfer_pool_));

    VkCommandBufferAllocateInfo cbai{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = transfer_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VKX_CHECK(dt.AllocateCommandBuffers(device_, &cbai, &transfer_cmd_));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKX_CHECK(dt.CreateFence(device_, &fci, nullptr, &transfer_fence_));
  } catch (...) {
    if (transfer_fence_ != VK_NULL_HANDLE) {
      dt.DestroyFence(device_, transfer_fence_, nullptr);
      transfer_fence_ = VK_NULL_HANDLE;
    }
    if (transfer_pool_ != VK_NULL_HANDLE) {
      dt.DestroyCommandPool(device_, transfer_pool_, nullptr);
      transfer_pool_ = VK_NULL_HANDLE;
      transfer_cmd_ = VK_NULL_HANDLE;
    }
    if (transfer_staging_data_ != nullptr) {
      dt.UnmapMemory(device_, transfer_staging_memory_);
      transfer_staging_data_ = nullptr;
    }
    if (transfer_staging_ != VK_NULL_HANDLE) {
      dt.DestroyBuffer(device_, transfer_staging_, nullptr);
      transfer_staging_ = VK_NULL_HANDLE;
    }
    if (transfer_staging_memory_ != VK_NULL_HANDLE) {
      dt.FreeMemory(device_, transfer_staging_memory_, nullptr);
      transfer_staging_memory_ = VK_NULL_HANDLE;
    }
    throw;
  }
}

void Device::check_prior_transfer_locked(const char* direction) {
  if (!transfer_state_.in_flight) {
    return;
  }
  auto& dt = vk::device_table();
  const VkResult st = transfer_state_.check_prior_in_flight([&]() {
    if (env_flag("MLX_OMARCHY_TEST_STAGING_FENCE_BUSY")) {
      return VK_NOT_READY;
    }
    return dt.GetFenceStatus(device_, transfer_fence_);
  });
  if (st == VK_SUCCESS) {
    if (auto page = std::move(transfer_state_.pending_texture)) {
      page->settle(page->target);
    }
    if (transfer_in_flight_buffer_ != VK_NULL_HANDLE) {
      omarchy::allocator().mark_transfer_in_flight(
          transfer_in_flight_buffer_, false);
      transfer_in_flight_buffer_ = VK_NULL_HANDLE;
    }
    return;
  }
  if (st == VK_NOT_READY) {
    throw std::runtime_error(
        std::string("[omarchy] previous activation staging transfer is still "
                    "in flight; cannot start ") +
        direction + " (Timeout). In-flight staging resources preserved.");
  }
  throw std::runtime_error(
      std::string("[omarchy] activation staging fence status failed before ") +
      direction + " (" + vk::result_string(st) + ").");
}

void Device::wait_transfer_fence_locked(
    VkBuffer target_buffer,
    const char* direction) {
  auto& dt = vk::device_table();
  const uint64_t timeout_ns =
      std::min(submit_hang_no_progress_ns(), submit_max_wall_ns());
  VkResult err = VK_SUCCESS;
  StagingTransferWaitResult wait_res = StagingTransferWaitResult::Completed;
  if (consume_test_staging_timeout()) {
    err = VK_TIMEOUT;
    wait_res = StagingTransferWaitResult::TimedOut;
  } else {
    wait_res = transfer_state_.wait_bounded(
        timeout_ns,
        kHangWatchPollNs,
        [&](uint64_t slice_ns) {
          return dt.WaitForFences(
              device_, 1, &transfer_fence_, VK_TRUE, slice_ns);
        },
        &err);
  }
  if (wait_res == StagingTransferWaitResult::Completed) {
    omarchy::allocator().mark_transfer_in_flight(target_buffer, false);
    transfer_in_flight_buffer_ = VK_NULL_HANDLE;
    return;
  }
  if (wait_res == StagingTransferWaitResult::TimedOut) {
    throw std::runtime_error(
        std::string("[omarchy] Vulkan activation staging ") + direction +
        " timed out after " + std::to_string(timeout_ns / 1000000ull) +
        " ms (Timeout). The device may be hung; in-flight staging resources"
        " preserved.");
  }
  throw std::runtime_error(
      std::string("[omarchy] Vulkan activation staging ") + direction +
      " fence wait failed (" + vk::result_string(err) +
      "). In-flight staging resources preserved.");
}

TexturePage::~TexturePage() {
  if (device != VK_NULL_HANDLE) {
    auto& dt = vk::device_table();
    if (image != VK_NULL_HANDLE) {
      dt.DestroyImage(device, image, nullptr);
    }
    if (memory != VK_NULL_HANDLE) {
      dt.FreeMemory(device, memory, nullptr);
    }
  }
}

void TexturePage::settle(PageResidency state) {
  if (state == PageResidency::Unbound && memory != VK_NULL_HANDLE) {
    vk::device_table().FreeMemory(device, memory, nullptr);
    memory = VK_NULL_HANDLE;
  }
  residency = state;
}

// Run |submit|, which submits and waits. If its fence is still outstanding on
// failure, the transfer state keeps the page Pending until the fence retires;
// if nothing is in flight, the page returns to its prior state.
template <typename SubmitFn>
static void transition_page_locked(
    Device& dev,
    const std::shared_ptr<TexturePage>& page,
    PageResidency target,
    SubmitFn&& submit) {
  const PageResidency prior = page->residency;
  page->target = target;
  page->residency = PageResidency::Pending;
  try {
    submit();
  } catch (...) {
    if (dev.transfer_state_.in_flight) {
      dev.transfer_state_.pending_texture = page;
    } else {
      page->settle(prior);
    }
    throw;
  }
  page->settle(target);
}

static VkDeviceSize page_memory_size(const TexturePage& page) {
  VkMemoryRequirements reqs{};
  vk::device_table().GetImageMemoryRequirements(
      page.device, page.image, &reqs);
  return reqs.size;
}

static void allocate_page_memory(Device& dev, TexturePage& page) {
  auto& dt = vk::device_table();
  VkMemoryRequirements reqs{};
  dt.GetImageMemoryRequirements(page.device, page.image, &reqs);
  VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  alloc.allocationSize = reqs.size;
  alloc.memoryTypeIndex = capacity_aware_memory_type(
      dev.memory_properties(),
      reqs.memoryTypeBits,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (alloc.memoryTypeIndex == UINT32_MAX) {
    throw std::runtime_error("[omarchy] no device-local texture memory");
  }
  VkDeviceMemory memory;
  VKX_CHECK(dt.AllocateMemory(page.device, &alloc, nullptr, &memory));
  page.memory = memory;
}

// Bind |memory| to the whole page; VK_NULL_HANDLE unbinds it.
static void bind_sparse_page_locked(
    Device& dev, const TexturePage& page, VkDeviceMemory memory) {
  // sparseBinding without sparse residency requires full opaque backing.
  VkSparseMemoryBind range{0, page_memory_size(page), memory, 0, 0};
  VkSparseImageOpaqueMemoryBindInfo image{page.image, 1, &range};
  VkBindSparseInfo bind{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  bind.imageOpaqueBindCount = 1;
  bind.pImageOpaqueBinds = &image;
  auto& dt = vk::device_table();
  VKX_CHECK(dt.ResetFences(dev.handle(), 1, &dev.transfer_fence_));
  {
    std::lock_guard qlk(dev.queue_mutex());
    VKX_CHECK(dt.QueueBindSparse(
        dev.transfer_state_.sparse_queue, 1, &bind, dev.transfer_fence_));
  }
  // Wait before submitting the first image access, even on the same queue.
  dev.transfer_state_.mark_submitted();
  dev.wait_transfer_fence_locked(
      VK_NULL_HANDLE, memory ? "sparse image bind" : "sparse image unbind");
}

static void upload_locked(
    Device& dev,
    VkBuffer destination,
    const void* src,
    size_t bytes,
    const TexturePage* page);

// Bind an allocated page and upload its texels.
static void back_page_locked(
    Device& dev,
    const std::shared_ptr<TexturePage>& page,
    std::span<const uint8_t> texels) {
  if (page->residency == PageResidency::Unbound) {
    transition_page_locked(dev, page, PageResidency::Bound, [&] {
      if (page->sparse) {
        bind_sparse_page_locked(dev, *page, page->memory);
      } else {
        VKX_CHECK(vk::device_table().BindImageMemory(
            page->device, page->image, page->memory, 0));
      }
    });
  }
  transition_page_locked(dev, page, PageResidency::Resident, [&] {
    upload_locked(
        dev, VK_NULL_HANDLE, texels.data(), texels.size(), page.get());
  });
}

static void check_sparse_page(
    const Device& dev,
    const std::shared_ptr<TexturePage>& page) {
  if (!page || !page->sparse || page->device != dev.handle() ||
      page->image == VK_NULL_HANDLE) {
    throw std::invalid_argument(
        "[omarchy] not a sparse texture page of this device");
  }
}

void CommandEncoder::unmap_texture_page(
    const std::shared_ptr<TexturePage>& page) {
  check_sparse_page(device_, page);
  std::lock_guard lk(device_.transfer_mutex_);
  device_.ensure_transfer_resources_locked();
  device_.check_prior_transfer_locked("texture page unmap");
  if (page->residency == PageResidency::Unbound) {
    throw std::invalid_argument("[omarchy] texture page is already unmapped");
  }
  transition_page_locked(device_, page, PageResidency::Unbound, [&] {
    bind_sparse_page_locked(device_, *page, VK_NULL_HANDLE);
  });
}

void CommandEncoder::map_texture_page(
    const std::shared_ptr<TexturePage>& page,
    std::span<const uint8_t> texels) {
  check_sparse_page(device_, page);
  if (uint64_t(page->extent.width) * page->extent.height != texels.size()) {
    throw std::invalid_argument("[omarchy] invalid R8_UINT texture page size");
  }
  std::lock_guard lk(device_.transfer_mutex_);
  device_.ensure_transfer_resources_locked();
  device_.check_prior_transfer_locked("texture page map");
  if (page->residency == PageResidency::Resident) {
    throw std::invalid_argument("[omarchy] texture page is already resident");
  }
  if (page->residency == PageResidency::Unbound) {
    allocate_page_memory(device_, *page);
  }
  back_page_locked(device_, page, texels);
}

std::shared_ptr<TexturePage> CommandEncoder::dispatch_texture_upload(
    VkExtent2D extent,
    std::span<const uint8_t> texels,
    bool request_sparse) {
  auto& transfer = device_.transfer_state_;
  const auto limit = transfer.max_image_dimension_2d;
  if (texels.empty() || texels.size() > kWeightStagingBytes ||
      extent.width > limit || extent.height > limit ||
      uint64_t(extent.width) * extent.height != texels.size()) {
    throw std::invalid_argument("[omarchy] invalid R8_UINT texture page size");
  }
  const bool sparse = request_sparse && transfer.sparse_queue != VK_NULL_HANDLE;
  const auto handle = device_.handle();
  auto page = std::make_shared<TexturePage>(handle, extent, sparse);
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.flags = sparse ? VK_IMAGE_CREATE_SPARSE_BINDING_BIT : 0;
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = VK_FORMAT_R8_UINT;
  ci.extent = page->extent;
  ci.mipLevels = ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  auto& dt = vk::device_table();
  VkImage image;
  VKX_CHECK(dt.CreateImage(handle, &ci, nullptr, &image));
  page->image = image;
  allocate_page_memory(device_, *page);

  std::lock_guard lk(device_.transfer_mutex_);
  device_.ensure_transfer_resources_locked();
  device_.check_prior_transfer_locked("texture upload");
  back_page_locked(device_, page, texels);
  return page;
}

static void record_texture_upload(
    VkCommandBuffer cmd,
    VkBuffer src,
    const TexturePage& page) {
  auto& dt = vk::device_table();
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout = page.imageLayout;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
      VK_QUEUE_FAMILY_IGNORED;
  barrier.image = page.image;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  dt.CmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 0, nullptr, 0, nullptr, 1, &barrier);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = page.extent;
  dt.CmdCopyBufferToImage(cmd, src, page.image, page.imageLayout, 1, &region);
}

void Device::upload_host_to_device(
    VkBuffer destination,
    const void* src,
    size_t bytes) {
  if (bytes == 0) {
    return;
  }
  std::lock_guard lk(transfer_mutex_);
  ensure_transfer_resources_locked();
  check_prior_transfer_locked("upload");
  upload_locked(*this, destination, src, bytes, nullptr);
}

static void upload_locked(
    Device& dev,
    VkBuffer destination,
    const void* src,
    size_t bytes,
    const TexturePage* page) {
  auto& dt = vk::device_table();
  const auto* src_bytes = static_cast<const uint8_t*>(src);
  auto* stage = static_cast<uint8_t*>(dev.transfer_staging_data_);

  for (size_t offset = 0; offset < bytes;) {
    const auto chunk = vram_staging_chunk(bytes, offset);
    std::memcpy(stage, src_bytes + chunk.byte_offset, chunk.byte_count);
    if (chunk.copy_bytes > chunk.byte_count) {
      std::memset(
          stage + chunk.byte_count, 0, chunk.copy_bytes - chunk.byte_count);
    }
    if (!dev.transfer_staging_coherent_) {
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = dev.transfer_staging_memory_;
      range.size = VK_WHOLE_SIZE;
      VKX_CHECK(dt.FlushMappedMemoryRanges(dev.device_, 1, &range));
    }
    VKX_CHECK(dt.ResetCommandBuffer(dev.transfer_cmd_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKX_CHECK(dt.BeginCommandBuffer(dev.transfer_cmd_, &bi));
    if (page) {
      record_texture_upload(dev.transfer_cmd_, dev.transfer_staging_, *page);
    } else {
      VkBufferCopy region{0, chunk.byte_offset, chunk.copy_bytes};
      dt.CmdCopyBuffer(
          dev.transfer_cmd_, dev.transfer_staging_, destination, 1, &region);
    }
    // Make transfer writes visible to subsequent compute and transfer
    // consumers on the device before signaling transfer_fence_.
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post_mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    post_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT;
    dt.CmdPipelineBarrier(
        dev.transfer_cmd_,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1,
        &post_mb,
        0,
        nullptr,
        0,
        nullptr);
    VKX_CHECK(dt.EndCommandBuffer(dev.transfer_cmd_));

    VKX_CHECK(dt.ResetFences(dev.device_, 1, &dev.transfer_fence_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &dev.transfer_cmd_;
    omarchy::allocator().mark_transfer_in_flight(destination, true);
    dev.transfer_in_flight_buffer_ = destination;
    try {
      if (env_flag("MLX_OMARCHY_TRACE_DISPATCH")) {
        fprintf(stderr,
                "[rtmod] XFER-SUBMIT tid=%lu dir=upload bytes=%llu\n",
                (unsigned long)syscall(SYS_gettid),
                (unsigned long long)chunk.copy_bytes);
      }
      std::lock_guard qlk(dev.queue_mutex_);
      VKX_CHECK(dt.QueueSubmit(dev.queue_, 1, &si, dev.transfer_fence_));
    } catch (...) {
      omarchy::allocator().mark_transfer_in_flight(destination, false);
      dev.transfer_in_flight_buffer_ = VK_NULL_HANDLE;
      throw;
    }
    dev.transfer_state_.mark_submitted();
    dev.wait_transfer_fence_locked(destination, "upload");
    offset += chunk.byte_count;
  }
}

void Device::download_device_to_host(
    VkBuffer source,
    void* dst,
    size_t bytes) {
  if (bytes == 0) {
    return;
  }
  std::lock_guard lk(transfer_mutex_);
  ensure_transfer_resources_locked();
  check_prior_transfer_locked("download");
  auto& dt = vk::device_table();
  auto* dst_bytes = static_cast<uint8_t*>(dst);
  const auto* stage = static_cast<const uint8_t*>(transfer_staging_data_);

  for (size_t offset = 0; offset < bytes;) {
    const auto chunk = vram_staging_chunk(bytes, offset);
    VKX_CHECK(dt.ResetCommandBuffer(transfer_cmd_, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VKX_CHECK(dt.BeginCommandBuffer(transfer_cmd_, &bi));
    // Establish device-memory visibility from prior GPU compute/transfer
    // writes to transfer reads before copying into staging (with gated
    // barriers, producer submit only emits a write->HOST_READ barrier).
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre_mb.srcAccessMask =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    pre_mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    dt.CmdPipelineBarrier(
        transfer_cmd_,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        1,
        &pre_mb,
        0,
        nullptr,
        0,
        nullptr);
    VkBufferCopy region{};
    region.srcOffset = chunk.byte_offset;
    region.dstOffset = 0;
    region.size = chunk.copy_bytes;
    dt.CmdCopyBuffer(transfer_cmd_, source, transfer_staging_, 1, &region);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    dt.CmdPipelineBarrier(
        transfer_cmd_,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        1,
        &mb,
        0,
        nullptr,
        0,
        nullptr);
    VKX_CHECK(dt.EndCommandBuffer(transfer_cmd_));

    VKX_CHECK(dt.ResetFences(device_, 1, &transfer_fence_));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &transfer_cmd_;
    omarchy::allocator().mark_transfer_in_flight(source, true);
    transfer_in_flight_buffer_ = source;
    try {
      if (env_flag("MLX_OMARCHY_TRACE_DISPATCH")) {
        fprintf(stderr,
                "[rtmod] XFER-SUBMIT tid=%lu dir=download bytes=%llu\n",
                (unsigned long)syscall(SYS_gettid),
                (unsigned long long)chunk.copy_bytes);
      }
      std::lock_guard qlk(queue_mutex_);
      VKX_CHECK(dt.QueueSubmit(queue_, 1, &si, transfer_fence_));
    } catch (...) {
      omarchy::allocator().mark_transfer_in_flight(source, false);
      transfer_in_flight_buffer_ = VK_NULL_HANDLE;
      throw;
    }
    transfer_state_.mark_submitted();
    wait_transfer_fence_locked(source, "download");
    if (!transfer_staging_coherent_) {
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = transfer_staging_memory_;
      range.size = VK_WHOLE_SIZE;
      VKX_CHECK(dt.InvalidateMappedMemoryRanges(device_, 1, &range));
    }
    std::memcpy(dst_bytes + chunk.byte_offset, stage, chunk.byte_count);
    offset += chunk.byte_count;
  }
}

bool device_local_activations_enabled() {
  // Memoized on the env epoch: this runs per malloc and its inputs (one
  // env var, process-stable device caps and memory types) cannot change
  // inside an eval. Epoch 0 keeps fresh reads pre-first-eval.
  static thread_local uint64_t memo_epoch = 0;
  static thread_local bool memo = false;
  const uint64_t epoch = omarchy::env_epoch();
  if (epoch != 0 && epoch == memo_epoch) {
    return memo;
  }
  bool result = false;
  if (is_available()) {
    auto& dev = device();
    const int env_setting =
        !omarchy::env_set("MLX_OMARCHY_VRAM_ACTIVATIONS")
        ? -1
        : (env_flag("MLX_OMARCHY_VRAM_ACTIVATIONS") ? 1 : 0);
    result =
        device_local_activations_default(dev.physical_type(), env_setting) &&
        vram_activation_memory_type(
            true, dev.physical_type(), dev.memory_properties(), UINT32_MAX) !=
            UINT32_MAX;
  }
  memo = result;
  memo_epoch = epoch;
  return result;
}

uint32_t VulkanAllocator::find_memory_type(
    uint32_t type_bits,
    VkMemoryPropertyFlags required) const {
  return capacity_aware_memory_type(
      device().memory_properties(), type_bits, required);
}

// MLX_OMARCHY_CACHE_LIMIT_MB (MiB, 0 disables reuse caching): startup
// clamp for both cache routes, read once at allocator construction.
// Returns SIZE_MAX when unset or malformed so the caller keeps the
// heap-derived default.
size_t env_cache_limit_bytes() {
  const char* v = omarchy::env_str("MLX_OMARCHY_CACHE_LIMIT_MB");
  if (v == nullptr || *v == '\0') {
    return SIZE_MAX;
  }
  char* end = nullptr;
  const long mb = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || mb < 0 ||
      static_cast<unsigned long>(mb) > (SIZE_MAX >> 20)) {
    return SIZE_MAX;
  }
  return static_cast<size_t>(mb) << 20;
}

VulkanAllocator::VulkanAllocator()
    : buffer_cache_(
          kPageSize,
          [](VulkanBuffer* buf) { return buf->size; },
          [this](VulkanBuffer* buf) { destroy_buffer(buf); }),
      device_local_cache_(
          kPageSize,
          [](VulkanBuffer* buf) { return buf->size; },
          [this](VulkanBuffer* buf) { destroy_buffer(buf); }) {
  size_t total = is_available() ? capability_report(0).total_memory : 0;
  heap_bytes_ = total;
  memory_limit_ = default_memory_limit(total);
  // Metal's `gc_limit_` is `min(0.95 * max_rec, 0.95 * memsize)`.
  // Honeykrisp has no separate max-recommended and the default heap is
  // already kept below the host memory (an explicit HK_SYSMEM is not), so
  // the ceiling is the whole host-visible heap: a ceiling below the
  // resident weights of a model that fits the heap makes every malloc
  // release cached buffers.
  gc_limit_ = default_gc_limit(total);
  cache_limit_ = default_cache_limit(total);
  size_t vram_total = is_available() ? device().device_local_heap_bytes() : 0;
  device_local_gc_limit_ = default_gc_limit(vram_total > 0 ? vram_total : total);
  device_local_cache_limit_ =
      default_cache_limit(vram_total > 0 ? vram_total : total);
  // MLX_OMARCHY_CACHE_LIMIT_MB clamps both cache routes the way
  // mx.set_cache_limit does, for workloads that cannot call the API -
  // a video/avatar/VL loop on a 62 GiB heap otherwise retains up to
  // ~15 GiB of freed buffers next to resident weights. An explicit
  // mx.set_cache_limit still overrides at runtime.
  if (const size_t env_limit = env_cache_limit_bytes();
      env_limit != SIZE_MAX) {
    cache_limit_ = env_limit;
    device_local_cache_limit_ = env_limit;
  }
}

// Reuse-cache floor under ceiling pressure (MLX_OMARCHY_CACHE_FLOOR_MB,
// default 512 MiB, 0 disables): when resident weights keep the working
// set above the ceiling permanently, pressure releases must not drain
// the cache - releasing `held - ceiling` on every activation temporary
// empties it each time, and the driver frees and re-allocs the same size
// classes per decode step (37.8K NV_ESC_RM_ALLOC + 30.7K NV_ESC_RM_FREE
// ioctls on a 17 GB model, ~0.43 tok/s on an RTX 5060 Ti).
size_t cache_floor_bytes() {
  static const size_t floor = [] {
    const char* env = omarchy::env_str("MLX_OMARCHY_CACHE_FLOOR_MB");
    if (env == nullptr || *env == '\0') {
      return size_t{512} << 20;
    }
    char* end = nullptr;
    const long mb = std::strtol(env, &end, 10);
    if (end == env || mb < 0) {
      return size_t{512} << 20;
    }
    return size_t(mb) << 20;
  }();
  return floor;
}

size_t VulkanAllocator::held_bytes(bool device_local, size_t request) const {
  // Weight buffers are device_local on every GPU: on UMA that is the one
  // heap every route shares, on a discrete card it is VRAM, which only
  // the device-local route draws from. Hybrid offload is the one split:
  // host-resident hybrid weights hold no VRAM and must not count on the
  // device-local route.
  const bool weights_on_route = device_local ||
      device().physical_type() != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  const auto& cache = device_local ? device_local_cache_ : buffer_cache_;
  return (weights_on_route ? device_local_weight_memory_ : 0) +
      active_memory_ + quarantine_bytes_ + cache.cache_size() + request;
}

Buffer VulkanAllocator::malloc(size_t size) {
  // The table is empty until the first device exists. A core flow can reach
  // malloc before anything else touches the device, so initialize here; the
  // table field would otherwise be read before the lazy init fills it.
  auto& dev = device();
  auto& dt = vk::device_table();
  if (size == 0) {
    return Buffer{new VulkanBuffer{}};
  }
  const size_t requested_size = size;
  size = round_size(size);
  const uint64_t bind_limit = dev.capabilities().max_storage_buffer_range;
  const bool acts_enabled = device_local_activations_enabled();
  // The residency gate applies only on the default route: an explicit
  // MLX_OMARCHY_VRAM_ACTIVATIONS=1 stays a force-on.
  const bool residency_gated =
      acts_enabled && !omarchy::env_set("MLX_OMARCHY_VRAM_ACTIVATIONS");

  std::unique_lock lk(mutex_);
  const bool want_device_local = should_use_device_local_activation(
      acts_enabled,
      requested_size,
      residency_gated ? device_local_weight_memory_ : 0,
      dev.device_local_heap_bytes());
  auto& cache = want_device_local ? device_local_cache_ : buffer_cache_;
  const size_t effective_gc_limit =
      want_device_local ? device_local_gc_limit_ : gc_limit_;
  // MLX_OMARCHY_TAPE_NO_REUSE (diagnostic, docs/install-omarchy.md):
  // skip the cache entirely so every allocation lands in fresh device
  // memory and nothing recycled can alias a tape dispatch.
  // MLX_OMARCHY_NO_BUFFER_CACHE (diagnostic): the same, but process-
  // wide - it also covers frees and re-hands outside the tape window,
  // which TAPE_NO_REUSE deliberately does not.
  if (!tape_no_reuse() && !buffer_cache_disabled()) {
    void* cached = cache.reuse_from_cache(size);
    bool wide_hit = false;
    if (cached == nullptr && !cache_wide_disabled()) {
      cached = cache.reuse_from_cache_large(size);
      wide_hit = cached != nullptr;
    }
    if (cached != nullptr) {
      auto* buf = static_cast<VulkanBuffer*>(cached);
      buf->bind_size =
          storage_bind_size(requested_size, buf->size, bind_limit);
      buf->recycled = true;
      buf->sync_state.on_recycle();
      live_by_handle_[buf->buffer] = buf;
      active_memory_ += buf->size;
      if (buf->device_local) {
        device_local_active_memory_ += buf->size;
      }
      peak_memory_ = std::max(active_memory_ + weight_memory_, peak_memory_);
      if (alloc_stats().enabled) {
        (wide_hit ? alloc_stats().wide_hits : alloc_stats().strict_hits)++;
      }
      lk.unlock();
      return Buffer{buf};
    }
    if (alloc_stats().enabled) {
      alloc_stats().misses++;
      alloc_stats().pool_bytes_at_miss += cache.cache_size();
    }
  }
  // Honor caller-set limits the way the Metal allocator does: an
  // allocation that would push active memory past the effective limit
  // (max(memory limit, wired limit)) first releases the reuse cache.
  // The vkAllocateMemory below stays the final arbiter — the limit
  // triggers cache release; it never fabricates a failure the driver
  // did not report.
  size_t effective_limit = std::max(memory_limit_, wired_limit_);
  if (active_memory_ + size > effective_limit) {
    cache.clear();
  }
  // Working-set ceiling (Metal: `gc_limit_`): keep weights + active +
  // quarantine + cache + this request under the ceiling by releasing the
  // reuse cache before we ask the driver. This is the A20 fix — without
  // it, KV-cache growth across decode steps adds a fresh size class per
  // step and the cache keeps every prior class around, climbing into the
  // Honeykrisp heap until vkAllocateMemory returns OOM. The ceiling is
  // the whole total_memory, lowered to the driver's own ceiling once a
  // refusal has shown where that is (admission_ceiling_); the free-side
  // cap (`cache_limit_`) sits below it. Quarantined buffers and inference
  // weights still hold device memory, so they count like active and
  // cached bytes do; leaving weights out let an 8 GB model climb 8 GB
  // past the kernel's per-client limit before the cache ever trimmed.
  size_t ceiling = effective_gc_limit;
  if (const size_t learned = admission_ceiling_[want_device_local];
      learned != 0 && learned < ceiling) {
    ceiling = learned;
  }
  const size_t held = held_bytes(want_device_local, size);
  if (held > ceiling) {
    // Bound the release by the reuse floor: a fitting block would already
    // have been reused above, so what stays under the floor is reserve
    // the driver cannot reclaim anyway without an OOM - and the OOM
    // retry below does a full clear when the driver actually refuses.
    if (const size_t release = cache_release_target(
            held - ceiling, cache.cache_size(), cache_floor_bytes());
        release > 0) {
      cache.release_cached_buffers(release);
      if (alloc_stats().enabled) {
        alloc_stats().releases++;
        alloc_stats().released_bytes += release;
      }
    }
  }
  // Fail-fast on a discrete card before the driver silently migrates the
  // working set into host memory (see discrete_working_set_blocks): on an
  // eGPU behind USB4/TB the resulting GTT faulting drops the link and the
  // host kernel dies on the dead BAR. Only device-local-route bytes count:
  // host-routed activations never touch VRAM, and the reuse cache is
  // releasable — but quarantined buffers still hold device memory until the
  // completion drain frees them, so they count.
  const size_t live = discrete_live_bytes(
      device_local_weight_memory_,
      device_local_active_memory_,
      device_local_quarantine_bytes_,
      size);
  if (want_device_local &&
      discrete_working_set_blocks(
          dev.physical_type(),
          dev.device_local_heap_bytes(),
          live,
          env_flag("MLX_OMARCHY_DISCRETE_HOST_SPILL"))) {
    throw std::runtime_error(
        "[omarchy] discrete-GPU allocation refused: working set " +
        std::to_string(live) + " B would exceed the " +
        std::to_string(dev.device_local_heap_bytes()) +
        " B device-local heap and the driver would page buffers through "
        "host memory over the external link. Set "
        "MLX_OMARCHY_DISCRETE_HOST_SPILL=1 to allow host spill.");
  }
  lk.unlock();

  auto* buf = new VulkanBuffer{};
  buf->size = size;
  buf->bind_size = storage_bind_size(requested_size, size, bind_limit);
  // Any throw before the buffer is published (CreateBuffer, an OOM after
  // the retries, BindBufferMemory, MapMemory) must release the VkBuffer
  // and VkDeviceMemory it already holds; a caller that catches the error
  // and retries would otherwise leak a whole allocation per attempt.
  struct ReleaseUnpublished {
    VulkanAllocator* self;
    std::unique_lock<std::mutex>& lk;
    VulkanBuffer* buf;
    ~ReleaseUnpublished() {
      if (buf != nullptr) {
        lk.lock();
        self->destroy_buffer(buf);
      }
    }
  } unpublished{this, lk, buf};

  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = size;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VKX_CHECK(dt.CreateBuffer(dev.handle(), &bci, nullptr, &buf->buffer));

  VkMemoryRequirements reqs{};
  dt.GetBufferMemoryRequirements(dev.handle(), buf->buffer, &reqs);

  uint32_t type_index = UINT32_MAX;
  if (want_device_local) {
    type_index = vram_activation_memory_type(
        true, dev.physical_type(), dev.memory_properties(), reqs.memoryTypeBits);
    if (type_index != UINT32_MAX) {
      buf->device_local = true;
      buf->coherent = true;
    }
  }
  if (!buf->device_local) {
    // Prefer host-visible coherent memory (unified memory on Apple GPUs). Fall
    // back to plain host-visible memory with explicit cache maintenance; fail
    // closed when even that is unavailable.
    type_index = find_memory_type(
        reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type_index != UINT32_MAX) {
      buf->coherent = true;
    } else {
      type_index = find_memory_type(
          reqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
      buf->coherent = false;
    }
    if (type_index == UINT32_MAX) {
      throw std::runtime_error(
          "[omarchy] no host-visible memory type available;"
          " the backend cannot stage CPU data without one.");
    }
  }

  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = reqs.size;
  mai.memoryTypeIndex = type_index;
  VkResult alloc_result = VK_SUCCESS;
  if (consume_test_oom()) {
    alloc_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  } else {
    alloc_result =
        dt.AllocateMemory(dev.handle(), &mai, nullptr, &buf->memory);
  }
  // The driver refused at what we hold right now: remember that as the
  // route's ceiling so later mallocs trim the cache before asking,
  // instead of repeating the wait-drop-retry path below on every step.
  // Noted before the host fallback, which would otherwise hide a
  // device-local refusal behind its own success.
  if (alloc_result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
      alloc_result == VK_ERROR_OUT_OF_HOST_MEMORY) {
    std::unique_lock rl(mutex_);
    admission_ceiling_[want_device_local] =
        held_bytes(want_device_local, 0);
  }
  if ((alloc_result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
       alloc_result == VK_ERROR_OUT_OF_HOST_MEMORY) &&
      buf->device_local) {
    // UMA overflow policy: heap[0] (DEVICE_LOCAL) exhausted while the
    // sysmem heap has room — re-select a non-device-local host-visible
    // type (staging_memory_type never picks a DEVICE_LOCAL heap, so this
    // cannot land back on the exhausted heap[0]) and actually allocate
    // again with the fallback type. (35B oQ4e-mtp on G13C hit exactly
    // this: heap[0] 21 GiB budget vs a ~20 GB weight load.)
    const uint32_t host_type = staging_memory_type(
        dev.memory_properties(), reqs.memoryTypeBits);
    if (host_type != UINT32_MAX) {
      type_index = host_type;
      buf->device_local = false;
      buf->coherent =
          (dev.memory_properties().memoryTypes[host_type].propertyFlags &
           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
      mai.memoryTypeIndex = host_type;
      alloc_result = VK_SUCCESS;
      alloc_result = dt.AllocateMemory(dev.handle(), &mai, nullptr, &buf->memory);
    }
  }
  if (alloc_result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
      alloc_result == VK_ERROR_OUT_OF_HOST_MEMORY) {
    if (const uint64_t submitted = dev.completions().last_reserved();
        submitted != 0) {
      dev.completions().wait(submitted);
      if (dev.completions().wait_settled(
              submitted,
              std::chrono::nanoseconds(submit_hang_no_progress_ns()))) {
        release_quarantine(submitted);
      }
    }
    {
      std::unique_lock rl(mutex_);
      buffer_cache_.clear();
      device_local_cache_.clear();
    }
    for (int attempt = 0; attempt < kOomRetryAttempts; ++attempt) {
      alloc_result = consume_test_oom()
          ? VK_ERROR_OUT_OF_DEVICE_MEMORY
          : dt.AllocateMemory(
                dev.handle(), &mai, nullptr, &buf->memory);
      if (alloc_result != VK_ERROR_OUT_OF_DEVICE_MEMORY &&
          alloc_result != VK_ERROR_OUT_OF_HOST_MEMORY) {
        break;
      }
      std::this_thread::sleep_for(kOomRetrySettle);
    }
  }
  if (alloc_result != VK_SUCCESS) {
    // A failed vkAllocateMemory leaves the output handle undefined.
    buf->memory = VK_NULL_HANDLE;
    lk.lock();
    const std::string held = "active=" + std::to_string(active_memory_) +
        " quarantined=" + std::to_string(quarantine_bytes_);
    lk.unlock();
    throw std::runtime_error(
        "[omarchy] vkAllocateMemory failed: " +
        std::string(vk::result_string(alloc_result)) + " (request=" +
        std::to_string(size) + " bytes; " + held +
        " bytes; cache released)");
  }
  VKX_CHECK(
      dt.BindBufferMemory(dev.handle(), buf->buffer, buf->memory, 0));
  if (!buf->device_local) {
    VKX_CHECK(dt.MapMemory(
        dev.handle(), buf->memory, 0, VK_WHOLE_SIZE, 0, &buf->data));
  }

  unpublished.buf = nullptr;
  lk.lock();
  live_by_handle_[buf->buffer] = buf;
  active_memory_ += buf->size;
  if (buf->device_local) {
    device_local_active_memory_ += buf->size;
  }
  peak_memory_ = std::max(active_memory_ + weight_memory_, peak_memory_);
  if (alloc_stats().enabled) {
    alloc_stats().driver_allocs++;
  }
  // The driver admitted this much, so a learned ceiling below it was a
  // transient refusal or the cap moved: follow the driver up. Without
  // this one early refusal would trim the cache on every later malloc.
  if (size_t& learned = admission_ceiling_[want_device_local];
      learned != 0) {
    learned = std::max(learned, held_bytes(want_device_local, 0));
  }
  if (!buf->device_local && !buf->coherent) {
    noncoherent_.push_back(buf);
  }
  lk.unlock();
  return Buffer{buf};
}

Buffer VulkanAllocator::malloc_weight(size_t size) {
  auto buf = std::make_unique<VulkanBuffer>();
  // Snapshot the live total before building the buffer: reading it inside
  // make_weight_buffer would race concurrent weight frees. The scoped
  // guard releases the mutex before the Vulkan calls, and the relock
  // below is exception-safe if make_weight_buffer throws.
  size_t live_weight_bytes = 0;
  {
    std::lock_guard<std::mutex> guard(mutex_);
    // Hybrid offload charges the card weights plus the KV reserve, so the
    // fill stops short of the heap and the KV cache keeps its room. Every
    // weight outside hybrid offload is device-local, where the total and
    // the device-local share are the same number.
    live_weight_bytes = omarchy::hybrid_offload_enabled()
        ? omarchy::hybrid_weight_budget_bytes(
              device_local_weight_memory_, omarchy::hybrid_kv_reserve_bytes())
        : weight_memory_;
  }
  *buf = make_weight_buffer(
      device(), (size + 3) & ~size_t{3}, false, live_weight_bytes);
  std::unique_lock lk(mutex_);
  try {
    live_by_handle_.emplace(buf->buffer, buf.get());
  } catch (...) {
    destroy_buffer(buf.release());
    throw;
  }
  weight_memory_ += buf->size;
  if (buf->device_local) {
    device_local_weight_memory_ += buf->size;
  }
  peak_memory_ = std::max(active_memory_ + weight_memory_, peak_memory_);
  return Buffer{buf.release()};
}

void VulkanAllocator::destroy_buffer(VulkanBuffer* buf) {
  // Cache clear/release funnels through here while callers already hold
  // mutex_, so the non-coherent registry drops the buffer before its
  // memory dies; later flush/invalidate must never see it.
  std::erase(noncoherent_, buf);
  auto& dt = vk::device_table();
  live_by_handle_.erase(buf->buffer);
  if (buf->host_shadow) {
    std::free(buf->host_shadow);
    buf->host_shadow = nullptr;
  }
  if (buf->data) {
    dt.UnmapMemory(device().handle(), buf->memory);
  }
  if (buf->buffer != VK_NULL_HANDLE) {
    dt.DestroyBuffer(device().handle(), buf->buffer, nullptr);
  }
  if (buf->memory != VK_NULL_HANDLE) {
    dt.FreeMemory(device().handle(), buf->memory, nullptr);
  }
  delete buf;
}

void VulkanAllocator::free(Buffer buffer) {
  auto* buf = static_cast<VulkanBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  size_t sz = buf->size;
  std::unique_lock lk(mutex_);
  (buf->inference_weight ? weight_memory_ : active_memory_) -= sz;
  if (buf->inference_weight && buf->device_local) {
    device_local_weight_memory_ -= sz;
  }
  if (!buf->inference_weight && buf->device_local) {
    device_local_active_memory_ -= sz;
  }
  // A buffer stamped with a completion value has recorded GPU work that
  // may still touch it (kPendingCompletion = an open batch). Freeing the
  // array drops the accounting here — upstream Metal semantics — but the
  // raw buffer skips the reuse cache and waits in the quarantine until
  // release_quarantine proves the driver finished its submission. A
  // buffer whose generation drained at least one generation ago (a later
  // generation is observable) needs no wait; without this an idle
  // process parks every freed buffer until the next submission.
  if (buf->transfer_in_flight || buf->completion != 0) {
    if (buf->transfer_in_flight ||
        buf->completion == kPendingCompletion || !runtime_alive() ||
        buf->completion >= device().completions().drained_value()) {
      if (buf->completion == kPendingCompletion) {
        pending_quarantine_bytes_ += sz;
      }
      if (!buf->inference_weight) {
        quarantine_bytes_ += sz;
        if (buf->device_local) {
          device_local_quarantine_bytes_ += sz;
        }
      }
      quarantine_.push_back(buf);
      return;
    }
    buf->completion = 0;
  }
  auto& cache = buf->device_local ? device_local_cache_ : buffer_cache_;
  const size_t limit =
      buf->device_local ? device_local_cache_limit_ : cache_limit_;
  if (!buf->inference_weight && sz > 0 && !tape_no_reuse() &&
      !buffer_cache_disabled() && cache.cache_size() + sz <= limit) {
    if (buf->host_shadow) {
      std::free(buf->host_shadow);
      buf->host_shadow = nullptr;
    }
    buf->sync_state.on_recycle();
    // Buffers stay mapped for their whole lifetime (malloc maps at
    // creation and only destroy_buffer unmaps), so the poison is a
    // plain host memset. Non-coherent buffers are flushed at the next
    // submit like any other host write.
    if (poison_freed() && buf->data != nullptr) {
      poison_freed_buffer(buf->data, sz);
    }
    cache.recycle_to_cache(buf);
    return;
  }
  // The cache is full, so release this block instead of retaining it.
  destroy_buffer(buf);
}

void VulkanAllocator::release_quarantine(uint64_t cleanup_done_through) {
  // Callable from any thread: the allocator mutex serializes passes, and
  // each entry's own stamps decide recyclability. A block recycles only
  // when its completion generation is at or below |cleanup_done_through|.
  // Callers pass a generation whose cleanup is proven. The drain pass passes
  // one behind the newest drained generation. The dispatcher's idle tick
  // passes the newest drained generation once the drain has been quiet for
  // a poll interval, and one behind it otherwise. The OOM retry passes the
  // requested generation after a later generation drained or the queue
  // went idle (the design's one-generation rule: observing generation N
  // does not prove the driver's submit-final cleanup for N has run).
  std::unique_lock lk(mutex_);
  if (quarantine_.empty()) {
    return;
  }
  std::vector<VulkanBuffer*> still_quarantined;
  for (auto* buf : quarantine_) {
    if (buf->transfer_in_flight ||
        buf->completion > cleanup_done_through ||
        buf->completion == kPendingCompletion) {
      still_quarantined.push_back(buf);
      continue;
    }
    buf->completion = 0;
    size_t sz = buf->size;
    if (!buf->inference_weight) {
      quarantine_bytes_ -= sz;
      if (buf->device_local) {
        device_local_quarantine_bytes_ -= sz;
      }
    }
    auto& cache = buf->device_local ? device_local_cache_ : buffer_cache_;
    const size_t limit =
        buf->device_local ? device_local_cache_limit_ : cache_limit_;
    if (!buf->inference_weight && sz > 0 && !tape_no_reuse() &&
        !buffer_cache_disabled() && cache.cache_size() + sz <= limit) {
      if (buf->host_shadow) {
        std::free(buf->host_shadow);
        buf->host_shadow = nullptr;
      }
      buf->sync_state.on_recycle();
      if (poison_freed() && buf->data != nullptr) {
        poison_freed_buffer(buf->data, sz);
      }
      cache.recycle_to_cache(buf);
    } else {
      // The cache is full, so release this block instead of retaining it.
      destroy_buffer(buf);
    }
  }
  quarantine_ = std::move(still_quarantined);
}

bool VulkanAllocator::has_quarantined() const {
  std::unique_lock lk(mutex_);
  return !quarantine_.empty();
}

void VulkanAllocator::stamp_batch(
    const std::unordered_set<VulkanBuffer*>& bufs,
    uint64_t completion) {
  std::unique_lock lk(mutex_);
  for (auto* buf : bufs) {
    if (buf) {
      buf->completion = completion;
    }
  }
  // Recount instead of subtracting per buffer: a buffer can sit in
  // several open batches (one per stream), and only a scan knows which
  // quarantined buffers still carry the pending stamp.
  size_t pending = 0;
  for (auto* buf : quarantine_) {
    if (buf->completion == kPendingCompletion) {
      pending += buf->size;
    }
  }
  pending_quarantine_bytes_ = pending;
}


VulkanBuffer* VulkanAllocator::note_buffer_handle(VkBuffer handle) {
  std::unique_lock lk(mutex_);
  auto it = live_by_handle_.find(handle);
  if (it == live_by_handle_.end()) {
    return nullptr;
  }
  VulkanBuffer* buf = it->second;
  buf->completion = kPendingCompletion;
  return buf;
}

VulkanBuffer* VulkanAllocator::lookup_buffer_handle(VkBuffer handle) {
  std::unique_lock lk(mutex_);
  auto it = live_by_handle_.find(handle);
  return it == live_by_handle_.end() ? nullptr : it->second;
}

uint64_t VulkanAllocator::buffer_completion(const VulkanBuffer* buf) const {
  std::unique_lock lk(mutex_);
  return buf ? buf->completion : 0;
}

void VulkanAllocator::mark_transfer_in_flight(
    VkBuffer handle,
    bool in_flight) {
  if (handle == VK_NULL_HANDLE) {
    return;
  }
  std::unique_lock lk(mutex_);
  auto it = live_by_handle_.find(handle);
  if (it != live_by_handle_.end() && it->second != nullptr) {
    it->second->transfer_in_flight = in_flight;
    return;
  }
  for (auto* buf : quarantine_) {
    if (buf && buf->buffer == handle) {
      buf->transfer_in_flight = in_flight;
      return;
    }
  }
}

size_t VulkanAllocator::size(Buffer buffer) const {
  auto* buf = static_cast<VulkanBuffer*>(buffer.ptr());
  return buf ? buf->size : 0;
}

MemoryPoolStats VulkanAllocator::memory_pool_stats() const {
  std::unique_lock lk(mutex_);
  const auto& stats = alloc_stats();
  return MemoryPoolStats{
      stats.enabled,
      stats.strict_hits,
      stats.wide_hits,
      stats.misses,
      stats.driver_allocs,
      stats.releases,
      stats.released_bytes,
      stats.pool_bytes_at_miss};
}

void VulkanAllocator::reset_memory_pool_stats() {
  std::unique_lock lk(mutex_);
  auto& stats = alloc_stats();
  stats.strict_hits = 0;
  stats.wide_hits = 0;
  stats.misses = 0;
  stats.driver_allocs = 0;
  stats.releases = 0;
  stats.released_bytes = 0;
  stats.pool_bytes_at_miss = 0;
}

bool VulkanAllocator::set_memory_pool_tracking(bool enabled) {
  std::unique_lock lk(mutex_);
  auto& stats = alloc_stats();
  const bool previous = stats.enabled;
  stats.enabled = enabled;
  return previous;
}

size_t VulkanAllocator::set_cache_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(cache_limit_, limit);
  device_local_cache_limit_ = cache_limit_;
  if (buffer_cache_.cache_size() > cache_limit_) {
    buffer_cache_.release_cached_buffers(
        buffer_cache_.cache_size() - cache_limit_);
  }
  if (device_local_cache_.cache_size() > device_local_cache_limit_) {
    device_local_cache_.release_cached_buffers(
        device_local_cache_.cache_size() - device_local_cache_limit_);
  }
  return limit;
}

void VulkanAllocator::clear_cache() {
  std::unique_lock lk(mutex_);
  buffer_cache_.clear();
  device_local_cache_.clear();
}

void VulkanAllocator::flush_noncoherent(VkDevice device) {
  std::vector<VkMappedMemoryRange> ranges;
  {
    std::lock_guard lk(mutex_);
    ranges.reserve(noncoherent_.size());
    for (auto* buf : noncoherent_) {
      if (!buf || !buf->memory) {
        continue;
      }
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = buf->memory;
      range.offset = 0;
      range.size = VK_WHOLE_SIZE;
      ranges.push_back(range);
    }
  }
  if (!ranges.empty()) {
    VKX_CHECK(
        vk::device_table().FlushMappedMemoryRanges(
            device, static_cast<uint32_t>(ranges.size()), ranges.data()));
  }
}

void VulkanAllocator::invalidate_noncoherent(VkDevice device) {
  std::vector<VkMappedMemoryRange> ranges;
  {
    std::lock_guard lk(mutex_);
    ranges.reserve(noncoherent_.size());
    for (auto* buf : noncoherent_) {
      if (!buf || !buf->memory) {
        continue;
      }
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = buf->memory;
      range.offset = 0;
      range.size = VK_WHOLE_SIZE;
      ranges.push_back(range);
    }
  }
  if (!ranges.empty()) {
    VKX_CHECK(
        vk::device_table().InvalidateMappedMemoryRanges(
            device, static_cast<uint32_t>(ranges.size()), ranges.data()));
  }
}

void VulkanAllocator::invalidate_noncoherent(
    VkDevice device,
    const std::unordered_set<VkBuffer>& written) {
  std::vector<VkMappedMemoryRange> ranges;
  std::unordered_set<VkDeviceMemory> seen;
  {
    std::lock_guard lk(mutex_);
    ranges.reserve(written.size());
    for (VkBuffer handle : written) {
      auto it = live_by_handle_.find(handle);
      if (it == live_by_handle_.end()) {
        continue;
      }
      VulkanBuffer* buf = it->second;
      if (!buf || !buf->memory || buf->device_local || buf->coherent ||
          !seen.insert(buf->memory).second) {
        continue;
      }
      VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      range.memory = buf->memory;
      range.offset = 0;
      range.size = VK_WHOLE_SIZE;
      ranges.push_back(range);
    }
  }
  if (!ranges.empty()) {
    VKX_CHECK(
        vk::device_table().InvalidateMappedMemoryRanges(
            device, static_cast<uint32_t>(ranges.size()), ranges.data()));
  }
}

VulkanAllocator& allocator() {
  // Deliberately never destroyed. The completion dispatcher drains
  // whenever a submission retires - including during static destruction,
  // when a watchdog-thrown submit finishes after the teardown has begun
  // - and the drained temporaries free arrays through this object's
  // virtuals. Destroying it under such a late drain aborts with "pure
  // virtual method called" (observed on the qmm teardown crash). The
  // device-side resources behind cached buffers are children of the
  // VkDevice and die with vkDestroyDevice; only the small host structs
  // leak, matching the scheduler-leak and teardown-temporaries-leak
  // precedents.
  static auto* allocator_ = new VulkanAllocator();
  return *allocator_;
}

} // namespace omarchy

namespace allocator {

Allocator& allocator() {
  return omarchy::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto* buffer = static_cast<omarchy::VulkanBuffer*>(ptr_);
  if (buffer->device_local) {
    if (buffer->sync_state.device_dirty) {
      uint64_t comp = omarchy::allocator().buffer_completion(buffer);
      if (comp == omarchy::kPendingCompletion) {
        omarchy::synchronize_pending_encoders();
        comp = omarchy::allocator().buffer_completion(buffer);
      }
      if (comp != 0 && comp != omarchy::kPendingCompletion &&
          omarchy::runtime_alive()) {
        omarchy::device().completions().wait(comp);
      }
      if (buffer->host_shadow == nullptr) {
        buffer->host_shadow = std::calloc(1, buffer->size);
        if (buffer->host_shadow == nullptr) {
          throw std::bad_alloc();
        }
      }
      omarchy::device().download_device_to_host(
          buffer->buffer, buffer->host_shadow, buffer->size);
    } else if (buffer->host_shadow == nullptr) {
      buffer->host_shadow = std::calloc(1, buffer->size);
      if (buffer->host_shadow == nullptr) {
        throw std::bad_alloc();
      }
    }
    (void)buffer->sync_state.on_host_raw_ptr();
    return buffer->host_shadow;
  }
  if (buffer->inference_weight) {
    // Unreachable today: every inference-weight buffer is device_local and
    // took the shadow path above. Kept as a guard against future placement
    // changes silently handing out unmapped storage.
    throw std::runtime_error("[omarchy] device-local inference weights are not host-accessible");
  }
  return buffer->data;
}

bool can_reuse_alien_buffer(void*) {
  return true;
}

bool over_memory_limit() {
  return omarchy::allocator().get_active_memory() >
      omarchy::allocator().get_memory_limit();
}

void move_to_device_memory(Buffer, StreamOrDevice) {
  // Omarchy buffers are host-visible coherent storage; host writes are
  // tracked through Buffer::raw_ptr()'s sync_state and flushed by the
  // next dispatch's barrier, so nothing moves here.
}

} // namespace allocator

size_t get_active_memory() {
  return omarchy::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return omarchy::allocator().get_peak_memory();
}
void reset_peak_memory() {
  omarchy::allocator().reset_peak_memory();
}
MemoryPoolStats get_memory_pool_stats() {
  return omarchy::allocator().memory_pool_stats();
}
void reset_memory_pool_stats() {
  omarchy::allocator().reset_memory_pool_stats();
}
bool set_memory_pool_tracking(bool enabled) {
  return omarchy::allocator().set_memory_pool_tracking(enabled);
}
size_t set_memory_limit(size_t limit) {
  return omarchy::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return omarchy::allocator().get_memory_limit();
}
size_t get_cache_memory() {
  return omarchy::allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return omarchy::allocator().set_cache_limit(limit);
}
void clear_cache() {
  omarchy::allocator().clear_cache();
}

// Omarchy is unified memory: there is no GPU-private RAM to wire and
// mlock(2) would only pin CPU pages the Vulkan allocator does not need
// pinned. The wired limit is therefore a second allocator ceiling: while
// it exceeds the memory limit (oMLX dflash acquire/restore raises it to
// max_recommended_working_set_size during a load phase), the effective
// limit becomes max(memory_limit, wired_limit) in malloc. The value is
// remembered in the allocator and restore round-trips the previous
// setting, so an "unset" state stays distinguishable from "set to 0".
// vkAllocateMemory remains the final arbiter of what actually fits.
size_t set_wired_limit(size_t limit) {
  return omarchy::allocator().set_wired_limit(limit);
}

} // namespace mlx::core
