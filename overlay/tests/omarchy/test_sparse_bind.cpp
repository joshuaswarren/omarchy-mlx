// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/vulkan.h"

#include <bit>
#include <cstdint>
#include <type_traits>
#include <vector>

using namespace mlx::core::omarchy;

namespace {

// Lavapipe lacks sparseBinding. Capture the real bind and copy dispatches.
// Below the Vulkan entry points a sparse image is dense and backed by memory
// the capture owns, so copies stay valid after the page's memory is freed.
vk::DeviceTable real;
VkImageCreateFlags flags;
VkImageLayout copy_layout;
int dense_binds, sparse_binds, sparse_unbinds;
int destroy_image_calls, free_memory_calls;
int allocate_memory_calls;
int null_destroy_image_calls, null_free_memory_calls;
VkImage last_destroyed_image;
VkDeviceMemory last_freed_memory;
VkDeviceMemory last_bound_memory;
int unbinds_at_free;
std::vector<VkDeviceMemory> shadow_memory;

template <typename Handle>
Handle fake_handle(uintptr_t value) {
  if constexpr (std::is_pointer_v<Handle>) {
    return reinterpret_cast<Handle>(value);
  } else {
    return static_cast<Handle>(value);
  }
}

struct Capture {
  Device& dev;
  VkQueue original_queue = dev.transfer_state_.sparse_queue;

  explicit Capture(Device& d) : dev(d) {
    auto& dt = vk::device_table();
    real = dt;
    dt.CreateImage = [](VkDevice d, const VkImageCreateInfo* info,
                         const VkAllocationCallbacks* alloc, VkImage* image) {
      flags = info->flags;
      auto dense = *info;
      dense.flags &= ~VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
      const VkResult result = real.CreateImage(d, &dense, alloc, image);
      if (result == VK_SUCCESS && flags) {
        VkMemoryRequirements reqs{};
        real.GetImageMemoryRequirements(d, *image, &reqs);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = std::countr_zero(reqs.memoryTypeBits);
        VkDeviceMemory shadow;
        VKX_CHECK(real.AllocateMemory(d, &mai, nullptr, &shadow));
        shadow_memory.push_back(shadow);
        VKX_CHECK(real.BindImageMemory(d, *image, shadow, 0));
      }
      return result;
    };
    dt.FreeMemory = [](VkDevice d, VkDeviceMemory memory,
                       const VkAllocationCallbacks* alloc) {
      ++free_memory_calls;
      last_freed_memory = memory;
      unbinds_at_free = sparse_unbinds;
      real.FreeMemory(d, memory, alloc);
    };
    dense_binds = sparse_binds = sparse_unbinds = free_memory_calls = 0;
    dt.BindImageMemory = [](VkDevice d, VkImage image, VkDeviceMemory mem,
                            VkDeviceSize offset) {
      ++dense_binds;
      return real.BindImageMemory(d, image, mem, offset);
    };
    dt.QueueBindSparse = [](VkQueue q, uint32_t n, const VkBindSparseInfo* info,
                            VkFence fence) {
      REQUIRE(n == 1);
      REQUIRE(info->imageOpaqueBindCount == 1);
      const auto& image = info->pImageOpaqueBinds[0];
      REQUIRE(image.bindCount == 1);
      const auto& range = image.pBinds[0];
      VkMemoryRequirements reqs{};
      real.GetImageMemoryRequirements(device().handle(), image.image, &reqs);
      CHECK(range.resourceOffset == 0);
      CHECK(range.size == reqs.size);
      CHECK(range.memoryOffset == 0);
      CHECK(range.flags == 0);
      ++(range.memory == VK_NULL_HANDLE ? sparse_unbinds : sparse_binds);
      last_bound_memory = range.memory;
      return real.QueueSubmit(q, 0, nullptr, fence);
    };
    dt.CmdCopyBufferToImage = [](VkCommandBuffer cmd, VkBuffer src, VkImage dst,
                                 VkImageLayout layout, uint32_t n,
                                 const VkBufferImageCopy* regions) {
      copy_layout = layout;
      real.CmdCopyBufferToImage(cmd, src, dst, layout, n, regions);
    };
  }

  ~Capture() {
    auto& dt = vk::device_table();
    dt.CreateImage = real.CreateImage;
    dt.BindImageMemory = real.BindImageMemory;
    dt.QueueBindSparse = real.QueueBindSparse;
    dt.CmdCopyBufferToImage = real.CmdCopyBufferToImage;
    dt.FreeMemory = real.FreeMemory;
    for (auto memory : shadow_memory) {
      real.FreeMemory(dev.handle(), memory, nullptr);
    }
    shadow_memory.clear();
    dev.transfer_state_.sparse_queue = original_queue;
  }
};

} // namespace

TEST_CASE("sparse binding needs the physical feature and a supporting queue") {
  VkQueueFamilyProperties queues[3]{};
  VkPhysicalDeviceFeatures features{};
  features.sparseBinding = VK_TRUE;
  CHECK(sparse_queue_family(features, queues, 1) == VK_QUEUE_FAMILY_IGNORED);
  queues[0].queueFlags = VK_QUEUE_SPARSE_BINDING_BIT;
  CHECK(sparse_queue_family(features, queues, 1) == VK_QUEUE_FAMILY_IGNORED);
  queues[0].queueCount = queues[1].queueCount = queues[2].queueCount = 1;
  queues[2].queueFlags = VK_QUEUE_SPARSE_BINDING_BIT;
  CHECK(sparse_queue_family(features, queues, 1) == 0);
  queues[1].queueFlags = VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_COMPUTE_BIT;
  CHECK(sparse_queue_family(features, queues, 1) == 1);
  features.sparseBinding = VK_FALSE;
  CHECK(sparse_queue_family(features, queues, 1) == VK_QUEUE_FAMILY_IGNORED);
}

TEST_CASE("texture page destruction skips null Vulkan handles") {
  auto& dt = vk::device_table();
  const auto real_destroy_image = dt.DestroyImage;
  const auto real_free_memory = dt.FreeMemory;
  destroy_image_calls = free_memory_calls = 0;
  last_destroyed_image = VK_NULL_HANDLE;
  last_freed_memory = VK_NULL_HANDLE;
  dt.DestroyImage = [](VkDevice, VkImage image,
                       const VkAllocationCallbacks*) {
    ++destroy_image_calls;
    last_destroyed_image = image;
  };
  dt.FreeMemory = [](VkDevice, VkDeviceMemory memory,
                     const VkAllocationCallbacks*) {
    ++free_memory_calls;
    last_freed_memory = memory;
  };

  {
    TexturePage image_only(fake_handle<VkDevice>(0x101), {1, 1}, false);
    image_only.image = fake_handle<VkImage>(0x202);
  }
  {
    TexturePage memory_only(fake_handle<VkDevice>(0x101), {1, 1}, false);
    memory_only.memory = fake_handle<VkDeviceMemory>(0x303);
  }
  {
    TexturePage empty(fake_handle<VkDevice>(0x101), {1, 1}, false);
  }

  dt.DestroyImage = real_destroy_image;
  dt.FreeMemory = real_free_memory;
  CHECK(destroy_image_calls == 1);
  CHECK(last_destroyed_image == fake_handle<VkImage>(0x202));
  CHECK(free_memory_calls == 1);
  CHECK(last_freed_memory == fake_handle<VkDeviceMemory>(0x303));
}

TEST_CASE("texture upload allocation failure destroys only live handles") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();

  auto& dt = vk::device_table();
  const auto real_allocate_memory = dt.AllocateMemory;
  const auto real_destroy_image = dt.DestroyImage;
  const auto real_free_memory = dt.FreeMemory;
  allocate_memory_calls = 0;
  destroy_image_calls = free_memory_calls = 0;
  null_destroy_image_calls = null_free_memory_calls = 0;
  dt.AllocateMemory = [](VkDevice, const VkMemoryAllocateInfo*,
                         const VkAllocationCallbacks*, VkDeviceMemory*) {
    ++allocate_memory_calls;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
  };
  dt.DestroyImage = [](VkDevice device, VkImage image,
                       const VkAllocationCallbacks* callbacks) {
    ++destroy_image_calls;
    if (image == VK_NULL_HANDLE) {
      ++null_destroy_image_calls;
      return;
    }
    real.DestroyImage(device, image, callbacks);
  };
  dt.FreeMemory = [](VkDevice device, VkDeviceMemory memory,
                     const VkAllocationCallbacks* callbacks) {
    ++free_memory_calls;
    if (memory == VK_NULL_HANDLE) {
      ++null_free_memory_calls;
      return;
    }
    real.FreeMemory(device, memory, callbacks);
  };

  const uint8_t pixel[] = {42};
  CHECK_THROWS_AS(
      encoder.dispatch_texture_upload({1, 1}, pixel, true),
      std::runtime_error);
  dt.AllocateMemory = real_allocate_memory;
  dt.DestroyImage = real_destroy_image;
  dt.FreeMemory = real_free_memory;

  CHECK(allocate_memory_calls == 1);
  CHECK(destroy_image_calls == 1);
  CHECK(null_destroy_image_calls == 0);
  CHECK(free_memory_calls == 0);
  CHECK(null_free_memory_calls == 0);
}

TEST_CASE("texture upload dispatch binds sparse pages only on request and support") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  const uint8_t pixels[] = {1, 2, 3, 4};
  for (bool supported : {false, true}) {
    dev.transfer_state_.sparse_queue = supported ? dev.queue() : VK_NULL_HANDLE;
    for (bool requested : {false, true}) {
      CAPTURE(supported);
      CAPTURE(requested);
      sparse_binds = dense_binds = 0;
      flags = 0;
      copy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
      auto page = encoder.dispatch_texture_upload({2, 2}, pixels, requested);
      const bool sparse = supported && requested;
      CHECK(flags == (sparse ? VK_IMAGE_CREATE_SPARSE_BINDING_BIT : 0));
      CHECK(sparse_binds == (sparse ? 1 : 0));
      CHECK(dense_binds == (sparse ? 0 : 1));
      CHECK(page->imageLayout == (sparse ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                         : VK_IMAGE_LAYOUT_GENERAL));
      CHECK(copy_layout == page->imageLayout);
      CHECK(page->residency == PageResidency::Resident);
      CHECK(page->memory != VK_NULL_HANDLE);
      if (sparse) {
        CHECK(last_bound_memory == page->memory);
      }
    }
  }
  CHECK_THROWS_AS(
      encoder.dispatch_texture_upload({2, 3}, pixels, true), std::invalid_argument);
  const uint8_t odd[] = {1, 2, 3};
  CHECK(encoder.dispatch_texture_upload({3, 1}, odd, true)->extent.width == 3);

  copy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  vk::device_table().QueueBindSparse =
      [](VkQueue, uint32_t, const VkBindSparseInfo*, VkFence) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      };
  CHECK_THROWS_AS(
      encoder.dispatch_texture_upload({2, 2}, pixels, true), std::runtime_error);
  CHECK(copy_layout == VK_IMAGE_LAYOUT_UNDEFINED);
  CHECK(dev.transfer_state_.pending_texture == nullptr);
  CHECK(!dev.transfer_state_.in_flight);
}

TEST_CASE("a timed-out sparse bind retains the page until the fence retires") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();
  const uint8_t pixel[] = {42};
  copy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
  CHECK_THROWS_AS(
      encoder.dispatch_texture_upload({1, 1}, pixel, true), std::runtime_error);
  unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
  CHECK(copy_layout == VK_IMAGE_LAYOUT_UNDEFINED);
  REQUIRE(dev.transfer_state_.pending_texture != nullptr);
  REQUIRE(real.WaitForFences(dev.handle(), 1, &dev.transfer_fence_, VK_TRUE,
                             1000000000) == VK_SUCCESS);
  encoder.dispatch_texture_upload({1, 1}, pixel, false);
  CHECK(dev.transfer_state_.pending_texture == nullptr);
}

namespace {

VkResult fail_sparse_bind(
    VkQueue, uint32_t, const VkBindSparseInfo*, VkFence) {
  return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

void retire_transfer(Device& dev) {
  REQUIRE(real.WaitForFences(dev.handle(), 1, &dev.transfer_fence_, VK_TRUE,
                             1000000000) == VK_SUCCESS);
}

} // namespace

TEST_CASE("unmap unbinds a resident page before freeing and map restores it") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();
  const uint8_t pixels[] = {1, 2, 3, 4};
  auto page = encoder.dispatch_texture_upload({2, 2}, pixels, true);
  const VkImage image = page->image;
  const VkDeviceMemory memory = page->memory;
  CHECK_THROWS_AS(encoder.map_texture_page(page, pixels), std::invalid_argument);

  encoder.unmap_texture_page(page);
  CHECK(page->residency == PageResidency::Unbound);
  CHECK(page->memory == VK_NULL_HANDLE);
  CHECK(page->image == image);
  CHECK(sparse_unbinds == 1);
  CHECK(free_memory_calls == 1);
  CHECK(last_freed_memory == memory);
  CHECK(unbinds_at_free == 1);
  CHECK_THROWS_AS(encoder.unmap_texture_page(page), std::invalid_argument);
  CHECK(sparse_unbinds == 1);

  const uint8_t small[] = {1};
  CHECK_THROWS_AS(encoder.map_texture_page(page, small), std::invalid_argument);
  CHECK(page->residency == PageResidency::Unbound);

  copy_layout = VK_IMAGE_LAYOUT_UNDEFINED;
  encoder.map_texture_page(page, pixels);
  CHECK(page->residency == PageResidency::Resident);
  CHECK(page->image == image);
  CHECK(page->memory != VK_NULL_HANDLE);
  CHECK(last_bound_memory == page->memory);
  CHECK(sparse_binds == 2);
  CHECK(copy_layout == page->imageLayout);
}

TEST_CASE("map and unmap reject pages without sparse backing") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  const uint8_t pixel[] = {42};
  auto dense = encoder.dispatch_texture_upload({1, 1}, pixel, false);
  CHECK_THROWS_AS(encoder.unmap_texture_page(dense), std::invalid_argument);
  CHECK_THROWS_AS(encoder.map_texture_page(dense, pixel), std::invalid_argument);
  CHECK_THROWS_AS(encoder.unmap_texture_page(nullptr), std::invalid_argument);
  CHECK(dense->residency == PageResidency::Resident);
  CHECK(sparse_unbinds == 0);
  CHECK(free_memory_calls == 0);
}

TEST_CASE("a timed-out unmap keeps the memory until the fence retires") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();
  const uint8_t pixel[] = {42};
  auto page = encoder.dispatch_texture_upload({1, 1}, pixel, true);
  const VkDeviceMemory memory = page->memory;
  setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
  CHECK_THROWS_AS(encoder.unmap_texture_page(page), std::runtime_error);
  unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
  CHECK(page->residency == PageResidency::Pending);
  CHECK(page->memory == memory);
  CHECK(free_memory_calls == 0);
  CHECK(dev.transfer_state_.pending_texture == page);

  retire_transfer(dev);
  encoder.map_texture_page(page, pixel);
  CHECK(free_memory_calls == 1);
  CHECK(last_freed_memory == memory);
  CHECK(sparse_binds == 2);
  CHECK(page->residency == PageResidency::Resident);
  CHECK(dev.transfer_state_.pending_texture == nullptr);
}

TEST_CASE("a timed-out map settles to bound and resumes with the upload") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();
  const uint8_t pixel[] = {42};
  auto page = encoder.dispatch_texture_upload({1, 1}, pixel, true);
  encoder.unmap_texture_page(page);
  setenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT", "1", 1);
  CHECK_THROWS_AS(encoder.map_texture_page(page, pixel), std::runtime_error);
  unsetenv("MLX_OMARCHY_TEST_STAGING_TIMEOUT");
  CHECK(page->residency == PageResidency::Pending);

  retire_transfer(dev);
  encoder.dispatch_texture_upload({1, 1}, pixel, false);
  CHECK(page->residency == PageResidency::Bound);
  CHECK(page->memory != VK_NULL_HANDLE);
  CHECK(sparse_binds == 2);
  encoder.map_texture_page(page, pixel);
  CHECK(page->residency == PageResidency::Resident);
  CHECK(sparse_binds == 2);
}

TEST_CASE("a rejected unbind or rebind restores the prior residency") {
  REQUIRE(device_count() > 0);
  auto& dev = device();
  CommandEncoder encoder(dev);
  Capture capture(dev);
  dev.transfer_state_.sparse_queue = dev.queue();
  auto& dt = vk::device_table();
  const auto capture_bind = dt.QueueBindSparse;
  const uint8_t pixel[] = {42};
  auto page = encoder.dispatch_texture_upload({1, 1}, pixel, true);
  const VkDeviceMemory memory = page->memory;

  dt.QueueBindSparse = fail_sparse_bind;
  CHECK_THROWS_AS(encoder.unmap_texture_page(page), std::runtime_error);
  CHECK(page->residency == PageResidency::Resident);
  CHECK(page->memory == memory);
  CHECK(free_memory_calls == 0);

  dt.QueueBindSparse = capture_bind;
  encoder.unmap_texture_page(page);
  CHECK(free_memory_calls == 1);

  dt.QueueBindSparse = fail_sparse_bind;
  CHECK_THROWS_AS(encoder.map_texture_page(page, pixel), std::runtime_error);
  CHECK(page->residency == PageResidency::Unbound);
  CHECK(page->memory == VK_NULL_HANDLE);
  CHECK(free_memory_calls == 2);
  CHECK(!dev.transfer_state_.in_flight);
}
