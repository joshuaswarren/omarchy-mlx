// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/vulkan.h"

#include <cstdint>
#include <type_traits>

using namespace mlx::core::omarchy;

namespace {

// Lavapipe lacks sparseBinding. Capture the real bind and copy dispatches,
// backing the image densely only below the Vulkan entry points.
vk::DeviceTable real;
VkImageCreateFlags flags;
VkImageLayout copy_layout;
int dense_binds, sparse_binds;
int destroy_image_calls, free_memory_calls;
int allocate_memory_calls;
int null_destroy_image_calls, null_free_memory_calls;
VkImage last_destroyed_image;
VkDeviceMemory last_freed_memory;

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
      return real.CreateImage(d, &dense, alloc, image);
    };
    dt.BindImageMemory = [](VkDevice d, VkImage image, VkDeviceMemory mem,
                            VkDeviceSize offset) {
      ++dense_binds;
      return real.BindImageMemory(d, image, mem, offset);
    };
    dt.QueueBindSparse = [](VkQueue q, uint32_t n, const VkBindSparseInfo* info,
                            VkFence fence) {
      ++sparse_binds;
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
      VKX_CHECK(real.BindImageMemory(
          device().handle(), image.image, range.memory, range.memoryOffset));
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
