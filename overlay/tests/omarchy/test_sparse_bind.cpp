// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/vulkan.h"

using namespace mlx::core::omarchy;

namespace {

// Lavapipe lacks sparseBinding. Capture the real bind and copy dispatches,
// backing the image densely only below the Vulkan entry points.
vk::DeviceTable real;
VkImageCreateFlags flags;
VkImageLayout copy_layout;
int dense_binds, sparse_binds;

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
