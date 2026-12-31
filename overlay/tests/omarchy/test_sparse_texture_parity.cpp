// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Sparse texture parity suite, Vulkan side. Uploads each page through
// CommandEncoder::dispatch_texture_upload with the driver's own
// vkQueueBindSparse, reads the image back and writes the raw texels for
// scripts/ci/sparse_texture_parity.py to compare with the Metal baseline.
// It also writes formats.json, the sparse residency support of every VkFormat
// the device enables (sparse_format_report.h).
//
//   omarchy_sparse_texture_parity OUTPUT_DIR
//
// test_sparse_bind.cpp covers the dispatch decisions with a substituted bind.
// Nothing is substituted here: the hooks below count calls and add
// TRANSFER_SRC usage, which the readback needs, then call the driver.

#include "mlx/backend/omarchy/encoder.h"
#include "mlx/backend/omarchy/vulkan.h"
#include "source_commit.h"
#include "sparse_format_report.h"
#include "sparse_texture_cases.h"

#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <set>

using namespace mlx::core::omarchy;

namespace {

vk::DeviceTable real;
VkImageCreateFlags image_flags;
std::set<VkFormat> image_formats;
int sparse_binds;

// The backend keeps its instance and physical device private. These hooks
// record the pair behind device(), so the format report describes the device
// the suite ran on. Install them before the backend starts.
PFN_vkGetInstanceProcAddr real_get_proc;
PFN_vkCreateDevice real_create_device;
VkInstance instance;
VkPhysicalDevice physical_device;

void record_device_handles() {
  if (!vk::load_loader()) {
    throw std::runtime_error("no Vulkan loader");
  }
  real_get_proc = vk::GetInstanceProcAddr;
  vk::GetInstanceProcAddr = [](VkInstance i,
                               const char* name) -> PFN_vkVoidFunction {
    const auto fn = real_get_proc(i, name);
    if (i) {
      instance = i;
    }
    if (!fn || std::strcmp(name, "vkCreateDevice") != 0) {
      return fn;
    }
    real_create_device = reinterpret_cast<PFN_vkCreateDevice>(fn);
    const PFN_vkCreateDevice hook =
        [](VkPhysicalDevice pd, const VkDeviceCreateInfo* info,
           const VkAllocationCallbacks* alloc, VkDevice* out) {
          physical_device = pd;
          return real_create_device(pd, info, alloc, out);
        };
    return reinterpret_cast<PFN_vkVoidFunction>(hook);
  };
}

void install_hooks() {
  auto& dt = vk::device_table();
  real = dt;
  dt.CreateImage = [](VkDevice d, const VkImageCreateInfo* info,
                      const VkAllocationCallbacks* alloc, VkImage* image) {
    image_flags = info->flags;
    image_formats.insert(info->format);
    auto readable = *info;
    readable.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    return real.CreateImage(d, &readable, alloc, image);
  };
  dt.QueueBindSparse = [](VkQueue q, uint32_t n, const VkBindSparseInfo* info,
                          VkFence fence) {
    ++sparse_binds;
    return real.QueueBindSparse(q, n, info, fence);
  };
}

// One host-visible buffer, command buffer and fence, sized for one page.
// The process exits after a failure, so error paths do not unwind handles.
std::vector<uint8_t> read_back(Device& dev, const TexturePage& page) {
  auto& dt = vk::device_table();
  const auto handle = dev.handle();
  const auto copy_image = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(
      dt.GetDeviceProcAddr(handle, "vkCmdCopyImageToBuffer"));
  if (!copy_image) {
    throw std::runtime_error("vkCmdCopyImageToBuffer is missing");
  }
  const VkDeviceSize bytes =
      VkDeviceSize(page.extent.width) * page.extent.height;

  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VkBuffer buffer;
  VKX_CHECK(dt.CreateBuffer(handle, &bci, nullptr, &buffer));
  VkMemoryRequirements reqs{};
  dt.GetBufferMemoryRequirements(handle, buffer, &reqs);
  constexpr VkMemoryPropertyFlags kHost =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const auto& props = dev.memory_properties();
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = reqs.size;
  mai.memoryTypeIndex = UINT32_MAX;
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((reqs.memoryTypeBits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & kHost) == kHost) {
      mai.memoryTypeIndex = i;
      break;
    }
  }
  if (mai.memoryTypeIndex == UINT32_MAX) {
    throw std::runtime_error("no host-coherent readback memory");
  }
  VkDeviceMemory memory;
  VKX_CHECK(dt.AllocateMemory(handle, &mai, nullptr, &memory));
  VKX_CHECK(dt.BindBufferMemory(handle, buffer, memory, 0));
  void* mapped = nullptr;
  VKX_CHECK(dt.MapMemory(handle, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
  std::memset(mapped, sparse_texture::kSentinel, size_t(bytes));

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = dev.queue_family();
  VkCommandPool pool;
  VKX_CHECK(dt.CreateCommandPool(handle, &pci, nullptr, &pool));
  VkCommandBufferAllocateInfo cai{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  VKX_CHECK(dt.AllocateCommandBuffers(handle, &cai, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VKX_CHECK(dt.BeginCommandBuffer(cmd, &begin));

  VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  to_src.oldLayout = page.imageLayout;
  to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  to_src.srcQueueFamilyIndex = to_src.dstQueueFamilyIndex =
      VK_QUEUE_FAMILY_IGNORED;
  to_src.image = page.image;
  to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  dt.CmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 0, nullptr, 0, nullptr, 1, &to_src);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = page.extent;
  copy_image(cmd, page.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1,
             &region);
  VkMemoryBarrier to_host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  dt.CmdPipelineBarrier(
      cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
      0, 1, &to_host, 0, nullptr, 0, nullptr);
  VKX_CHECK(dt.EndCommandBuffer(cmd));

  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  VKX_CHECK(dt.CreateFence(handle, &fci, nullptr, &fence));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  {
    std::lock_guard lock(dev.queue_mutex());
    VKX_CHECK(dt.QueueSubmit(dev.queue(), 1, &submit, fence));
  }
  VKX_CHECK(dt.WaitForFences(handle, 1, &fence, VK_TRUE, 10'000'000'000ull));

  const auto* data = static_cast<const uint8_t*>(mapped);
  std::vector<uint8_t> out(data, data + bytes);
  dt.DestroyFence(handle, fence, nullptr);
  dt.DestroyCommandPool(handle, pool, nullptr);
  dt.DestroyBuffer(handle, buffer, nullptr);
  dt.FreeMemory(handle, memory, nullptr);
  return out;
}

int run(const std::string& dir) {
  std::filesystem::create_directories(dir);
  record_device_handles();
  if (device_count() == 0) {
    throw std::runtime_error("no supported Vulkan device");
  }
  auto& dev = device();
  const auto& caps = dev.hardware_capabilities();
  std::printf("source %s on %s (%s)\n", MLX_OMARCHY_SOURCE_COMMIT,
              caps.device_name.c_str(), caps.icd_path.c_str());
  install_hooks();
  CommandEncoder encoder(dev);
  std::vector<sparse_texture::Result> results;
  for (bool sparse : {false, true}) {
    for (const auto extent : sparse_texture::kExtents) {
      image_flags = 0;
      sparse_binds = 0;
      const auto source = sparse_texture::texels(extent);
      const auto page = encoder.dispatch_texture_upload(
          {extent.width, extent.height}, source, sparse);
      results.push_back(
          {extent, sparse,
           (image_flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0,
           sparse_binds, read_back(dev, *page)});
    }
  }
  const auto driver = caps.driver_name + " " + caps.driver_info;
  sparse_format::write_report(
      dir, instance, physical_device, caps.device_name, driver,
      MLX_OMARCHY_SOURCE_COMMIT, image_formats);
  return sparse_texture::write_results(
      dir, "vulkan", caps.device_name, driver,
      is_apple_driver_id(caps.driver_id), results);
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s OUTPUT_DIR\n", argv[0]);
    return 2;
  }
  try {
    return run(argv[1]) == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "sparse texture parity: %s\n", e.what());
    return 1;
  }
}
