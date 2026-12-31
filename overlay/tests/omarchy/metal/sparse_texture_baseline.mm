// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Sparse texture parity suite, Metal side. Uploads the pages of
// sparse_texture_cases.h into sparse-heap textures (every tile mapped) and
// into ordinary private textures, then reads them back.
//
//   clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal \
//     -I overlay/tests/omarchy \
//     overlay/tests/omarchy/metal/sparse_texture_baseline.mm -o baseline
//   ./baseline OUTPUT_DIR

#import <Metal/Metal.h>

#include "sparse_texture_cases.h"

#include <cstring>
#include <exception>
#include <filesystem>

namespace {

void finish(id<MTLCommandBuffer> cmd, const char* what) {
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    throw std::runtime_error(
        std::string(what) + ": " +
        (cmd.error ? cmd.error.localizedDescription.UTF8String : "failed"));
  }
}

// Returns a texture with every tile backed, the full-backing equivalent of
// the Vulkan path's single opaque bind. The caller must keep `heap` alive
// until the GPU is done: the texture does not keep its tiles' memory.
id<MTLTexture> sparse_texture_for(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    MTLTextureDescriptor* desc,
    __strong id<MTLHeap>& heap,
    int& maps) {
  const MTLSize tile = [dev sparseTileSizeWithTextureType:desc.textureType
                                              pixelFormat:desc.pixelFormat
                                              sampleCount:1];
  const NSUInteger tile_bytes = dev.sparseTileSizeInBytes;
  if (tile.width == 0 || tile.height == 0 || tile_bytes == 0) {
    throw std::runtime_error("the device reports no sparse tile size");
  }
  const NSUInteger across = (desc.width + tile.width - 1) / tile.width;
  const NSUInteger down = (desc.height + tile.height - 1) / tile.height;
  MTLHeapDescriptor* heap_desc = [MTLHeapDescriptor new];
  heap_desc.type = MTLHeapTypeSparse;
  heap_desc.storageMode = MTLStorageModePrivate;
  // One spare tile covers a mip tail on pages smaller than a tile.
  heap_desc.size = (across * down + 1) * tile_bytes;
  heap = [dev newHeapWithDescriptor:heap_desc];
  id<MTLTexture> texture = [heap newTextureWithDescriptor:desc];
  if (!texture || !texture.isSparse) {
    throw std::runtime_error("cannot create a sparse texture");
  }
  const bool tail = texture.firstMipmapInTail == 0;
  const MTLRegion tiles = tail
      ? MTLRegionMake3D(0, 0, 0, texture.tailSizeInBytes / tile_bytes, 1, 1)
      : MTLRegionMake3D(0, 0, 0, across, down, 1);
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLResourceStateCommandEncoder> enc = [cmd resourceStateCommandEncoder];
  [enc updateTextureMapping:texture
                       mode:MTLSparseTextureMappingModeMap
                     region:tiles
                   mipLevel:0
                      slice:0];
  [enc endEncoding];
  finish(cmd, "sparse tile mapping");
  ++maps;
  return texture;
}

sparse_texture::Result run_case(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    sparse_texture::Extent extent,
    bool sparse) {
  MTLTextureDescriptor* desc = [MTLTextureDescriptor
      texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                   width:extent.width
                                  height:extent.height
                               mipmapped:NO];
  desc.storageMode = MTLStorageModePrivate;
  desc.usage = MTLTextureUsageShaderRead;
  int maps = 0;
  __attribute__((objc_precise_lifetime)) id<MTLHeap> heap = nil;
  id<MTLTexture> texture = sparse
      ? sparse_texture_for(dev, queue, desc, heap, maps)
      : [dev newTextureWithDescriptor:desc];
  const auto source = sparse_texture::texels(extent);
  id<MTLBuffer> upload = [dev newBufferWithBytes:source.data()
                                         length:source.size()
                                        options:MTLResourceStorageModeShared];
  id<MTLBuffer> readback = [dev newBufferWithLength:source.size()
                                            options:MTLResourceStorageModeShared];
  if (!texture || !upload || !readback) {
    throw std::runtime_error("cannot allocate Metal test resources");
  }
  std::memset(readback.contents, sparse_texture::kSentinel, source.size());

  const MTLSize size = MTLSizeMake(extent.width, extent.height, 1);
  const MTLOrigin origin = MTLOriginMake(0, 0, 0);
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLBlitCommandEncoder> up = [cmd blitCommandEncoder];
  [up copyFromBuffer:upload
             sourceOffset:0
        sourceBytesPerRow:extent.width
      sourceBytesPerImage:source.size()
               sourceSize:size
                toTexture:texture
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:origin];
  [up endEncoding];
  // Heap textures have untracked hazards: Metal does not order the readback
  // after the upload, so the upload completes first.
  finish(cmd, "texture upload");
  cmd = [queue commandBuffer];
  id<MTLBlitCommandEncoder> down = [cmd blitCommandEncoder];
  [down copyFromTexture:texture
                   sourceSlice:0
                   sourceLevel:0
                  sourceOrigin:origin
                    sourceSize:size
                      toBuffer:readback
             destinationOffset:0
        destinationBytesPerRow:extent.width
      destinationBytesPerImage:source.size()];
  [down endEncoding];
  finish(cmd, "texture readback");
  const auto* data = static_cast<const uint8_t*>(readback.contents);
  return {extent, sparse, bool(texture.isSparse), maps,
          std::vector<uint8_t>(data, data + source.size())};
}

int run(const std::string& dir) {
  std::filesystem::create_directories(dir);
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) {
    throw std::runtime_error("no Metal device");
  }
  std::printf("Metal device: %s, sparse tile bytes: %lu\n",
              dev.name.UTF8String, (unsigned long)dev.sparseTileSizeInBytes);
  for (int family = 1; family <= 10; ++family) {
    if ([dev supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + family - 1)]) {
      std::printf("supports MTLGPUFamilyApple%d\n", family);
    }
  }
  if (![dev supportsFamily:MTLGPUFamilyApple6]) {
    throw std::runtime_error(
        "Metal sparse textures need MTLGPUFamilyApple6 or newer");
  }
  id<MTLCommandQueue> queue = [dev newCommandQueue];
  std::vector<sparse_texture::Result> results;
  for (bool sparse : {false, true}) {
    for (const auto extent : sparse_texture::kExtents) {
      @autoreleasepool {
        results.push_back(run_case(dev, queue, extent, sparse));
      }
    }
  }
  const std::string os =
      NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String;
  return sparse_texture::write_results(
      dir, "metal", dev.name.UTF8String, "macOS " + os, true, results);
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s OUTPUT_DIR\n", argv[0]);
    return 2;
  }
  @autoreleasepool {
    try {
      return run(argv[1]) == 0 ? 0 : 1;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "sparse texture baseline: %s\n", e.what());
      return 1;
    }
  }
}
