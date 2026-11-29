// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// GPU work on a worker thread that then exits and is joined, then the
// process must exit 0. The crash was in the thread-local CommandEncoder's
// destructor at thread exit: under __call_tls_dtors its
// synchronize()/commit() walked state teardown had already released
// (observed: SIGSEGV in __memcmpeq inside commit(), first seen on the
// parakeet _GpuWarm thread and reproduced by a bare matmul-on-a-thread).
// A failure is a signal at thread exit, so the standalone process is the
// assertion.

#include <cstdio>
#include <thread>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

int main() {
  if (!gpu::is_available()) {
    std::printf(
        "omarchy thread-exit-teardown: no qualifying Vulkan device, skip\n");
    return 0;
  }
  set_default_device(Device::gpu);
  // The parakeet _GpuWarm pattern: sustained submits on a short-lived
  // thread, then thread exit -> TLS teardown -> per-thread CommandEncoder
  // destructor.
  std::thread worker([] {
    array values = ones({1024, 1024}, float32);
    values.eval();
    for (int i = 0; i < 8; ++i) {
      array product = matmul(values, values);
      product.eval();
    }
  });
  worker.join();
  std::printf(
      "omarchy thread-exit-teardown: worker joined, expecting exit 0\n");
  return 0;
}
