// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

#include "mlx/backend/omarchy/deferred_eval.h"

#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <mutex>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/scheduler.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"

namespace mlx::core::omarchy {

namespace {

thread_local bool g_on_record_thread = false;

struct RecordThreadScope {
  bool previous;
  RecordThreadScope() : previous(g_on_record_thread) {
    g_on_record_thread = true;
  }
  ~RecordThreadScope() {
    g_on_record_thread = previous;
  }
};

// Async evals queued but not yet recorded. Two keep the record thread fed
// while bounding how far a frontend can run ahead of the backend.
constexpr int kMaxPendingAsync = 2;

struct DeferredState {
  std::mutex mu;
  std::condition_variable cv;
  int pending{0};
  std::exception_ptr error;
};

DeferredState& state() {
  static DeferredState s;
  return s;
}

bool deferral_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("MLX_OMARCHY_DEFER_EVAL");
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
  }();
  return on;
}

// One record thread for every deferred eval, whatever stream the outputs
// name: eval_impl records into each stream's encoder itself, and a single
// writer keeps the tape, status and detach bookkeeping race-free.
Stream record_stream() {
  return default_stream(Device::gpu);
}

} // namespace

bool on_record_thread() {
  return g_on_record_thread;
}

void rethrow_deferred_error() {
  std::exception_ptr e;
  {
    std::lock_guard<std::mutex> lk(state().mu);
    e = state().error;
    state().error = nullptr;
  }
  if (e) {
    std::rethrow_exception(e);
  }
}

void run_on_record_thread(const Stream&, std::function<void()> fn) {
  if (!deferral_enabled() || g_on_record_thread || !gpu::is_available()) {
    fn();
    return;
  }
  auto p = std::make_shared<std::promise<void>>();
  std::future<void> f = p->get_future();
  scheduler::enqueue(record_stream(), [p, fn = std::move(fn)]() {
    RecordThreadScope scope;
    try {
      fn();
      p->set_value();
    } catch (...) {
      p->set_exception(std::current_exception());
    }
  });
  f.get();
}

bool defer_eval(std::vector<array>& outputs, bool async) {
  if (!deferral_enabled() || g_on_record_thread || detail::in_tracing() ||
      !gpu::is_available()) {
    return false;
  }
  for (const auto& o : outputs) {
    if (o.is_tracer()) {
      return false;
    }
  }
  rethrow_deferred_error();
  auto& st = state();
  if (async) {
    {
      std::unique_lock<std::mutex> lk(st.mu);
      st.cv.wait(lk, [&st] { return st.pending < kMaxPendingAsync; });
      ++st.pending;
    }
    scheduler::enqueue(record_stream(), [outs = std::move(outputs)]() mutable {
      RecordThreadScope scope;
      try {
        ::mlx::core::async_eval(std::move(outs));
      } catch (...) {
        std::lock_guard<std::mutex> lk(state().mu);
        state().error = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(state().mu);
        --state().pending;
      }
      state().cv.notify_all();
    });
    return true;
  }
  // Sync: the record thread schedules the graph (async_eval attaches the
  // stream events), then the caller waits on the outputs itself so the
  // record thread stays free for the next deferred eval while the GPU
  // finishes this one.
  auto p = std::make_shared<std::promise<void>>();
  std::future<void> f = p->get_future();
  scheduler::enqueue(record_stream(), [outs = outputs, p]() mutable {
    RecordThreadScope scope;
    try {
      ::mlx::core::async_eval(std::move(outs));
      p->set_value();
    } catch (...) {
      p->set_exception(std::current_exception());
    }
  });
  f.get();
  for (auto& o : outputs) {
    o.wait();
  }
  return true;
}

} // namespace mlx::core::omarchy
