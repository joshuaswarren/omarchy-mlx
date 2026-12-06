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
#include <optional>
#include <unordered_set>

#include "mlx/backend/cpu/encoder.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/omarchy/encoder.h"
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
  // One record thread for every deferred eval from every frontend thread:
  // the scheduler thread of the first GPU default stream that deferred.
  // eval_impl records into each node's own stream encoder; a single
  // writer keeps the tape, status and detach bookkeeping race-free.
  std::optional<Stream> record;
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

Stream record_stream() {
  auto& st = state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (!st.record) {
    st.record = default_stream(mlx::core::Device::gpu);
  }
  return *st.record;
}

// Streams register their encoder in the creating thread's table. The
// record thread reaches a GPU encoder through the global table and a CPU
// stream through an encoder of its own on the same stream index (the CPU
// encoder only forwards to that stream's scheduler thread), so a frontend
// thread hands both over before its first deferred eval on them. The
// global GPU table is only written from the record thread, which is also
// its only reader, so the hand-over rides the queue. The caller's default
// streams follow so implicit stream lookups on the record thread resolve
// to the same streams the caller's graph names.
void publish_thread_streams(const Stream& record) {
  static thread_local std::unordered_set<int> published_gpu;
  static thread_local std::unordered_set<int> published_cpu;
  for (auto& [idx, enc] : get_command_encoders()) {
    if (!published_gpu.insert(idx).second) {
      continue;
    }
    scheduler::enqueue(record, [idx = idx, enc]() {
      get_global_command_encoders().emplace(idx, enc);
    });
  }
  for (auto& [idx, enc] : cpu::get_command_encoders()) {
    if (!published_cpu.insert(idx).second) {
      continue;
    }
    scheduler::enqueue(record, [s = Stream(idx, mlx::core::Device::cpu)]() {
      cpu::new_stream(s);
    });
  }
  if (auto d = peek_default_stream(mlx::core::Device::cpu); d.has_value()) {
    static thread_local int published_default = -1;
    if (published_default != d->index) {
      published_default = d->index;
      scheduler::enqueue(record, [d = *d]() { set_default_stream(d); });
    }
  }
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
  const Stream record = record_stream();
  publish_thread_streams(record);
  auto p = std::make_shared<std::promise<void>>();
  std::future<void> f = p->get_future();
  scheduler::enqueue(record, [p, fn = std::move(fn), record]() {
    RecordThreadScope scope;
    set_default_stream(record);
    try {
      fn();
      p->set_value();
    } catch (...) {
      p->set_exception(std::current_exception());
    }
  });
  f.get();
  rethrow_deferred_error();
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
  const Stream record = record_stream();
  publish_thread_streams(record);
  auto& st = state();
  if (async) {
    {
      std::unique_lock<std::mutex> lk(st.mu);
      st.cv.wait(lk, [&st] { return st.pending < kMaxPendingAsync; });
      ++st.pending;
    }
    scheduler::enqueue(record, [outs = std::move(outputs), record]() mutable {
      RecordThreadScope scope;
      set_default_stream(record);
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
  scheduler::enqueue(record, [outs = outputs, p, record]() mutable {
    RecordThreadScope scope;
    set_default_stream(record);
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
  // An earlier async eval that failed reports here at the latest: its
  // task ran before this one on the same queue.
  rethrow_deferred_error();
  return true;
}

} // namespace mlx::core::omarchy
