// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Deferred eval: mx.eval / mx.async_eval run the whole eval (tape build,
// fold plan, per-node recording, finalize) on the GPU stream's scheduler
// thread instead of the calling thread, so a Python frontend builds the
// next graph while the backend records the current one and the GPU runs
// underneath. All graph mutation (status, detach, tape) stays on that one
// thread; the caller only constructs nodes and waits.
//
// MLX_OMARCHY_DEFER_EVAL=0 restores the inline path.
#pragma once

#include <functional>
#include <vector>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::omarchy {

// True on the record thread (inside a deferred eval or a nested eval it
// runs). Entry points that already run there take the inline path.
bool on_record_thread();

// Route eval()/async_eval() to the record thread. Returns false when the
// caller must run the inline path: deferral off, already on the record
// thread, a tracing context, or a tracer output. A sync eval blocks until
// the deferred eval has recorded and its synchronizer has completed; an
// async eval returns once the work is queued (bounded run-ahead).
bool defer_eval(std::vector<array>& outputs, bool async);

// Run fn on the record thread and wait for it. From the record thread fn
// runs inline. Host entry points that touch encoder state (synchronize,
// the pre-wait flush of a host event wait) go through here.
void run_on_record_thread(const Stream& s, std::function<void()> fn);

// Rethrow an exception a deferred async eval left behind, if any.
void rethrow_deferred_error();

} // namespace mlx::core::omarchy
