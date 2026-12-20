// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Leaf environment-cache interface for the Omarchy backend.
//
// Kept separate from device.h so leaf headers (dep_tracker, step_timeline,
// honeykrisp_identity, gather_tile_policy, cpu_uclamp, engram_table) can use
// the per-eval-cached env reads without dragging in mlx/api.h or churning
// device.h's pinned digest. The definitions live in device.cpp; device.h
// includes this header and re-exports the declarations.
#pragma once

#include <cstdint>

namespace mlx::core::omarchy {

// True when the named MLX_OMARCHY_* boolean environment variable is set
// to 1/on/true/yes (case-insensitive). False when unset or any other
// value. Values are cached for the duration of one graph eval
// (env_note_eval() boundary below) — a setenv between evals applies at
// the next eval; nothing inside a single eval can change an env flag's
// value for that eval, which no caller could observe anyway.
bool env_flag(const char* name);

// True when the named variable is set to anything, including the empty
// string — the existence check std::getenv(name) != nullptr performs,
// with the same per-eval caching as env_flag.
bool env_set(const char* name);

// The cached value, or nullptr when unset — the string lives until the
// next env_note_eval(), so callers must not hold it across an eval.
const char* env_str(const char* name);

// Current env-cache epoch on this thread: 0 before the first eval
// boundary (all env reads fresh). Callers memoizing on env values key
// their memo on this and recompute while it is 0.
uint64_t env_epoch();

// Marks one graph-eval boundary: cached env reads refresh lazily on the
// next call. Runs once per eval_impl from EagerFusionScope's ctor. Calls
// on threads that have never passed a boundary always read fresh.
void env_note_eval();

}  // namespace mlx::core::omarchy
