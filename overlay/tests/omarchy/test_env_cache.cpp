// Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
// SPDX-License-Identifier: MIT

// Host tests for the per-eval-cached environment helpers
// (device.cpp: env_str/env_set/env_flag/env_epoch/env_note_eval):
// a thread that has never passed an eval boundary reads fresh getenv,
// values cache for the duration of one epoch, env_note_eval() refreshes
// lazily at the next call, env_flag's truthy words are
// 1/on/true/yes case-insensitive, and the cache is thread_local —
// a worker thread keeps its own epoch and reads fresh.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <cstdlib>
#include <cstring>
#include <thread>

#include "mlx/backend/omarchy/device.h"

namespace omarchy = mlx::core::omarchy;

namespace {

constexpr const char* kVar = "MLX_OMARCHY_TEST_ENV_CACHE";

struct ScopedUnset {
  ~ScopedUnset() {
    unsetenv(kVar);
  }
};

} // namespace

TEST_CASE("env helpers read the live environment before any eval boundary") {
  std::thread([] {
    ScopedUnset guard;
    CHECK(omarchy::env_epoch() == 0);

    unsetenv(kVar);
    CHECK(omarchy::env_str(kVar) == nullptr);
    CHECK(!omarchy::env_set(kVar));
    CHECK(!omarchy::env_flag(kVar));

    setenv(kVar, "alpha", 1);
    REQUIRE(omarchy::env_str(kVar) != nullptr);
    CHECK(std::strcmp(omarchy::env_str(kVar), "alpha") == 0);
    CHECK(omarchy::env_set(kVar));
    CHECK(!omarchy::env_flag(kVar));

    // The empty string exists but is never truthy.
    setenv(kVar, "", 1);
    CHECK(omarchy::env_set(kVar));
    CHECK(!omarchy::env_flag(kVar));

    // Epoch 0 reads fresh: back-to-back mutations are visible.
    for (const char* word : {"1", "on", "true", "yes", "ON", "True", "YES"}) {
      setenv(kVar, word, 1);
      CHECK(omarchy::env_flag(kVar));
    }
    for (const char* word :
         {"0", "off", "false", "no", "2", "y", "enabled"}) {
      setenv(kVar, word, 1);
      CHECK(!omarchy::env_flag(kVar));
    }
  }).join();
}

TEST_CASE("values cache inside an epoch and refresh at the next boundary") {
  std::thread([] {
    ScopedUnset guard;
    setenv(kVar, "first", 1);

    omarchy::env_note_eval();
    REQUIRE(omarchy::env_epoch() == 1);
    REQUIRE(omarchy::env_str(kVar) != nullptr);
    CHECK(std::strcmp(omarchy::env_str(kVar), "first") == 0);

    // A setenv inside the epoch does not move the cached value.
    setenv(kVar, "second", 1);
    REQUIRE(omarchy::env_str(kVar) != nullptr);
    CHECK(std::strcmp(omarchy::env_str(kVar), "first") == 0);

    omarchy::env_note_eval();
    CHECK(omarchy::env_epoch() == 2);
    REQUIRE(omarchy::env_str(kVar) != nullptr);
    CHECK(std::strcmp(omarchy::env_str(kVar), "second") == 0);

    // Unsetting clears the cached value at the next boundary too.
    unsetenv(kVar);
    omarchy::env_note_eval();
    CHECK(omarchy::env_epoch() == 3);
    CHECK(omarchy::env_str(kVar) == nullptr);
    CHECK(!omarchy::env_set(kVar));
  }).join();
}

TEST_CASE("the epoch and cache are thread_local") {
  ScopedUnset guard;
  setenv(kVar, "mainval", 1);

  // Push this thread's epoch past 0 so its reads actually cache.
  omarchy::env_note_eval();
  REQUIRE(omarchy::env_epoch() >= 1);
  REQUIRE(omarchy::env_str(kVar) != nullptr);
  CHECK(std::strcmp(omarchy::env_str(kVar), "mainval") == 0);

  setenv(kVar, "workerval", 1);

  // A fresh worker has its own epoch 0: it sees the live value while
  // this thread still serves the cached one.
  std::thread([] {
    CHECK(omarchy::env_epoch() == 0);
    REQUIRE(omarchy::env_str(kVar) != nullptr);
    CHECK(std::strcmp(omarchy::env_str(kVar), "workerval") == 0);
  }).join();

  REQUIRE(omarchy::env_str(kVar) != nullptr);
  CHECK(std::strcmp(omarchy::env_str(kVar), "mainval") == 0);
}
