#!/bin/sh
# Compile and run the weight staging ring regression tests. Dependency: a
# C++17 compiler (g++ or clang++). No Vulkan device needed: the ring
# bookkeeping under test is plain C++ state.
# no set -e: POSIX sh has no pipefail; set -eu is set and there are no pipelines
set -eu
cd "$(dirname "$0")"
CXX=${CXX:-g++}
OUT=$(mktemp /tmp/omarchy-weight-staging-ring-test.XXXXXX)
trap 'rm -f "$OUT"' EXIT
$CXX -std=c++17 -O0 -Wall -Wextra -o "$OUT" weight_staging_ring_test.cpp
"$OUT"
