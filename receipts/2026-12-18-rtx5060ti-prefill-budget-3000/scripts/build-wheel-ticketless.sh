#!/bin/bash
# Release wheel of omarchy-mlx from a source archive, built in the user's RAM-backed runtime dir so the disk is untouched
# until the finished wheel is copied. One class=build ticket with no card.
# Env (from the ticket command): TAG (build name), SHA (short commit stamp), SRC16 (first 16 hex of the archive sha256).
set -eu
H=${WORKDIR:?set WORKDIR to a working directory holding the source archive and the bundle wheel}
BUILD_ROOT=${BUILD_ROOT:?set BUILD_ROOT to a RAM-backed directory with room for a 3 GB build}
B=$BUILD_ROOT/build-${TAG:?set TAG}
SHA=${SHA:?set SHA}
SRC16=${SRC16:?set SRC16}
SRC=$H/src-$TAG.tar.gz
BUNDLE_WHEEL=${BUNDLE_WHEEL:?set BUNDLE_WHEEL to an existing release wheel that carries the parakeet bundle}

free_gb() { df -BG --output=avail /home | tail -1 | tr -dc 0-9; }
need_free() { local g; g=$(free_gb); echo "disk free: ${g}G"; [ "$g" -ge 15 ] || { echo "free disk ${g}G is under the 15G floor: stop"; exit 3; }; }

echo "start $(date -u +%FT%TZ) tag=$TAG sha=$SHA boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
need_free
echo "mem: $(free -g | sed -n 2p)"
echo "build tmpfs: $(df -h "$BUILD_ROOT" | tail -1)"
test -f "$SRC"
[ "$(sha256sum "$SRC" | cut -c1-16)" = "$SRC16" ] || { echo "source archive hash differs"; exit 4; }
test -f "$BUNDLE_WHEEL"
mkdir "$B"   # fails when it exists: never build on stale state
mkdir "$B/tmp"
tar -xzf "$SRC" -C "$B"
cd "$B"
export DEV_RELEASE=1 MLX_OMARCHY_SOURCE_COMMIT="$SHA" MLX_OMARCHY_WORK_DIR="$B/work" \
  MLX_OMARCHY_WHOLE_BUNDLE_WHEEL="$BUNDLE_WHEEL" CMAKE_BUILD_PARALLEL_LEVEL=8 TMPDIR="$B/tmp" PYTHONDONTWRITEBYTECODE=1
bash scripts/build-wheel.sh
echo "build finished $(date -u +%FT%TZ)"
need_free
mkdir -p "$H/dist-$TAG"
cp dist/*.whl "$H/dist-$TAG/"
sha256sum "$H/dist-$TAG"/*.whl
cd /
case "$B" in "$BUILD_ROOT"/build-*) rm -rf "$B" ;; esac   # the wheels are on disk; free the RAM-backed tree for the next build
echo "mem: $(free -g | sed -n 2p)"
echo "build tmpfs: $(df -h "$BUILD_ROOT" | tail -1)"
need_free
echo "end $(date -u +%FT%TZ)"
