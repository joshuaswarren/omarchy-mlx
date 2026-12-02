#!/usr/bin/env bash
# Build the mlx-omarchy wheel end to end.
# This is the U5 packaging gate: scripts/build-wheel.sh
#
# Prepares the pinned upstream tree with the Omarchy-only backend, builds the
# python bindings, and writes the main wheel plus the companion
# mlx-<ver> metadata-alias wheel into dist/ at the repo root.
#
# A release build from an unpacked tarball tree (no git metadata) must export
# DEV_RELEASE=1 and set MLX_OMARCHY_SOURCE_COMMIT=<short sha>; the stamp guard
# below refuses the build when the commit cannot be resolved.
#
# Options:
#   --diagnostics  Build the dev diagnostics wheel instead of a release
#                  wheel. Compiles in the GPU profiling harness
#                  (-DMLX_OMARCHY_GPU_PROFILING=ON), stamps the version
#                  with a "+diag" local segment, and stages the
#                  mlx-omarchy-info binary next to the wheel. The harness
#                  runs slower and this artifact is not for production.
#                  Without the flag the build is unchanged: profiling
#                  harness compiled OUT, release wheel as before.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${MLX_OMARCHY_WORK_DIR:-$ROOT/.work}"
VENV_DIR="$WORK_DIR/venv-build"
DIST_DIR="$ROOT/dist"
# The wheel is assembled and post-processed under STAGE_DIR and moved into
# DIST_DIR only once vendoring, pin stamping and every check have passed:
# an installer watching dist/ must never see a pre-vendor libmlx.so whose
# bare libopenblas.so.0 NEEDED breaks `import mlx.core; import torch`
# (the 2026-12-01 jw16 venv installed the wheel mid-build, between pip
# wheel and openblas_isolation vendor, and every mlx_lm job died on
# "libtorch_cpu.so: undefined symbol: sbgemm_").
STAGE_DIR="$WORK_DIR/wheel-stage"

DIAGNOSTICS=0
for arg in "$@"; do
  case "$arg" in
    --diagnostics) DIAGNOSTICS=1 ;;
    *) echo "unknown option: $arg (supported: --diagnostics)" >&2; exit 2 ;;
  esac
done

# Stamp the source commit into the version's local segment so every
# artifact is traceable to the exact commit that built it. v0.3.2
# recorded no commit anywhere in its wheel, and proving what it did or
# did not contain took a static-diff investigation
# (receipts/2026-09-03-wheel-delta-v0.3.2-vs-local.md). No
# byte-reproducibility requirement exists for these wheels - the dev
# segment already carries minute-level timestamps - so the stamp adds no
# new nondeterminism. DEV_RELEASE=1 (operator-exported for release
# builds) suppresses setup.py's own git-hash suffix, which is why the
# release path must stamp explicitly. Default dev builds keep setup.py's
# behavior untouched.
resolve_commit() {
  if [[ -n "${MLX_OMARCHY_SOURCE_COMMIT:-}" ]]; then
    printf '%s' "$MLX_OMARCHY_SOURCE_COMMIT"
    return
  fi
  git -C "$ROOT" rev-parse --short=7 HEAD 2>/dev/null || true
}

if [[ $DIAGNOSTICS -eq 1 ]]; then
  commit="$(resolve_commit)"
  if [[ -z "$commit" ]]; then
    echo "ERROR: cannot stamp the source commit: build from a git checkout or set MLX_OMARCHY_SOURCE_COMMIT" >&2
    exit 2
  fi
  export MLX_OMARCHY_LOCAL_VERSION="diag.$commit"
elif [[ "${DEV_RELEASE:-0}" == 1 && -z "${MLX_OMARCHY_LOCAL_VERSION:-}" ]]; then
  commit="$(resolve_commit)"
  if [[ -z "$commit" ]]; then
    echo "ERROR: cannot stamp the source commit: build from a git checkout or set MLX_OMARCHY_SOURCE_COMMIT" >&2
    exit 2
  fi
  export MLX_OMARCHY_LOCAL_VERSION="$commit"
fi

echo "== prepare upstream tree =="
"$ROOT/scripts/prepare-mlx.sh"

# Stage the whole-encoder bundle into the build source if the runtime
# pin declares it. The bundle is 458 MB and gitignored; it must be
# supplied via MLX_OMARCHY_WHOLE_BUNDLE_DIR, copied into the
# tools/mlx-omarchy-parakeet share tree after prepare-mlx.sh so the
# CMake install(DIRECTORY share/mlx-omarchy ...) rule picks it up.
#
# A wheel built without the whole bundle would still pass the rest of
# this script -- the build chain only stages files reachable from
# overlay/ -- and the runner would then silently fall back to the
# 705-1050 ms split-island path. Refusing here forces the bundle to
# travel with the build, which makes the silent fallback impossible.
# There is no opt-out: when the runtime pin declares
# parakeet-encoder-whole the build refuses unless
# MLX_OMARCHY_WHOLE_BUNDLE_DIR points at the exact pinned bytes
# (packaging/stage-whole-bundle.sh).
echo "== stage whole-encoder bundle =="
# shellcheck disable=SC1091
source "$ROOT/packaging/stage-whole-bundle.sh"
stage_whole_bundle "$WORK_DIR"

# The share tree ships verbatim into the wheel, so a dirty working copy
# (e.g. a locally rebuilt libane-strict.so that never moved the pin) would
# become a published wheel whose own worker seal refuses it. Fail here,
# at the build, with expected/actual digests.
echo "== verify pinned runtime assets =="
python3 "$ROOT/scripts/verify_runtime_assets.py" \
  "$WORK_DIR/mlx/tools/mlx-omarchy-parakeet/share/mlx-omarchy/parakeet-1"

echo "== build venv ($VENV_DIR) =="
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  python3 -m venv --system-site-packages "$VENV_DIR"
fi
venv_python="$VENV_DIR/bin/python"

# Offline-first: keep system packages when they satisfy the pyproject build
# requirements (setuptools>=80, typing_extensions, cmake>=3.25); pip install
# only what is missing.
if ! "$venv_python" - <<'EOF'
import setuptools, typing_extensions
assert int(setuptools.__version__.split(".")[0]) >= 80
EOF
then
  "$venv_python" -m pip install 'setuptools>=80' typing_extensions
fi

cmake_version="$(cmake --version 2>/dev/null | sed -n '1s/^cmake version //p' || true)"
if [[ -z "$cmake_version" || "$(printf '%s\n' 3.25 "$cmake_version" | sort -V | head -n1)" != "3.25" ]]; then
  "$venv_python" -m pip install 'cmake>=3.25'
fi

echo "== wheel build =="
rm -rf "$DIST_DIR" "$STAGE_DIR"
mkdir -p "$DIST_DIR" "$STAGE_DIR"

# A reused CMake build dir whose cache predates these CMAKE_ARGS compiles the
# omarchy backend OUT while the python sources still reference it, and pip
# exits 0 with a wheel that fails at import (undefined
# mlx::core::fast::GdnConvDeltaUpdate vtable; the 2026-12-01 dist-1418
# wheels). The build dir lives inside the prepared tree, so clear it here.
rm -rf "$WORK_DIR/mlx/build"

# setup.py appends CMAKE_ARGS to its cmake invocation; it splits the value on
# spaces, so keep each -D flag space separated. The base args live in
# scripts/wheel-cmake-args.sh so tests can assert the release flags.
# shellcheck disable=SC1091
source "$ROOT/scripts/wheel-cmake-args.sh"
export CMAKE_ARGS
# MLX's CPU backend needs lapacke.h and finds it only in /usr/include,
# /usr/local/include, and CMAKE_INCLUDE_PATH. Arch Linux ARM's openblas ships
# it in /usr/include/openblas (libopenblas also carries the LAPACKE symbols),
# so pass that directory in. Without any lapacke.h, configure fails with only
# LAPACK_INCLUDE_DIRS-NOTFOUND, so stop here and name the package instead.
lapacke_dirs=(/usr/include /usr/local/include /usr/include/*-linux-gnu)
IFS=: read -r -a cmake_include_dirs <<< "${CMAKE_INCLUDE_PATH:-}"
lapacke_found=0
for dir in "${lapacke_dirs[@]}" "${cmake_include_dirs[@]}"; do
  if [[ -n "$dir" && -f "$dir/lapacke.h" ]]; then lapacke_found=1; fi
done
if [[ "$lapacke_found" == 0 && -f /usr/include/openblas/lapacke.h ]]; then
  export CMAKE_ARGS="$CMAKE_ARGS -DLAPACK_INCLUDE_DIRS=/usr/include/openblas"
elif [[ "$lapacke_found" == 0 ]]; then
  echo "ERROR: lapacke.h not found. Install it: 'sudo pacman -S openblas' (or lapacke) on Arch/Omarchy," >&2
  echo "       'sudo apt install liblapacke-dev' on Debian-family distributions." >&2
  exit 2
fi
# MLX looks for cblas.h only in /usr/include, /usr/local/include and
# $BLAS_HOME/include. With blas-openblas installed in place of the reference
# blas and cblas packages, cblas.h exists only in /usr/include/openblas and
# configure exits 1 with BLAS_INCLUDE_DIRS-NOTFOUND (reproduced 2026-10-11 on
# a 16-inch M1 Max with a copy of MLX's find_path lines). Pass the directory in.
if [[ ! -f /usr/include/cblas.h && ! -f /usr/local/include/cblas.h &&
      ! -f "${BLAS_HOME:-/nonexistent}/include/cblas.h" &&
      -f /usr/include/openblas/cblas.h ]]; then
  export CMAKE_ARGS="$CMAKE_ARGS -DBLAS_INCLUDE_DIRS=/usr/include/openblas"
fi
if [[ -n "${MLX_OMARCHY_ANE_SOURCE_DIR:-}" ]]; then
  [[ -d "$MLX_OMARCHY_ANE_SOURCE_DIR" ]] || {
    echo "ERROR: MLX_OMARCHY_ANE_SOURCE_DIR is not a directory" >&2
    exit 2
  }
  [[ "$MLX_OMARCHY_ANE_SOURCE_DIR" != *" "* ]] || {
    echo "ERROR: MLX_OMARCHY_ANE_SOURCE_DIR cannot contain spaces" >&2
    exit 2
  }
  export CMAKE_ARGS="$CMAKE_ARGS -DMLX_OMARCHY_ANE_SOURCE_DIR=$MLX_OMARCHY_ANE_SOURCE_DIR"
fi
if [[ $DIAGNOSTICS -eq 1 ]]; then
  # Diagnostics wheel: compile in the env-gated GPU profiling harness.
  # DEV_RELEASE=1 keeps setup.py from appending its own git-hash local
  # segment; the MLX_OMARCHY_LOCAL_VERSION stamped above (diag.<commit>)
  # reaches the version through patches/mlx-version-time.patch instead.
  export CMAKE_ARGS="$CMAKE_ARGS -DMLX_OMARCHY_GPU_PROFILING=ON"
  export DEV_RELEASE=1
fi

# Honor an explicit override, else the machine's actual core count. A
# hardcoded 16 on the single-core M1 queues 96 compiler processes on one
# CPU (cmake+ninja+cc1plus fan-out) and thrashes 16 GB into the OOM zone.
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
export PATH="$VENV_DIR/bin:$PATH"

# aarch64 wheels ship the Parakeet runtime surface: the standalone
# fd-protocol ANE worker (mlx/bin/mlx-omarchy-ane-worker) beside the
# pinned island bundles and strict libane under share/mlx-omarchy/. The
# worker only compiles under MLX_OMARCHY_ANE_DEVICE, and that flag
# builds nothing on other architectures (no libane surface).
case "$(uname -m)" in
  aarch64|arm64)
    export CMAKE_ARGS="$CMAKE_ARGS -DMLX_OMARCHY_ANE_DEVICE=ON"
    ;;
esac

"$venv_python" -m pip wheel --no-build-isolation --no-deps \
  --wheel-dir "$STAGE_DIR" "$WORK_DIR/mlx"

shopt -s nullglob
wheels=("$STAGE_DIR"/mlx_omarchy-*.whl)
shopt -u nullglob
if [[ ${#wheels[@]} -ne 1 ]]; then
  echo "expected exactly one mlx_omarchy wheel in $STAGE_DIR, found ${#wheels[@]}" >&2
  exit 1
fi
wheel="${wheels[0]}"
if [[ $DIAGNOSTICS -eq 1 ]]; then
  echo "== diagnostics staging =="
  # The wheel must carry the profiling harness (the getenv literal only
  # exists when MLX_OMARCHY_GPU_PROFILING was ON) and the info tool. The
  # tool binary is staged from the wheel itself so the asset matches the
  # artifact byte for byte.
  python3 - "$wheel" "$STAGE_DIR" <<'EOF'
import sys, zipfile
wheel, dist = sys.argv[1], sys.argv[2]
has_profile = False
tool = None
with zipfile.ZipFile(wheel) as zf:
    for name in zf.namelist():
        data = zf.read(name)
        if not has_profile and b"MLX_OMARCHY_GPU_PROFILE" in data:
            has_profile = True
        if name.endswith("bin/mlx-omarchy-info"):
            tool = data
if not has_profile:
    sys.exit("diagnostics wheel was built with the profiling harness compiled OUT")
if tool is None:
    sys.exit("diagnostics wheel does not ship mlx/bin/mlx-omarchy-info")
with open(f"{dist}/mlx-omarchy-info", "wb") as fh:
    fh.write(tool)
EOF
  chmod 755 "$STAGE_DIR/mlx-omarchy-info"
  echo "[receipt] profiling harness: compiled IN (MLX_OMARCHY_GPU_PROFILE literal found in wheel)"
  echo "[receipt] staged tool: $STAGE_DIR/mlx-omarchy-info"
fi

# The ANE worker compiles inside this build, so its digest is knowable only
# after the wheel exists, and it is NOT byte-reproducible across releases
# (v0.7.22 ships 7fe5b720…, v0.7.31 f4562eff…, both 161744 B) — a fixed
# binary-sha pin would be a lie. Stamp the built worker's sha256 into the
# shipped pin (assets.worker), fix the RECORD line, then re-verify the
# finished wheel with the same stdlib checker the recipe and install.sh run.
echo "== stamp worker pin =="
python3 "$ROOT/scripts/stamp_worker_pin.py" "$wheel"

echo "== verify finished wheel =="
VERIFY_DIR="$WORK_DIR/verify-wheel"
rm -rf "$VERIFY_DIR"
python3 - "$wheel" "$VERIFY_DIR" <<'EOF'
import sys, zipfile
wheel, dest = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(wheel) as zf:
    names = zf.namelist()
    workers = [name for name in names if name.endswith("bin/mlx-omarchy-ane-worker")]
    configs = [name for name in names if name.endswith("lib/tmpfiles.d/mlx-omarchy-ane.conf")]
    if wheel.endswith(("_aarch64.whl", "_arm64.whl")) or workers:
        if len(workers) != 1 or len(configs) != 1:
            sys.exit("wheel does not contain exactly one ANE worker and tmpfiles policy")
    for name in zf.namelist():
        prefix = "/" + name
        if "/mlx/bin/" in prefix or "/mlx/share/mlx-omarchy/" in prefix:
            zf.extract(name, dest)
EOF
python3 "$ROOT/scripts/verify_runtime_assets.py" \
  "$VERIFY_DIR/mlx/share/mlx-omarchy/parakeet-1"


echo "== vendor CPU BLAS (openblas soname isolation) =="
# libmlx.so links the system OpenBLAS through the bare soname
# libopenblas.so.0, and torch CPU wheels ship a different library under
# the same soname: whichever loads first serves both, and mlx-first
# breaks torch with "undefined symbol: sbgemm_". Vendoring a
# content-hashed copy next to libmlx.so (RUNPATH $ORIGIN) gives each
# library its own BLAS; see scripts/openblas_isolation.py. The PKGBUILD
# is unaffected: it builds from source against the system openblas it
# already declares.
if ! command -v patchelf >/dev/null 2>&1; then
  "$venv_python" -m pip install patchelf
fi
python3 "$ROOT/scripts/openblas_isolation.py" vendor "$wheel"
python3 "$ROOT/scripts/openblas_isolation.py" check-layout "$wheel"
python3 "$ROOT/scripts/openblas_isolation.py" check "$wheel"
python3 "$ROOT/scripts/wheel_symbol_closure.py" "$wheel"

echo "== mlx distribution alias =="
# The wheel installs the `mlx` module but registers only the
# `mlx-omarchy` dist-info, so importlib.metadata.version("mlx") raised
# PackageNotFoundError for version-probing consumers (songe's
# trainability probe; omarchy-mlx#566). PEP 427 allows only one
# dist-info per wheel, so emit a companion metadata-only
# `mlx-<ver>-py3-none-any.whl` next to it; standalone pip/uv users
# install both.
python3 "$ROOT/scripts/mlx_dist_alias.py" \
  --emit-wheel "$wheel" --out "$STAGE_DIR"

# Every artifact is now final: publish to dist/ in one move so consumers
# only ever observe finished wheels (see STAGE_DIR above).
echo "== publish dist/ =="
mv "$STAGE_DIR"/* "$DIST_DIR"/
rmdir "$STAGE_DIR"
wheel="$DIST_DIR/$(basename "$wheel")"

echo "== receipt =="
echo "[receipt] wheel: $wheel"
echo "[receipt] size: $(stat -c '%s' "$wheel") bytes"
echo "[receipt] sha256: $(sha256sum "$wheel" | cut -d' ' -f1)"
echo "[receipt] source commit: $(git -C "$ROOT" rev-parse --short=7 HEAD 2>/dev/null || echo unknown)"
cat <<'GATE'
[receipt] NEXT STEP - do not skip: after you upload this wheel to a
[receipt] release, verify the UPLOADED asset with
[receipt]   python3 scripts/verify-release-assets.py <tag>
[receipt] It must print VERIFIED before the release is announced as
[receipt] usable. See docs/release.md. A local build check does not
[receipt] verify what users download.
GATE
