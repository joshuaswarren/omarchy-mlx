#!/usr/bin/env bash
# Strict mode first: tests/test_shell_strict_mode.py requires it within the
# first 30 lines of every tracked .sh.
set -euo pipefail
# G24 hardware leg body, called by .github/workflows/g24-egpu-bench.yml as
#
#   bash scripts/ci/g24_leg.sh build   # CPU work only: overlay venv + pinned mlx wheel; no GPU, no lock
#   flock -n -E 75 /tmp/m1-gpu.lock bash scripts/ci/g24_leg.sh bench
#
# The file exists so the leg body can contain single quotes (python -c,
# apostrophes in comments) without ending a bash -c block: at c5c86b7fca
# the inline body's first apostrophe terminated the quoted text and the
# benchmark ran OUTSIDE the host GPU lock.
#
# Phases:
#   build  Create $RUNNER_TEMP/g24-venv, then build the mlx wheel from THIS
#          checkout (mlx.lock pin + overlay + patch series, the same recipe
#          as scripts/build-wheel.sh) and install it into the overlay venv.
#          This is what fixes #3226 without touching the serving venv: the
#          serving build (6d50a472c, 2026-12-05) predates mx.fast.stq_decode
#          (#3048), so the leg no longer borrows mlx from it. The serving
#          venv is only ever read: its site-packages stay appended behind
#          the overlay venv's own packages (the _g24-parent-site.pth file)
#          for numpy and friends, and its share tree supplies the
#          hash-checked parakeet whole-encoder bundle the wheel build
#          refuses to build without. The #3232 refusal ("Check the
#          interpreter" contract) now asserts mx.fast.stq_decode on the
#          overlay venv's OWN mlx — the one the leg will actually run — and
#          still exits 3 when it is missing. $RUNNER_TEMP is per-run, so a
#          failed build leaves nothing behind.
#   bench  Run the benchmark with the built overlay venv; the caller holds
#          the host GPU lock. Re-asserts the overlay mlx and the #3232
#          refusal right before the GPU work.
#
# G24_LEG_BENCH_ONLY=1 (offline contract tests): skip the venv and build
# entirely and run the benchmark invocation alone with $LEG_PYTHON, which
# the tests point at a stub interpreter.
#
# Environment (exported by the workflow steps): LEG_PYTHON, LEG_CYCLES,
# LEG_TOKENS, RUNNER_TEMP, HF_HUB_OFFLINE, MLX_OMARCHY_DFLASH2_KERNELS.
# The current directory must be the repo checkout.

require_env() {
  [[ -f scripts/spec_quant_abba.py ]] || {
    echo "g24 leg: run from the repo checkout (scripts/spec_quant_abba.py not found)" >&2
    exit 4
  }
  [[ -n "${LEG_PYTHON:-}" && -n "${RUNNER_TEMP:-}" ]] || {
    echo "g24 leg: LEG_PYTHON and RUNNER_TEMP are required" >&2
    exit 4
  }
  [[ -x "$LEG_PYTHON" ]] || {
    echo "g24 leg: LEG_PYTHON is not an executable interpreter: $LEG_PYTHON" >&2
    exit 4
  }
  # Absolute WITHOUT following the final symlink (Kilo review 2026-12-31;
  # run 53003156081): the serving venv's bin/python is a symlink to the base
  # interpreter, and only the invoked path makes Python pick up the venv's
  # pyvenv.cfg and site-packages. readlink -f turned it into the bare system
  # python, which imports no mlx; dirname/pwd keeps it absolute but intact.
  LEG_PYTHON="$(cd "$(dirname "$LEG_PYTHON")" && pwd)/$(basename "$LEG_PYTHON")"
}

run_benchmark() { # interpreter cycles tokens
  "$1" scripts/spec_quant_abba.py \
    --cycles "$2" --tokens "$3" \
    --rule-target --bootstrap 10000 \
    --out "$OUT_DIR/result.json"
}

# G24 per-step acceptance + divergence, on the fixed 2048-token prompt. Runs
# on the argmax-exact rule target: arm S (BF16 through DFlash2) must be
# token-exact against plain BF16, so arm Q's divergence measures the mixed
# weights and not the draft/verify loop. Exit 4 is a recorded negative
# result, so it must not stop the receipt upload.
run_profile() { # interpreter
  local rc=0
  # 1024 steps, not 64: a 64-token stream resolves divergence no finer than
  # 1.56%, so it cannot express a 0.1% ceiling at all.
  "$1" scripts/spec_acceptance_profile.py \
    --prompt-tokens 2048 --steps 1024 --rule-target \
    --out "$OUT_DIR/profile.json" || rc=$?
  # Exit 5 is a defect in the draft/verify loop (arm S diverged from plain
  # BF16 on identical weights). That is a broken build, never a recorded
  # negative result, so the leg fails on it. Exit 4 is only the quantized
  # arm over the ceiling, which is a real measurement worth recording.
  if [ "$rc" -eq 4 ]; then
    echo "g24 leg: profile recorded a quantization divergence outside the ceiling (negative result)" >&2
    return 0
  fi
  if [ "$rc" -eq 5 ]; then
    echo "g24 leg: profile found the speculative path is not token-exact; failing the leg" >&2
  fi
  return "$rc"
}

# The #3232 pre-flight contract, now against the mlx the leg actually runs:
# refuse (exit 3, in seconds, with the reason) any mlx build that predates
# mx.fast.stq_decode (#3048), before the GPU is touched.
require_stq_decode() { # interpreter
  "$1" -c 'import mlx.core as mx; print("mlx", mx.__version__, mx.default_device()); assert hasattr(mx.fast, "stq_decode"), "this mlx build predates mx.fast.stq_decode (#3048); the leg must build its wheel from a pinned commit that includes it"' || {
    echo "interpreter $1 has no usable mlx (or no mx.fast.stq_decode)" >&2
    exit 3
  }
}

# The measurement must run the overlay venv's own mlx, not the serving copy
# that rides behind it on sys.path.
require_mlx_from_venv() { # interpreter venv
  "$1" -c 'import sys, mlx.core; venv = sys.argv[1]; assert mlx.core.__file__.startswith(venv), "mlx is not from the overlay venv: " + mlx.core.__file__' "$2"
}

build_phase() {
  for tool in git patch cmake ninja python3; do
    command -v "$tool" >/dev/null 2>&1 || {
      echo "g24 leg build: missing build tool '$tool' (install it on the runner, e.g. sudo pacman -S --needed cmake ninja patch)" >&2
      exit 4
    }
  done

  OUT_DIR="$RUNNER_TEMP/g24"
  mkdir -p "$OUT_DIR"
  VENV="$RUNNER_TEMP/g24-venv"
  rm -rf "$VENV"
  "$LEG_PYTHON" -m venv "$VENV"
  SP="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  PARENT_SITE="$("$LEG_PYTHON" -c 'import mlx.core, os; print(os.path.dirname(os.path.dirname(mlx.core.__file__)))')"
  printf '%s\n' "$PARENT_SITE" > "$SP/_g24-parent-site.pth"
  # The version the 0.32 patch series and its tests pin
  # (tests/test_apply_mlxlm_series.py VERSIONS); mlx-lm 0.32.x release builds
  # drift from the series and must not be patched.
  "$VENV/bin/python" -m pip install --no-deps --quiet "mlx-lm==0.32.0"
  # The harness builds its random-init Inkling-2 through the shared
  # test fixture (tests.test_mlx_lm_inkling2_load), whose module top level
  # imports pytest. The serving venv is a runtime venv and carries no test
  # dependency, so the overlay venv installs pytest itself (run 52943695237:
  # ModuleNotFoundError: No module named 'pytest'). Numeric packages are not
  # installed here on purpose: numpy and friends resolve to the parent
  # serving venv, the exact versions the fleet serves with.
  "$VENV/bin/python" -m pip install --quiet pytest
  bash scripts/apply-mlx-lm-patches.sh "$VENV"

  # The pinned mlx wheel: build-wheel.sh is the U5 packaging gate (pinned
  # mlx.lock tarball + overlay + patches, vendored BLAS, pin stamping). The
  # parakeet whole-encoder bundle is hash-checked against the runtime pin;
  # take it from the serving install's share tree, whose bytes are the
  # published pin (unchanged since v0.7.58) — no download, and a wrong or
  # stale bundle is still refused.
  BUNDLE="$PARENT_SITE/mlx/share/mlx-omarchy/parakeet-1/bundles/parakeet-encoder-whole"
  [[ -f "$BUNDLE/manifest.json" && -f "$BUNDLE/program-0.anec" ]] || {
    echo "g24 leg build: parakeet whole-encoder bundle not found under the serving install ($BUNDLE);" >&2
    echo "  supply the pinned bundle another way via MLX_OMARCHY_WHOLE_BUNDLE_DIR (packaging/stage-whole-bundle.sh)" >&2
    exit 4
  }

  SRC_COMMIT="$(git rev-parse HEAD)"
  # shellcheck source=/dev/null
  source mlx.lock
  echo "g24 leg: building the pinned mlx wheel from source commit $SRC_COMMIT (mlx.lock pins upstream mlx $MLX_VERSION at $MLX_COMMIT)"
  # PATH keeps the serving venv's python3 first so the wheel's ABI tag
  # (cp314) matches the overlay venv that will install it.
  MLX_OMARCHY_WHOLE_BUNDLE_DIR="$BUNDLE" PATH="$(dirname "$LEG_PYTHON"):$PATH" \
    bash scripts/build-wheel.sh
  shopt -s nullglob
  wheels=("$PWD"/dist/mlx_omarchy-*.whl "$PWD"/dist/mlx-[0-9]*.whl)
  shopt -u nullglob
  [[ ${#wheels[@]} -eq 2 ]] || {
    echo "g24 leg build: expected the mlx_omarchy wheel and its mlx metadata alias in dist/, found ${#wheels[*]}" >&2
    exit 4
  }
  echo "g24 leg: installing ${wheels[*]}"
  sha256sum "${wheels[@]}"
  "$VENV/bin/python" -m pip install --quiet --no-deps --force-reinstall "${wheels[@]}"

  # The overlay venv now carries its own mlx; it must shadow the parent
  # site AND expose mx.fast.stq_decode (#3226 closed by the build, #3232's
  # refusal kept as the gate).
  require_mlx_from_venv "$VENV/bin/python" "$VENV"
  require_stq_decode "$VENV/bin/python"
  "$VENV/bin/python" scripts/mlx_provenance.py
  echo "g24 leg: overlay venv carries the pinned mlx build from commit $SRC_COMMIT (mx.fast.stq_decode present); serving venv untouched"
}

bench_phase() {
  OUT_DIR="$RUNNER_TEMP/g24"
  VENV="$RUNNER_TEMP/g24-venv"
  [[ -x "$VENV/bin/python" ]] || {
    echo "g24 leg: overlay venv missing under $RUNNER_TEMP; run the build phase first" >&2
    exit 4
  }
  require_mlx_from_venv "$VENV/bin/python" "$VENV"
  require_stq_decode "$VENV/bin/python"
  # The benchmark must measure the overlay venv's patched mlx_lm.
  "$VENV/bin/python" -c 'import sys, mlx.core, mlx_lm; venv = sys.argv[1]; assert mlx_lm.__file__.startswith(venv), "mlx_lm is not from the overlay venv: " + mlx_lm.__file__; print("mlx:", mlx.core.__file__); print("mlx_lm:", mlx_lm.__file__)' "$VENV"

  run_benchmark "$VENV/bin/python" "$LEG_CYCLES" "$LEG_TOKENS"
  run_profile "$VENV/bin/python"
}

g24_leg_main() {
  local phase="${1:-all}"
  require_env
  if [[ "${G24_LEG_BENCH_ONLY:-0}" == 1 ]]; then
    # Offline contract tests run the benchmark invocation alone against a
    # stub interpreter; the hardware leg builds the overlay venv first.
    OUT_DIR="$RUNNER_TEMP/g24"
    mkdir -p "$OUT_DIR"
    run_benchmark "$LEG_PYTHON" "$LEG_CYCLES" "$LEG_TOKENS"
    run_profile "$LEG_PYTHON"
    return 0
  fi
  case "$phase" in
    build) build_phase ;;
    bench) bench_phase ;;
    all)   build_phase; bench_phase ;;
    *) echo "usage: g24_leg.sh [build|bench|all] (or G24_LEG_BENCH_ONLY=1)" >&2; exit 4 ;;
  esac
}

# Sourcing (offline tests import require_stq_decode) must not run the leg.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  g24_leg_main "$@"
fi
