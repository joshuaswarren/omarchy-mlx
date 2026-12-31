#!/usr/bin/env bash
# G24 hardware leg body, called by .github/workflows/g24-egpu-bench.yml as
#
#   flock -n -E 75 /tmp/m1-gpu.lock bash scripts/ci/g24_leg.sh
#
# The file exists so the leg body can contain single quotes (python -c,
# apostrophes in comments) without ending a bash -c block: at c5c86b7fca
# the inline body's first apostrophe terminated the quoted text and the
# benchmark ran OUTSIDE the host GPU lock.
#
# Environment (exported by the workflow step): LEG_PYTHON, LEG_CYCLES,
# LEG_TOKENS, RUNNER_TEMP, HF_HUB_OFFLINE, MLX_OMARCHY_DFLASH2_KERNELS.
# The current directory must be the repo checkout.
set -euo pipefail

[[ -f scripts/spec_quant_abba.py ]] || {
  echo "g24 leg: run from the repo checkout (scripts/spec_quant_abba.py not found)" >&2
  exit 4
}
[[ -n "${LEG_PYTHON:-}" && -n "${RUNNER_TEMP:-}" ]] || {
  echo "g24 leg: LEG_PYTHON and RUNNER_TEMP are required" >&2
  exit 4
}

OUT_DIR="$RUNNER_TEMP/g24"
mkdir -p "$OUT_DIR"

run_benchmark() { # interpreter cycles tokens
  "$1" scripts/spec_quant_abba.py \
    --cycles "$2" --tokens "$3" \
    --rule-target --bootstrap 10000 \
    --out "$OUT_DIR/result.json"
}

# Offline contract tests run the benchmark invocation alone against a stub
# interpreter; the hardware leg always builds the overlay venv first.
if [[ "${G24_LEG_BENCH_ONLY:-0}" == 1 ]]; then
  run_benchmark "$LEG_PYTHON" "$LEG_CYCLES" "$LEG_TOKENS"
  exit 0
fi

# Runner-local overlay venv over the serving venv's site-packages: a .pth
# file appends the serving venv (where the omarchy Metal mlx build lives)
# AFTER this venv's own site-packages, so the pinned, fully patched mlx-lm
# below shadows the serving copy while mlx resolves to the Metal build. The
# serving venv itself is not written by this leg, and a run that fails
# mid-repair leaves nothing behind ($RUNNER_TEMP is per-run). (An earlier
# sudo repair pass on run 52922611041 did modify the serving venv; that
# path is gone.)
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

# The benchmark must measure the overlay venv's patched mlx_lm, with mlx
# resolving to the Metal build through the parent site.
"$VENV/bin/python" -c 'import sys, mlx.core, mlx_lm; venv = sys.argv[1]; assert mlx_lm.__file__.startswith(venv), "mlx_lm is not from the overlay venv: " + mlx_lm.__file__; print("mlx:", mlx.core.__file__); print("mlx_lm:", mlx_lm.__file__)' "$VENV"

run_benchmark "$VENV/bin/python" "$LEG_CYCLES" "$LEG_TOKENS"
