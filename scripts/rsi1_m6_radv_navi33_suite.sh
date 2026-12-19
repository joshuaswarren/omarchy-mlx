#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${OMX_PYTHON:-/usr/lib/omarchy-mlx/venv/bin/python}"
ABBA="${ABBA:-$HERE/defer_commit_abba.py}"
export MLX_DISABLE_COMPILE=${MLX_DISABLE_COMPILE:-1}
export MLX_OMARCHY_DEFER_TOKENS=${MLX_OMARCHY_DEFER_TOKENS:-0}
export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/radeon_icd.aarch64.json}
MODEL="${MODEL:-}"
PROMPT="${PROMPT:-}"
PROMPT_FILE="${PROMPT_FILE:-}"
OUT="${OUT:-$HOME/scratch/wG6-rsi1-m6/suite-$(date -u +%Y%m%dT%H%M%SZ)}"
CYCLES="${CYCLES:-5}"
TOKENS="${TOKENS:-32}"
if [[ -z "$MODEL" ]]; then echo "Set MODEL" >&2; exit 2; fi
if [[ -n "$PROMPT_FILE" ]]; then PROMPT="$(<"$PROMPT_FILE")"; fi
if [[ -z "$PROMPT" ]]; then echo "Set PROMPT or PROMPT_FILE" >&2; exit 2; fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/suite.log") 2>&1
echo "=== rsi1_m6_radv_navi33_suite ==="
"$PY" -c "import mlx.core as mx; print('mlx', mx.__version__)" || true
run_phase() {
  local name=$1; shift
  echo ""; echo "=== PHASE $name ==="
  "$PY" "$ABBA" --model "$MODEL" --prompt "$PROMPT" --tokens "$TOKENS" --cycles "$CYCLES" "$@" | tee "$OUT/${name}.txt"
}
run_phase sdpa-online --arm-env MLX_OMARCHY_SDPA_ONLINE --a unset --b 1
run_phase prefill-rows4 --arm-env MLX_OMARCHY_QMM_FMA_R4_MAX_M --a 0 --b 32
echo "=== DONE ==="
