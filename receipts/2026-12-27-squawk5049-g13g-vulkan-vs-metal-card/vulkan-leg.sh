#!/usr/bin/env bash
# vulkan-leg.sh — the Linux/Vulkan leg of the Vulkan-vs-Metal parity card.
#
# Runs the card cell (scripts/wheel_card_row.py: ctx 512, decode 128 greedy
# tokens, single-forward prefill, 1 discarded warm-up + 5 timed runs, SHA-256
# of the greedy ids per run) for the two pinned 4-bit models on whatever mlx
# is importable in the installed omarchy-mlx venv, under the host's GPU lock,
# and records the environment a reader needs to judge the numbers.
#
# The macOS/Metal twin of the same cell is scripts/m3_macos_baseline.py; the
# pair is checked and turned into bench-rows lines by m3_compare_card.py.
#
# Usage (on the Apple Silicon Linux host):
#   REPO=/path/to/omarchy-mlx-checkout OUT=/path/to/out bash vulkan-leg.sh
# Environment overrides: VENV_PY (python with mlx + mlx-lm), MACHINE (card
# "Machine" column), MODELS (default "2b 4b"), CTX (default 512),
# HF_HOME (model cache; the default keeps downloads inside WORK/hf).
set -euo pipefail

# One GPU owner per physical host: re-exec under the lock.
if [[ "${1:-}" != "--locked" ]]; then
  exec flock -w 900 /tmp/m1-gpu.lock "$0" --locked
fi

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$WORK/omarchy-mlx}"
OUT="${OUT:-$WORK/out}"
VENV_PY="${VENV_PY:-/usr/lib/omarchy-mlx/venv/bin/python}"
MACHINE="${MACHINE:-13-inch M1 MacBook Pro (8-core GPU)}"
MODELS="${MODELS:-2b 4b}"
CTX="${CTX:-512}"
export MLX_OMARCHY_DEFER_TOKENS=0
export HF_HOME="${HF_HOME:-$WORK/hf}"
mkdir -p "$OUT"
cd "$REPO"

env_line() {
  echo "== $1 $(date -u +%FT%TZ)"
  echo "boot_id=$(cat /proc/sys/kernel/random/boot_id)"
  echo "kernel=$(uname -r) os=$(. /etc/os-release && echo "$PRETTY_NAME")"
  echo "mesa=$(pacman -Q mesa-aurora 2>/dev/null | cut -f2- | cut -d' ' -f2 || echo unknown)"
  echo "icd_pkg=$(pacman -Q omarchy-mlx-vulkan 2>/dev/null | cut -f2- | cut -d' ' -f2 || echo unknown)"
  echo "mlx_pkg=$(pacman -Q omarchy-mlx 2>/dev/null | cut -f2- | cut -d' ' -f2 || echo unknown)"
  echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
  echo "power_profile=$(powerprofilesctl get 2>/dev/null || echo unknown)"
  echo "harness_commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
  echo "uptime:$(uptime | sed 's/.*up/ up/')"
  echo "gpu_users:$(fuser /dev/dri/renderD* 2>/dev/null | tr -s ' ' | cut -c1-240)"
  echo "mlx_vk_env:$(env | grep -E '^(MLX|VK_|VULKAN)' | sort | tr '\n' ' ' | cut -c1-400)"
  for h in /sys/class/hwmon/hwmon*; do
    n=$(cat "$h/name" 2>/dev/null || continue)
    for t in "$h"/temp*_input; do
      [[ -e "$t" ]] || continue
      l=$(cat "${t%_input}_label" 2>/dev/null || basename "${t%_input}")
      printf 'temp: %s/%s=%s.%sC\n' "$n" "$l" "$(( $(cat "$t") / 1000 ))" "$(( ($(cat "$t") % 1000) / 100 ))"
    done
  done
}

serve_metrics() {
  # Serving-quiescence evidence: the counters of the resident llama-server
  # (a Vulkan process on this host) must not move across the leg.
  curl -s -m 4 http://127.0.0.1:8095/metrics 2>/dev/null \
    | grep -E '^llamacpp:(prompt_tokens_total|tokens_predicted_total|requests_processing|requests_deferred|n_busy_slots)' \
    | tr '\n' ' ' || true
}

{
  env_line "vulkan leg start"
  echo "llama_metrics_before: $(serve_metrics)"
} | tee "$OUT/leg-env.txt"

echo "venv_python: $($VENV_PY -c 'import sys; print(sys.executable)')"
echo "venv_mlx_lm: $($VENV_PY -c 'import importlib.metadata as m; print(m.version("mlx-lm"))')"
echo "venv_libmlx_sha256: $(sha256sum "$("$VENV_PY" -c 'import mlx.core as mx, os; print(os.path.join(os.path.dirname(os.path.realpath(mx.__file__)), "lib", "libmlx.so"))')" | cut -c1-64)"
# The provenance line: the loaded libmlx.so against the wheel RECORD, plus
# the harness commit. verified=match is required before any number is emitted.
"$VENV_PY" - <<'PY' 2>&1 | tee "$OUT/provenance.txt"
import sys
sys.path.insert(0, "scripts")
from mlx_provenance import installed_provenance, provenance_line
prov = installed_provenance()
print(provenance_line(prov))
sys.exit(0 if prov["verified"] == "match" else 3)
PY

rc=0
for m in $MODELS; do
  echo "== cell model=$m ctx=$CTX $(date -u +%FT%TZ)"
  "$VENV_PY" scripts/wheel_card_row.py --installed --machine "$MACHINE" \
    --model "$m" --ctx "$CTX" --out "$OUT" 2>&1 | tee "$OUT/card-$m-ctx$CTX.log" || rc=$?
  echo "cell model=$m exit=$rc"
  [[ $rc -eq 0 ]] || break
done

{
  echo "llama_metrics_after: $(serve_metrics)"
  env_line "vulkan leg end"
} | tee -a "$OUT/leg-env.txt"
exit "$rc"
