#!/usr/bin/env bash
# metal-leg.sh — the macOS/Metal leg of the Vulkan-vs-Metal parity card.
#
# Self-contained on purpose: it is delivered over ssh stdin while the Mac sits
# in a macOS comparison window (one-shot next boot), fetches the two harness
# files at a pinned commit and verifies them by sha256 before use, and installs
# nothing system-wide. It runs the card's macOS twin (scripts/
# m3_macos_baseline.py: same ctx, same prompt, same decode budget, 1 discarded
# warm-up + 5 timed runs, SHA-256 of the greedy ids per run) on the stock
# upstream stack, so m3_compare_card.py can pair it with the Vulkan leg.
#
# Usage (from the controller, while the Mac is in macOS):
#   ssh <mac> 'bash -s' < metal-leg.sh
# then end the window the way the window tool expects:
#   ssh <mac> 'touch ~/w7k-window-done'
#
# Results: out/*.json beside the log lines, and a base64 tar of out/ between
# B64-BEGIN/B64-END markers, so the controller holds the cells before the
# return reboot. Overrides: WORK, MODELS (default "2b 4b"), CTX (512),
# DECODE_TOKENS (128), MLX_PIN (stock mlx version; default: the upstream
# version the Vulkan wheel is built from), MLX_LM_PIN (0.31.3).
set -euo pipefail

PIN=6728bee2ffbe626c511e2f370c094f65564c9212   # harness commit, joshuaswarren/omarchy-mlx
RAW="https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/$PIN"
WORK="${WORK:-$HOME/squawk-5049-g11-metal}"
OUT="$WORK/out"
MODELS="${MODELS:-2b 4b}"
CTX="${CTX:-512}"
DECODE_TOKENS="${DECODE_TOKENS:-128}"
MLX_PIN="${MLX_PIN:-0.32.4}"
MLX_LM_PIN="${MLX_LM_PIN:-0.31.3}"

[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] \
  || { echo "need macOS on Apple Silicon (uname -sm = $(uname -sm))" >&2; exit 2; }
command -v python3 >/dev/null || { echo "need python3 (Xcode CLT)" >&2; exit 2; }
command -v curl >/dev/null || { echo "need curl" >&2; exit 2; }

# A neutral environment: no omarchy or Vulkan knob may reach the stock stack.
for v in $(env | grep -oE '^(MLX_OMARCHY[A-Z_]*|VK_[A-Z_]+|VULKAN_[A-Z_]+)=' | tr -d '='); do
  unset "$v" 2>/dev/null || true
done
if env | grep -qE '^(MLX_OMARCHY|VK_|VULKAN_)[A-Z_]*='; then
  echo "a knob survived the scrub: $(env | grep -oE '^(MLX_OMARCHY|VK_|VULKAN_)[A-Z_]*' | tr '\n' ' ')" >&2
  exit 1
fi

mkdir -p "$WORK/harness" "$OUT"
cd "$WORK"
# Two 4-bit snapshots (about 3.5 GB) plus a venv: refuse before filling a disk.
free_gb=$(df -g "$WORK" | awk 'NR==2{print $4}')
(( free_gb >= 8 )) || { echo "need 8 GB free under $WORK, have ${free_gb} GB" >&2; exit 2; }

# ---- harness at the pinned commit, verified by sha256 -------------------
fetch() { # $1=path in the repo  $2=sha256
  curl -fsSL "$RAW/$1" -o "harness/$(basename "$1")"
  echo "$2  harness/$(basename "$1")" | shasum -a 256 -c -
}
fetch scripts/m3_macos_baseline.py ee19ded4fdae7fe3dbec1457b253aa6d2a5751b7224118410efb3340fb428213
fetch scripts/m3_compare_card.py    85c0348282d7ad612a1685ad6c516a50e00d45906929485cad013d29bc67d924

# ---- venv: stock upstream stack, pinned like the Linux leg -------------
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet "mlx==$MLX_PIN" "mlx-lm==$MLX_LM_PIN" \
    'transformers==5.16.1' huggingface_hub
fi
PY=.venv/bin/python

# ---- environment a reader needs ----------------------------------------
{
  echo "== metal leg start $(date -u +%FT%TZ)"
  echo "os=macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "chip=$(sysctl -n machdep.cpu.brand_string | tr -d ',')"
  echo "gpu_cores=$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2; exit}')"
  echo "boot_session=$(sysctl -n kern.bootsessionuuid)"
  echo "harness_commit=$PIN"
  echo "mlx=$("$PY" -m pip list 2>/dev/null | awk '/^(mlx|mlx-lm|transformers|huggingface-hub) /{printf "%s=%s ", $1, $2}')"
  echo "stock_stack=$("$PY" -c 'import importlib.metadata as m; print("mlx-omarchy" in {d.metadata["Name"] for d in m.distributions()})')"
  echo "device_info=$("$PY" -c 'import json, mlx.core as mx; print(json.dumps(mx.device_info(), sort_keys=True))' 2>&1 | cut -c1-600)"
  echo "uptime:$(uptime | sed 's/.*up/ up/')"
  echo "power:$(pmset -g batt 2>/dev/null | head -1 | sed 's/^ *//')"
  echo "thermal:$(pmset -g therm 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
} | tee "$OUT/leg-env.txt"

# ---- cells: the nonce dir is the window gate m3_macos_baseline.py checks
NONCE="$(openssl rand -hex 16)"
mkdir -m 700 "$HOME/.m2-window-$NONCE"
trap 'rm -rf "$HOME/.m2-window-$NONCE"' EXIT

rc=0
for m in $MODELS; do
  echo "== cell model=$m ctx=$CTX decode=$DECODE_TOKENS $(date -u +%FT%TZ)"
  "$PY" harness/m3_macos_baseline.py "$OUT" "$m" --nonce "$NONCE" \
    --ctx "$CTX" --decode-tokens "$DECODE_TOKENS" --fetch \
    2>&1 | tee "$OUT/cell-$m-ctx$CTX.log" || rc=$?
  echo "cell model=$m exit=$rc"
  [[ $rc -eq 0 ]] || break
done

# ---- results travel in the log before the return reboot ----------------
echo "B64-BEGIN"
tar -czf - -C "$WORK" out | base64
echo "B64-END"
echo "METAL-LEG-DONE rc=$rc $(date -u +%FT%TZ)"
exit "$rc"
