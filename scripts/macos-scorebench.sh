#!/bin/bash
# Run the score_bench decode + prefill measurement on macOS with the stock
# upstream mlx stack (Metal backend): two models at pinned Hugging Face
# revisions, the pinned prompt corpus, and the same flags used by the
# Linux score_bench rows. Prints one CARD-ROW line per model plus a JSON
# result file per model for the Linux-vs-macOS comparison.
#
# score_bench.py and prompts.jsonl are fetched from this repository at a
# pinned commit and verified by sha256 before use.
#
# Requirements: macOS on Apple Silicon, python3 (Command Line Tools),
# network access to huggingface.co. Everything is written under a fresh
# scratch directory; nothing is installed system-wide.
#
# Usage: bash scripts/macos-scorebench.sh
set -euo pipefail

WORK=$(mktemp -d -t macos-scorebench)
mkdir -p "$WORK/bench"
echo "Work: $WORK"

[ "$(uname -s)" = Darwin ] || { echo "must run on macOS (uname -s = $(uname -s))" >&2; exit 1; }
[ "$(uname -m)" = arm64 ] || { echo "must run on Apple Silicon (uname -m = $(uname -m))" >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 not found - install Command Line Tools (xcode-select --install)" >&2; exit 1; }

# A neutral environment: no omarchy or Vulkan variables may leak into the
# stock upstream stack.
for v in $(env | grep -oE '^(MLX_OMARCHY[A-Z_]*|VK_[A-Z_]+|VULKAN_[A-Z_]+)=' | tr -d '='); do
  unset "$v" 2>/dev/null || true
done
# The scrub above must leave no omarchy knob behind, or the macOS number
# is not the stock-upstream number the Linux row is set against.
if env | grep -qE '^MLX_OMARCHY[A-Z_]*='; then
  echo "an MLX_OMARCHY variable survived the scrub: $(env | grep -oE '^MLX_OMARCHY[A-Z_]*' | tr '\n' ' ')" >&2
  exit 1
fi

# ---- payloads: fetched at a pinned commit, verified by sha256 ----------
PIN=5f17af139086bc8f64be7348d7a058e4c09b57e2
BASE="https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/$PIN/receipts/2026-10-09-linux-vs-macos"
curl -fsSL "$BASE/score_bench.py" -o "$WORK/score_bench.py"
curl -fsSL "$BASE/prompts.jsonl" -o "$WORK/prompts.jsonl"

sha_file() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
CSHA=$(sha_file "$WORK/prompts.jsonl")
[ "$CSHA" = 9299a3b2fc136a4c0c355f9ad3e211be81823a5fb9eeadbc2e6608fb3e5718a0 ] \
  || { echo "prompts corpus sha256 mismatch: $CSHA" >&2; exit 1; }
SSHA=$(sha_file "$WORK/score_bench.py")
[ "$SSHA" = 5f39ff96f4ca83c1f965c645488ee56a2c144948376e2134ef56c7acbd6c6ebb ] \
  || { echo "score_bench sha256 mismatch: $SSHA" >&2; exit 1; }

# ---- venv + pinned deps -------------------------------------------------
python3 -m venv "$WORK/.venv"
PY="$WORK/.venv/bin/python3"
echo "installing mlx-lm==0.31.3 (the same mlx-lm release as the Linux rows; resolves stock mlx)..."
"$PY" -m pip install -q 'mlx-lm==0.31.3' 'transformers[sentencepiece]==5.16.1' huggingface_hub

# ---- the two pinned model revisions -------------------------------------
declare -a MODELS=(
  "SiddhJagani/Qwen3.8-2B-mlx-4Bit|0867d98bfb174b042d88461c0e7c97b86b34b381"
  "mlx-community/Qwen3-4B-Instruct-2507-4bit|50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
)

for entry in "${MODELS[@]}"; do
  repo="${entry%%|*}"; rev="${entry##*|}"
  base=$(basename "$repo")
  out="$WORK/bench/macos-$base.json"
  echo "== $repo @ ${rev:0:12} =="
  snap=$("$PY" - "$repo" "$rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))
PY
)
  "$PY" "$WORK/score_bench.py" --model "$snap" --prompts "$WORK/prompts.jsonl" \
    --label "macos-$base" --out "$out" \
    --warmup 2 --decode-new 64 --decode-limit 5 --decode-passes 2 \
    --pf-tokens 512 --pf-reps 5
done

echo
"$PY" - "$WORK" <<'PY'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/bench/macos-*.json")):
    d = json.load(open(f))
    print("CARD-ROW %s | %s | %s | decode %.2f tok/s (n=%d sd %.2f) | prefill %.2f tok/s | peak %.2f GB | digest %s" % (
        d["label"], d["env"]["mlx_dist"], d["env"]["platform"].split("-")[0],
        d["decode_tok_s"]["median"], d["decode_tok_s"]["n"], d["decode_tok_s"]["stdev"],
        d["prefill_tok_s"]["median"], d["peak_mem_gb"] or -1, d["decode_digest"][:16]))
PY
