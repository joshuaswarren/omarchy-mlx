#!/usr/bin/env bash
# m5-macos-baseline.sh — Apple M5 Max macOS baseline for the MLX/NAX
# decode+prefill harness, one command.
#
# Runs the same harness the M5 Max Linux run uses
# (scripts/bench_nax_decode_prefill.py) on stock macOS MLX (Metal) with the
# same model, prompt tiler, context sizes and pinned decode length, so the
# macOS decode tok/s and prefill tok/s cells sit beside the Linux cells:
#   model: mlx-community/Qwen4-35B-A3B-4bit @ 8f55c0174eea (pinned snapshot)
#   ctx 128 and ctx 512, 128 greedy tokens, temp 0, seed 0, warmup 4
#   -> decode tok/s, prefill tok/s, prompt_tokens, ids_sha256_16 per rep
#   (the Linux reference digests live in the committed
#    receipts/2026-12-27-m5-max-nax-decode-prefill/ receipt and are pinned
#    here as EXPECT_*; a macOS run that returns a different digest is a real
#    divergence and must be flagged in the artifact, not only printed)
#
# Usage (macOS arm64, internet required for the first run):
#   curl -fsSL <url>/m5-macos-baseline.sh | bash
#   or: bash m5-macos-baseline.sh [--work DIR]
set -euo pipefail

WORK="${M5BL_WORK:-$HOME/scratch/m5-macos-baseline}"
PIN_REF="${M5BL_PIN_REF:-main}"
RAW="${M5BL_RAW:-https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/$PIN_REF}"
MODEL_REPO="mlx-community/Qwen4-35B-A3B-4bit"
MODEL_REV="8f55c0174eea7d6ee46ccaefdc1b59b219800209"
# Harness content pin (sha256 of bench_nax_decode_prefill.py). The ref only has to
# serve these bytes; the sha check refuses anything else. The Linux reference digests
# below are greedy token ids (same model, same tiled prompts), so they are independent
# of the harness bookkeeping and still match the run in
# receipts/2026-12-27-m5-max-nax-decode-prefill/.
HARNESS_SHA="${M5BL_HARNESS_SHA:-24488cc0b558157f1fef6511a37e928af9919d8f64c2c4f0ea19b30a8900a451}"
# Linux reference digests (the M5 Max Linux run in that receipt).
EXPECT_DIGEST_128="${M5BL_EXPECT_128:-3476b0832039ea64}"
EXPECT_DIGEST_512="${M5BL_EXPECT_512:-664437215b9a8987}"
CTX="128 512"
TOKENS=128
REPS=1

[ "$(uname -s)" = "Darwin" ] || { echo "need macOS (Darwin)"; exit 2; }
[ "$(uname -m)" = "arm64" ] || { echo "need Apple silicon (arm64)"; exit 2; }
command -v python3 >/dev/null || { echo "need python3 (Xcode CLT: xcode-select --install)"; exit 2; }
PYBIN=""
for p in python3.13 python3.12 python3.11 python3.10 python3; do
  command -v "$p" >/dev/null 2>&1 && { PYBIN="$p"; break; }
done
while [ "${1:-}" = "--work" ]; do WORK="$2"; shift 2; done
mkdir -p "$WORK/harness" "$WORK/out"
cd "$WORK"

echo "== m5-macos-baseline =="
echo "host: $(sysctl -n machdep.cpu.brand_string 2>/dev/null) | $(uname -srm)"
echo "work: $WORK"

# --- 1. harness (pinned files, sha-verified when a pin is set) ---
for f in bench_nax_decode_prefill.py bench_decode.py caps_sim_guard.py \
         mlx_provenance.py defer_tokens_guard.py; do
  curl -fsSL "$RAW/scripts/$f" -o "harness/$f"
done
if [ -n "$HARNESS_SHA" ]; then
  echo "$HARNESS_SHA  harness/bench_nax_decode_prefill.py" \
    | shasum -a 256 -c --status \
    || { echo "bench_nax_decode_prefill.py sha mismatch"; exit 3; }
  echo "harness: bench_nax_decode_prefill.py sha ${HARNESS_SHA:0:8} verified"
fi

# --- 2. venv ---
echo "python: $PYBIN ($($PYBIN --version 2>&1))"
[ -x venv/bin/python ] || "$PYBIN" -m venv venv
PY="$WORK/venv/bin/python"
"$PY" -m pip -q install --upgrade pip
"$PY" -m pip -q install mlx-lm huggingface_hub
"$PY" -m pip freeze > out/pip-freeze.txt 2>/dev/null || true
echo "pip: $("$PY" -m pip freeze | grep -iE '^(mlx|mlx-lm|mlx_lm|huggingface|tokenizers|numpy)' | tr '\n' ' ')"

# --- 3. model snapshot (pinned revision) ---
SNAP=$("$PY" - "$MODEL_REPO" "$MODEL_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2]))
PY
)
echo "model: $MODEL_REPO @ ${MODEL_REV:0:8} -> $SNAP"

# --- 4. harness run: decode + prefill tok/s per context ---
# Every replicate's harness exit status is recorded (the pipeline's status
# under pipefail, never tee's) and the summary below refuses a run with any
# nonzero exit or a short replicate count. The harness also enforces the
# device pin itself: an unread device name refuses instead of skipping.
echo "== harness: ctx $CTX, $TOKENS greedy tokens, $REPS rep(s) =="
: > out/m5-macos.ndjson
: > out/m5-macos-rep.rc
for i in $(seq 1 "$REPS"); do
  echo "-- replicate $i"
  rc=0
  "$PY" harness/bench_nax_decode_prefill.py --model "$SNAP" \
    --ctx $CTX --tokens "$TOKENS" --reps 1 \
    --require-device "Apple M5 Max" \
    --out out/m5-macos.ndjson \
    2>&1 | tee "out/m5-macos-rep$i.txt" || rc=$?
  echo "$rc" >> out/m5-macos-rep.rc
done

# --- 5. summary + digest check against the Linux reference ---
# Writes the result JSON first (the artifact of whatever ran), then exits 1
# if a replicate's harness exited nonzero or a context saw fewer rows than
# REPS; a partial run never reads as a successful one.
"$PY" - out/m5-macos.ndjson out/m5-macos-result.json \
  "$EXPECT_DIGEST_128" "$EXPECT_DIGEST_512" out/m5-macos-rep.rc "$REPS" <<'PY'
import json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1])
        if l.strip().startswith("{")]
if not rows:
    print("harness produced no result lines", file=sys.stderr); sys.exit(1)
rc_file, reps_wanted = sys.argv[5], int(sys.argv[6])
harness_rc = [int(l) for l in open(rc_file) if l.strip().lstrip("-").isdigit()]
cells = {}
for r in rows:
    ctx = r["ctx"]
    c = cells.setdefault(ctx, {"ctx": ctx, "prompt_tokens": r.get("prompt_tokens"),
                               "decode_tps": [], "prefill_tps": [],
                               "ids_sha256_16": set()})
    c["decode_tps"].append(r["decode_tps"])
    c["prefill_tps"].append(r["prefill_tps"])
    c["ids_sha256_16"].add(r.get("ids_sha256_16"))
res = {"arm": "m5-macos-baseline", "cells": [], "harness_rc": harness_rc,
       "reps_wanted": reps_wanted}
flags = []
for i, rc in enumerate(harness_rc, 1):
    if rc != 0:
        flags.append(f"harness_exit_nonzero_rep{i}")
expect = {128: sys.argv[3], 512: sys.argv[4]}
for ctx in sorted(cells):
    c = cells[ctx]
    digests = sorted(c["ids_sha256_16"])
    cell = {"ctx": ctx, "prompt_tokens": c["prompt_tokens"],
            "decode_tps_median": round(statistics.median(c["decode_tps"]), 2),
            "prefill_tps_median": round(statistics.median(c["prefill_tps"]), 2),
            "reps": len(c["decode_tps"]), "ids_sha256_16": digests}
    if len(c["decode_tps"]) < reps_wanted:
        flags.append(f"ctx{ctx}_reps_short")
    exp = expect.get(ctx)
    if exp:
        cell["expected_ids_sha256_16"] = exp
        cell["digest_match"] = digests == [exp]
        if not cell["digest_match"]:
            flags.append(f"ctx{ctx}_digest_differs_from_linux_reference")
    res["cells"].append(cell)
res["flags"] = flags
json.dump(res, open(sys.argv[2], "w"), indent=1)
print("M5_MACOS " + json.dumps(res, sort_keys=True))
if flags:
    print("m5-macos-baseline: " + ", ".join(flags), file=sys.stderr)
    sys.exit(1)
PY
echo "== done: $WORK/out/m5-macos-result.json =="
echo "CARD-CELLS: decode tok/s + prefill tok/s per ctx, prompt_tokens, ids_sha256_16"
