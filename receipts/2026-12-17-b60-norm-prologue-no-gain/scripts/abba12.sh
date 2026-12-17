#!/usr/bin/env bash
# Matched 12-leg B-A-A-B ABBA on the Arc Pro B60 (BMG G21), ICD pinned by exact path.
# One wheel. A arms: MLX_OMARCHY_NORM_PROLOGUE=0 (ordinary norm + R2S16 GEMV).
# B arms: norm prologue on, consumer set and grid from NP_MASK / NP_GRID.
# Per-leg record: decode_tps, ids_sha256_16 (real token-id digest), device name.
#
# Required environment:
#   VENV   python venv with the wheel under test installed
#   MODEL  4-bit MLX model directory (Qwen3.8-9B-mlx-4Bit in the receipt)
#   BENCH  path to scripts/bench_decode.py
# Optional: NP_MASK (default 0x4 = MLP gate/up norms), NP_GRID (default 40),
#           LOG (default ./np-abba.log), LOCK (default /tmp/b60-gpu.lock)
set -u
: "${VENV:?}" "${MODEL:?}" "${BENCH:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
LOCK="${LOCK:-/tmp/b60-gpu.lock}"
LOG="${LOG:-./np-abba.log}"
PROMPT="The quick brown fox jumps over the lazy dog. Machine learning systems rely on fast decode paths; every millisecond counts when serving tokens to users around the world. Profiling guides the hand, but only matched measurement earns the default."
: > "$LOG"

run_leg() {  # $1 = arm
  (
    flock -x 9
    if [ "$1" = A ]; then
      export MLX_OMARCHY_NORM_PROLOGUE=0
    else
      export MLX_OMARCHY_NORM_PROLOGUE_CONS_MASK="${NP_MASK:-0x4}" \
             MLX_OMARCHY_NORM_PROLOGUE_GRID="${NP_GRID:-40}"
    fi
    "$VENV/bin/python" "$BENCH" --model "$MODEL" --raw-prompt --prompt "$PROMPT" \
      --tokens 48 --warmup-tokens 8 --seed 0 2>&1 | grep '^{"decode_tps"'
  ) 9>>"$LOCK"
}

i=0
for arm in B A A B B A A B B A A B; do
  i=$((i+1))
  printf 'leg%d %s %s\n' "$i" "$arm" "$(run_leg "$arm")" >> "$LOG"
done

python3 - "$LOG" <<'PYEOF'
import json, statistics, sys
rows = []
for line in open(sys.argv[1]):
    head, _, js = line.strip().partition(" {")
    leg, arm = head.split()[:2]
    r = json.loads("{" + js)
    rows.append((leg, arm, r["decode_tps"], r["ids_sha256_16"], r["device"]))
digs = {r[3] for r in rows}
devs = {r[4] for r in rows}
a = [r[2] for r in rows if r[1] == "A"]
b = [r[2] for r in rows if r[1] == "B"]
ma, mb = statistics.median(a), statistics.median(b)
print(f"devices={sorted(devs)}")
print(f"ids_digests={sorted(digs)} identical={len(digs) == 1}")
print(f"A(n={len(a)}) median={ma:.3f} legs={a}")
print(f"B(n={len(b)}) median={mb:.3f} legs={b}")
print(f"delta={100 * (mb - ma) / ma:+.2f}%")
PYEOF
