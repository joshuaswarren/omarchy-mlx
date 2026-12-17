#!/usr/bin/env bash
# Strict interleaved prefill ABBA on the Arc Pro B60 (BMG G21): 1 warmup + B A A B x3 = 13 legs per N.
# One wheel, one venv, default chunking (the mlx-lm patch series decides the chunk size).
# A = the default build
# B = the same wheel with ARM_B_ENV set (e.g. MLX_OMARCHY_NO_MATMUL_XE16_BIG=1: the 32x32 Xe16 dense matmul)
# Per-leg record: n, prefill_tps, ids_sha256_16, device. One process per leg, GPU lock held per leg.
#
# Required environment: VENV, MODEL, BENCH (prefill_bench.py), GUARD_DIR (holds defer_tokens_guard.py),
#   ARM_B_ENV (NAME=VALUE)
# Optional: LOG (default ./pf-abba.log), LOCK (default /tmp/b60-gpu.lock), NS (default "512 2048")
set -u
: "${VENV:?}" "${MODEL:?}" "${BENCH:?}" "${GUARD_DIR:?}" "${ARM_B_ENV:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1
LOCK="${LOCK:-/tmp/b60-gpu.lock}"
LOG="${LOG:-./pf-abba.log}"
NS="${NS:-512 2048}"
: > "$LOG"

run_leg() {  # $1 = arm, $2 = N
  (
    flock -x 9
    cd "$GUARD_DIR" || exit 1
    if [ "$1" = B ]; then
      env "$ARM_B_ENV" "$VENV/bin/python" "$BENCH" --model "$MODEL" --n "$2" --step 0 2>&1 | grep '^{"n"'
    else
      "$VENV/bin/python" "$BENCH" --model "$MODEL" --n "$2" --step 0 2>&1 | grep '^{"n"'
    fi
  ) 9>>"$LOCK"
}

for n in $NS; do
  printf 'N=%s warm A %s\n' "$n" "$(run_leg A "$n")" >> "$LOG"
  i=0
  for arm in B A A B B A A B B A A B; do
    i=$((i+1))
    printf 'N=%s leg%d %s %s\n' "$n" "$i" "$arm" "$(run_leg "$arm" "$n")" >> "$LOG"
  done
done

python3 - "$LOG" <<'PYEOF'
import json, statistics, sys
rows = {}
with open(sys.argv[1]) as fh:
    for line in fh:
        parts = line.strip().split(" ", 3)
        n, leg, arm = parts[0], parts[1], parts[2]
        if leg == "warm":
            continue
        r = json.loads(parts[3])
        rows.setdefault(n, []).append((leg, arm, r["prefill_tps"], r["ids_sha256_16"], r["device"]))
for n, legs in rows.items():
    a = [x[2] for x in legs if x[1] == "A"]
    b = [x[2] for x in legs if x[1] == "B"]
    ma, mb = statistics.median(a), statistics.median(b)
    digs = {x[3] for x in legs}
    devs = {x[4] for x in legs}
    print(f"{n}: B median {mb:.2f}  A median {ma:.2f}  delta {100 * (ma - mb) / mb:+.2f}%  "
          f"legs={len(legs)} ids={sorted(digs)} identical={len(digs) == 1} devices={sorted(devs)}")
PYEOF
