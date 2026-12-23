#!/usr/bin/env bash
# Strict interleaved decode ABBA on the Arc Pro B60 (BMG G21): 1 warmup + B A A B x3 = 13 legs.
# One wheel, one venv. One process per leg (scripts/bench_decode.py, EOS suppressed, exactly TOKENS tokens
# generated, greedy), GPU lock held per leg. Per-leg record: decode_tps, ids_sha256_16, device.
# A = the default build; B = the same wheel with ARM_B_ENV set (e.g. MLX_OMARCHY_ADD_NORM_BF16_DECODE=0).
#
# Required environment: VENV, MODEL, BENCH (bench_decode.py), GUARD_DIR (holds the scripts it imports),
#   ARM_B_ENV (NAME=VALUE)
# Optional: LOG (default ./decode-abba.log), LOCK (default /tmp/b60-gpu.lock), TOKENS (default 128),
#   PROMPT (default below)
set -u
: "${VENV:?}" "${MODEL:?}" "${BENCH:?}" "${GUARD_DIR:?}" "${ARM_B_ENV:?}"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/intel_icd.json
export MLX_DISABLE_COMPILE=1
LOCK="${LOCK:-/tmp/b60-gpu.lock}"
LOG="${LOG:-./decode-abba.log}"
TOKENS="${TOKENS:-128}"
PROMPT="${PROMPT:-Write a long story about a lighthouse keeper.}"
: > "$LOG"

leg_json() {  # prints the one JSON result line of a bench_decode.py run
  grep '^{"decode_tps"' | head -1
}

run_leg() {  # $1 = arm
  (
    flock -x 9
    cd "$GUARD_DIR" || exit 1
    if [ "$1" = B ]; then
      env "$ARM_B_ENV" "$VENV/bin/python" "$BENCH" --model "$MODEL" --prompt "$PROMPT" --raw-prompt --tokens "$TOKENS" 2>&1 | leg_json
    else
      "$VENV/bin/python" "$BENCH" --model "$MODEL" --prompt "$PROMPT" --raw-prompt --tokens "$TOKENS" 2>&1 | leg_json
    fi
  ) 9>>"$LOCK"
}

printf 'warm A %s\n' "$(run_leg A)" >> "$LOG"
i=0
for arm in B A A B B A A B B A A B; do
  i=$((i+1))
  printf 'leg%d %s %s\n' "$i" "$arm" "$(run_leg "$arm")" >> "$LOG"
done

python3 - "$LOG" <<'PYEOF'
import json, statistics, sys
legs = []
with open(sys.argv[1]) as fh:
    for line in fh:
        parts = line.strip().split(" ", 2)
        if parts[0] == "warm":
            continue
        r = json.loads(parts[2])
        legs.append((parts[0], parts[1], r["decode_tps"], r["ids_sha256_16"], r["device"]))
a = [x[2] for x in legs if x[1] == "A"]
b = [x[2] for x in legs if x[1] == "B"]
ma, mb = statistics.median(a), statistics.median(b)
digs = {x[3] for x in legs}
devs = {x[4] for x in legs}
print(f"B median {mb:.2f}  A median {ma:.2f}  delta {100 * (ma - mb) / mb:+.2f}%  legs={len(legs)} "
      f"ids={sorted(digs)} identical={len(digs) == 1} devices={sorted(devs)}")
PYEOF
