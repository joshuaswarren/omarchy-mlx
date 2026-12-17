#!/bin/bash
# Width-2048 ABBA on Qwen3.8-2B-mlx-4Bit: both arms run the SAME candidate wheel in the SAME venv, fresh process per leg, prefill step 256,
# B A A B x3. Arm A = MLX_OMARCHY_NORM_APPLE_ALL_ROWS=0 (the 2048-wide Apple norm stops at 64 rows: today's behaviour for this width).
# Arm B = no env (the new default). Preceded by a step-64 reference leg (default) and followed by bit checks at steps 128 and 512.
# One guard ticket; aborts on a failed leg, a DRM scheduler timeout or <15G disk. Usage: abba5.sh REPS TAG
set -u
REPS=${1:?reps}
TAG=${2:?tag}
W=$WORK
OUT=$W/abba-$TAG
PY=$CAND_VENV/bin/python
M=SiddhJagani/Qwen3.8-2B-mlx-4Bit
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
unset MLX_OMARCHY_NORM_APPLE_ALL_ROWS MLX_OMARCHY_NORM_APPLE_4096 MLX_OMARCHY_NORM_APPLE_2560
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) reps=$REPS"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G  mem: $(free -g | sed -n 2p)"
test -x "$PY" || { echo "venv missing: $PY"; exit 5; }
leg() { # label step reps [env assignment]
  local before rc delta
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; return 9; }
  before=$(gt)
  if [ -n "${4:-}" ]; then
    timeout 480 env "$4" "$PY" "$W/ladder.py" --model "$M" --step "$2" --reps "$3" --npy "$OUT/lp-$1.npy" > "$OUT/$1.json" 2> "$OUT/$1.err"
  else
    timeout 480 "$PY" "$W/ladder.py" --model "$M" --step "$2" --reps "$3" --npy "$OUT/lp-$1.npy" > "$OUT/$1.json" 2> "$OUT/$1.err"
  fi
  rc=$?
  delta=$(( $(gt) - before ))
  echo "leg $1 rc=$rc timeouts_delta=$delta $(tail -c 700 "$OUT/$1.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at $1 (rc=$rc delta=$delta)"; return 8; fi
}
leg ref-64 64 "$REPS" || { echo "end $(date -u +%FT%TZ)"; exit 1; }
i=0
for arm in B A A B B A A B B A A B; do
  i=$((i + 1))
  if [ "$arm" = A ]; then
    leg "leg$i-$arm" 256 "$REPS" MLX_OMARCHY_NORM_APPLE_ALL_ROWS=0 || break
  else
    leg "leg$i-$arm" 256 "$REPS" || break
  fi
done
leg bit-128 128 1 && leg bit-512 512 1
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)  mem: $(free -g | sed -n 2p)"
echo "end $(date -u +%FT%TZ)"
