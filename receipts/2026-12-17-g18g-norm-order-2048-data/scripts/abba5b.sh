#!/bin/bash
# Continuation of abba5.sh. The first ticket hit the guard's 30-minute cap during leg 10 (legs take about 2 min 45 s each with model
# load, not the 80 s planned). Same wheel, same venv, same arms, same sequence: legs 10 (A), 11 (A), 12 (B), then the bit checks at
# steps 128 and 512. Leg numbering continues so the two directories merge into one 12-leg B A A B x3 design. Usage: abba5b.sh REPS TAG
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
i=9
for arm in A A B; do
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
