#!/bin/bash
# Strict interleaved ABBA of the G18G all-rows Apple norm: arm A = baseline wheel, arm B = candidate wheel, each in its own
# venv, both at an explicit prefill step 256, fresh process per leg, B A A B x3. A reference leg first: the baseline wheel at
# step 64 (today's default) for the first-token logprob comparison. Aborts on a failed leg, a DRM scheduler timeout or <15G disk.
# Usage: abba2.sh MODEL REPS TAG
set -u
MODEL=${1:?model}
REPS=${2:?reps}
TAG=${3:?tag}
W=$WORK
OUT=$W/abba-$TAG
PYA=$BASE_VENV/bin/python
PYB=$CAND_VENV/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
unset MLX_OMARCHY_NORM_APPLE_ALL_ROWS MLX_OMARCHY_NORM_APPLE_4096
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) model=$MODEL reps=$REPS"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G  mem: $(free -g | sed -n 2p)"
for p in "$PYA" "$PYB"; do test -x "$p" || { echo "venv missing: $p"; exit 5; }; done
leg() { # $1=label $2=python $3=step
  local before rc delta
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; return 9; }
  before=$(gt)
  timeout 480 "$2" "$W/ladder.py" --model "$MODEL" --step "$3" --reps "$REPS" --npy "$OUT/lp-$1.npy" > "$OUT/$1.json" 2> "$OUT/$1.err"
  rc=$?
  delta=$(( $(gt) - before ))
  echo "leg $1 rc=$rc timeouts_delta=$delta $(tail -c 700 "$OUT/$1.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at $1 (rc=$rc delta=$delta)"; return 8; fi
}
leg ref-A64 "$PYA" 64 || { echo "end $(date -u +%FT%TZ)"; exit 1; }
i=0
for arm in B A A B B A A B B A A B; do
  i=$((i + 1))
  if [ "$arm" = A ]; then py=$PYA; else py=$PYB; fi
  leg "leg$i-$arm" "$py" 256 || break
done
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)  mem: $(free -g | sed -n 2p)"
echo "end $(date -u +%FT%TZ)"
