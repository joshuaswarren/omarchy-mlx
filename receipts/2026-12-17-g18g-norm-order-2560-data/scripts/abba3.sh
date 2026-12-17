#!/bin/bash
# Width-2560 ABBA on Qwen3-4B-Instruct-2507-4bit: arm A = baseline wheel, arm B = candidate wheel 2, each in its own venv, explicit
# prefill step 256, fresh process per leg, B A A B x3, preceded by a baseline step-64 reference leg (today's default). Then bit checks
# on the candidate: the 4B at steps 64, 128, 512 and the 8B at 256 (width 4096 must still equal main's step-64 digest). One guard
# ticket; aborts on a failed leg, a DRM scheduler timeout or <15G disk. Usage: abba3.sh REPS TAG
set -u
REPS=${1:?reps}
TAG=${2:?tag}
W=$WORK
OUT=$W/abba-$TAG
PYA=$BASE_VENV/bin/python
PYB=$WORKDIR/bin/python
M4=mlx-community/Qwen3-4B-Instruct-2507-4bit
M8=mlx-community/Qwen3-8B-4bit
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
unset MLX_OMARCHY_NORM_APPLE_ALL_ROWS MLX_OMARCHY_NORM_APPLE_4096 MLX_OMARCHY_NORM_APPLE_2560
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) reps=$REPS"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G  mem: $(free -g | sed -n 2p)"
for p in "$PYA" "$PYB"; do test -x "$p" || { echo "venv missing: $p"; exit 5; }; done
leg() { # label python model step reps
  local before rc delta
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; return 9; }
  before=$(gt)
  timeout 480 "$2" "$W/ladder.py" --model "$3" --step "$4" --reps "$5" --npy "$OUT/lp-$1.npy" > "$OUT/$1.json" 2> "$OUT/$1.err"
  rc=$?
  delta=$(( $(gt) - before ))
  echo "leg $1 rc=$rc timeouts_delta=$delta $(tail -c 700 "$OUT/$1.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at $1 (rc=$rc delta=$delta)"; return 8; fi
}
leg ref-A64 "$PYA" "$M4" 64 "$REPS" || { echo "end $(date -u +%FT%TZ)"; exit 1; }
i=0
for arm in B A A B B A A B B A A B; do
  i=$((i + 1))
  if [ "$arm" = A ]; then py=$PYA; else py=$PYB; fi
  leg "leg$i-$arm" "$py" "$M4" 256 "$REPS" || break
done
# bit checks on the candidate (one rep each)
leg bit-c4-64 "$PYB" "$M4" 64 1 && leg bit-c4-128 "$PYB" "$M4" 128 1 && leg bit-c4-512 "$PYB" "$M4" 512 1 && leg bit-c8-256 "$PYB" "$M8" 256 1
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)  mem: $(free -g | sed -n 2p)"
echo "end $(date -u +%FT%TZ)"
