#!/bin/bash
# Strict interleaved ABBA on the G18G prefill default: legs B A A B, three rounds, a fresh process per leg. Arm A is the
# mlx-lm patch series as on main (default prefill step 64), arm B the same series with the G18G row (step 256). Both arms
# share one mlx and mlx_omarchy wheel; PYTHONPATH picks the mlx_lm tree and each leg records the tree it loaded and the step
# it resolved. Aborts on a failed leg or any rise in the DRM scheduler timeout count. Usage: abba.sh MODEL REPS TAG
set -u
MODEL=${1:?model}
REPS=${2:?reps}
TAG=${3:?tag}
W=$WORK
OUT=$W/abba-$TAG
PY=$BASE_VENV/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id) model=$MODEL reps=$REPS"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G  mem: $(free -g | sed -n 2p)"
for t in A B; do test -d "$ARMS/lm-$t/lib/python3.14/site-packages/mlx_lm" || { echo "arm $t tree missing"; exit 5; }; done
i=0
for arm in B A A B B A A B B A A B; do
  i=$((i + 1))
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; break; }
  before=$(gt)
  PYTHONPATH="$ARMS/lm-$arm/lib/python3.14/site-packages" timeout 480 "$PY" "$W/ladder.py" --model "$MODEL" \
    --step default --reps "$REPS" --npy "$OUT/lp-leg$i-$arm.npy" > "$OUT/leg$i-$arm.json" 2> "$OUT/leg$i-$arm.err"
  rc=$?
  delta=$(( $(gt) - before ))
  echo "leg $i arm=$arm rc=$rc timeouts_delta=$delta $(tail -c 900 "$OUT/leg$i-$arm.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at leg $i (rc=$rc delta=$delta)"; break; fi
done
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)  mem: $(free -g | sed -n 2p)"
echo "end $(date -u +%FT%TZ)"
