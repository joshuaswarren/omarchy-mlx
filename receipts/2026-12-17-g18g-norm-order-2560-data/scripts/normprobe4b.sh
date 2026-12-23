#!/bin/bash
# Does the 64-row cutoff of the Apple norm explain the 8B's step-64 vs step-256 logprob difference? Four runs of Qwen3-4B-Instruct-2507-4bit
# prefill (2048 tokens): step 64 and 256, each with the 2560-wide Apple norm at its default and forced off. One guard ticket;
# no source change, no download. Prediction: (64, off) == (256, default) == (256, off) in first-token logprobs; (64, default) differs.
set -u
W=$WORK
OUT=$W/normprobe4b
PY=$BASE_VENV/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G"
test -x "$PY" || { echo "venv missing"; exit 5; }
for cfg in "64 default" "256 default" "64 off" "256 off"; do
  set -- $cfg; step=$1; mode=$2
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; break; }
  before=$(gt)
  if [ "$mode" = off ]; then export MLX_OMARCHY_NORM_APPLE_2560=0; else unset MLX_OMARCHY_NORM_APPLE_2560; fi
  timeout 480 "$PY" "$W/ladder.py" --model mlx-community/Qwen3-4B-Instruct-2507-4bit --step "$step" --reps 2 --npy "$OUT/lp-$step-$mode.npy" \
    > "$OUT/run-$step-$mode.json" 2> "$OUT/run-$step-$mode.err"
  rc=$?
  delta=$(( $(gt) - before ))
  echo "run step=$step norm_apple_2560=$mode rc=$rc timeouts_delta=$delta $(tail -c 700 "$OUT/run-$step-$mode.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at step=$step mode=$mode (rc=$rc delta=$delta)"; break; fi
done
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)"
echo "end $(date -u +%FT%TZ)"
