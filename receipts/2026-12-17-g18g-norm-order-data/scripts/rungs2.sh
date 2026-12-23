#!/bin/bash
# Candidate wheel: Qwen3-8B-4bit at steps 64, 128, 512 (first-token logprobs must equal the baseline's step-64 digest), and the
# 14B (width 5120, not served by the Apple norm) at step 256 on both wheels (must be identical). One rep each, fresh process each.
# One guard ticket; aborts on a failed run, a DRM scheduler timeout or <15G disk.
set -u
W=$WORK
OUT=$W/rungs2
PYA=$BASE_VENV/bin/python
PYB=$CAND_VENV/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
unset MLX_OMARCHY_NORM_APPLE_ALL_ROWS MLX_OMARCHY_NORM_APPLE_4096
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)  disk free: $(free_gb)G"
run() { # label python model step
  local before rc delta
  [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; return 9; }
  before=$(gt)
  timeout 480 "$2" "$W/ladder.py" --model "$3" --step "$4" --reps 1 --npy "$OUT/lp-$1.npy" > "$OUT/$1.json" 2> "$OUT/$1.err"
  rc=$?
  delta=$(( $(gt) - before ))
  echo "run $1 rc=$rc timeouts_delta=$delta $(tail -c 600 "$OUT/$1.json" | tr -d '\n')"
  if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP at $1 (rc=$rc delta=$delta)"; return 8; fi
}
M8=mlx-community/Qwen3-8B-4bit
M14=mlx-community/Qwen3-14B-4bit
run c8-64 "$PYB" "$M8" 64 && run c8-128 "$PYB" "$M8" 128 && run c8-512 "$PYB" "$M8" 512 \
  && run a14-256 "$PYA" "$M14" 256 && run c14-256 "$PYB" "$M14" 256
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)"
echo "end $(date -u +%FT%TZ)"
