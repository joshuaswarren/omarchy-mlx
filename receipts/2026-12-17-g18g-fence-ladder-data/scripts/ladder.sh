#!/bin/bash
# G18G prefill-step ladder on the patched baseline venv: default path, then ascending rungs; aborts a model's ladder at the first
# rung that errors or raises the DRM-scheduler timeout count. Qwen3-8B-4bit: default,64,128,256,512. Qwen3-14B-4bit: default,64,128,256.
# One guard ticket. No source change, no download, outputs only under OUT.
set -u
W=$WORK
OUT=$W/ladder
PY=$BASE_VENV/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
gt() { dmesg 2>/dev/null | grep -c 'Job timed out on the DRM scheduler\|GPU timeout'; }
free_gb() { df -BG --output=avail / | tail -1 | tr -dc 0-9; }
mkdir -p "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r) boot=$(cut -c1-8 /proc/sys/kernel/random/boot_id)"
echo "dmesg lines readable: $(dmesg 2>/dev/null | wc -l)  timeouts so far: $(gt)"
echo "disk free: $(free_gb)G"
test -x "$PY" || { echo "baseline venv missing"; exit 5; }
echo "mlx: $("$PY" -c 'import mlx.core as m; print(m.__version__)')  mlx_lm: $("$PY" -m pip list 2>/dev/null | grep -i '^mlx-lm ' | tr -s ' ')"
for spec in "mlx-community/Qwen3-8B-4bit:default 64 128 256 512" "mlx-community/Qwen3-14B-4bit:default 64 128 256"; do
  model=${spec%%:*}; steps=${spec#*:}; tag=$(basename "$model")
  for step in $steps; do
    [ "$(free_gb)" -ge 15 ] || { echo "disk under the 15G floor: stop"; break 2; }
    before=$(gt)
    timeout 480 "$PY" "$W/ladder.py" --model "$model" --step "$step" --npy "$OUT/lp-$tag-$step.npy" \
      > "$OUT/rung-$tag-$step.json" 2> "$OUT/rung-$tag-$step.err"
    rc=$?
    delta=$(( $(gt) - before ))
    echo "rung $tag step=$step rc=$rc timeouts_delta=$delta $(tail -c 700 "$OUT/rung-$tag-$step.json" | tr -d '\n')"
    if [ "$rc" -ne 0 ] || [ "$delta" -gt 0 ]; then echo "STOP ladder for $tag at step=$step (rc=$rc delta=$delta)"; break; fi
  done
done
echo "timeouts total: $(gt)"
echo "disk after: $(df -h / | tail -1)"
echo "end $(date -u +%FT%TZ)"
