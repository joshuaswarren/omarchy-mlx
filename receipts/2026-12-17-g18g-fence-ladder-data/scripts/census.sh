#!/bin/bash
# G18G dense-Q4 prefill census: untraced tok/s at 2048 tokens, then a traced 512-token prefill per step, per model.
# Runs as one guard ticket. No source change, no download (HF offline), nothing written outside OUT.
set -u
W=$WORK
OUT=$W/out
PY=$HOME/venv-wEM-g18g/bin/python
export HF_HUB_OFFLINE=1 MLX_DISABLE_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT" || exit 1
echo "start $(date -u +%FT%TZ) host=$(hostname) kernel=$(uname -r)"
echo "disk: $(df -h / | tail -1)"
echo "mem: $(free -g | sed -n 2p)"
for model in mlx-community/Qwen3-8B-4bit mlx-community/Qwen3.5-4B-4bit; do
  tag=$(basename "$model")
  for step in 64 128 256; do
    echo "== untimed-trace-free $tag step=$step"
    timeout 600 "$PY" "$W/census.py" --model "$model" --prompt-tokens 2048 --step "$step" --reps 3 \
      > "$OUT/tps-$tag-$step.json" 2> "$OUT/tps-$tag-$step.err"
    echo "rc=$? $(tail -c 400 "$OUT/tps-$tag-$step.json")"
    echo "== traced $tag step=$step"
    MLX_OMARCHY_TRACE_DISPATCH=1 timeout 600 "$PY" "$W/census.py" --model "$model" --prompt-tokens 512 --step "$step" --reps 1 \
      > "$OUT/trace-$tag-$step.json" 2> "$OUT/trace-$tag-$step.err"
    echo "rc=$? lines=$(wc -l < "$OUT/trace-$tag-$step.err")"
  done
done
echo "disk after: $(df -h / | tail -1)"
echo "end $(date -u +%FT%TZ)"
