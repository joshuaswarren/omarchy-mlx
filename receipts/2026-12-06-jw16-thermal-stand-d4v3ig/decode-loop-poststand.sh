#!/bin/bash
# Sustained decode for the thermal window: llama-3.2-3b-4bit decode-64
# on repeat, under /tmp/m1-gpu.lock. Logs per-run tok/s.
MODEL=$HOME/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/7f0dc925e0d0afb0322d96f9255cfddf2ba5636e
BENCH=$HOME/src/omarchy-mlx/wt-w94-rnf16/scripts/bench_decode.py
PY=$HOME/venvs/w94-rnf16-head/bin/python
LOG=$HOME/scratch/w94-thermal/decode-poststand.log
end=$((SECONDS+880))
i=0
while [ $SECONDS -lt $end ]; do
  i=$((i+1))
  out=$(flock /tmp/m1-gpu.lock -c "$PY $BENCH --model $MODEL --prompt \"The quick brown fox\" --tokens 64 2>&1")
  echo "$out" | grep -i "provenance\|wheel" >> $LOG
  tps=$(echo "$out" | grep -o "decode [0-9.]* tok/s" | head -1)
  echo "$(date +%H:%M:%S) leg$i $tps" >> $LOG
done
