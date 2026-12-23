#!/usr/bin/env bash
# runs on the 16-inch lab host: 1 warm-up + (B A A B) x 3, B = default, A = MLX_OMARCHY_RESNORM_D4096_MIDSB=0
R=${RUN_DIR:?set RUN_DIR to a scratch dir holding the unpacked wheel in rel/}
PY=python3
MODEL=${MODELS:?set MODELS}/Qwen3.8-9B-mlx-4Bit
unset VK_DRIVER_FILES VK_ICD_FILENAMES
export PYTHONPATH="$R/rel"
export MLX_DISABLE_COMPILE=1
OUT=$R/abba-legs.jsonl
: > "$OUT"
leg() {
  local arm=$1 line
  if [ "$arm" = A ]; then
    line=$(env MLX_OMARCHY_RESNORM_D4096_MIDSB=0 flock -w 900 "${GPU_LOCK:?set GPU_LOCK}" "$PY" "bw_leg.py" --model "$MODEL" --n 128 --tokens 128 2>/dev/null | tail -1)
  else
    line=$(flock -w 900 "${GPU_LOCK:?set GPU_LOCK}" "$PY" "bw_leg.py" --model "$MODEL" --n 128 --tokens 128 2>/dev/null | tail -1)
  fi
  printf '{"arm":"%s","leg":%s}\n' "$arm" "${line:-null}" >> "$OUT"
}
leg B  # warm-up, discarded
sed -i '$d' "$OUT"
for pair in 1 2 3; do
  for a in B A A B; do leg "$a"; done
done
wc -l "$OUT"
