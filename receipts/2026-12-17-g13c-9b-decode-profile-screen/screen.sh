#!/usr/bin/env bash
# runs on the 16-inch lab host: interleaved env-arm screen, 1 fresh process per leg, host GPU lock per leg
R=${RUN_DIR:?set RUN_DIR to a scratch dir holding the unpacked wheel in rel/}
PY=python3
MODEL=${MODELS:?set MODELS}/Qwen3.8-9B-mlx-4Bit
unset VK_DRIVER_FILES VK_ICD_FILENAMES
export PYTHONPATH="$R/rel"
export MLX_DISABLE_COMPILE=1
OUT=$R/screen-legs.jsonl
ROUNDS=${ROUNDS:-3}
: > "$OUT"
# arm name -> env assignments
declare -A ENVS=(
  [base]=""
  [rn_p2]="MLX_OMARCHY_RESNORM_D4096_P2=1"
  [sw_s32]="MLX_OMARCHY_SWIGLU_R2S16=0 MLX_OMARCHY_SWIGLU_R1=0 MLX_OMARCHY_SWIGLU_R2S32=1"
  [sw_s32_p2]="MLX_OMARCHY_SWIGLU_R2S16=0 MLX_OMARCHY_SWIGLU_R1=0 MLX_OMARCHY_SWIGLU_R2S32=1 MLX_OMARCHY_SWIGLU_R2S32_P2=1"
  [rn_nomid]="MLX_OMARCHY_RESNORM_D4096_MIDSB=0"
)
ARMS=(base rn_p2 sw_s32 sw_s32_p2 rn_nomid)
leg() {
  local arm=$1 line
  # shellcheck disable=SC2086
  line=$(env ${ENVS[$arm]} flock -w 900 "${GPU_LOCK:?set GPU_LOCK}" "$PY" "bw_leg.py" --model "$MODEL" --n 128 --tokens 128 2>/dev/null | tail -1)
  printf '{"arm_name":"%s","leg":%s}\n' "$arm" "${line:-null}" >> "$OUT"
}
leg base  # warm-up, discarded
sed -i '$d' "$OUT"
for round in $(seq 0 $((ROUNDS - 1))); do
  for i in 0 1 2 3 4; do
    leg "${ARMS[$(( (i + round) % 5 ))]}"
  done
done
wc -l "$OUT"
