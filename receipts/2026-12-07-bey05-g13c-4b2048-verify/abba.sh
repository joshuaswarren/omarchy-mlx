#!/bin/bash
# BEY-05 disjoint ABBA: arm A = env-emulated pre-#1390 defaults
# (SDPA_G13C_BLK=4 + LM_R2S16=0), arm B = shipped defaults.
# One process per leg, BABA interleave, 4 pairs per cell.
PY=~/venvs/wAY-bey05/bin/python
SC=~/scratch/wAY-bey05/dec_cell.py
export MLX_OMARCHY_NO_MLXLM_WARNING=1
M4=mlx-community/Qwen3-4B-Instruct-2507-4bit
M9=mlx-community/Qwen3.5-9B-4bit
run_leg() { # cell model ptok gen arm pair
  local cell=$1 model=$2 ptok=$3 gen=$4 arm=$5 pair=$6
  if [ "$arm" = A ]; then
    export MLX_OMARCHY_SDPA_G13C_BLK=4 MLX_OMARCHY_LM_R2S16=0
  else
    unset MLX_OMARCHY_SDPA_G13C_BLK MLX_OMARCHY_LM_R2S16
  fi
  echo "CELL=$cell arm=$arm pair=$pair $($PY $SC $model $ptok $gen 2>/dev/null | tail -1)"
}
for cell in "4B-2048 $M4 2048 96" "4B-512 $M4 512 96" "9B-2048 $M9 2048 96"; do
  set -- $cell; c=$1; m=$2; p=$3; g=$4
  for pair in 1 2 3 4; do
    run_leg $c $m $p $g B $pair
    run_leg $c $m $p $g A $pair
    run_leg $c $m $p $g A $pair
    run_leg $c $m $p $g B $pair
  done
done
