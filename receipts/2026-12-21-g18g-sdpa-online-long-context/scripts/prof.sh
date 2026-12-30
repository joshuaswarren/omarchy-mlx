#!/usr/bin/env bash
# Per-dispatch GPU timestamps and submission spans, split-K (S) vs online (O).
set -uo pipefail
H=$HOME/scratch/wG-sdpa; PY=$H/venv-diag/bin/python; D=$H/kv; O=$H/prof; mkdir -p $O; rm -f $O/*
source $HOME/scratch/wFP-lmhead/apple-icd-env.sh || exit 3
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/*)
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_OMARCHY_NO_MLXLM_WARNING=1 MLX_OMARCHY_SUBMIT_TIMESTAMPS=1
$PY $H/mlx_provenance.py | grep -E version
for c in 2560 4096 8192; do for arm in S O; do
  k=0; [ $arm = O ] && k=16384
  for mode in 1 0; do
    MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=$k MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=$k MLX_OMARCHY_GPU_PROFILE=$O/$arm-$c-d$mode.ndjson \
    MLX_OMARCHY_GPU_PROFILE_LABEL=$arm-$c MLX_OMARCHY_GPU_PROFILE_DISPATCH=$mode timeout 200 $PY $H/leg.py leg --model $M --ctx $c --dir $D --arm $arm-d$mode --tokens 32 2>&1 | tail -1
  done; done; done
ls -la $O; echo PROF_DONE
