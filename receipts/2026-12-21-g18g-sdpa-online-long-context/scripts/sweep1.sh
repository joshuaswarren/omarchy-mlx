#!/usr/bin/env bash
# G18G: online-rope vs split-K handoff length sweep, Qwen3-4B-4bit. Fresh process per leg, ABBA order.
set -uo pipefail
H=$HOME/scratch/wG-sdpa; PY=$HOME/scratch/wFP-lmhead/venv/bin/python; D=$H/kv; mkdir -p "$D"
source $HOME/scratch/wFP-lmhead/apple-icd-env.sh || exit 3
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/*)
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_OMARCHY_NO_MLXLM_WARNING=1
$PY $H/mlx_provenance.py
uname -r; sha256sum "$M/model.safetensors" | cut -c1-16
for c in 1024 2048 2560 3072 4096 6144 8192; do
  [ -f $D/cache-$c.safetensors ] || timeout 400 $PY $H/leg.py prep --model "$M" --ctx $c --dir $D --text $H/prompt.txt 2>&1 | tail -1
done
leg() { # ctx arm
  local e=(); case $2 in
    O) e=(MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=16384 MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=16384);;
    S) e=(MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=0 MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=0);; esac
  env "${e[@]}" timeout 120 $PY $H/leg.py leg --model "$M" --ctx $1 --dir $D --arm $2 2>&1 | tail -1; }
for r in 1 2 3; do
  for c in 1024 2048; do leg $c O; leg $c S; leg $c S; leg $c O; done
  for c in 2560 3072 4096 6144 8192; do [ -f $D/cache-$c.safetensors ] || continue; leg $c S; leg $c O; leg $c O; leg $c S; done
done
echo SWEEP_DONE
