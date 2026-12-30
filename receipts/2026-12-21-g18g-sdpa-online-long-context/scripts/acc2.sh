#!/usr/bin/env bash
# Release wheels, default routes: S = main (split-K past 2304 keys), O = candidate (online), R = f32 attention reference.
set -uo pipefail
H=$HOME/scratch/wG-sdpa; D=$H/kv; source $HOME/scratch/wFP-lmhead/apple-icd-env.sh || exit 3
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/*)
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_OMARCHY_NO_MLXLM_WARNING=1
for c in 2560 4096 8192; do
  timeout 300 $H/venv-cand/bin/python $H/acc.py --model $M --ctx $c --dir $D --arm R --tokens 128
  timeout 200 $H/venv-base/bin/python $H/acc.py --model $M --ctx $c --dir $D --arm S --tokens 128
  timeout 200 $H/venv-cand/bin/python $H/acc.py --model $M --ctx $c --dir $D --arm O --tokens 128
  $H/venv-cand/bin/python $H/acc_cmp.py $D $c > $H/acc2-$c.json; cat $H/acc2-$c.json; rm -f $D/lg-$c-*.npy
done; echo ACC2_DONE
