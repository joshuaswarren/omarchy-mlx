#!/usr/bin/env bash
# Release wheels, no MLX_OMARCHY route env set: A = main, B = main + this change. Interleaved ABBA/BAAB, fresh process per leg.
# abba.sh MODEL_DIR KVDIR ROUNDS ctx...
set -uo pipefail
H=$HOME/scratch/wG-sdpa; M=$1; D=$2; R=$3; shift 3; mkdir -p $D
source $HOME/scratch/wFP-lmhead/apple-icd-env.sh || exit 3
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_OMARCHY_NO_MLXLM_WARNING=1
A=$H/venv-base/bin/python; B=$H/venv-cand/bin/python
va=$($A $H/mlx_provenance.py | grep -m1 mx_version); vb=$($B $H/mlx_provenance.py | grep -m1 mx_version); echo "A $va"; echo "B $vb"
$A $H/mlx_provenance.py | grep -c '"match": true'; $B $H/mlx_provenance.py | grep -c '"match": true'
[ "$va" != "$vb" ] || { echo "STAMPS EQUAL: refusing"; exit 5; }
grep -q "$(cat $H/sha-base)" <<<"$va" && grep -q "$(cat $H/sha-cand)" <<<"$vb" || { echo "STAMP MISMATCH"; exit 5; }
uname -r; cat /proc/sys/kernel/random/boot_id; sha256sum "$M"/model*.safetensors | cut -c1-16
for c in "$@"; do [ -f $D/cache-$c.safetensors ] || timeout 400 $A $H/leg.py prep --model "$M" --ctx $c --dir $D --text $H/prompt.txt 2>&1 | tail -1; done
leg() { local p=$A; [ $2 = B ] && p=$B; timeout 150 $p $H/leg.py leg --model "$M" --ctx $1 --dir $D --arm $2 --tokens ${TOK:-64} 2>&1 | tail -1; }
for r in $(seq $R); do for c in "$@"; do
  if (( r % 2 )); then leg $c A; leg $c B; leg $c B; leg $c A; else leg $c B; leg $c A; leg $c A; leg $c B; fi
done; done
echo ABBA_DONE
