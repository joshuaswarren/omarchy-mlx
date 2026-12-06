#!/bin/bash
# recur16 vs recur8_staged ABBA: 5 interleaved BABA pairs per T, one
# process per leg. Arm A = 16-lane-K regscan (RECUR16=1), arm B =
# staged recur8 (RECUR16=0 -> staged). RECUR32=1+RECUR8=1 keeps the
# recur8 route active in both; RECUR8_R2=0 pins the 128-thread recur8
# family; RECUR8_STAGED=1 keeps staged as the fallback arm.
set -u
BIN=/tmp/bench_recur8_staged
export MLX_OMARCHY_GDN_RECUR32=1
export MLX_OMARCHY_GDN_RECUR8=1
export MLX_OMARCHY_GDN_RECUR8_R2=0
export MLX_OMARCHY_GDN_RECUR8_STAGED=1

# Dispatch proof: one traced call per arm before timing.
echo "=== dispatch trace arm A (recur16) ==="
MLX_OMARCHY_TRACE_DISPATCH=1 MLX_OMARCHY_GDN_RECUR16=1 "$BIN" 128 16 2 2>&1 | grep -iE "kernel|staged|recur|dispatch" | head -8
echo "=== dispatch trace arm B (staged) ==="
MLX_OMARCHY_TRACE_DISPATCH=1 MLX_OMARCHY_GDN_RECUR16=0 "$BIN" 128 16 2 2>&1 | grep -iE "kernel|staged|recur|dispatch" | head -8

declare -A ITERS=([128]=40 [512]=20 [2048]=8 [4096]=6)

for T in 128 512 2048 4096; do
  n=${ITERS[$T]}
  for pair in 1 2 3 4 5; do
    for arm in B A B A; do
      if [ "$arm" = A ]; then
        out=$(MLX_OMARCHY_GDN_RECUR16=1 "$BIN" "$T" 16 "$n" | tail -1)
      else
        out=$(MLX_OMARCHY_GDN_RECUR16=0 "$BIN" "$T" 16 "$n" | tail -1)
      fi
      echo "T=$T pair=$pair arm=$arm $out"
    done
  done
done
