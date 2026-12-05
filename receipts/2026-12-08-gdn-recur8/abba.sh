#!/bin/bash
# recur8 vs recur32 ABBA: 5 interleaved pairs per T point, one process
# per leg. Arm A = recur8 (RECUR8=1), arm B = recur32 (RECUR8=0); both
# carry RECUR32=1 so the recur32 route is active in both arms.
# Run inside a single gpu-turn ticket.
set -u
BIN=/tmp/bench_recur8
export MLX_OMARCHY_GDN_RECUR32=1

declare -A ITERS=([128]=40 [512]=20 [2048]=8 [4096]=6)

for T in 128 512 2048 4096; do
  n=${ITERS[$T]}
  for pair in 1 2 3 4 5; do
    # B A B A order within a pair
    for arm in B A B A; do
      if [ "$arm" = A ]; then
        out=$(MLX_OMARCHY_GDN_RECUR8=1 "$BIN" "$T" 16 "$n" | tail -1)
      else
        out=$(MLX_OMARCHY_GDN_RECUR8=0 "$BIN" "$T" 16 "$n" | tail -1)
      fi
      echo "T=$T pair=$pair arm=$arm $out"
    done
  done
done
