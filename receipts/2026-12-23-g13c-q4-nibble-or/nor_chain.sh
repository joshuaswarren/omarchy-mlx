#!/usr/bin/env bash
# jw16: confirmation C and hypothesis H in one quiet period. Stops at the first failure.
set -euo pipefail
exec 2>&1
cd "$(dirname "$0")"
LM=MLX_OMARCHY_LM_NIB_OR SW=MLX_OMARCHY_SWIGLU_NIB_OR H=$HOME/models
sha256sum nor_chain.sh
echo "=== C-4b"; NOR_FLAG=$LM,$SW bash nor_model.sh jw16-linux abba C-4b $H/Qwen3-4B-4bit 835:1709,821:1710 40 16
echo "=== C-9b"; NOR_FLAG=$LM,$SW bash nor_model.sh jw16-linux abba C-9b $H/Qwen3.8-9B-mlx-4Bit 830:1708,821:1710 24 12
echo "=== H-4b"; NOR_ABSENT=1707,1708,1709 NOR_FLAG=$LM bash nor_model.sh jw16-linux abba H-4b $H/Qwen3-4B-4bit 821:1710 16 8
echo "=== H-9b"; NOR_ABSENT=1707,1708,1709 NOR_FLAG=$LM bash nor_model.sh jw16-linux abba H-9b $H/Qwen3.8-9B-mlx-4Bit 821:1710 16 8
echo "NOR-CHAIN-DONE $(date -u +%FT%TZ)"
