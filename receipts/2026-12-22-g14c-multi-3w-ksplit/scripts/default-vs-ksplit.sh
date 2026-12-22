#!/bin/bash
# Fast3wKsplit arm vs shipped default (R2S16W2UpfrontFast3M) — context legs.
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1
cd ~/src/omarchy-mlx-w7w/receipts/2026-12-22-g14c-multi-r2s4-fast3w/scripts
M="${M2_MODEL:-$HOME/models/SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/0867d98bfb174b042d88461c0e7c97b86b34b381/}"
ARM="MLX_OMARCHY_MULTI_R2S16=0 MLX_OMARCHY_Q4_UPFRONT=0 MLX_OMARCHY_QMM_FAST_ONLY=1 MLX_OMARCHY_MULTI_3W_KSPLIT=4"
run(){ env $1 flock -w 600 /tmp/m2-gpu.lock timeout 240 ~/venvs/ksplit-probe/bin/python bench_decode.py --model "$M" --prompt "What is the capital of France?" --raw-prompt --tokens 32 2>/dev/null | tail -1 | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['decode_tps'],r['ids_sha256_16'])"; }
echo "pair A(default) B(Fast3wKsplit-4 arm)"
for i in $(seq 1 4); do
  a=$(run ""); b=$(run "$ARM"); b2=$(run "$ARM"); a2=$(run "")
  echo "$i A1=$a B1=$b B2=$b2 A2=$a2"
done
