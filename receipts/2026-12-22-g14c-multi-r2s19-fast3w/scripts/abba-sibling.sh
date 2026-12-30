#!/bin/bash
# R2S19W2Fast3w (608-thr/38-col) vs R2S8W2Fast3w (256-thr/16-col) sibling ABBA.
# Both legs pin the reaching envs; only MULTI_3W_R2S19 differs.
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1
cd ~/src/omarchy-mlx-w7w/receipts/2026-12-22-g14c-multi-r2s19-fast3w/scripts
M="${M2_MODEL:-$HOME/models/SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/0867d98bfb174b042d88461c0e7c97b86b34b381/}"
BASE="MLX_OMARCHY_MULTI_R2S16=0 MLX_OMARCHY_Q4_UPFRONT=0 MLX_OMARCHY_QMM_FAST_ONLY=1"
run(){ env $1 flock -w 600 /tmp/m2-gpu.lock timeout 240 ~/venvs/r29-cand/bin/python bench_decode.py --model "$M" --prompt "What is the capital of France?" --raw-prompt --tokens 32 2>/dev/null | tail -1 | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['decode_tps'],r['ids_sha256_16'])"; }
A="$BASE MLX_OMARCHY_MULTI_3W_R2S19=0"
B="$BASE MLX_OMARCHY_MULTI_3W_R2S19=1"
echo "pair A(R2S8W2Fast3w) B(R2S19W2Fast3w)"
for i in $(seq 1 "${PAIRS:-10}"); do
  a=$(run "$A"); b=$(run "$B"); b2=$(run "$B"); a2=$(run "$A")
  echo "$i A1=$a B1=$b B2=$b2 A2=$a2"
done
