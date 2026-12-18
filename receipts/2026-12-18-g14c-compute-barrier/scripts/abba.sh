#!/bin/bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_FOREIGN_ICD=$VK_ICD_FILENAMES MLX_OMARCHY_ALLOW_NON_APPLE=1 MLX_DISABLE_COMPILE=1 MLX_OMARCHY_NO_MLXLM_WARNING=1
cd ~/src/omarchy-mlx
M="${M2_MODEL:-$HOME/models/SiddhJagani--Qwen3.8-2B-mlx-4Bit/snapshots/0867d98bfb174b042d88461c0e7c97b86b34b381/}"
run(){ env $1 flock -w 600 /tmp/m2-gpu.lock timeout 240 ~/venvs/r29-cand/bin/python bench_decode.py --model "$M" --prompt "What is the capital of France?" --raw-prompt --tokens 32 2>/dev/null | tail -1 | python3 -c "import json,sys; r=json.load(sys.stdin); print(r[\"decode_tps\"],r[\"ids_sha256_16\"])"; }
# Pin both arms: post-merge the default IS the compute barrier, so an unset arm A would silently run A-vs-A.
A="MLX_OMARCHY_COMPUTE_BARRIER=0"
B="MLX_OMARCHY_COMPUTE_BARRIER=1"
echo "pair A(full-barrier) B(compute-barrier)"
for i in $(seq 1 "${PAIRS:-10}"); do
  a=$(run "$A"); b=$(run "$B"); b2=$(run "$B"); a2=$(run "$A")
  echo "$i A1=$a B1=$b B2=$b2 A2=$a2"
done
