#!/bin/bash
# Poll (non-blocking flock) for the shared /tmp/m1-gpu.lock, then run the G25
# multidevice decode while holding that lock through the inherited fd 9.
# Driver = Apple M1 Max iGPU (Borealis default ICD, device 0);
# Peer   = Intel Arc Pro B60 eGPU (intel_icd, device 0 via --peer-icd).
set -euo pipefail
trap "" TERM
G=/home/joshuawarren/scratch/g25md
exec 9<>/tmp/m1-gpu.lock
until flock -n 9; do sleep 2; done
exec > "$G/run2.out" 2> "$G/run2.err"
echo "LOCK-ACQUIRED $(date -u +%FT%TZ)"
cd "$G/repo"
unset VK_DRIVER_FILES VK_ICD_FILENAMES MLX_OMARCHY_CAPS_SIM MLX_OMARCHY_FOREIGN_ICD MLX_OMARCHY_ALLOW_NON_APPLE || true
export OPENBLAS_NUM_THREADS=1
exec "$G/venv/bin/python" scripts/bench_expert_sharding.py \
  --model "$G/model" \
  --devices 0,0 \
  --peer-icd /usr/share/vulkan/icd.d/intel_icd.json \
  --split 16 \
  --budget-gib 12 \
  --peer-budget-gib 1 \
  --page-peer \
  --prompt-ids 9707,11 \
  --tokens 8 \
  --warmup 2 \
  --timeout 1800 \
  --lock-fd 9 \
  --out "$G/decode.json"
