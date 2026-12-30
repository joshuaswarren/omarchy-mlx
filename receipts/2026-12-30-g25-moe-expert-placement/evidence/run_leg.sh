#!/bin/bash
# G25 placement leg. Usage: run_leg.sh <card|apple>
#   card : the Intel Arc Pro B60 eGPU (ANV: 23.66 GiB pure DEVICE_LOCAL VRAM +
#          46.71 GiB sysmem) - the two-heap device this placement is for.
#   apple: the M1 Max GPU (Borealis: one unified 31.14 GiB heap) - evidence
#          that no pure device-local heap exists there, so nothing can take it.
set -uo pipefail
KIND=${1:?card|apple}
G=~/scratch/g25
OUT=$G/out-$KIND
PY=$G/venv/bin/python
export PYTHONPATH=$G/repo
mkdir -p "$OUT"
cd "$G"
case "$KIND" in
  card)
    FX=$G/fx2
    # General buffers (mapped weights, KV, activations) into host-visible
    # sysmem: on a discrete card the general allocator prefers VRAM too.
    export MLX_OMARCHY_VRAM_ACTIVATIONS=0
    export MLX_OMARCHY_ALLOW_NON_APPLE=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json MLX_OMARCHY_DEVICE_INDEX=0 ;;
  apple)
    FX=$G/fx3
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json ;;
esac
if [ ! -f "$FX/plan.json" ]; then
  case "$KIND" in
    card)  HOT=24; VOCAB=32768; HEAP=25400705024 ;;   # B60: 23.66 GiB VRAM heap
    apple) HOT=36; VOCAB=151936; HEAP=33432797184 ;;   # M1 Max: one 31.14 GiB unified heap
  esac
  "$PY" "$G"/repo/scripts/moe_expert_banks.py fixture "$FX" --layers 12 --experts 128 --hidden 4096 --moe-inter 1216 \
    --heads 32 --kv-heads 8 --head-dim 128 --vocab $VOCAB --top-k 8 --hot-experts $HOT --seed 0 --shard-bytes 4294967296 \
    --device-local-heap-bytes $HEAP
fi
# The card plan must be the card fixture's own (review round 1: the first leg ran on the Apple plan).
[ "$KIND" != card ] || "$PY" -c "import json,sys; p=json.load(open('$FX/plan.json')); assert p['device_local_heap_bytes']==25400705024, p['device_local_heap_bytes']"
echo "LEG-START kind=$KIND $(date -u +%FT%TZ) boot=$(cat /proc/sys/kernel/random/boot_id) kernel=$(uname -r)"
echo "mlx wheel: $($PY -c 'import mlx.core as mx; print(mx.__version__)')"
vulkaninfo 2>/dev/null | grep -E "deviceName|deviceType|driverInfo|memoryHeaps: count|^\s+(size|budget)\s|^\s+propertyFlags|MEMORY_PROPERTY|MEMORY_HEAP" > "$OUT/vulkaninfo.txt"
free -g | sed -n 2p
"$PY" -c 'import mlx.core as mx; d=mx.device_info(); print({k: d[k] for k in ("device_name","driver","driver_info","total_memory","device_local_memory","unified_memory")})'

# Arm A: the plan's environment; the weight log is this process's stderr.
export MLX_OMARCHY_VRAM_WEIGHTS="$FX"
export MLX_OMARCHY_HYBRID_OFFLOAD=1
export MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES=$("$PY" -c "import json;print(json.load(open('$FX/plan.json'))['kv_reserve_bytes'])")
export MLX_OMARCHY_VRAM_WEIGHTS_LOG=1
echo "ARM-A env: VRAM_WEIGHTS=$MLX_OMARCHY_VRAM_WEIGHTS HYBRID_OFFLOAD=1 KV_RESERVE=$MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES"
"$PY" "$G"/repo/scripts/moe_expert_placement_check.py "$FX" --weights-log "$OUT/armA.weights.log" --out "$OUT/armA.json" --decode 32 --prefill 512 2> "$OUT/armA.weights.log"
echo "ARM-A rc=$?"
if [ "$KIND" = card ]; then
  "$PY" "$G"/repo/scripts/moe_expert_stats.py "$FX" --random-tokens 16 --num-prompts 4 --max-tokens 8 --out "$OUT/armC-stats.json" 2> "$OUT/armC.stderr.log"
  echo "ARM-C rc=$?"
  # Arm B: control, the env unset.
  unset MLX_OMARCHY_HYBRID_OFFLOAD MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES
  export MLX_OMARCHY_VRAM_WEIGHTS=0
  "$PY" "$G"/repo/scripts/moe_expert_placement_check.py "$FX" --weights-log "$OUT/armB.weights.log" --out "$OUT/armB.json" --decode 8 --prefill 256 --control 2> "$OUT/armB.weights.log"
  echo "ARM-B rc=$?"
fi
free -g | sed -n 2p
"$PY" "$G"/summarize.py "$OUT" "$FX" "$KIND"
echo "LEG-DONE kind=$KIND $(date -u +%FT%TZ)"
