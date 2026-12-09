#!/usr/bin/env bash
# Inkling-2-Mini plain decode on the 16-inch M1 Max against the per-process submission settings. The G13C
# moe_decode_budget (60000 work-groups per submission) was calibrated on 2026-12-05 at ~29 ms/token; decode is now
# ~21 ms/token. Arms (each a fresh process, env read once per process): default; MLX_OMARCHY_BATCH_WORK =
# 40000 / 80000 / 120000 / 0 (uncapped); MLX_OMARCHY_WAVE_SCHED=0. Two passes, the second in reverse order.
# Each process: decode_steady.py, 3 prompts, 8 warm tokens, then 3 rounds of 64 tokens. Wheel: cra/venv (ffc7a50,
# the G13C two-dispatch conv-norm default). System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=ffc7a501bdea665fdaa69bd02d467311ad1ea7cb
B=$WORK/cra
V=$B/venv
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py mlx_provenance.py
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
out=$("$V/bin/python" mlx_provenance.py)
echo "venv: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${HEAD_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
arms=(default BATCH_WORK=40000 BATCH_WORK=80000 BATCH_WORK=120000 BATCH_WORK=0 WAVE_SCHED=0)
order=("${arms[@]}")
for ((i = ${#arms[@]} - 1; i >= 0; i--)); do
  order+=("${arms[i]}")
done
for arm in "${order[@]}"; do
  envs=()
  [ "$arm" = default ] || envs=("MLX_OMARCHY_$arm")
  echo "== arm $arm load $(cut -d' ' -f1-3 /proc/loadavg)"
  env "${envs[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -E '^(chat|code|eng) \| A '
  echo "decode exit ${PIPESTATUS[0]}"
done
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
