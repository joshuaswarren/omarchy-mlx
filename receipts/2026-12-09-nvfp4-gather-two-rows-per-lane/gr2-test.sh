#!/usr/bin/env bash
# Experiment wheel 4bc7a92 (cra/venv-g) on the 16-inch M1 Max: gqmm_arms.py MLX_OMARCHY_GATHER_NVFP4_RPL 2s8 2s4 for
# k = 1, 2, 3, 4, 6, 8, 12 and 16 experts (chains of 64 dependent nvfp4 gathers on Inkling-2-Mini shapes, arms
# rotating, output bits against the unset arm), to find the expert count where 2 rows per lane starts to win.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
GR_SHA=4bc7a9225538f6f071a1dceec89e48ab4d1fec61
B=$WORK/cra
V=$B/venv-g
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$GR_SHA$" "$B/gr-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum gqmm_arms.py mlx_provenance.py gr-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
W=$(ls "$WORK"/gr-wheels/mlx_omarchy-*+"${GR_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$W")
echo "venv-g: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${GR_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
echo "== gather chains load $(cut -d' ' -f1-3 /proc/loadavg)"
GQMM_KS=1,2,3,4,6,8,12,16 timeout 1500 "$V/bin/python" -u gqmm_arms.py MLX_OMARCHY_GATHER_NVFP4_RPL 2s8 2s4 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]'
echo "gqmm exit ${PIPESTATUS[0]}"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
