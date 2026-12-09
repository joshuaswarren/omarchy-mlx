#!/usr/bin/env bash
# Experiment wheel 4bc7a92 (cra/venv-g) on the 16-inch M1 Max:
#   1. gqmm_arms.py MLX_OMARCHY_GATHER_NVFP4_RPL 2s8 2s4 4s4: chains of 64 dependent nvfp4 gathers on Inkling-2-Mini
#      shapes, k = 1 and 8, arms rotating, output bits against the unset arm;
#   2. probe_flag.py MLX_OMARCHY_GATHER_NVFP4_RPL=2s8|2s4|4s4: Inkling-2-Mini logits bits, prefill and 24 decode
#      steps, the variable unset and set;
#   3. decode_steady.py: arm A = default, B = 2s8, C = 2s4, D = 4s4, 3 prompts, 8 warm tokens, 5 rounds of 64
#      tokens, rotating arms, --trace; check_digests.py on its log.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
LH_SHA=4bc7a9225538f6f071a1dceec89e48ab4d1fec61
B=$WORK/cra
V=$B/venv-g
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$LH_SHA$" "$B/gr-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum gqmm_arms.py probe_flag.py decode_steady.py check_digests.py mlx_provenance.py gr-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
W=$(ls "$WORK"/gr-wheels/mlx_omarchy-*+"${LH_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$W")
echo "venv-g: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${LH_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
echo "== gather chains load $(cut -d' ' -f1-3 /proc/loadavg)"
timeout 900 "$V/bin/python" -u gqmm_arms.py MLX_OMARCHY_GATHER_NVFP4_RPL 2s8 2s4 4s4 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]'
echo "gqmm exit ${PIPESTATUS[0]}"
for flag in MLX_OMARCHY_GATHER_NVFP4_RPL=2s8 MLX_OMARCHY_GATHER_NVFP4_RPL=2s4 MLX_OMARCHY_GATHER_NVFP4_RPL=4s4; do
  echo "== model bits $flag"
  timeout 600 "$V/bin/python" -u probe_flag.py "$flag" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' | tail -4
  echo "probe exit ${PIPESTATUS[0]}"
done
echo "== decode load $(cut -d' ' -f1-3 /proc/loadavg)"
log=$WORK/gr-decode.log
timeout 2400 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
  --ab MLX_OMARCHY_GATHER_NVFP4_RPL=2s8 --ab MLX_OMARCHY_GATHER_NVFP4_RPL=2s4 --ab MLX_OMARCHY_GATHER_NVFP4_RPL=4s4 \
  --provenance "$WORK/mlx_provenance.py" 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]' | tee "$log"
rc=${PIPESTATUS[0]}
echo "decode exit $rc" | tee -a "$log"
python3 check_digests.py "$log"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
