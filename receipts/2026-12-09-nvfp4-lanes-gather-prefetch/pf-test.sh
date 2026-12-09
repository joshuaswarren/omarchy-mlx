#!/usr/bin/env bash
# Experiment wheel cdb585e (cra/venv-p) on the 16-inch M1 Max, MLX_OMARCHY_GATHER_NVFP4_PREFETCH unset and set:
#   1. gqmm_ab.py: chains of 64 dependent nvfp4 gathers on Inkling-2-Mini shapes, k = 1 and 8, wall clock, bits;
#   2. probe_flag.py: Inkling-2-Mini logits bits, prefill and 24 decode steps;
#   3. decode_steady.py: arm A = default, arm B = the variable set, 3 prompts, 8 warm tokens, 5 rounds of 64 tokens,
#      rotating arms, --trace; check_digests.py on its log.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
PF_SHA=cdb585e5f73bb1dacbe165ef7dba2af91d245a26
B=$WORK/cra
V=$B/venv-p
FLAG=MLX_OMARCHY_GATHER_NVFP4_PREFETCH
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$PF_SHA$" "$B/pf-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum gqmm_ab.py probe_flag.py decode_steady.py check_digests.py mlx_provenance.py pf-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
W=$(ls "$WORK"/pf-wheels/mlx_omarchy-*+"${PF_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$W")
echo "venv-p: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${PF_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
echo "== gather chains"
timeout 600 "$V/bin/python" -u gqmm_ab.py "$FLAG" 2>&1 | grep -vE '^\[notice\]'
echo "gqmm exit ${PIPESTATUS[0]}"
echo "== model bits"
timeout 600 "$V/bin/python" -u probe_flag.py "$FLAG" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]'
echo "probe exit ${PIPESTATUS[0]}"
echo "== decode load $(cut -d' ' -f1-3 /proc/loadavg)"
log=$WORK/pf-decode.log
timeout 1500 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
  --ab "$FLAG=1" --provenance "$WORK/mlx_provenance.py" 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]' | tee "$log"
rc=${PIPESTATUS[0]}
echo "decode exit $rc" | tee -a "$log"
python3 check_digests.py "$log"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
