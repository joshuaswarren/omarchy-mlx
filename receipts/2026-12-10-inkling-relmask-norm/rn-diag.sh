#!/usr/bin/env bash
# Where the #2108 build's Inkling-2-Mini logits leave main's, on the 16-inch M1 Max: (1) probe_sbits.py dump again
# with each build (cra/venv-rnm main, cra/venv-rnh #2108) and compare with the rn-ab dumps, so each build's
# repeatability is known; (2) rn_diag.py in venv-rnh: per decode step, both masks of every sliding-attention call,
# the first mismatch saved to rn-diag.npz. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum probe_sbits.py rn_diag.py || exit 1
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for arm in m h; do
  timeout 900 "$B/venv-rn$arm/bin/python" -u probe_sbits.py dump "$WORK/rn-bits-${arm}2.json" 2>&1 |
    grep -vE '^\[notice\]|^\[transformers\]' | tail -1
  python3 probe_sbits.py compare "$WORK/rn-bits-$arm.json" "$WORK/rn-bits-${arm}2.json"
  echo "compare $arm vs ${arm}2 exit $?"
done
python3 probe_sbits.py compare "$WORK/rn-bits-m2.json" "$WORK/rn-bits-h2.json"
echo "compare m2 vs h2 exit $?"
timeout 900 "$B/venv-rnh/bin/python" -u rn_diag.py "$WORK/rn-diag.npz" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]'
echo "diag exit ${PIPESTATUS[0]}"
echo "== done"
