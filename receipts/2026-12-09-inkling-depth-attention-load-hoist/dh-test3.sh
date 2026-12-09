#!/usr/bin/env bash
# Experiment wheel of fddf786 on the 16-inch M1 Max (hoisted depth attention loads; the norm
# kernel's epilogue as the original). Installs it into a fresh cra/venv-d (re-patching a reinstalled mlx-lm in
# cra/venv-c failed: the files the series adds were still there), then:
#   1. probe_hoist2.py: depth_attention / depth_attention_norm bits with MLX_OMARCHY_INKLING_DEPTH_HOIST unset and
#      set over 432 shape cases, then Inkling-2-Mini chat prefill and 24 decode steps;
#   2. decode_steady.py: arm A = default, arm B = MLX_OMARCHY_INKLING_DEPTH_HOIST=1, 3 prompts, 8 warm tokens,
#      5 rounds of 64 tokens, rotating arms; it exits 1 if arm B changes a token; check_digests.py on its log.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
DH_SHA=fddf786b99695723aa5cbd1dd8b4d68bc35e209c
SHORT=${DH_SHA:0:7}
B=$WORK/cra
V=$B/venv-d
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q " $DH_SHA$" "$B/rt-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
W=$(ls "$WORK"/dh-wheels/mlx_omarchy-*+"$SHORT"-cp314-cp314-linux_aarch64.whl)
S=$(ls "$WORK"/dh-wheels/mlx-*+"$SHORT"-py3-none-any.whl)
sha256sum decode_steady.py check_digests.py probe_hoist2.py mlx_provenance.py "$W" "$S"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
[ ! -e "$V" ] || { echo "refuse: $V exists"; exit 1; }
python3 -m venv --system-site-packages "$V"
printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$V/lib/python3.14/site-packages/omarchy-system-deps.pth"
"$V/bin/python" -m pip install -q --no-deps "$W" "$S" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
(cd "$B/head" && bash scripts/apply-mlx-lm-patches.sh "$V") > "$B/d-apply.log" 2>&1
tail -2 "$B/d-apply.log"
grep -q "does not apply" "$B/d-apply.log" && { echo "refuse: patch series did not apply"; exit 1; }
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$W")
echo "venv-d: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$SHORT"; then
  echo "provenance failed"
  exit 1
fi
echo "== probe"
timeout 900 "$V/bin/python" -u probe_hoist2.py 2>&1 | grep -vE '^\[notice\]|^\[transformers\]'
echo "probe exit ${PIPESTATUS[0]}"
echo "== decode load $(cut -d' ' -f1-3 /proc/loadavg)"
log=$WORK/dh3-decode.log
timeout 1500 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
  --ab MLX_OMARCHY_INKLING_DEPTH_HOIST=1 --provenance "$WORK/mlx_provenance.py" 2>&1 \
  | grep -vE '^\[notice\]|^\[transformers\]' | tee "$log"
rc=${PIPESTATUS[0]}
echo "decode exit $rc" | tee -a "$log"
python3 check_digests.py "$log"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
