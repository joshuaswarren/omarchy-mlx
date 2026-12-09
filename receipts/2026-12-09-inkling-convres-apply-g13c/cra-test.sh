#!/usr/bin/env bash
# validate ffc7a50 on the 16-inch M1 Max.
#   1. omarchy_sdpa_split_tests at head and at main 4f413ce (classify head failures against main).
#   2. Inkling-2-Mini plain decode on the head wheel (cra/venv): arm A = default (G13C now runs the conv-norm
#      split + NormApply as two dispatches), arm B = MLX_OMARCHY_INKLING_CONVRES_FUSED=1 (the last-WG fold).
#      3 prompts, 5 scored rounds of 64 tokens after 8 warm, rotating arms, token digests must match arm A,
#      --trace counts dispatches per token per arm. Once on the system Vulkan ICD, once on the packaged ICD.
# The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=ffc7a501bdea665fdaa69bd02d467311ad1ea7cb
B=$WORK/cra
V=$B/venv
T=.work/build-doctest/tests/omarchy/omarchy_sdpa_split_tests
export HF_HUB_OFFLINE=1
[ "$(cat "$B/build.done" 2>/dev/null)" = "$HEAD_SHA" ] || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py mlx_provenance.py "$B/head/$T" "$B/base/$T"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
echo "head $(git -C "$B/head" rev-parse HEAD) base $(git -C "$B/base" rev-parse HEAD)"

for side in head base; do
  for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
    echo "== doctest $side icd $icd"
    VK_ICD_FILENAMES=$icd timeout 600 "$B/$side/$T" > "$B/doctest-$side-$(basename "$icd" .json).log" 2>&1
    echo "exit $?"
    grep -E '^\[doctest\] (test cases|assertions|Status)' "$B/doctest-$side-$(basename "$icd" .json).log"
    grep -E 'ERROR:|FATAL' "$B/doctest-$side-$(basename "$icd" .json).log" | sort | uniq -c | head -20
  done
done

out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$(ls "$B"/head/dist/mlx_omarchy-*.whl)")
echo "venv: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${HEAD_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
  log=$B/decode-$(basename "$icd" .json).log
  echo "== decode icd $icd load $(cut -d' ' -f1-3 /proc/loadavg)"
  VK_ICD_FILENAMES=$icd timeout 1200 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
    --ab MLX_OMARCHY_INKLING_CONVRES_FUSED=1 --provenance "$WORK/mlx_provenance.py" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]' | tee "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" | tee -a "$log"
  [ "$rc" -eq 0 ] || exit 1
done
python3 check_digests.py "$B"/decode-*.log || exit 1
echo "$HEAD_SHA" > "$B/test-a.done"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
