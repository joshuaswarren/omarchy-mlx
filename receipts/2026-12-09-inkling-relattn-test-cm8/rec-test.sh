#!/usr/bin/env bash
# wFK: validate wFK/convres-recompute 22464dc on the 16-inch M1 Max.
#   1. omarchy_sdpa_split_tests at 22464dc (main 4f413ce logs come from the ffc7a50 row).
#   2. wFK/relattn-test-cm8 d9d174b (test-only, parent 4f413ce) in cra/base: rebuild omarchy_sdpa_split_tests and
#      run it on both ICDs.
#   3. Inkling-2-Mini plain decode on the 22464dc wheel (cra/venv-b): arm A = default (G13C runs the conv-norm
#      split + NormApply as two dispatches), arm B = MLX_OMARCHY_INKLING_CONVRES_FUSED=1 (the last-WG fold, which
#      now recomputes the row instead of reading it back through a coherent buffer), arm C =
#      MLX_OMARCHY_GATHER_FP_COMBINE=1 (expert down-projection gather + router-weighted combine in one dispatch,
#      default off). 3 prompts, 5 scored rounds of 64 tokens after 8 warm, rotating arms, token digests compared
#      with arm A, --trace counts dispatches per token per arm. Once on the system Vulkan ICD, once on the
#      packaged ICD.
# The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
HEAD_SHA=22464dc3e142fd46de63f27c19dca7c94b80dcd2
RAT_SHA=d9d174b9694e4007b284ece26bd6bdc74966145d
B=$HOME/scratch/wfk-p2/cra
V=$B/venv-b
T=.work/build-doctest/tests/omarchy/omarchy_sdpa_split_tests
export HF_HUB_OFFLINE=1
[ "$(cat "$B/build-b.done" 2>/dev/null)" = "$HEAD_SHA" ] || { echo "refuse: build not done"; exit 1; }
cd "$HOME/scratch/wfk-p2" || exit 1
sha256sum decode_steady.py mlx_provenance.py "$B/head/$T"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
echo "head $(git -C "$B/head" rev-parse HEAD)"

for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
  log=$B/doctest-b-$(basename "$icd" .json).log
  echo "== doctest b icd $icd"
  VK_ICD_FILENAMES=$icd timeout 600 "$B/head/$T" > "$log" 2>&1
  echo "exit $?"
  grep -E '^\[doctest\] (test cases|assertions|Status)' "$log"
  grep -E 'ERROR:|FATAL' "$log" | sort | uniq -c | head -20
done

git -C "$B/base" fetch -q --depth 1 https://github.com/joshuaswarren/omarchy-mlx.git "$RAT_SHA"
git -C "$B/base" checkout -q --detach FETCH_HEAD
echo "base $(git -C "$B/base" log -1 --format='%H %s')"
if [ "$(git -C "$B/base" rev-parse HEAD)" = "$RAT_SHA" ] &&
  (cd "$B/base" && bash scripts/prepare-mlx.sh) > "$B/rat-prepare.log" 2>&1 &&
  ninja -C "$B/base/.work/build-doctest" omarchy_sdpa_split_tests > "$B/rat-ninja.log" 2>&1; then
  sha256sum "$B/base/$T"
  for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
    log=$B/doctest-rat-$(basename "$icd" .json).log
    echo "== doctest rat icd $icd"
    VK_ICD_FILENAMES=$icd timeout 600 "$B/base/$T" > "$log" 2>&1
    echo "exit $?"
    grep -E '^\[doctest\] (test cases|assertions|Status)' "$log"
    grep -E 'ERROR:|FATAL' "$log" | sort | uniq -c | head -20
  done
else
  echo "rat build failed"
  tail -5 "$B/rat-ninja.log"
fi

out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$(ls "$B"/head/dist/mlx_omarchy-*.whl)")
echo "venv-b: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "${HEAD_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi
for icd in /usr/share/vulkan/icd.d/asahi_icd.aarch64.json /usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json; do
  echo "== decode icd $icd load $(cut -d' ' -f1-3 /proc/loadavg)"
  VK_ICD_FILENAMES=$icd timeout 1200 "$V/bin/python" -u decode_steady.py --rounds 5 --tokens 64 --warm 8 --trace \
    --ab MLX_OMARCHY_INKLING_CONVRES_FUSED=1 --ab MLX_OMARCHY_GATHER_FP_COMBINE=1 \
    --provenance "$HOME/scratch/wfk-p2/mlx_provenance.py" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "decode exit ${PIPESTATUS[0]}"
done
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
