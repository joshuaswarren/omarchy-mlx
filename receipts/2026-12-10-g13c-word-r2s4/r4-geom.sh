#!/usr/bin/env bash
# The d7590af6 test binaries (cra/head/.work/build-doctest) on the 16-inch M1 Max (G13C):
# 1. omarchy_qmm_geometry_tests with the head defaults, then with MLX_OMARCHY_WORD_R2S4=0 MLX_OMARCHY_LM_R2S32=0
#    (the main 378d1940 picks on G13C);
# 2. the k768 child under MLX_OMARCHY_QMM_GEOM=2x4 and 2x16kcont with MLX_OMARCHY_TRACE_DISPATCH=1, head
#    defaults: kernel ids per run and a byte compare of the outputs;
# 3. omarchy_capability_sim_tests once per profile it lists.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
B=$WORK/cra
T=$B/head/.work/build-doctest/tests/omarchy
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
test "$(git -C "$B/head" rev-parse HEAD)" = d7590af6acf6bd9eff8441dce9683cc600e8569f || { echo "head moved"; exit 1; }
sha256sum "$T/omarchy_qmm_geometry_tests" "$T/omarchy_capability_sim_tests"
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"

echo "== geometry, head defaults"
timeout 900 "$T/omarchy_qmm_geometry_tests" > "$WORK/r4g-geom-head.log" 2>&1
echo "exit $?"
grep -E '^FAIL|GEOM-TEST' "$WORK/r4g-geom-head.log"
echo "== geometry, MLX_OMARCHY_WORD_R2S4=0 MLX_OMARCHY_LM_R2S32=0"
MLX_OMARCHY_WORD_R2S4=0 MLX_OMARCHY_LM_R2S32=0 timeout 900 "$T/omarchy_qmm_geometry_tests" \
  > "$WORK/r4g-geom-mainpicks.log" 2>&1
echo "exit $?"
grep -E '^FAIL|GEOM-TEST' "$WORK/r4g-geom-mainpicks.log"

echo "== k768 child kernels (ComputeKernel ids), head defaults"
for g in 2x4 2x16kcont; do
  MLX_OMARCHY_QMM_GEOM=$g MLX_OMARCHY_TRACE_DISPATCH=1 timeout 300 "$T/omarchy_qmm_geometry_tests" \
    --child k768 "$B/r4g-k768-$g.bin" > "$WORK/r4g-k768-$g.log" 2>&1
  echo "$g exit $? kernels: $(grep -oE 'DISPATCH kernel=[0-9]+ count=[0-9]+ gx=[0-9]+' "$WORK/r4g-k768-$g.log" \
    | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
done
cmp "$B/r4g-k768-2x4.bin" "$B/r4g-k768-2x16kcont.bin" && echo "k768 outputs identical" || echo "k768 outputs differ"

echo "== capability sim profiles"
profiles=$("$T/omarchy_capability_sim_tests" 2>&1 | sed -n 's/^profiles: //p')
for p in $profiles; do
  timeout 900 "$T/omarchy_capability_sim_tests" "$p" > "$WORK/r4g-capsim-$p.log" 2>&1
  rc=$?
  echo "$p exit $rc $(grep -E '^\[doctest\] (test cases|assertions)' "$WORK/r4g-capsim-$p.log" | tr -s ' ' | tr '\n' ' ')"
done
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
