#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max: main 3accd06 (venv-m) against 4035d3d (venv-h,
# hoisted depth attention vec4 loads). Each venv is new, with the wheel of its build and mlx-lm 0.32.0 patched by
# that build's series. Then:
#   1. omarchy_sdpa_split_tests built at 4035d3d (depth attention cases included);
#   2. probe_bits.py: depth attention bits over 432 cases and Inkling-2-Mini logits bits (prefill + 24 decode
#      steps), dumped by each build and compared;
#   3. decode_steady.py, one process per build in the order main, head, head, main: 3 prompts, 8 warm tokens,
#      3 rounds of 64 tokens, --trace; check_digests.py --across on the four logs.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=4035d3d390d2dafb21a057424ed281779e5dc30b
BASE_SHA=3accd062c7c9d0e399207353542960b7418a0696
B=$WORK/cra
LMWHL=$WORK/wheels/mlx_lm-0.32.0-py3-none-any.whl
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA $BASE_SHA$" "$B/dhd-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_bits.py mlx_provenance.py dhd-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"

# venv NAME SHA TREE: a new venv with the wheel built at SHA and the patch series of TREE; checks provenance
venv() {
  local v=$B/$1 short=${2:0:7} w s out
  w=$(ls "$WORK"/dhd-wheels/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  s=$(ls "$WORK"/dhd-wheels/mlx-*+"$short"-py3-none-any.whl)
  [ ! -e "$v" ] || { echo "refuse: $v exists"; return 1; }
  python3 -m venv --system-site-packages "$v"
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$v/bin/python" -m pip install -q --no-deps "$w" "$s" "$LMWHL" 2>&1 | grep -v '^\[notice\]'
  (cd "$B/$3" && bash scripts/apply-mlx-lm-patches.sh "$v") > "$B/$1-apply.log" 2>&1
  if grep -q "does not apply" "$B/$1-apply.log"; then
    echo "refuse: patch series did not apply in $1"
    return 1
  fi
  out=$("$v/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$1: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  printf '%s\n' "$out" | grep -q '"verified": "match"' && printf '%s\n' "$out" | grep -q "+$short"
}
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
[ "$(git -C "$B/base" rev-parse HEAD)" = "$BASE_SHA" ] || { echo "refuse: cra/base is not $BASE_SHA"; exit 1; }
venv venv-m "$BASE_SHA" base || { echo "provenance failed"; exit 1; }
venv venv-h "$HEAD_SHA" head || { echo "provenance failed"; exit 1; }

echo "== sdpa_split tests at ${HEAD_SHA:0:7}"
T=$B/head/.work/build-doctest/tests/omarchy/omarchy_sdpa_split_tests
sha256sum "$T"
timeout 900 "$T" > "$WORK/dhd-sdpa.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR:|FATAL|TEST CASE:' "$WORK/dhd-sdpa.log" | head -40

echo "== bits"
for arm in m h; do
  timeout 900 "$B/venv-$arm/bin/python" -u probe_bits.py dump "$WORK/dhd-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "dump $arm exit ${PIPESTATUS[0]}"
done
python3 probe_bits.py compare "$WORK/dhd-bits-m.json" "$WORK/dhd-bits-h.json"
echo "bits compare exit $?"

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/dhd-$n-$arm.log
  echo "== decode $n venv-$arm load $(cut -d' ' -f1-3 /proc/loadavg)"
  timeout 600 "$B/venv-$arm/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  grep -E '^provenance:|^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/dhd-[1-4]-?.log || exit 1
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
