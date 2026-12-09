#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max: main 740cc11 (venv-pm) against a558b8d (venv-ph, the nvfp4 lanes gather
# loads the next weight and scale words first). Firmware, package and Vulkan device identity; then:
#   1. omarchy_matmul_family_tests built at a558b8d, the gather decode cases; pytest tests/test_gather_fp_swiglu.py
#      and tests/test_gather_nvfp4_lanes_default.py of the same tree with venv-ph;
#   2. probe_gbits.py: nvfp4 gather bits over 24 cases and Inkling-2-Mini logits bits (prefill + 24 decode steps),
#      dumped by each build and compared;
#   3. decode_steady.py, one process per build in the order main, head, head, main (3 prompts, 8 warm tokens, 3
#      rounds of 64 tokens, --trace), the SoC die and hottest SMC temperature before and after each process;
#      check_digests.py --across on the four logs;
#   4. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=a558b8d2402dbc18023b873e3abe864ef232ceb0
BASE_SHA=740cc11b7e5662ae04c633603fc0119de876ee78
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA $BASE_SHA$" "$B/pd-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py mlx_provenance.py pd-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for f in os-fw-version system-fw-version m1n1-stage2-version; do
  echo "firmware $f: $(tr -d '\0' < "/proc/device-tree/chosen/asahi,$f")"
done
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null |
  grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
SMC=$(dirname "$(grep -l '^macsmc_hwmon$' /sys/class/hwmon/hwmon*/name | head -1)")

# temps: the SoC die temperature and the hottest readable SMC sensor, in degrees C
temps() {
  local die=0 max=0 v l
  for l in "$SMC"/temp*_label; do
    v=$(cat "${l%_label}_input" 2>/dev/null) || continue
    [ "$(cat "$l")" = "SoC Die Temperature" ] && die=$v
    [ "$v" -gt "$max" ] && max=$v
  done
  printf 'soc_die %s.%s C, max sensor %s.%s C' "$((die / 1000))" "$((die % 1000 / 100))" "$((max / 1000))" \
    "$((max % 1000 / 100))"
}

for arm in m h; do
  short=$([ "$arm" = m ] && echo "${BASE_SHA:0:7}" || echo "${HEAD_SHA:0:7}")
  w=$(ls "$WORK"/pd-wheels/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$B/venv-p$arm/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "venv-p$arm: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done

echo "== matmul_family gather decode cases at ${HEAD_SHA:0:7}"
T=$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests
sha256sum "$T"
timeout 900 "$T" -tc='gather_qmm nvfp4 and mxfp8 decode*,gather_qmm fp4 Group4 lanes kernels*' \
  > "$WORK/pd-doctest.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR:|FATAL|TEST CASE:' "$WORK/pd-doctest.log" | head -20
echo "== pytest at ${HEAD_SHA:0:7}"
(cd "$B/head" && timeout 900 "$B/venv-ph/bin/python" -m pytest -q tests/test_gather_fp_swiglu.py \
  tests/test_gather_nvfp4_lanes_default.py) > "$WORK/pd-pytest.log" 2>&1
echo "exit $?"
tail -3 "$WORK/pd-pytest.log"

echo "== bits"
for arm in m h; do
  timeout 900 "$B/venv-p$arm/bin/python" -u probe_gbits.py dump "$WORK/pd-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "dump $arm exit ${PIPESTATUS[0]}"
done
python3 probe_gbits.py compare "$WORK/pd-bits-m.json" "$WORK/pd-bits-h.json"
echo "bits compare exit $?"

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/pd-$n-$arm.log
  echo "== decode $n venv-p$arm load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
  timeout 600 "$B/venv-p$arm/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/pd-[1-4]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/pd-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/pd-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
