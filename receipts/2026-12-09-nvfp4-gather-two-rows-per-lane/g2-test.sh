#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max: main 6ae77c7 (venv-rm) against 1035e23 (venv-g2h, the nvfp4 lanes-8
# gather takes 2 rows per lane from 6 index rows). Firmware, package and Vulkan device identity; then:
#   1. omarchy_matmul_family_tests built at 1035e23, every gather case; pytest tests/test_gather_fp_swiglu.py and
#      tests/test_gather_nvfp4_lanes_default.py of the same tree with venv-g2h;
#   2. probe_gbits.py: nvfp4 gather bits over 24 cases and Inkling-2-Mini logits bits (prefill + 24 decode steps),
#      dumped by each build and compared;
#   3. decode_steady.py, one process per build in the order main, head, head, main (3 prompts, 8 warm tokens, 3
#      rounds of 64 tokens, --trace), the SoC die and hottest SMC temperature before and after each process;
#      check_digests.py --across on the four logs;
#   4. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=1035e2342b597efb311a1f5cb4b306458bedca7b
BASE_SHA=6ae77c741aa86b92a23edf4be81d574073643520
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/g2-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py mlx_provenance.py g2-wheels/*.whl rm-wheels/*+6ae77c7-*.whl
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

# venv ARM: m = main (venv-rm, rm-wheels), h = head (venv-g2h, g2-wheels)
venv() { [ "$1" = m ] && echo "$B/venv-rm" || echo "$B/venv-g2h"; }
for arm in m h; do
  if [ "$arm" = m ]; then short=${BASE_SHA:0:7} dir=rm-wheels; else short=${HEAD_SHA:0:7} dir=g2-wheels; fi
  w=$(ls "$WORK/$dir"/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done

echo "== matmul_family gather cases at ${HEAD_SHA:0:7}"
T=$B/head/.work/build-doctest/tests/omarchy/omarchy_matmul_family_tests
sha256sum "$T"
timeout 1200 "$T" -tc='gather*' > "$WORK/g2-doctest.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR:|FATAL|TEST CASE:' "$WORK/g2-doctest.log" | head -20
echo "== pytest at ${HEAD_SHA:0:7}"
(cd "$B/head" && timeout 900 "$B/venv-g2h/bin/python" -m pytest -q tests/test_gather_fp_swiglu.py \
  tests/test_gather_nvfp4_lanes_default.py) > "$WORK/g2-pytest.log" 2>&1
echo "exit $?"
tail -3 "$WORK/g2-pytest.log"

echo "== bits"
for arm in m h; do
  timeout 900 "$(venv "$arm")/bin/python" -u probe_gbits.py dump "$WORK/g2-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "dump $arm exit ${PIPESTATUS[0]}"
done
python3 probe_gbits.py compare "$WORK/g2-bits-m.json" "$WORK/g2-bits-h.json"
echo "bits compare exit $?"

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/g2-$n-$arm.log
  echo "== decode $n $(basename "$(venv "$arm")") load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
  timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/g2-[1-4]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/g2-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/g2-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
