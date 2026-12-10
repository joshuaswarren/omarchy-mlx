#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max: main 07508f38 (cra/venv-cbm) against the PR head (cra/venv-cbh: the
# InklingMoeCombine -> InklingPostMlpConvRes decode fold). Firmware, package and Vulkan device identity; then:
#   1. a cc1plus count (another build on the host invalidates the timing);
#   2. omarchy_fused_chain_tests built at the head: the two fold cases, then the whole suite;
#   3. probe_gbits.py: Inkling-2-Mini logits bits (prefill + 24 decode steps), dumped by each build and compared;
#   4. decode_steady.py, one process per build in the order main, head, head, main, for Inkling-2-Mini-4bit (3
#      prompts, 8 warm tokens, 3 rounds of 64 tokens, --trace), the SoC die and hottest SMC temperature before and
#      after each process; check_digests.py --across;
#   5. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
BASE_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
HEAD_SHA=${1:?usage: cb-test.sh HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/cb-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py mlx_provenance.py cb-wheels/*.whl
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

# venv ARM: m = main (cra/venv-cbm), h = head (cra/venv-cbh)
venv() { [ "$1" = m ] && echo "$B/venv-cbm" || echo "$B/venv-cbh"; }
for arm in m h; do
  if [ "$arm" = m ]; then short=${BASE_SHA:0:7}; else short=${HEAD_SHA:0:7}; fi
  w=$(ls "$WORK"/cb-wheels/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

bin=$(find "$B/head/.work/build-doctest" -name omarchy_fused_chain_tests -type f | head -1)
sha256sum "$bin"
echo "== omarchy_fused_chain_tests -tc='eager moe combine*'"
timeout 900 "$bin" -tc='eager moe combine*' > "$WORK/cb-fold-tests.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR|FATAL' "$WORK/cb-fold-tests.log" | head -12
echo "== omarchy_fused_chain_tests (whole suite)"
timeout 1800 "$bin" > "$WORK/cb-fused-chain-tests.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR|FATAL' "$WORK/cb-fused-chain-tests.log" | head -12

echo "== bits"
for arm in m h; do
  timeout 900 "$(venv "$arm")/bin/python" -u probe_gbits.py dump "$WORK/cb-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "dump $arm exit ${PIPESTATUS[0]}"
done
python3 probe_gbits.py compare "$WORK/cb-bits-m.json" "$WORK/cb-bits-h.json"
echo "bits compare exit $?"

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/cb-i-$n-$arm.log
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
python3 check_digests.py --across "$WORK"/cb-i-[1-4]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/cb-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/cb-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
