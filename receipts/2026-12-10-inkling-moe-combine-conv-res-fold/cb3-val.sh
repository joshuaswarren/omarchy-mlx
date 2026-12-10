#!/usr/bin/env bash
# Validation half of the fold A/B on the 16-inch M1 Max: main 07508f38 (cra/venv-cbm) and the MoE combine ->
# post-MLP conv-res fold on that main (f097d970, cra/venv-cbh2; the same library patch as the PR head). Firmware,
# package and Vulkan device identity; then:
#   1. omarchy_fused_chain_tests built at the head: the two fold cases, then the whole suite;
#   2. probe_gbits.py: Inkling-2-Mini logits bits (prefill + 24 decode steps), dumped by each build and compared;
#   3. seq_census.py per build (a lone trace process): every dispatch of one Inkling-2-Mini decode token; then
#      decode_steady.py --trace-only per build: dispatches and submissions per decode token over 16 tokens;
#   4. a Vulkan device reopen in a new process.
# No timing: the decode timing is the perf half (cb3-perf.sh). System Vulkan ICD.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
BASE_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
HEAD_SHA=${1:?usage: cb3-val.sh HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/cb2-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/head" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/head is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py seq_census.py grid_census.py mlx_provenance.py \
  cb-wheels/*+"${BASE_SHA:0:7}"-*.whl cb-wheels/*+"${HEAD_SHA:0:7}"-*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
for f in os-fw-version system-fw-version m1n1-stage2-version; do
  echo "firmware $f: $(tr -d '\0' < "/proc/device-tree/chosen/asahi,$f")"
done
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null |
  grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
SMC=$(dirname "$(grep -l '^macsmc_hwmon$' /sys/class/hwmon/hwmon*/name | head -1)")

# die_mc: the SoC die temperature in millidegrees C
die_mc() {
  local l
  for l in "$SMC"/temp*_label; do
    if [ "$(cat "$l")" = "SoC Die Temperature" ]; then
      cat "${l%_label}_input"
      return
    fi
  done
  echo 0
}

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

# cool: wait until the SoC die reads 80 C or less, at most 240 s
cool() {
  local t=0
  while [ "$t" -lt 240 ] && [ "$(die_mc)" -gt 80000 ]; do
    sleep 10
    t=$((t + 10))
  done
  echo "waited ${t} s"
}

# venv ARM: m = main (cra/venv-cbm), h = head (cra/venv-cbh2)
venv() { [ "$1" = m ] && echo "$B/venv-cbm" || echo "$B/venv-cbh2"; }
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
timeout 900 "$bin" -tc='eager moe combine*' > "$WORK/cb3-fold-tests.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR|FATAL' "$WORK/cb3-fold-tests.log" | head -12
echo "== omarchy_fused_chain_tests (whole suite)"
timeout 1800 "$bin" > "$WORK/cb3-fused-chain-tests.log" 2>&1
echo "exit $?"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR|FATAL' "$WORK/cb3-fused-chain-tests.log" | head -16

echo "== bits"
for arm in m h; do
  timeout 900 "$(venv "$arm")/bin/python" -u probe_gbits.py dump "$WORK/cb3-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  echo "dump $arm exit ${PIPESTATUS[0]}"
done
python3 probe_gbits.py compare "$WORK/cb3-bits-m.json" "$WORK/cb3-bits-h.json"
echo "bits compare exit $?"

C=$B/head/overlay/mlx/backend/omarchy/compute.h
for arm in m h; do
  log=$WORK/cb3-census-$arm.log
  timeout 600 "$(venv "$arm")/bin/python" -u seq_census.py "$C" > "$log" 2>&1
  echo "census $arm exit $?: $(sed '/^== adjacent pairs/q' "$log" | grep -cE '^ *[0-9]+ +[0-9]+ ') dispatches per token," \
    "InklingMoeCombineBF16 $(grep -cE ' InklingMoeCombineBF16$' "$log"), *CombineSg32BF16" \
    "$(sed '/^== adjacent pairs/q' "$log" | grep -cE 'ResSplit(Apply)?CombineSg32BF16$')"
done
for arm in m h; do
  timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --trace-only \
    --provenance "$WORK/mlx_provenance.py" > "$WORK/cb3-trace-$arm.log" 2>&1
  echo "trace $arm exit $?: $(grep -E '^trace arm A' "$WORK/cb3-trace-$arm.log")"
done

echo "== reopen"
vulkaninfo --summary > "$B/cb3-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/cb3-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
