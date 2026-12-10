#!/usr/bin/env bash
# Validation of the conv-norm NormApply -> depth-attention fold on the 16-inch M1 Max: 0a48ad39 (cra/venv-nd; the
# fold on f097d970, the same patch as PR head 74225d97) against f097d970 (cra/venv-cbh2, the MoE combine fold) and
# main 07508f38 (cra/venv-cbm). Firmware, package and Vulkan device identity; then:
#   1. omarchy_fused_chain_tests built at 0a48ad39: the NormApply and combine fold cases, then the whole suite;
#   2. probe_gbits.py: Inkling-2-Mini logits bits (prefill + 24 decode steps) dumped by each build and compared;
#   3. seq_census.py for 0a48ad39 (a lone trace process): every dispatch of one Inkling-2-Mini decode token;
#   4. decode_steady.py --trace-only for f097d970 and 0a48ad39: dispatches and submissions per decode token;
#   5. a Vulkan device reopen in a new process.
# No timing (fold3-perf.sh). System Vulkan ICD.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
MAIN_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
COMB_SHA=f097d970ce7af76d5543f1ea034d5ae6bc37c730
HEAD_SHA=${1:?usage: nd-val.sh HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/nd-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/base" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/base is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py seq_census.py mlx_provenance.py \
  cb-wheels/*+"${MAIN_SHA:0:7}"-*.whl cb-wheels/*+"${COMB_SHA:0:7}"-*.whl cb-wheels/*+"${HEAD_SHA:0:7}"-*.whl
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

# venv ARM / sha ARM: m = main (cra/venv-cbm), c = the combine fold (cra/venv-cbh2), n = combine + NormApply fold
# (cra/venv-nd)
venv() { case "$1" in m) echo "$B/venv-cbm" ;; c) echo "$B/venv-cbh2" ;; *) echo "$B/venv-nd" ;; esac; }
sha() { case "$1" in m) echo "$MAIN_SHA" ;; c) echo "$COMB_SHA" ;; *) echo "$HEAD_SHA" ;; esac; }
for arm in m c n; do
  short=$(sha "$arm")
  short=${short:0:7}
  w=$(ls "$WORK"/cb-wheels/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

bin=$(find "$B/base/.work/build-doctest" -name omarchy_fused_chain_tests -type f | head -1)
sha256sum "$bin"
echo "== omarchy_fused_chain_tests -tc='eager conv-norm*,eager moe combine*'"
timeout 900 "$bin" -tc='eager conv-norm*,eager moe combine*' > "$WORK/nd-fold-tests.log" 2>&1
rc=$?
echo "exit $rc"
grep -E '^\[doctest\] (test cases|assertions|Status)|ERROR|FATAL' "$WORK/nd-fold-tests.log" | head -12
[ "$rc" = 0 ] || exit 1
echo "== omarchy_fused_chain_tests (whole suite)"
timeout 1800 "$bin" > "$WORK/nd-fused-chain-tests.log" 2>&1
echo "exit $?"
grep -E '^TEST CASE|^\[doctest\] (test cases|assertions|Status)' "$WORK/nd-fused-chain-tests.log" | head -24

echo "== bits"
for arm in m c n; do
  rm -f "$WORK/nd-bits-$arm.json"
  timeout 900 "$(venv "$arm")/bin/python" -u probe_gbits.py dump "$WORK/nd-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  rc=${PIPESTATUS[0]}
  echo "dump $arm exit $rc"
  [ "$rc" = 0 ] || exit 1
done
for arm in m c; do
  python3 probe_gbits.py compare "$WORK/nd-bits-$arm.json" "$WORK/nd-bits-n.json"
  rc=$?
  echo "bits compare $arm vs n exit $rc"
  [ "$rc" = 0 ] || exit 1
done

C=$B/base/overlay/mlx/backend/omarchy/compute.h
log=$WORK/nd-census-n.log
timeout 600 "$(venv n)/bin/python" -u seq_census.py "$C" > "$log" 2>&1
rc=$?
[ "$rc" = 0 ] || { echo "census n exit $rc"; exit 1; }
seq=$(sed '/^== adjacent pairs/q' "$log")
echo "census n exit $rc: $(printf '%s\n' "$seq" | grep -cE '^ *[0-9]+ +[0-9]+ ') dispatches per token," \
  "InklingNormApply $(printf '%s\n' "$seq" | grep -cE ' InklingNormApply(Vec4)?F32$')," \
  "*ApplyFoldSg32 $(printf '%s\n' "$seq" | grep -cE 'ApplyFoldSg32(F32|BF16)$')," \
  "*CombineSg32BF16 $(printf '%s\n' "$seq" | grep -cE 'ResSplit(Apply)?CombineSg32BF16$')"
for arm in c n; do
  timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --trace-only \
    --provenance "$WORK/mlx_provenance.py" > "$WORK/nd-trace-$arm.log" 2>&1
  rc=$?
  echo "trace $arm exit $rc: $(grep -E '^trace arm A' "$WORK/nd-trace-$arm.log")"
  [ "$rc" = 0 ] || exit 1
done
echo "== reopen"
vulkaninfo --summary > "$B/nd-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/nd-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
