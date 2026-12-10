#!/usr/bin/env bash
# Timing of the MoE combine fold and the conv-norm NormApply fold on the 16-inch M1 Max: main 07508f38
# (cra/venv-cbm), the combine fold f097d970 (cra/venv-cbh2) and the combine + NormApply folds 0a48ad39 (cra/venv-nd;
# the same patches as PR heads a7f3e145 and 74225d97). Firmware, package and Vulkan device identity; a cc1plus count
# (another build on the host invalidates the timing); then decode_steady.py, one process per build in the order ORDER
# (comma-separated; two rows: m,c,n,n,c,m then n,c,m,m,c,n) for Inkling-2-Mini-4bit (3 prompts, 8 warm tokens, 3 rounds of 64
# tokens); logs TAG-i-N-ARM.log. Before each
# process the run waits up to 240 s for the SoC die to cool to 80 C; the SoC die and hottest SMC temperature before
# and after each process; check_digests.py --across; a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds the Apple GPU lock and waits for a settled host; eGPU work on the
# host's other cards may run beside it.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
MAIN_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
COMB_SHA=f097d970ce7af76d5543f1ea034d5ae6bc37c730
HEAD_SHA=${1:?usage: fold3-perf.sh HEAD_SHA ORDER TAG}
ORDER=${2:?usage: fold3-perf.sh HEAD_SHA ORDER TAG}
TAG=${3:?usage: fold3-perf.sh HEAD_SHA ORDER TAG}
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

n=0
for arm in ${ORDER//,/ }; do
  n=$((n + 1))
  log=$WORK/$TAG-i-$n-$arm.log
  echo "== decode $n $(basename "$(venv "$arm")") load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
  timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/"$TAG"-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/$TAG-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/$TAG-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
