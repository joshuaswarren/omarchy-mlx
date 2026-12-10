#!/usr/bin/env bash
# Inkling-2-Mini decode on the 16-inch M1 Max with the encoder grid guard: main MAIN_SHA (cra/venv-egm, m) against
# HEAD_SHA (cra/venv-egh, h). The guard adds a compare per dispatch and drops three std::min, so the decode time and
# tokens must not move. Firmware, package and Vulkan device identity; provenance; then decode_steady.py, one process
# per build in the order m,h,h,m (3 prompts, 8 warm tokens, 3 rounds of 64 tokens; before each process the run waits
# up to 240 s for the SoC die to cool to 80 C); check_digests.py --across; a Vulkan device reopen in a new process.
# Exit 1 when a step fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
WORK=<work>
B=$WORK/cra
MAIN_SHA=3af3f7ffb3c0ec82f9b4f88156fb7f650491c837
HEAD_SHA=fd21a3a083e7f57a9158c9972fd3524f411acb35
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/eg-venv.done" || { echo "refuse: eg-venv.done does not hold $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py rbw/*+"${MAIN_SHA:0:7}"-*.whl rbw/*+"${HEAD_SHA:0:7}"-*.whl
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

# venv ARM: m = main, h = the guard
venv() { [ "$1" = m ] && echo "$B/venv-egm" || echo "$B/venv-egh"; }
for arm in m h; do
  if [ "$arm" = m ]; then short=${MAIN_SHA:0:7}; else short=${HEAD_SHA:0:7}; fi
  w=$(ls rbw/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/eg-i-$n-$arm.log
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
python3 check_digests.py --across "$WORK"/eg-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/eg-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/eg-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
