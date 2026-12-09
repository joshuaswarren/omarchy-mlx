#!/usr/bin/env bash
# Receipt fields and a second distinct-build A/B on the 16-inch M1 Max: main 3accd06 (venv-m) against 4035d3d
# (venv-h), the venvs that dhd-test.sh built. Firmware, package and Vulkan device identity; then decode_steady.py as
# one process per build in the order main, head, head, main (3 prompts, 8 warm tokens, 3 rounds of 64 tokens,
# --trace), with the SoC die temperature and the hottest SMC sensor read before and after each process;
# check_digests.py --across on the four logs; then a Vulkan device reopen in a new process. The guard row holds
# /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
HEAD_SHA=4035d3d390d2dafb21a057424ed281779e5dc30b
BASE_SHA=3accd062c7c9d0e399207353542960b7418a0696
B=$WORK/cra
ICD=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=$ICD
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py dhd-wheels/*.whl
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
  local die="" max=0 v l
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
  w=$(ls "$WORK"/dhd-wheels/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$B/venv-$arm/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "venv-$arm: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done

n=0
for arm in m h h m; do
  n=$((n + 1))
  log=$WORK/dhd2-$n-$arm.log
  echo "== decode $n venv-$arm load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
  timeout 600 "$B/venv-$arm/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/dhd2-[1-4]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/dhd2-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/dhd2-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
