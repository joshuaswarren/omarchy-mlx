#!/usr/bin/env bash
# Second decode A/B on the 16-inch M1 Max of the full-attention raw-r rel mask (mlx-lm patch at GR_SHA, no MLX change),
# in cra/venv-cg from gr-ab.sh (main's wheel WHEEL_SHA, mlx-lm 0.32.0, GR_SHA's patch series): g (default) against o
# (MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0), decode_steady.py one process per arm in the order g,o,o,g,g,o,o,g
# (3 prompts, 8 warm tokens, 3 rounds of 64 tokens; before each process the run waits up to 240 s for the SoC die to
# cool to 80 C); check_digests.py across all eight; a Vulkan device reopen. Exit 1 when a step fails. System Vulkan
# ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
GR_SHA=8838ad2455c5c652d1195bece7bc35fbaa59d39a
WHEEL_SHA=4afd474f8b85ef3d60bc66020cefb640a6d60a56
ARM=MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0
V=$B/venv-cg
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py \
  rbw/*+"${WHEEL_SHA:0:7}"-*.whl || exit 1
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

test -x "$V/bin/python" || { echo "refuse: no venv-cg"; exit 1; }
test "$(git -C "$B/tree-cg" rev-parse HEAD)" = "$GR_SHA" || { echo "refuse: cra/tree-cg is not at $GR_SHA"; exit 1; }
w=$(ls rbw/mlx_omarchy-*+"${WHEEL_SHA:0:7}"-cp314-cp314-linux_aarch64.whl)
grep -q "global-relmask-norm" "$B/cg-apply.log" || { echo "refuse: venv-cg lacks the global relmask patch"; exit 1; }
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$w")
echo "venv-cg: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+${WHEEL_SHA:0:7}"; then
  echo "provenance failed"
  exit 1
fi

n=0
for arm in g o o g g o o g; do
  n=$((n + 1))
  log=$WORK/gr2-i-$n-$arm.log
  if [ "$arm" = o ]; then envs=("$ARM"); else envs=(); fi
  echo "== decode $n arm $arm load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
  env "${envs[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
echo "== arms g and o across"
python3 check_digests.py --across "$WORK"/gr2-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/gr2-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/gr2-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
