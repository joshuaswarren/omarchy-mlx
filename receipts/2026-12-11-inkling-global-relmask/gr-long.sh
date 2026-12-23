#!/usr/bin/env bash
# Inkling-2-Mini past the log-scaling floor on the 16-inch M1 Max, for the full-attention raw-r rel mask (mlx-lm patch
# at GR_SHA, no MLX change), in cra/venv-cg from gr-ab.sh (main's wheel WHEEL_SHA, mlx-lm 0.32.0, GR_SHA's series):
# probe_long.py with MLX_OMARCHY_TRACE_DISPATCH=1 compares the default against
# MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0 in one process on a 12289-token prompt in 128-token prefill chunks (the
# chunks that end past n_floor 8192 get a tau array) and 17 decode steps (scalar tau about 1.04); the run counts the
# rel-mask and head-norm dispatches in each arm's second decode step. If the 12289-token run fails before it compares,
# the run repeats it at 9217 tokens. A Vulkan device reopen. Exit 1 when a step fails. System Vulkan ICD. The guard row
# holds the Apple GPU lock.
set -uo pipefail
: "${WORK:=$HOME/scratch/work}"
B=$WORK/cra
GR_SHA=8838ad2455c5c652d1195bece7bc35fbaa59d39a
WHEEL_SHA=4afd474f8b85ef3d60bc66020cefb640a6d60a56
ARM=MLX_OMARCHY_INKLING_GLOBAL_RELMASK_NORM=0
V=$B/venv-cg
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum probe_long.py decode_steady.py mlx_provenance.py \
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

# kcount ARM: the rel-mask (1438 norm, 1069 plain) and head-norm (1068) dispatches between ARM's markers
kcount() {
  awk -v arm="$1" '$0 ~ "MARK-K-START " arm {on = 1; next}
    $0 ~ "MARK-K-END " arm {on = 0}
    on && match($0, /DISPATCH kernel=[0-9]+ /) {c[substr($0, RSTART + 16, RLENGTH - 17)]++}
    END {printf "%s: mask_norm_1438 %d mask_1069 %d qkvr_norm_1068 %d\n", arm, c["1438"], c["1069"], c["1068"]}' \
    "$WORK/gr-long-$2.err"
}

for n in 12289 9217; do
  echo "== long $n load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool); before: $(temps)"
  MLX_OMARCHY_TRACE_DISPATCH=1 timeout 900 "$V/bin/python" -u probe_long.py "$ARM" "$n" 16 \
    > "$WORK/gr-long-$n.log" 2> "$WORK/gr-long-$n.err"
  rc=$?
  echo "after: $(temps)"
  grep -vE '^\[notice\]|^\[transformers\]' "$WORK/gr-long-$n.log"
  echo "long exit $rc"
  if [ "$rc" = 0 ] || [ "$rc" = 3 ] || [ "$rc" = 4 ]; then
    kcount unset "$n"
    kcount set "$n"
    break
  fi
  tail -5 "$WORK/gr-long-$n.err"
done
echo "== reopen"
vulkaninfo --summary > "$B/gl-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/gl-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
[ "$rc" = 0 ] || exit 1
