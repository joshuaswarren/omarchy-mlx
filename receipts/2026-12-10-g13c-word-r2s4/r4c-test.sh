#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max, timing only (r4b-test.sh holds the grid census and the bits of the same
# two builds): main 07508f38 (cra/venv-cbm) against 1337b7d0 (cra/venv-r4b: G13C takes Word R2S4W2 decode GEMVs and
# the R2S32W2 vocabulary head at both lm_head sites; the same patch as PR head 5ad882a2). Firmware, package and Vulkan
# device identity; then:
#   1. a cc1plus count (another build on the host invalidates the timing);
#   2. decode_steady.py --trace-only per build and model: dispatches and submissions per decode token (a lone
#      trace process);
#   3. decode_steady.py, one process per build, for Inkling-2-Mini-4bit in the order main, head, head, main, main,
#      head, head, main, then Qwen3-4B-Instruct-2507-4bit in the order main, head, head, main (3 prompts, 8 warm
#      tokens, 3 rounds of 64 tokens). Before each process the run waits up to 240 s for the SoC die to cool to 80 C;
#      the SoC die and hottest SMC temperature before and after each process; check_digests.py --across per model;
#   4. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds the Apple GPU lock and waits for a settled host; eGPU work on the
# host's other cards may run beside it.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
BASE_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
HEAD_SHA=${1:?usage: r4c-test.sh HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/r4b-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py mlx_provenance.py cb-wheels/*+"${BASE_SHA:0:7}"-*.whl r4b-wheels/*.whl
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

# venv ARM: m = main (cra/venv-cbm), h = head (cra/venv-r4b); wheels ARM: the wheel directory of that build
venv() { [ "$1" = m ] && echo "$B/venv-cbm" || echo "$B/venv-r4b"; }
wheels() { [ "$1" = m ] && echo "$WORK/cb-wheels" || echo "$WORK/r4b-wheels"; }
for arm in m h; do
  if [ "$arm" = m ]; then short=${BASE_SHA:0:7}; else short=${HEAD_SHA:0:7}; fi
  w=$(ls "$(wheels "$arm")"/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

for model in i q; do
  if [ "$model" = i ]; then repo=mlx-community/Inkling-2-Mini-4bit; else repo=mlx-community/Qwen3-4B-Instruct-2507-4bit; fi
  for arm in m h; do
    timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --repo "$repo" --trace-only \
      --provenance "$WORK/mlx_provenance.py" > "$WORK/r4c-trace-$model-$arm.log" 2>&1
    echo "trace $model $arm exit $?: $(grep -E '^trace arm A' "$WORK/r4c-trace-$model-$arm.log")"
  done
done

for model in i q; do
  if [ "$model" = i ]; then
    repo=mlx-community/Inkling-2-Mini-4bit
    order="m h h m m h h m"
  else
    repo=mlx-community/Qwen3-4B-Instruct-2507-4bit
    order="m h h m"
  fi
  n=0
  for arm in $order; do
    n=$((n + 1))
    log=$WORK/r4c-$model-$n-$arm.log
    echo "== decode $repo $n $(basename "$(venv "$arm")") load $(cut -d' ' -f1-3 /proc/loadavg); cool: $(cool);" \
      "before: $(temps)"
    timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --repo "$repo" --rounds 3 --tokens 64 --warm 8 \
      --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
    rc=${PIPESTATUS[0]}
    echo "decode exit $rc" >> "$log"
    echo "after: $(temps)"
    grep -E '^provenance:|^(chat|code|eng) \| A ' "$log"
    echo "decode exit $rc"
    [ "$rc" = 0 ] || exit 1
  done
  python3 check_digests.py --across "$WORK"/r4c-"$model"-[1-8]-?.log || exit 1
done
echo "== reopen"
vulkaninfo --summary > "$B/r4c-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/r4c-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
