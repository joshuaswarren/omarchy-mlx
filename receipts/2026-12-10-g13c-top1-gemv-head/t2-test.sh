#!/usr/bin/env bash
# The G13C GEMV-route top-1 vocabulary head on the 16-inch M1 Max: main MAIN_SHA (cra/$VENV_M, m) against
# HEAD_SHA, the change on that main (cra/$VENV_H, h). Firmware, package and Vulkan device identity; a cc1plus count;
# then:
#   1. tests/test_wave8d_qmm_q4_top1.py --require-runtime under $VENV_H: token parity with quantized_matmul +
#      softcap + unpadded slice + argmax, the tie/cut/saturation edges and the 0-ULP logit bracket for the default,
#      GEMV-forced, S16-forced, S8-forced and fallback arms; stops on failure;
#   2. the kernels each build dispatches for one top-1 call on the Inkling-2-Mini head shape
#      (MLX_OMARCHY_TRACE_DISPATCH=1);
#   3. lmh_bench.py top1, 40 calls, wall time per call: m, h, and h with MLX_OMARCHY_Q4_TOP1_GEMV=0,
#      three rounds in rotating order;
#   4. decode_steady.py, one process per build in the order m,h,h,m,m,h,h,m for Inkling-2-Mini-4bit (3 prompts,
#      8 warm tokens, 3 rounds of 64 tokens, greedy through generate_step, which takes mx.fast.qmm_q4_top1 for this
#      untied head); before each process the run waits up to 240 s for the SoC die to cool to 80 C;
#      check_digests.py --across;
#   5. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
MAIN_SHA=${1:?usage: t2-test.sh MAIN_SHA HEAD_SHA}
HEAD_SHA=${2:?usage: t2-test.sh MAIN_SHA HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
# The venvs and wheels: VENV_M/VENV_H under cra/, WHEELS, and DONE, a marker file under cra/ holding HEAD_SHA.
VENV_M=${VENV_M:-venv-t2m} VENV_H=${VENV_H:-venv-t2} WHEELS=${WHEELS:-$WORK/cb-wheels} DONE=${DONE:-t2-build.done}
grep -q "^$HEAD_SHA$" "$B/$DONE" 2>/dev/null || { echo "refuse: $DONE does not hold $HEAD_SHA"; exit 1; }
[ "$(git -C "$B/base" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/base is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py lmh_bench.py grid_census.py mlx_provenance.py \
  "$WHEELS"/*+"${MAIN_SHA:0:7}"-*.whl "$WHEELS"/*+"${HEAD_SHA:0:7}"-*.whl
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

# venv ARM: m = main ($VENV_M), h = the change ($VENV_H)
venv() { [ "$1" = m ] && echo "$B/$VENV_M" || echo "$B/$VENV_H"; }
for arm in m h; do
  if [ "$arm" = m ]; then short=${MAIN_SHA:0:7}; else short=${HEAD_SHA:0:7}; fi
  w=$(ls "$WHEELS"/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$(venv "$arm")/bin/python" mlx_provenance.py --expect-wheel "$w")
  echo "$(basename "$(venv "$arm")"): $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

echo "== top-1 runtime tests ($VENV_H)"
timeout 1200 "$(venv h)/bin/python" -u "$B/base/tests/test_wave8d_qmm_q4_top1.py" --require-runtime \
  > "$WORK/t2-runtime-tests.log" 2>&1
rc=$?
grep -E '^(PASS|FAIL|OK|Ran|provenance)|Error' "$WORK/t2-runtime-tests.log" | head -40
echo "runtime tests exit $rc"
[ "$rc" = 0 ] || exit 1

echo "== kernels of one top-1 call per build (dispatch count, kernel)"
for arm in m h; do
  MLX_OMARCHY_TRACE_DISPATCH=1 timeout 300 "$(venv "$arm")/bin/python" -u lmh_bench.py top1 1 \
    > "$WORK/t2-kernel-$arm.log" 2>&1
  rc=$?
  echo "$(basename "$(venv "$arm")") exit $rc"
  [ "$rc" = 0 ] || exit 1
  grep -oE 'DISPATCH kernel=[0-9]+' "$WORK/t2-kernel-$arm.log" | sort | uniq -c | sort -rn | head -5 |
    while read -r count _ id; do
      python3 -c "import sys; sys.path.insert(0, '$WORK'); from grid_census import kernel_names; \
k = kernel_names('$B/base/overlay/mlx/backend/omarchy/compute.h'); print('  $count', k.get(int(sys.argv[1]), sys.argv[1]))" \
        "${id#kernel=}"
    done
done

echo "== lmh_bench top1, wall per call"
for round in 1 2 3; do
  case $round in
    1) order="m h h0" ;;
    2) order="h h0 m" ;;
    *) order="h0 m h" ;;
  esac
  for a in $order; do
    case $a in
      m) line=$(timeout 300 "$(venv m)/bin/python" -u lmh_bench.py top1 40 2>&1 | tail -1) ;;
      h) line=$(timeout 300 "$(venv h)/bin/python" -u lmh_bench.py top1 40 2>&1 | tail -1) ;;
      *) line=$(MLX_OMARCHY_Q4_TOP1_GEMV=0 timeout 300 "$(venv h)/bin/python" -u lmh_bench.py top1 40 2>&1 | tail -1) ;;
    esac
    echo "round $round $a: $line"
  done
done

n=0
for arm in m h h m m h h m; do
  n=$((n + 1))
  log=$WORK/t2-i-$n-$arm.log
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
python3 check_digests.py --across "$WORK"/t2-i-*-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/t2-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/t2-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
