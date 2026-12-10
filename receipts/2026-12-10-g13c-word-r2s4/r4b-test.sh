#!/usr/bin/env bash
# Distinct-build A/B on the 16-inch M1 Max: main 07508f38 (cra/venv-cbm) against the change on that main (1337b7d0,
# cra/venv-r4b: G13C takes Word R2S4W2 decode GEMVs and the R2S32W2 vocabulary head at both lm_head sites; the same
# patch as PR head 5ad882a2). Firmware, package and Vulkan device identity; then (the test binaries ran in
# r4-geom.sh at d7590af6, the same patch on 378d1940):
#   1. a cc1plus count (another build on the host invalidates the timing);
#   2. grid_census.py per build: the GEMV kernels and workgroups of one Inkling-2-Mini decode token;
#   3. probe_gbits.py: Inkling-2-Mini logits bits (prefill + 24 decode steps), dumped by each build and compared;
#   4. decode_steady.py, one process per build in the order main, head, head, main, for Inkling-2-Mini-4bit and then
#      Qwen3-4B-Instruct-2507-4bit (3 prompts, 8 warm tokens, 3 rounds of 64 tokens, --trace), the SoC die and
#      hottest SMC temperature before and after each process; check_digests.py --across per model;
#   5. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
BASE_SHA=07508f38dd0acc8f7fa263331ce9f0e058ccab9e
HEAD_SHA=${1:?usage: r4b-test.sh HEAD_SHA}
B=$WORK/cra
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
grep -q "^$HEAD_SHA$" "$B/r4b-build.done" 2>/dev/null || { echo "refuse: build not done"; exit 1; }
[ "$(git -C "$B/base" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: cra/base is not $HEAD_SHA"; exit 1; }
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_gbits.py grid_census.py mlx_provenance.py \
  cb-wheels/*+"${BASE_SHA:0:7}"-*.whl r4b-wheels/*.whl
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

C=$B/base/overlay/mlx/backend/omarchy/compute.h
for arm in m h; do
  echo "== GEMV kernels per decode token, $(basename "$(venv "$arm")") (dispatches | workgroups | kernel)"
  timeout 600 "$(venv "$arm")/bin/python" -u grid_census.py "$C" 2>&1 | grep -E 'QmmVec|^exit|rror'
done

echo "== bits"
for arm in m h; do
  rm -f "$WORK/r4b-bits-$arm.json"
  timeout 900 "$(venv "$arm")/bin/python" -u probe_gbits.py dump "$WORK/r4b-bits-$arm.json" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]'
  rc=${PIPESTATUS[0]}
  echo "dump $arm exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 probe_gbits.py compare "$WORK/r4b-bits-m.json" "$WORK/r4b-bits-h.json"
rc=$?
echo "bits compare exit $rc"
[ "$rc" = 0 ] || exit 1

for model in i q; do
  if [ "$model" = i ]; then repo=mlx-community/Inkling-2-Mini-4bit; else repo=mlx-community/Qwen3-4B-Instruct-2507-4bit; fi
  n=0
  for arm in m h h m; do
    n=$((n + 1))
    log=$WORK/r4b-$model-$n-$arm.log
    echo "== decode $repo $n $(basename "$(venv "$arm")") load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
    timeout 600 "$(venv "$arm")/bin/python" -u decode_steady.py --repo "$repo" --rounds 3 --tokens 64 --warm 8 \
      --trace --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
    rc=${PIPESTATUS[0]}
    echo "decode exit $rc" >> "$log"
    echo "after: $(temps)"
    grep -E '^provenance:|^(chat|code|eng) \| A |^trace arm A' "$log"
    echo "decode exit $rc"
    [ "$rc" = 0 ] || exit 1
  done
  python3 check_digests.py --across "$WORK"/r4b-"$model"-[1-4]-?.log || exit 1
done
echo "== reopen"
vulkaninfo --summary > "$B/r4b-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/r4b-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
