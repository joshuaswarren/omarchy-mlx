#!/usr/bin/env bash
# PR #2083 at HEAD_SHA on the 13-inch M1 (G13G), with the change before the X-grid check (OLD_SHA) for the grid
# case only. Venvs RB/venv-t2v (HEAD_SHA wheels from RB/rb-t2h) and RB/venv-t2o (OLD_SHA wheels), each with no-deps
# wheel installs on the system omarchy-mlx site-packages; then:
#   1. identity: kernel, boot id, packages, Vulkan device and maxComputeWorkGroupCount; provenance of both venvs;
#   2. tests/test_wave8d_qmm_q4_top1.py --require-runtime from the HEAD_SHA tree under venv-t2v: parity, edges and
#      the 0-ULP bracket for the default, GEMV-forced, S16-forced, S8-forced and fallback arms, the float64
#      reference, and the grid case (N 600000, K 64, 2x4 geometry, R2S32 and R2S16 off, GEMV route forced);
#   3. grid_probe.py under each venv with MLX_OMARCHY_TRACE_DISPATCH=1: the tokens and the kernels of each top-1
#      call; venv-t2v must return row 599000;
#   4. a Vulkan device reopen in a new process.
# Exit 1 when a step fails. System Vulkan ICD. The guard row holds the Apple GPU lock.
set -uo pipefail
RB=${RB:?set RB to the work directory}
HEAD_SHA=4c65cb1b8e5ced0973a80886181b834a874c3f4f
OLD_SHA=f32081556e5fb9e5d869b3ecfb860e88f1d2d9a5
TREE=$RB/rb-t2h/tree
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
[ "$(git -C "$TREE" rev-parse HEAD)" = "$HEAD_SHA" ] || { echo "refuse: $TREE is not $HEAD_SHA"; exit 1; }
cd "$RB" || exit 1

# mkvenv NAME WHEEL_DIR SHORT: a venv with that build's mlx and mlx_omarchy wheels
mkvenv() {
  local v=$RB/$1
  [ -e "$v" ] && { echo "refuse: $v exists"; return 1; }
  python3 -m venv --system-site-packages "$v" || return 1
  printf '%s\n' /usr/lib/omarchy-mlx/venv/lib/python3.14/site-packages \
    > "$v/lib/python3.14/site-packages/omarchy-system-deps.pth"
  "$v/bin/python" -m pip install -q --no-deps "$2"/mlx_omarchy-*+"$3"-cp314-cp314-linux_aarch64.whl \
    "$2"/mlx-*+"$3"-py3-none-any.whl 2>&1 | grep -v '^\[notice\]'
  return "${PIPESTATUS[0]}"
}
mkvenv venv-t2v "$RB/rb-t2h/wheels" "${HEAD_SHA:0:7}" || { echo "venv-t2v failed"; exit 1; }
mkvenv venv-t2o "$RB/old-wheels" "${OLD_SHA:0:7}" || { echo "venv-t2o failed"; exit 1; }

sha256sum grid_probe.py grid_census.py compute-f3208155.h "$TREE/tests/test_wave8d_qmm_q4_top1.py" \
  rb-t2h/wheels/*.whl old-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null |
  grep -E '^\s*(apiVersion|driverVersion|deviceName|driverID|driverName|driverInfo|conformanceVersion)\s*='
vulkaninfo 2>/dev/null | grep -m1 -A3 maxComputeWorkGroupCount

for pair in "venv-t2v rb-t2h/wheels ${HEAD_SHA:0:7}" "venv-t2o old-wheels ${OLD_SHA:0:7}"; do
  read -r v dir short <<< "$pair"
  w=$(ls "$dir"/mlx_omarchy-*+"$short"-cp314-cp314-linux_aarch64.whl)
  out=$("$RB/$v/bin/python" "$TREE/scripts/mlx_provenance.py" --expect-wheel "$w")
  echo "$v: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
  if ! printf '%s\n' "$out" | grep -q '"verified": "match"' || ! printf '%s\n' "$out" | grep -q "+$short"; then
    echo "provenance failed"
    exit 1
  fi
done
echo "cc1plus processes: $(pgrep -c cc1plu[s])"

echo "== runtime suite from ${HEAD_SHA:0:8} under venv-t2v"
timeout 1500 "$RB/venv-t2v/bin/python" -u "$TREE/tests/test_wave8d_qmm_q4_top1.py" --require-runtime \
  > t2v-runtime-tests.log 2>&1
rc=$?
grep -E '^(PASS|FAIL|OK|Ran|provenance)|Error' t2v-runtime-tests.log | head -40
echo "runtime suite exit $rc"
[ "$rc" = 0 ] || exit 1

echo "== grid case alone (2x4 geometry, R2S32 and R2S16 off, GEMV route forced), kernels per top-1 call"
for v in venv-t2v venv-t2o; do
  if [ "$v" = venv-t2v ]; then header="$TREE/overlay/mlx/backend/omarchy/compute.h"; else header="$RB/compute-f3208155.h"; fi
  log=t2v-grid-$v.log
  MLX_OMARCHY_TRACE_DISPATCH=1 MLX_OMARCHY_Q4_TOP1_GEMV=1 MLX_OMARCHY_QMM_GEOM=2x4 MLX_OMARCHY_LM_R2S32=0 \
    MLX_OMARCHY_LM_R2S16=0 timeout 300 "$RB/$v/bin/python" -u grid_probe.py > "$log" 2>&1
  rc=$?
  echo "$v exit $rc: $(grep -E '^JSON:' "$log")"
  [ "$rc" = 0 ] || exit 1
  awk '/^MARK-START/ {on = 1; next} /^MARK-END/ {on = 0} on' "$log" |
    grep -oE 'DISPATCH kernel=[0-9]+ count=[0-9]+ gx=[0-9]+' | sort | uniq -c | sort -rn |
    while read -r count _ kid _ gx; do
      python3 -c "import sys; sys.path.insert(0, '$RB'); from grid_census import kernel_names; \
k = kernel_names(sys.argv[4]); print('  ' + sys.argv[1], k.get(int(sys.argv[2]), sys.argv[2]), sys.argv[3])" \
        "$count" "${kid#kernel=}" "$gx" "$header"
    done
done
grep -q '^JSON:{"0.0": 599000, "30.0": 599000}$' t2v-grid-venv-t2v.log || { echo "venv-t2v grid token wrong"; exit 1; }

echo "== reopen"
timeout 120 "$RB/venv-t2v/bin/python" -c "import mlx.core as mx; a = mx.ones(4); mx.eval(a); print('reopen', mx.default_device(), a.sum().item())"
rc=$?
echo "reopen exit $rc"
[ "$rc" = 0 ] || exit 1
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg)"
