#!/usr/bin/env bash
# Dense decode GEMV routes on the 16-inch M1 Max (G13C) with the 1035e23 wheel (cra/venv-g2h; its decode code is
# the code of main 378d1940). The large-vocab lm_head (N 201024, K 2304) runs R2S8W2 (12564 workgroups) on G13C:
# R2S16 midsb needs K % 512 == 0 and R2S32 is not a G13C default. Arms, each in its own process (the GEMV group
# plans can be cached by the fold plan cache, so arms do not alternate inside one process):
#   A  default
#   B  MLX_OMARCHY_LM_R2S32=1              (lm_head: 1024-thread R2S32W2, 3141 workgroups)
#   C  MLX_OMARCHY_WORD_R2S4=1             (N >= 2048 projections: 128-thread R2S4W2, 8 columns per workgroup)
#   D  MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1
# 1. grid_census.py under arms B and C: the GEMV kernels and workgroup counts each arm dispatches;
# 2. probe_flag.py per arm B-D against A (logits bits, prefill + 24 decode steps, MLX_OMARCHY_FOLD_PLAN_CACHE=0 so
#    the in-process switch replans);
# 3. decode_steady.py, one process per arm in the order A B C D D C B A (3 prompts, 8 warm tokens, 3 rounds of 64
#    tokens, --trace), SoC die and hottest SMC temperature before and after each; check_digests.py --across;
# 4. a Vulkan device reopen in a new process.
# System Vulkan ICD. The guard row holds /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
B=$WORK/cra
V=$B/venv-g2h
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py probe_flag.py grid_census.py mlx_provenance.py g2-wheels/*.whl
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

# arm_env ARM: the variables of one arm, as NAME=VALUE words
arm_env() {
  case "$1" in
    A) echo "" ;;
    B) echo "MLX_OMARCHY_LM_R2S32=1" ;;
    C) echo "MLX_OMARCHY_WORD_R2S4=1" ;;
    D) echo "MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1" ;;
  esac
}

w=$(ls "$WORK"/g2-wheels/mlx_omarchy-*+1035e23-cp314-cp314-linux_aarch64.whl)
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$w")
echo "venv-g2h: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
printf '%s\n' "$out" | grep -q '"verified": "match"' || { echo "provenance failed"; exit 1; }

echo "== kernels per arm (grid_census.py: dispatches per token | workgroups | kernel)"
for arm in B C; do
  read -ra kv <<< "$(arm_env "$arm")"
  echo "-- arm $arm: ${kv[*]}"
  env "${kv[@]}" timeout 600 "$V/bin/python" -u grid_census.py "$B/head/overlay/mlx/backend/omarchy/compute.h" 2>&1 \
    | grep -E 'QmmVec|^exit|rror'
done

echo "== bits"
for arm in B C D; do
  read -ra kv <<< "$(arm_env "$arm")"
  # probe_flag.py switches one variable in process; the other variables of the arm stay set in both of its arms
  last=${kv[${#kv[@]}-1]}
  fixed=("${kv[@]:0:${#kv[@]}-1}")
  echo "-- arm $arm: ${kv[*]}"
  env MLX_OMARCHY_FOLD_PLAN_CACHE=0 "${fixed[@]}" timeout 900 "$V/bin/python" -u probe_flag.py "$last" 2>&1 \
    | grep -vE '^\[notice\]|^\[transformers\]|^\{'
  rc=${PIPESTATUS[0]}
  echo "probe $arm exit $rc"
  [ "$rc" = 0 ] || exit 1
done

n=0
for arm in A B C D D C B A; do
  n=$((n + 1))
  log=$WORK/ev-$n-$arm.log
  read -ra kv <<< "$(arm_env "$arm")"
  echo "== decode $n arm $arm (${kv[*]:-default}) load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
  env "${kv[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --rounds 3 --tokens 64 --warm 8 --trace \
    --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ] || exit 1
done
python3 check_digests.py --across "$WORK"/ev-[1-8]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/ev-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/ev-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
