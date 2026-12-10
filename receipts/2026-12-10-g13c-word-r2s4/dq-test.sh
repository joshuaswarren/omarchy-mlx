#!/usr/bin/env bash
# Word R2S4 decode GEMV on the 16-inch M1 Max (G13C), 1035e23 wheel (cra/venv-g2h; decode code of main 378d1940).
# ev-test measured Inkling-2-Mini 0.982x with MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1 (arm D). This run checks
# a dense model on the same device and one more Inkling arm. Arms, each in its own process:
#   A  default
#   D  MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1
#   E  D + MLX_OMARCHY_G14C_FAST_ONLY=1   (Inkling only: the K % 512 == 0 projections take R2S4W2FastB1)
# 1. Qwen3-4B-Instruct-2507-4bit: decode_steady.py --repo, order A D D A;
# 2. Inkling-2-Mini-4bit: grid_census.py under arm E, then decode_steady.py, order A D E E D A;
# each process 3 prompts, 8 warm tokens, 3 rounds of 64 tokens, --trace; SoC die and hottest SMC temperature before
# and after; check_digests.py --across per model; a Vulkan device reopen. System Vulkan ICD. The guard row holds
# /tmp/m1-gpu.lock.
set -uo pipefail
: "${WORK:?set WORK to the work directory}"
B=$WORK/cra
V=$B/venv-g2h
export HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
cd "$WORK" || exit 1
sha256sum decode_steady.py check_digests.py grid_census.py mlx_provenance.py g2-wheels/*.whl
echo "kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
pacman -Q vulkan-aurora linux-aurora
vulkaninfo --summary 2>/dev/null | grep -E '^\s*(deviceName|driverInfo)\s*='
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
    D) echo "MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1" ;;
    E) echo "MLX_OMARCHY_LM_R2S32=1 MLX_OMARCHY_WORD_R2S4=1 MLX_OMARCHY_G14C_FAST_ONLY=1" ;;
  esac
}

w=$(ls "$WORK"/g2-wheels/mlx_omarchy-*+1035e23-cp314-cp314-linux_aarch64.whl)
out=$("$V/bin/python" mlx_provenance.py --expect-wheel "$w")
echo "venv-g2h: $(printf '%s\n' "$out" | grep -E '"(verified|dist_version)"' | tr -d '\n ')"
printf '%s\n' "$out" | grep -q '"verified": "match"' || { echo "provenance failed"; exit 1; }

# run_decode TAG N ARM REPO: one decode_steady.py process into dq-TAG-N-ARM.log
run_decode() {
  local log=$WORK/dq-$1-$2-$3.log kv rc
  read -ra kv <<< "$(arm_env "$3")"
  echo "== decode $1 $2 arm $3 (${kv[*]:-default}) load $(cut -d' ' -f1-3 /proc/loadavg); before: $(temps)"
  env "${kv[@]}" timeout 600 "$V/bin/python" -u decode_steady.py --repo "$4" --rounds 3 --tokens 64 --warm 8 \
    --trace --provenance "$WORK/mlx_provenance.py" 2>&1 | grep -vE '^\[notice\]|^\[transformers\]' > "$log"
  rc=${PIPESTATUS[0]}
  echo "decode exit $rc" >> "$log"
  echo "after: $(temps)"
  grep -E '^(chat|code|eng) \| A |^trace arm A' "$log"
  echo "decode exit $rc"
  [ "$rc" = 0 ]
}

n=0
for arm in A D D A; do
  n=$((n + 1))
  run_decode q "$n" "$arm" mlx-community/Qwen3-4B-Instruct-2507-4bit || exit 1
done
python3 check_digests.py --across "$WORK"/dq-q-[1-4]-?.log || exit 1

echo "== Inkling kernels under arm E (grid_census.py: dispatches per token | workgroups | kernel)"
read -ra kv <<< "$(arm_env E)"
env "${kv[@]}" timeout 600 "$V/bin/python" -u grid_census.py "$B/head/overlay/mlx/backend/omarchy/compute.h" 2>&1 \
  | grep -E 'QmmVec|^exit|rror'
n=0
for arm in A D E E D A; do
  n=$((n + 1))
  run_decode i "$n" "$arm" mlx-community/Inkling-2-Mini-4bit || exit 1
done
python3 check_digests.py --across "$WORK"/dq-i-[1-6]-?.log || exit 1
echo "== reopen"
vulkaninfo --summary > "$B/dq-reopen.log" 2>&1
echo "reopen exit $? $(grep -m1 -E '^\s*deviceName\s*=' "$B/dq-reopen.log")"
echo "== done load $(cut -d' ' -f1-3 /proc/loadavg); $(temps)"
