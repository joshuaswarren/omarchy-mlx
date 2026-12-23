#!/usr/bin/env bash
# usage: sw_run.sh HOSTNAME bits | time TAG PROCESSES ROUNDS | head TAG PROCESSES ROUNDS
set -euo pipefail
exec 2>&1
cd "$(dirname "$0")"
[ "$(hostname)" = "$1" ]; shift
if [ "$(hostname)" = jw16-linux ]; then icd=asahi; else icd=aurora; fi
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/${icd}_icd.aarch64.json
sha256sum -c --quiet SHA256SUMS
echo "utc: $(date -u +%FT%TZ) kernel: $(uname -r) boot: $(cat /proc/sys/kernel/random/boot_id) load: $(cut -d' ' -f1-3 /proc/loadavg)"
pacman -Q vulkan-aurora
sha256sum /usr/lib/libvulkan_${icd}.so
# KIND N K COLS SPV-PREFIX: SwiGLU of Qwen3-4B and Qwen3.8-2B, vocabulary head of Qwen3-4B.
if [ "$(hostname)" = jw16-linux ]; then shapes=("sw 9728 2560 38 sw19" "sw 12288 4096 32 sw16" "word 151936 2560 64 lm"); else shapes=("sw 9728 2560 38 sw19" "sw 6144 2048 16 sw8" "word 151936 2560 64 lm"); fi
# head: vocabulary heads only (Qwen3-4B, and the 9B where memory allows)
if [ "$1" = head ]; then shift; set -- time "$@"; shapes=("word 151936 2560 64 lm"); [ "$(hostname)" != jw16-linux ] || shapes+=("word 248320 4096 64 lm"); fi
if [ "$1" = bits ]; then
  fail=0
  for sh in "${shapes[@]}"; do
    read -r kind n k cols p <<< "$sh"
    out=$(RB_SEEDS=300 timeout 400 ./sw_bench $kind $n $k $cols 0 stock=spv/$p.stock.spv or=spv/$p.or.spv badexp=spv/$p.badexp.spv order=spv/$p.order.spv) || fail=1
    echo "$out"
    grep -q '^DONE' <<< "$out" || fail=1
    grep -qE '^BITS or .*: 0 of ' <<< "$out" || { echo "CANDIDATE DIFFERS $sh"; fail=1; }
    for m in badexp order; do
      grep -qE "^BITS $m .*: [1-9][0-9]* of " <<< "$out" || { echo "MUTANT NOT CAUGHT $m $sh"; fail=1; }
    done
  done
  [ $fail = 0 ] && echo "SW-ALL-BITS-EQUAL" || { echo "SW-BITS-FAIL"; exit 1; }
else
  tag=$2 procs=$3 rounds=$4
  export RB_SEEDS=0 RB_JSON=$PWD/$tag.ndjson
  [ ! -e "$RB_JSON" ] || { echo "refusing to append to $RB_JSON"; exit 1; }
  for ((i = 1; i <= procs; i++)); do
    echo "== process $i"
    for sh in "${shapes[@]}"; do
      read -r kind n k cols p <<< "$sh"
      # about 0.9 GB of SwiGLU weights in turn (0.45 GB on the 16 GB M1), two copies of the head
      if [ $kind = word ]; then ly=2 rp=6; elif [ "$(hostname)" = jw16-linux ]; then ly=16 rp=32; else ly=16 rp=16; fi
      RB_LAYERS=$ly RB_REPS=$rp timeout 300 ./sw_bench $kind $n $k $cols "$rounds" stock=spv/$p.stock.spv or=spv/$p.or.spv stock2=spv/$p.stock.spv | grep -E '^(TIME|WEIGHTS)'
    done
  done
  echo "SW-TIME-DONE $(date -u +%FT%TZ)"
fi
