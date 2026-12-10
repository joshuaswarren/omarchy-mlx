#!/bin/bash
# Cold-path KV-restore read benchmark with ARC eviction between legs.
#
# Dataset: 64 x 16 MiB PRNG-filled chunk files (safetensors KV-chunk shape).
# Each buffered leg gets a fresh 40 GiB churn of PRNG writes first — the pool's
# ARC cap on this host is 34 GiB, so 40 GiB of new data evicts the dataset and
# the next read is a true device-path cold pass. demand_data_misses deltas are
# printed beside each leg as the cold-pass proof (~8K blocks = 1 GiB missed).
set -u
cd "$(dirname "$0")"
BIN=/tmp/bench_kv_restore
DATA=/tmp/kvbench-data
CHURN=/tmp/kvbench-churn

g++ -O2 -std=c++17 -pthread bench_kv_restore.cpp -o "$BIN" || exit 1
mkdir -p "$DATA" "$CHURN"

arc() { awk "/^demand_data_misses/{print \$3}" /proc/spl/kstat/zfs/arcstats 2>/dev/null || echo 0; }

echo "=== selftest (all five paths must return identical bytes) ==="
rm -f /tmp/kvbench-selftest/kvchunk-*; "$BIN" --selftest || exit 1

echo "=== dataset: 64 x 16 MiB ==="
rm -f "$DATA"/kvchunk-*; "$BIN" --dir "$DATA" --files 64 --mib 16 --genonly

cold() { # $1 = next leg's mode string
  rm -f "$CHURN"/kvchunk-*
  "$BIN" --dir "$CHURN" --files 40 --mib 1024 --genonly | sed "s/^/  churn: /"
  m1=$(arc)
  "$BIN" --dir "$DATA" --no-gen --files 64 --mib 16 --iters 1 --workers 8 \
      --modes "$1" --ref-checksum "$REF"
  m2=$(arc)
  echo "  $1 cold pass: arc demand_data_misses +$((m2-m1)) blocks (1 GiB ~= 8192 x 128K)"
}

# learn the reference checksum on the warm serial pass
REF=$("$BIN" --dir "$DATA" --no-gen --files 64 --mib 16 --iters 1 --modes serial 2>/dev/null \
      | awk '/checksum/{print $NF}')
echo "reference checksum: $REF"

echo "=== cold legs (ARC-evicted) ==="
cold serial
cold batched
cold uring
cold odirect
cold uring-odirect

echo "=== warm legs (ARC-resident, no churn) ==="
"$BIN" --dir "$DATA" --no-gen --files 64 --mib 16 --iters 3 --workers 8 \
    --modes batched,odirect,uring,uring-odirect --ref-checksum "$REF"

rm -f "$CHURN"/kvchunk-*
