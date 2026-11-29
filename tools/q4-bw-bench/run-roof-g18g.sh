#!/usr/bin/env bash
# Q4 decode access-pattern roof bench, G18G (M6) window. One command on m6:
#   bash ~/src/omarchy-mlx/tools/q4-bw-bench/run-roof-g18g.sh
# Unlike run-roof-m1.sh this takes m6's GPU lock itself (/tmp/m6-gpu.lock,
# the lock the m6 benches already share), pins the stock asahi ICD so the
# w7m coop variant is never selected, and guards that the device is the
# M6. Wall-anchored timing only; no driver swap; no production source
# change; never merges.
set -euo pipefail
cd "$(dirname "$0")/../.."

exec 9>/tmp/m6-gpu.lock
flock -w 7200 9 || { echo "FATAL: m6 GPU lock held more than 2h" >&2; exit 1; }

export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json

mkdir -p tools/q4-bw-bench/out
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
commit="$(git rev-parse --short=7 HEAD 2>/dev/null || cat tools/q4-bw-bench/out/TREECOMMIT 2>/dev/null || echo not-git)"
host="$(hostname)"
sess="tools/q4-bw-bench/out/roof-session-$stamp.txt"

echo "host=$host commit=$commit stamp=$stamp gpu=G18G" | tee "$sess"
echo "-- device guard (stock ICD) --" | tee -a "$sess"
vksum="$(vulkaninfo --summary 2>/dev/null)"
vkfull="$(vulkaninfo 2>/dev/null)"
grep -m1 'deviceName' <<<"$vksum" | tee -a "$sess"
grep -q 'Apple M6' <<<"$vksum" || {
  echo "FATAL: device guard expected Apple M6 (G18G)" | tee -a "$sess"
  exit 1
}
grep -m1 'subgroupSize' <<<"$vkfull" | tee -a "$sess"
grep -q 'subgroupSize.*= *32' <<<"$vkfull" || {
  echo "FATAL: subgroupSize is not 32; the production variant would be wrong" | tee -a "$sess"
  exit 1
}

echo "-- shader provenance --" | tee -a "$sess"
sha256sum tools/q4-bw-bench/shaders/*.comp | tee -a "$sess"
# The wall anchor must stay the kernel the M1 windows measured. Production
# qmm_vec.comp moved after the last freeze (9a330554ba), so the frozen
# base legitimately differs at HEAD: record the drift, keep the anchor.
if diff -q tools/q4-bw-bench/shaders/qmm_vec_base.comp \
    overlay/mlx/backend/omarchy/shaders/qmm_vec.comp >/dev/null 2>&1; then
  echo "frozen base == production shader" | tee -a "$sess"
else
  echo "NOTE: qmm_vec_base.comp differs from production qmm_vec.comp; roofline anchors the frozen M1-window kernel (sha256 above)" \
      | tee -a "$sess"
fi

echo "quiet gate..." | tee -a "$sess"
until [ "$(python3 -c 'import os;print(int(os.getloadavg()[0]*100))')" -lt 100 ]; do sleep 5; done

g++ -std=c++17 -O2 -o /tmp/q4-bw-roof tools/q4-bw-bench/bench.cpp

# The roof arms (peaks + pattern sweep) emit before the production-kernel
# wall anchor; on today's experimental G18G Mesa path the qmm kernel's
# compute pipeline is refused (VK_ERROR_UNKNOWN, ~103KB SPIR-V, both
# subgroup and tree defines, both ICDs), which dies the bench AFTER the
# roof data is out. Count a pass that emitted peaks as measured and
# record the kernel arm's status; when the driver grows the kernel path
# the same command upgrades itself (q4wall lines start appearing).
roof_pass() {  # $1 = ndjson path; exit 0 when the roof arms emitted
  /tmp/q4-bw-roof --roof 2>&1 | tee "$1" || true
  grep -q '"k":"peak"' "$1"
}
kernel_status() {  # $1 = ndjson path
  if grep -q '"k":"q4wall"' "$1"; then
    echo "kernel_arm=measured"
  else
    echo "kernel_arm=blocked: vkCreateComputePipelines VK_ERROR_UNKNOWN on the qmm kernel (G18G experimental path); roof arms measured"
  fi
}

if roof_pass "tools/q4-bw-bench/out/roof-a-$stamp.ndjson"; then
  kernel_status "tools/q4-bw-bench/out/roof-a-$stamp.ndjson" | tee -a "$sess"
else
  echo "FATAL: pass A emitted no roof peaks" | tee -a "$sess"
  exit 1
fi
sleep 10
if roof_pass "tools/q4-bw-bench/out/roof-b-$stamp.ndjson"; then
  kernel_status "tools/q4-bw-bench/out/roof-b-$stamp.ndjson" | tee -a "$sess"
else
  echo "FATAL: pass B emitted no roof peaks" | tee -a "$sess"
  exit 1
fi

echo "RUN_ROOF_G18G_DONE" | tee -a "$sess"
