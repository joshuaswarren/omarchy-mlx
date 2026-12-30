#!/bin/bash
# Preflight for the G25 card leg: hold the row until the B60 has room for a
# ~3.0 GB phase-1 fill in VRAM and ~10.5 GB of cold banks in sysmem.
set -uo pipefail
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/intel_icd.json
out=$(timeout 20 vulkaninfo 2>/dev/null | awk '
  /memoryHeaps\[0\]:/{h=0} /memoryHeaps\[1\]:/{h=1}
  h==0 && /^\t\tbudget\s/ && !b0 {b0=$3} h==1 && /^\t\tbudget\s/ && !b1 {b1=$3}
  END{printf "%s %s", b0, b1}')
b0=${out% *}; b1=${out#* }
holder=$(pgrep -fc "[b]uild-vk-r13/bin/llama-server" || true)
echo "preflight: B60 heap0 budget=$b0 heap1 budget=$b1 (need >= 5000000000 and >= 12000000000); r13 llama-server holders=$holder (need 0)"
[ "$holder" = 0 ] || exit 1
[ -n "$b0" ] && [ "$b0" -ge 5000000000 ] && [ "$b1" -ge 12000000000 ]
