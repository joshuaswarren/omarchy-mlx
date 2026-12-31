# Finite attention on Apple M1 Max (G13C C0)

The [six runs](checked.json) compare two Linux arm64 Release builds with
Omarchy enabled and CPU tensor evaluation disabled. These runs predate the
sparse texture merge. Both builds link the same C++ test object from #3161
(`61908cc79f41`) and GGUF support archive (`abf1a0e478a7`). No model,
weights, Python wheel or ANE was used.

| Build | Source | libmlx.a | Test executable | Failures per unequal-score run | Fully masked rows |
| --- | --- | --- | --- | ---: | ---: |
| main | `5e86bdbb1fff` | `fddb80fe1399` | `9ef70309869a` | 2,784 / 4,263 | 0 / 46,683 |
| #3161 | `1680c0a32e3a` | `cb5f2bd8290a` | `4edff1130215` | 0 / 4,263 | 0 / 46,683 |

The unequal-score test ran in both orders. Each patched run recorded 23
`SdpaAddBiasF16` and 48 `SdpaAddBiasF32` dispatches. The ten cooperative
BF16 query-key matmuls used FP32 scores. The direct BF16 add-bias kernel
was outside this device path. No trace events were dropped. A separate
process reopened the Vulkan device before and after every case.

The JSON gives full hashes, kernel, firmware, Mesa build, commands, dispatch
counts and per-run results. For each run the launcher mounts the executable
for its build at `/fast_ops` and an empty output directory at `/output`,
then appends the run's command array. Runs were bounded to 90 seconds on AC
power. Device counters establish GPU activity. This is a correctness test
with no throughput or full-device qualification claim.
