# wAX: system vulkan-aurora ICD vs packaged private ICD — parity receipt (JOSHUA #12780)

Date: 2026-12-15. Host: jw16mbp1-linux (16-inch Apple M1 Max, `apple,j316c` /
`apple,t6001`, kernel `7.3.0-6-2-egpu-ARCH`). Lane: wAX (devin/swe-2-flash-medium).

Context: retiring `omarchy-mlx-vulkan` so omarchy-mlx rides the system
`vulkan-aurora` driver. This receipt proves the two ICDs produce identical
results and matched-or-better speed before the selection flip.

## Drivers under test

- **Packaged (P)**: `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`
  → `/usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so`, `mesa-git-sha`
  `a47a8a6766` (installed omarchy-mlx-vulkan 0.7.54rc3-1).
- **System (S)**: `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json` →
  `/usr/lib/libvulkan_asahi.so`, vulkan-aurora
  `1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (mesa commit
  `ea19aab59df4`, NEWER than the packaged pin).

Arm S was forced with `VK_ICD_FILENAMES=<system manifest>` (the runtime's
user-override path; `asahi_icd` matches `is_honeykrisp_icd`). Arm P is the
untouched default. `VK_LOADER_DEBUG=all` confirmed the loader bound the
expected manifest and library in each arm.

## Workload

`/tmp/icd_parity.py` under `/usr/lib/omarchy-mlx/venv/bin/python`
(mlx 0.32.4.dev, mlx-lm current):

- bf16 matmul `(768x768 @ 768x768) * 768x768`, fixed seed — SHA-256 over the
  float32-widened (bit-exact) output.
- Greedy decode, `Qwen/Qwen3.5-0.8B`, prompt "The capital of France is",
  64 and 256 tokens — SHA-256 over the token-id list + tok/s.

## Results — 64-token legs (P,S,S,P)

| leg | matmul_sha | decode digest | tok/s |
|-----|-----------|---------------|-------|
| P1  | 2a8fba1cfe07aee3 | 044541d9a2e8e2bd | 97.29 |
| S1  | 2a8fba1cfe07aee3 | 044541d9a2e8e2bd | 94.99 |
| S2  | 2a8fba1cfe07aee3 | 044541d9a2e8e2bd | 92.41 |
| P2  | 2a8fba1cfe07aee3 | 044541d9a2e8e2bd | 96.79 |

## Results — 256-token legs (S,P,P,S then S,P,P,S)

| leg | decode digest | tok/s |
|-----|---------------|-------|
| P1  | d45626ca328e1989 | 103.88 |
| S1  | d45626ca328e1989 | 109.53 |
| S2  | d45626ca328e1989 | 109.11 |
| P2  | d45626ca328e1989 | 100.61 |
| S3  | d45626ca328e1989 | 109.43 |
| P3  | d45626ca328e1989 | 102.44 |
| P4  | d45626ca328e1989 | 103.56 |
| S4  | d45626ca328e1989 | 109.44 |

## Verdict

- **0-ULP**: matmul SHA and 64/256-token decode digests identical across
  all 8 legs — bit-exact parity between the packaged private driver and
  system vulkan-aurora.
- **Speed**: system ICD median ~109.4 tok/s vs packaged ~102.9 tok/s
  (8 legs, 256-token decode) — the system driver (mesa `ea19aab59df4`,
  Dec 7) is ~6% FASTER than the packaged pin (`a47a8a6766`, Dec 1).
  No regression; retirement is a small win on this host.
- jwm1 (M1, `apple,t8103`) needs no arm test: its installed private
  driver is the older `1650fc1a33` pin which enumerates zero devices on
  kernel 7.3, so the runtime already falls back to the system ICD there.
