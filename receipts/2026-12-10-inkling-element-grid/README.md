# Inkling element kernels past 65535 workgroups (#2103)

A 2048-token Inkling-2-Mini prefill asks InklingSwigluInterleaved for more than 65535 workgroups along X. Before
#2096 the encoder clamped the grid and the last outputs were never written; since #2096 it refuses the dispatch. #2103
makes InklingSwigluInterleaved, InklingGatedMul, InklingMoeCombine, InklingRelMask and the 1D InklingRelLogitsMask
stride over their elements, with the host grid capped at 65535.

Hardware: a 13-inch M1 MacBook Pro (G13G), kernel 7.3.0-6-1-ARCH, and a 16-inch M1 Max MacBook Pro (G13C), kernel
7.3.0-6-2-egpu-ARCH; vulkan-aurora 26.3.0_devel.20261207. Release wheels of main c27a9f91 and of the fix 9f8ea98a were
built on the 13-inch M1 (`rb-build.sh` is in `receipts/2026-12-10-g13c-top1-gemv-head/`). Each run checks the loaded
`libmlx.so` against its wheel (`scripts/mlx_provenance.py`).

## Unit test on the 13-inch M1 (`sg-test.sh`, `sg-test.log`)

- `tests/test_inkling_element_grid_limit.py` fails on main (`sg-new-m.log`: the encoder refuses
  InklingSwigluInterleaved at 73728 workgroups) and passes on the fix (`sg-new-f.log`): each of the five ops past the
  limit (73728 to 75000 workgroups) equals its chunks below the limit bit for bit.
- `tests/test_sdpa_outgate_multitoken.py`, `tests/test_sdpa_split_ms_p2_outgate.py` and `tests/test_gather_fp_swiglu.py`,
  which call these ops as references: 12 passed on both builds (`sg-ref-m.log`, `sg-ref-f.log`).

## Inkling-2-Mini on the 16-inch M1 Max (`sg-e2e.sh`, `sg_e2e.py`, `sg-e2e.log`)

`sg_e2e.py` prefills a repeated chat text in one chunk and decodes 8 greedy tokens.

- 2048-token prompt (2047 prefill tokens): main raises `InklingSwigluInterleaved compute dispatch asks for 73692 x 1 x 1
  workgroups` (`sg-e2e-fm-2048.log`); the fix decodes 8 tokens (`sg-e2e-sg-2048.log`).
- 8192-token prompt in one chunk: both builds stop earlier, at an AsType dispatch that binds 6442450944 bytes, past
  the 4294967295-byte maxStorageBufferRange (`sg-e2e-fm-8192.log`, `sg-e2e-sg-8192.log`). The default 2048-token
  prefill chunks do not reach that dispatch. The row's last check counted this case as a failure of the fix; the gated
  mul and the MoE combine past the grid limit are covered by the unit test.
