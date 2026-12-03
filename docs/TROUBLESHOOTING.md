# Troubleshooting

Back to the [README](../README.md).

- `import mlx.core` fails on a missing shared library: install
  `openblas`, `lapack`, and `blas` through pacman. The installers do
  this for you; a manual wheel install has to.
- `mlx-omarchy-info` does not report `icd_source` `packaged`: the
  wheels do not ship the driver. Install `omarchy-mlx-vulkan` (the
  `omarchy-mac-ml` package pulls it in). It places a private Honeykrisp
  ICD under `/usr/lib/omarchy-mlx/vulkan/` and leaves the system Mesa
  driver installed. See
  [docs/install-omarchy.md](install-omarchy.md).
- `mlx-omarchy-info` reports `icd_source` `search` and names a path in
  `icd_fallback_from`: the packaged driver was selected but enumerated
  no supported device on this chip, so the backend retried on the system
  driver named by `icd_path`. Update `omarchy-mlx-vulkan` to a build that
  knows the chip; the fallback keeps MLX working meanwhile.
- After a `mesa-aurora` or `vulkan-aurora` upgrade, the packaged driver
  enumerates no device and the fallback path takes over: the pinned
  driver is built against a specific Mesa ABI, and a system Mesa
  upgrade moves that ABI out from under it. Rebuild or re-pin
  `omarchy-mlx-vulkan` against the new system Mesa. See
  [docs/2026-12-03-system-mesa-upgrade-breaks-pinned-driver.md](2026-12-03-system-mesa-upgrade-breaks-pinned-driver.md).
- The backend refuses to start and names a non-Apple GPU. The refusal
  is on purpose. Set `MLX_OMARCHY_ALLOW_NON_APPLE=1` only on a dev
  box with software Vulkan.
- `mlx-omarchy-parakeet transcribe` refuses before it runs: run
  `mlx-omarchy-parakeet download` first. The ANE needs an M1 or
  M1 Max with `/dev/accel/accel0` present and the `ane` module
  loaded. The refusal names the missing piece.
- On an M2 Max, `mlx-omarchy-info` reports the ANE as available when the
  `ane_t6021` driver is loaded. An older release could report it as
  missing; if yours does, update the package.
