# Troubleshooting

Back to the [README](../README.md).

- `import mlx.core` fails on a missing shared library: install
  `openblas`, `lapack`, and `blas` through pacman. The installers do
  this for you; a manual wheel install has to.
- `mlx-omarchy-info` reports `icd_source` `search` naming the system
  `asahi_icd` manifest: that is the expected state on Omarchy — the
  runtime prefers the `vulkan-aurora` system driver and only falls back
  to the legacy private ICD (`icd_source` `packaged`,
  `/usr/lib/omarchy-mlx/vulkan/`) on a host with no system Honeykrisp
  ICD. See [docs/install-omarchy.md](install-omarchy.md).
- After a `mesa-aurora` or `vulkan-aurora` upgrade the system driver
  stops enumerating a device: the packaged fallback only covers hosts
  with no system Honeykrisp ICD at all, so fix the system package —
  update or reinstall `vulkan-aurora`/`mesa-aurora`. See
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
