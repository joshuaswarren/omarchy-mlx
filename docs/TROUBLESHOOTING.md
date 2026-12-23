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
- The service crash-loops with `no Vulkan physical devices found` right
  after a `vulkan-aurora` update, and
  `/usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so` is old (seen on an M5
  Max, 2026-12-19: 1,583 restarts of one unit). The installed `libmlx.so`
  predates the aurora manifest rename: it does not recognise
  `aurora_icd.aarch64.json` as Honeykrisp, so it keeps the stale packaged
  driver and finds no system ICD to retry on. Check with
  `strings .../mlx/lib/libmlx.so | grep -c aurora_icd` (0 means too old).
  Fix: rebuild and reinstall omarchy-mlx from a commit that has the
  system-first rule and the aurora names (`honeykrisp_identity.h`); the
  system manifest is then chosen and the bundle only serves hosts without
  one. Until then pin the system manifest in the unit with
  `Environment=VK_DRIVER_FILES=/usr/share/vulkan/icd.d/aurora_icd.aarch64.json`,
  and give the unit a `StartLimitBurst` so a startup failure stops instead
  of looping. A build that has the rule but meets another renamed manifest
  now says which system manifests it saw and how to pin one.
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
