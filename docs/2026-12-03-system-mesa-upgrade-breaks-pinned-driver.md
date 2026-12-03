# A system Mesa upgrade breaks the pinned omarchy-mlx Vulkan driver

Date: 2026-12-03. Measured on a 13-inch M1 MacBook Pro.

## What happened

The pinned driver and the system driver disagree after the system Mesa and Vulkan
packages are upgraded:

    /usr/lib/omarchy-mlx/vulkan/libvulkan_asahi.so   Nov 30 09:52   14551136 bytes   pinned, built against the 26.2.x-era Mesa
    /usr/lib/libvulkan_asahi.so                       Dec  1 02:25   27045216 bytes   system, 26.3.x

The system ICD points at the system driver:

    /usr/share/vulkan/icd.d/asahi_icd.aarch64.json -> "library_path": "/usr/lib/libvulkan_asahi.so"

After the host upgraded `mesa-aurora` and `vulkan-aurora` to
`1:26.3.0_devel.20261201.234660.a47a8a6766b-1` (the pacman log records
`upgraded vulkan-mesa-implicit-layers (1:26.2.7-1 -> 1:26.3.1-3)` and
`upgraded mesa-aurora` at 13:41 CST on 2026-12-03) and then rebooted, the pinned
driver returns zero physical devices while the system driver enumerates the
G13G B1 device correctly. The DRM nodes are present throughout, so this is a
userspace ABI problem, not a missing device.

## The rule

**Rebuild or re-pin the omarchy-mlx Vulkan driver after any system
`mesa-aurora` or `vulkan-aurora` upgrade.** The pinned driver is built against a
specific Mesa ABI; a system Mesa upgrade moves that ABI out from under it, and the
symptom is silence - the device vanishes from enumeration rather than erroring.

This applies to every host that runs the pinned `omarchy-mlx` Vulkan driver, not
only one machine. A host can appear healthy until the next reboot, because the
stale userspace keeps working until something reloads it. The same exposure
covers both pin lineages.

The failure is quiet in the places that matter: an MLX chat on a pinned host can
keep answering while its prefill silently regresses, because the packaged driver
enumerates nothing and the fallback path takes over. If a pinned host's numbers
change after a Mesa upgrade, check the driver before blaming the model.

## How to tell which one you have

    ls -l /usr/lib/omarchy-mlx/vulkan/ /usr/lib/libvulkan_asahi.so
    cat /usr/share/vulkan/icd.d/asahi_icd.aarch64.json
    mlx-omarchy-info          # prints icd_source

If the ICD names the system path, an enumeration probe exercises the system
driver, not the pinned one. Probe the pinned driver explicitly before concluding
that a pinned host is healthy - the loader takes the driver from the ICD, and the
pinned ICD is selected in-process rather than through the system ICD directory:

    VK_DRIVER_FILES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json llama-server --list-devices

`mlx-omarchy-info` reports `icd_source`, and TROUBLESHOOTING.md documents the
`icd_fallback_from` fallback for the case where the packaged driver enumerates
nothing. Where the pin's ICD file is named `borealis_icd.aarch64.json` instead,
both names are accepted.

Related: `docs/2026-11-30-g704-m3-mesa-pin.md` records the pin itself.
