# M6 mini video decode: VA-API initialization failed (G42)

[Linux capture](linux.json) · 2026-12-28 19:09:05 UTC · `55cff10766ccadbaec14c2295db607f2a26e0fa8`

**No parity score.** The first warmup stopped before any timed frames. No
same-mini macOS 27.2.1 VideoToolbox capture was available. The last macOS
readiness check (December 19) recorded **27.0.1 build 26A434**, not 27.2.1.
The December 28 boot preflight rejected that nine-day-old check (three-day
limit). No OS switch was made. The four null percentages are not zeros, and
the 278.8% target was not evaluated.

| Clip | VA-API | % of VideoToolbox |
|---|---|---:|
| H.264 1920×1080 | Device initialization failed | — |
| H.264 3840×2160 | Not run | — |
| HEVC 1920×1080 | Not run | — |
| HEVC 3840×2160 | Not run | — |

## Device and dispatch

Apple M6 Mac mini (j873g, T8152), Arch Linux ARM `7.3.0-m6-union+`.
FFmpeg 9.1 opened the H.264 clip and requested VA-API on the integrated
G18G render node with `LIBVA_DRIVER_NAME=v4l2_request`. Driver output:

```text
libva-v4l2request: no V4L2 Request API decoder found
Device creation failed: -5.
```

FFmpeg exited 251 and the [suite](../../bench/vaapi-vidodecode-parity) exited
2. The T8152 AVD platform device had no bound driver before or after the run.
There were no video or media nodes. `modinfo apple-avd` found no module for
the running kernel. The installed module advertising `apple,t8152-avd` has
vermagic `7.3.0-11-1-ARCH`, not the running kernel's release. No module was
loaded, and neither software decoding nor an external GPU was substituted.

This was a device check, not an idle timing window. Two other processes had
GPU descriptors open. The governor was `performance`; the maximum thermal
zone reading went from 57.437 °C to 51.671 °C. The boot stayed the same,
the GPU timeout counter stayed at zero, and the child processes exited.
No Vulkan or ANE workload ran; there was no device session to reopen.

## Reproduction

The four 240-frame, 30 fps `testsrc2` clips were encoded once with FFmpeg
5.1.9 (`prepare clips`) and copied unchanged to the mini. `linux.json` records
the clip hashes, tool and driver versions, firmware profile, script hash,
and FFmpeg arguments. The bounded invocation for this capture was:

```sh
timeout -k 3 100 bench/vaapi-vidodecode-parity measure clips \
  --source-commit 55cff10766ccadbaec14c2295db607f2a26e0fa8 -o linux.json
```

A comparison requires the bound AVD request decoder and both boots of the
same mini. On macOS 27.2.1, use `measure clips -o vt.json`. On Linux, use
`measure clips --baseline vt.json -o parity.json` with the same script and
clips. Each category requires identical decoded NV12 hashes and five complete
passes per OS. The score is 100 × median VA-API fps / median VideoToolbox fps,
including readback on both sides. Each category must reach 278.8%.
