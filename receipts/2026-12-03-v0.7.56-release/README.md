# omarchy-mlx v0.7.56 release receipt

[Agent wF3 for Joshua Warren, 2026-12-03]

Tag `v0.7.56` (annotated) points at `9a89fad90a5b359a1311f08bdb9a6fd5680c481f`. The release
was drafted first, the asset gate ran against the draft's uploaded bytes, and it was
published only after the gate printed VERIFIED (published 2026-12-03 19:26:53Z).

## Scope note

Cut from main head at task start was `6de0704c7b1` (#1678); the delta since v0.7.55 is 566
commits (531 non-merge, 2026-11-27..12-03). Main's ship list (PRs 1672/1674/1677/1678 + the
interpreter-exit teardown fixes #1297/#1308) is the featured set inside that range; the
published notes carry the honest commit count. A release-blocking regression in
`packaging/verify-voice-venv.sh` (raw apostrophes inside the outer single-quoted `bash -c`
body, introduced by #1411 on 2026-11-30, first release to run it) was found during the cut
and fixed on main as `9a89fad90a5`; the tag and both wheels are at that commit. Gate
battery scope matches the v0.7.49 precedent: the release-assets gate on the draft, the
installed-from-release gate, and the pinned decode; the full g1-g15 battery was not run.

## Assets (SHA256SUMS of the release)

```
24ca7106debc543ab1cbcbc673a3cade1b3c342693b7d56d23ceb0c7b2adb9a0  mlx_omarchy-0.32.4.dev202612031906+9a89fad90-cp314-cp314-linux_aarch64.whl
b53dec1573b3ebf808253145b11d47aebe8b6bb27cb91bb1fd144b7d8e7e9eb2  mlx_omarchy-0.32.4.dev202612031859+9a89fad90a5-cp311-cp311-linux_x86_64.whl
c0beed72e70e5b5dcce70f30358e01e24983504c7989b52d129668de0d58335c  omarchy-mlx-vendor-wheels-v0.7.56-cp314-aarch64.tar
f87171d166a608481bdcddfc3acde7b5e7450aadf0234680003967fd155ab8e1  omarchy-mlx-vendor-wheels-v0.7.56-cp314-aarch64.tar.sha256
24ca7106debc543ab1cbcbc673a3cade1b3c342693b7d56d23ceb0c7b2adb9a0  omarchy-mlx-wheel-cp314-aarch64.whl
```

- The aarch64 cp314 wheel (426,112,484 B) and the vendor tar (796,631,040 B) were built on
  the M1 Max Linux host from the tag's tree; transfer to the build box verified by
  sha256 (24ca7106… both sides). The fixed-name copy is byte-identical (`cmp`).
- The x86_64 cp311 wheel (26,324,181 B) was built on the Debian 12 dev box from the same
  commit; openblas/libgfortran runtime isolation vendored (sha b53dec15…, layout check and
  symbol closure green). `packaging/qualified-mesa-commit` is unchanged from v0.7.55
  (53ad9af196f5b748cb67b5d847a43dbafa6aef86).
- `scripts/verify-release-assets.py v0.7.56` against the DRAFT's uploaded bytes printed
  `VERIFIED: every uploaded asset matches what the release claims` (stamps checked against
  the tag; fixed-name copy byte-identical; tar sidecar cross-checked).

## Gates

- Build + tests at the commit (dev box, non-Apple allow mode): prepare clean;
  `omarchy_primitive_tests` PASS; `omarchy_runtime_tests` 82/83 on first run (one throw at
  `test_runtime.cpp:3034`, 30018/30018 assertions), immediate rerun 83/83 SUCCESS — the
  documented timing-flake signature (same pass/fail/pass recorded at #1308);
  `omarchy_exit_teardown_tests` PASS; `omarchy_thread_exit_teardown_tests` PASS (the
  shipped interpreter-exit fix verified at the tag commit); `omarchy_syntax_check.py` PASS.
- Installed-from-release gate (M1 Max Linux host): `install.sh` via
  `MLX_OMARCHY_VERSION=v0.7.56 MLX_OMARCHY_RELEASE_BASE=file://<draft assets>` — install
  OK; `mlx_provenance.py` `version_match: true` for `0.32.4.dev202612031906+9a89fad90`.
- Vendor gate: `packaging/vendor-wheels.sh --wheel <aarch64 wheel>` on the aarch64 cp314
  host — 84 wheels verified against the lock, nodeps closure ok, offline voice-venv proof
  PASS (this is the gate the 9a89fad90a5 fix repaired; measured INNER-ARGC=4 before the
  fix, full offline stack installs after).

## Pinned decode on the uploaded aarch64 asset

Installed from the release on the M1 Max Linux host (GPU lock held for the run; foreign
GPU users 0):

```
MLX_DISABLE_COMPILE=1 .local/share/mlx-omarchy/venv/bin/python \
  scripts/bench_decode.py --model SiddhJagani/Qwen3.8-2B-mlx-4Bit \
  --prompt "The capital of France is" --tokens 64
```

- `decode 148.1503 tok/s over 64 tokens`; prefill 0.238s (excluded); prompt 15 tokens.
- `generated_ids sha256:362690e0531479dc`; provenance verified (the run refuses to emit
  without a wheel RECORD match).
- Host had just rebooted (0 min uptime at first attempt — connection refused during the
  boot window, not a hung host); the recorded run is after load settled (0.20). Single
  pinned run, matching the v0.7.54 receipt convention.

## Known limit

Speech on M6-family hosts remains unqualified (unchanged from prior releases).
