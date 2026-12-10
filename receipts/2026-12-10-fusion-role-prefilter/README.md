# Fusion role-membership prefilter — Inkling-2-Mini ABBA (M2 Max)

`try_eval_eager_fusion` probes ~40 role tables per tape node; a decode
token on Inkling-2-Mini evaluates ~2967 tape nodes and only ~330 carry a
role, so the walk paid ~40 missed lookups per roleless node. A
`TapeIndex<uint8_t> role_members` union index is now marked by every
role-table insert (via a `track_` hook on `TapeIndex` and a `RoleMap`
subclass for the `unordered_map` tables), and one `find()` gates the
walk. Kill switch: `MLX_OMARCHY_ROLE_PREFILTER=0`.

## Measurement

Host: M2 Max, Vulkan device G14C, single-user decode.
Bench: `~/scratch/g13c-bench.py --tokens 48 --prompt-tokens 512`
(Inkling-2-Mini-4bit, nvfp4 expert override), under `/tmp/m2-gpu.lock`.
Same `libmlx.so` for both arms; `MLX_OMARCHY_ROLE_PREFILTER` selects.

| leg | ms/tok med | toksha |
|---|---|---|
| on1  | 24.58 | e156973b4ba151e2 |
| off1 | 24.71 | e156973b4ba151e2 |
| off2 | 24.68 | e156973b4ba151e2 |
| on2  | 24.57 | e156973b4ba151e2 |
| on3  | 24.58 | e156973b4ba151e2 |
| off3 | 24.68 | e156973b4ba151e2 |

Median on 24.58 vs off 24.68 → **+0.41%**, bitwise-identical tokens.

Caveat on the run above (wB4 round 2): at `b40daf51` the `=0` arm
bypassed only the lookup - `prepare()` still sized `role_members` and
wired every insertion mark, so the off arm paid the feature's setup
cost and the delta did not measure the change against prior behavior.

## Re-run, corrected switch (d920c62b)

`d920c62b` gates the index allocation and the `track_` wiring behind
the same env read, so `MLX_OMARCHY_ROLE_PREFILTER=0` is now the true
prior cost: no table allocated, no insert marked.

Host: M1 Max (jw16-linux, kernel 7.3.0-6-1-ARCH aarch64), Honeykrisp
Vulkan (`asahi_icd.aarch64.json`), single-user decode.
Bench: `~/scratch/w7w-2085/bench.py --tokens 48 --prompt-tokens 512`
(mlx-community/Inkling-2-Mini-4bit, nvfp4 expert override, greedy).
Same `core.cpython-314` for every leg; the env var selects the arm.

Producing SHA: `d920c62b8` (`w9d/fusion-role-prefilter`).
Loaded binary: `core.cpython-314-aarch64-linux-gnu.so`
sha256 `b9cacc3cca74662b497058c470e5c5b11dfb4548985212379fce834118c1c974`.

Unrounded leg medians (ms/tok):

| leg | ms/tok med | toksha |
|---|---|---|
| off A1 | 20.6805 | e156973b4ba151e2 |
| on  B1 | 20.6825 | e156973b4ba151e2 |
| on  B2 | 20.6750 | e156973b4ba151e2 |
| off A2 | 20.7238 | e156973b4ba151e2 |
| off A3 | 20.7755 | e156973b4ba151e2 |
| on  B3 | 20.6766 | e156973b4ba151e2 |
| on  B4 | 20.7085 | e156973b4ba151e2 |
| off A4 | 20.7239 | e156973b4ba151e2 |
| off A5 | 20.6759 | e156973b4ba151e2 |
| on  B5 | 20.7334 | e156973b4ba151e2 |
| on  B6 | 20.6557 | e156973b4ba151e2 |
| off A6 | 20.7865 | e156973b4ba151e2 |
| off A7 | 20.7810 | e156973b4ba151e2 |
| on  B7 | 20.6988 | e156973b4ba151e2 |
| on  B8 | 20.7318 | e156973b4ba151e2 |
| off A8 | 20.7222 | e156973b4ba151e2 |

Median on 20.6907 vs off 20.7238 → **-0.16%**, bitwise-identical tokens
on every leg. On this host the index is cost-neutral within noise: the
miss-walk is ~40ns/node, not the ~1-3µs projected - most tables are
empty `TapeIndex` early-outs; the real dispatch-block weight is the
~330 fold dispatches (~10µs each). The prefilter is still worth
keeping: it is O(1) per node, it capped a cost that grows with every
new role table, and it is bitwise-safe (over-inclusive marks only ever
cost the same walk they replace). It now also exits cleanly: the kill
switch removes allocation, insertion marks and the lookup.

Build: `build-shared` ninja, `MLX_BUILD_OMARCHY=ON`,
`BUILD_SHARED_LIBS=ON`, `MLX_EXPORT_ALL_SYMBOLS=ON`, source HEAD
`w9d/fusion-role-prefilter` on `origin/main` @ 65f7181fe.
