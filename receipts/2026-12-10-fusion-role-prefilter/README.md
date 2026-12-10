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

Median on 24.58 vs off 24.69 → **+0.45%**, bitwise-identical tokens.
Honest read: the miss-walk was ~40ns/node, not the ~1-3µs projected —
most tables are empty `TapeIndex` early-outs; the real dispatch-blk
weight is the ~330 fold dispatches (~10µs each). The prefilter is still
worth keeping: it is O(1) per node, it capped a cost that grows with
every new role table, and it is bitwise-safe (over-inclusive marks only
ever cost the same walk they replace).

Build: `build-shared` ninja, `MLX_BUILD_OMARCHY=ON`,
`BUILD_SHARED_LIBS=ON`, `MLX_EXPORT_ALL_SYMBOLS=ON`, source HEAD
`w9d/fusion-role-prefilter` on `origin/main` @ 65f7181fe.
