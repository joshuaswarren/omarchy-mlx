# mlx-lm prefill: keep the allocator cache between chunks (G17C)

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Models: Inkling-2-Mini-4bit and Qwen3-4B-4bit. Release wheel at main
`4126046391` (sha256 `573059c9a0216df1`), same wheel for both arms, 2048-token
prompt (Qwen3-4B at pinned step 512), 64 generated tokens.

## Why

A per-chunk probe on Inkling-2-Mini (2048-token prompt, steps 512 and 1024)
found page faults are not the cost (400 to 580 minor faults per chunk at 16 KiB
pages, no major faults). The chunk loop in `mlx_lm` calls `mx.clear_cache()`
after every chunk, and each call costs 37 to 148 ms; the buffers it returns to
the system are allocated again by the next chunk (about 9 MB of scratch per chunk
token). With the call removed the chunk's eval time is unchanged.

## Change

`patches/mlx-lm-prefill-keep-cache.patch` (0.31.3 series, applied last by
`scripts/apply-mlx-lm-patches.sh`; skipped on the 0.32 line, where it is
unmeasured): `_omarchy_prefill_keep_cache(remaining_after)` skips the per-chunk
`mx.clear_cache()` between two chunks. The last chunk still clears before the
final prompt step and decode. Default on for G17C;
`MLX_OMARCHY_PREFILL_KEEP_CACHE=1/0` forces it on or off on any part. The patch
applies cleanly to a fresh mlx-lm 0.31.3 tree with the full series, and the
second run reports it as already applied.

## Prefill, A B B A x2, `MLX_OMARCHY_PREFILL_KEEP_CACHE=0` vs default

| Case | `=0` tok/s | default tok/s | ratio | peak alloc `=0` / default |
|---|---|---|---|---|
| Inkling step 512 | 696.74 | 717.44 | 1.0297 (two unflagged dips) | 24.34 / 23.74 GB |
| Inkling step 1024 | 871.78 | 911.43 | 1.0455 | 28.17 / 28.05 GB |
| Qwen3-4B pinned step 512 | 1279.28 | 1336.91 | 1.0450 | 4.21 / 4.21 GB |

Ids are identical in every leg of both arms, per model: Inkling 2048-prompt ids
`ab11aef4911c8dd2` at step 1024 and haiku decode ids `f310dfc6130b8d54`;
Qwen3-4B ids `f4768f64bb745d02` and haiku `56d8c3fef33d99b1`.

Decode check: keep skips the mid-prompt clears and still clears after the last
chunk (allocator cache read right after prefill: 0.00 GB at step 512, 0.28 GB at step
1024; read before the final prompt step ran, cause not isolated).

## Not measured

The 0.32 mlx-lm line; devices other than G17C (the default leaves them on the
per-chunk clear); a process with little free memory beside the load (the
allocator trims its cache before asking the system for more, and the budget
logic is unchanged).
