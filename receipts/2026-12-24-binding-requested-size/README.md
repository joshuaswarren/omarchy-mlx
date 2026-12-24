# Bind arrays that fit the 2 GiB limit when their allocation does not

**Status: the GPU check has not run.** `gpu_check.py` must pass on one Mac before this merges.

## The problem

- Apple parts allow 2^31 - 1 bytes per storage-buffer binding, and the encoder refuses more.
- The allocator rounds sizes above 1 MiB up to one of 8 bins per power of two, at most 12.5%.
- Since #711 a binding covers the whole allocation.
- So every array between 1.875 GiB and the limit was refused although it fits. One example is 4,054 to 4,324 rows of
  bf16 logits at vocabulary 248,320.
- Rounding is not the only way to get there. When the cache has no closer block, a small array gets a large freed one.
  After an output over 2 GiB is freed, an array far below the limit could be refused too (found by lane w17).

## The change

`storage_bind_size()` binds the whole block when that fits the limit, as before. When it does not, and the requested
bytes do, it binds as much of the block as the limit allows.

- **#711 stays fixed.** Concatenate writes past the view it binds, but not past the output it was given. The bound
  range is never shorter than that output.
- **Loads at the end of an array.** A 16-byte load can end past an array whose size is not a multiple of 16. Binding
  only the requested bytes would put part of it out of range (pointed out by lane w17), so the slack stays bound. An
  array that ends in the last 15 bytes below the limit has no room for that slack. It is refused by name, as before.
- **Recycled blocks.** `malloc` decides again on every reuse, after either kind of cache hit, so a block never carries
  the decision made for an earlier array.
- **Arrays that reach past the bound range** take the whole block, so they are refused by name.

## Checked without a GPU

- `tests/test_storage_bind_size.py`: the real `binding()` on 24,300 pairs of request and block around the bin edges of
  five limits. Nothing is bound short, a 16-byte load at the end of an array included. Nothing is bound past its block,
  a block that fits is bound whole, and nothing over the limit is admitted. It sees each of five planted faults.
- `gpu_check.py --dry-run 4194303` passes on the MLX CPU wheel, and three broken copies of it fail the right check.

## GPU check

About 8 GB free, on a part with the 2^31 - 1 limit (M1 Max or M2 Max), with a wheel built from this branch:

```sh
python receipts/2026-12-24-binding-requested-size/gpu_check.py
```

It exits 0 when every check passes. On a wheel from `main`, "elementwise" fails with the `maxStorageBufferRange`
refusal; run that first as the control. The 4,400-row check also covers #2756, which has not run on a GPU either.
