# Downshift KV prototype (#14407)

Joshua #14407: 3-plane nested INT8→INT4 KV cache with **in-span** coarse→fine
tiering (no slab realloc on downshift).

## Code

- `omarchy_mlx/downshift_kv.py` — `DownshiftCache`, `DownshiftPolicy`, `kv_tier_footprint`
- `tests/test_downshift_kv.py` — Q4-in-Q8 span fit, post-downshift parity vs nested Q8→Q4 requant, span stability
- `tools/downshift_kv_bench.py` — memory + dense_view latency arms

## NeuralSplice

`kv_tier_footprint()` feeds conductor spill thresholds (`vram_all` → `vram_ram`);
same demand curve as `hccomposer/host_profile.py` without faking bandwidth.

Run bench (GPU/MLX host):

```bash
python3 tools/downshift_kv_bench.py --out receipts/2026-12-19-downshift-kv-prototype/bench.json
```

CI: `tests/test_downshift_kv.py` skips unless a real MLX GPU backend is reachable
(same probe as `test_greedy_fused_identity`); no silent skip on import/type errors.

Committed `bench.json` from `tools/downshift_kv_bench.py` (4 layers, 512 tokens;
studio Lavapipe smoke, wall 16.6s).

**Slab vs conductor model (prototype honesty):** in-span downshift re-packs
pages inside fixed `Slab` spans — `kv_bytes_slab` / `slab_used_bytes` stay
**6422528** after downshift (same as all-Q8), and `page_payload_saved_reported`
is **0**. Logical tier mix still shifts (`pages_q8`→`pages_q4` in bench.json).
`conductor_footprint_model.kv_bytes_total` (**2883584**) is the spilled-demand
estimate from `kv_tier_footprint()`, not realized slab residency yet.

Bench wall on LVP: downshift `dense_view` **0.29s** vs Q8 **0.35s** (single run,
not ABBA).

**Executed pytest (Lavapipe studio):** see
`pytest-lavapipe-studio-2026-12-19.log` — **5 passed** in 2.78s @ `fd5fb16c`
(including post-downshift parity on non-anchor layers).
