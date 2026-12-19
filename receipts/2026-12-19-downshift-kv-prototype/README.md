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
studio Lavapipe smoke, wall 16.6s). downshift dense_view 0.29s vs Q8 0.35s.
