# G13S (M1 Pro) batch-work round 2: prefill flat, MoE budgets unmeasurable

- Host: MacLab m1-pro (Apple M1 Pro 16 GB), kernel 7.3.0-11-1-ARCH
- GPU: Apple M1 Pro (G13S C0), Borealis Mesa 26.3.0-devel (git-78d870ebcc)
- Wheel: mlx_omarchy-0.32.4.dev202612120109+f7c556d0e (release), mlx-lm 0.31.3
- Vulkan heap: one DEVICE_LOCAL heap, 7.52 GiB (8074035200 B)
- Row on main: `{"G13S", 10000}` — prefill_budget, moe_decode_budget,
  moe_q4_decode_budget all inherit budget (round-2 surface)
- Harness: bench.py fresh process per leg, MLX_OMARCHY_BATCH_WORK env-proxy
  dose, Qwen3-4B-Instruct-2507-4bit, prompt p512 (seeded wordlist)

## prefill_budget: stays inherited (0)

Round 3 (clean, 20/20 legs, warm steady state, interleaved B/D):

| dose | med tok/s | vs base 229.0 |
|------|-----------|---------------|
| 80000  | 224.2 | -2.1% |
| 160000 | 222.3 | -2.9% |

Round 2 (16/16 dose legs, interleaved): 120000 -2.1%, 160000 -2.6%,
240000 -2.9%, uncapped(0) -3.5% vs its own base legs (~228.8).

Round 1 showed an apparent +16% at 40000-80000 but it is a warm-up /
co-tenant artifact: a concurrent MoE loader held ~5.6 GB of the GPU heap
during those blocks, and the box-wide baseline climbed 176 -> 229 tok/s
across rounds. The clean confirmation round (idle box, every leg
accounted) puts every dose below the inherited 10000 baseline. ids_sha
ee8080fca33a on all legs (prefill legs generate one token by design).

## moe_q4_decode_budget and moe_decode_budget: unmeasurable on this board

- Qwen1.5-MoE-A2.7B-Chat-4bit (affine Q4 GatherQmmQ4*, ~7.4 GB packed)
  OOMs at vkAllocateMemory: `VK_ERROR_OUT_OF_DEVICE_MEMORY
  (request=92274688; active=6969106432; quarantined=200048640)` even
  with the seat0 desktop session stopped — the weight set alone leaves
  no allocator headroom inside the 7.52 GiB heap.
- Inkling-2-Mini-4bit (nvfp4, 17.3 GB weights) cannot fit a 16 GB part
  at all; moe_decode_budget inherits for the same reason as G15G/G16G.

No fitting affine-Q4 MoE exists on mlx-community for a 7.52 GiB heap
(same wall as receipts/2026-12-11-w7x-g15s-batch-work-row.md on the
18-core G15S bin, and the G15G note that any model over ~5.4 GiB
resident cannot load on a single-heap board with all memory types
device-local).

## Consequence

The G13S row stays `{"G13S", 10000}` — round 2 adds no row change, same
outcome class as the G15G round-2 receipt (PR #2198).
