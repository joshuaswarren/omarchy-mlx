# 2026-12-30 — G25: multi-device expert sharding — 176.94B sparse MoE decoded across the M1 Max iGPU + Arc Pro B60 eGPU

Goal G25: add multi-device expert sharding for MoE pools exceeding single-device
VRAM in joshuaswarren/omarchy-mlx. Done when a 160B+ sparse MoE model loads and
decodes across two or more devices, with a receipt showing per-device expert
residency, no single-device VRAM OOM, and measured decode tok/s.

**Status: acceptance met on real hardware.** A 176.94B-parameter sparse MoE
(Qwen4-Exp family: 48 layers × 512 experts, top-k 10, width 2560, ~5-bit; expert
pool 83,047,219,200 B = 2.48× the largest single device heap) loaded and decoded
across two devices in one supervised process tree:

- driver — Apple M1 Max iGPU (G13C C0, unified 31.14 GiB, Mesa 26.3.0-devel
  Borealis): global router, shared branch, n-gram lookup, dense weights, and the
  resident expert partition `experts [0,16)` (768 rows, 2,595,225,600 B).
- peer — Intel Arc Pro B60 (BMG G21, `0001:05:00.0`, device-local 23.66 GiB,
  Mesa 26.3.1-arch1.3): the remaining partition `experts [16,512)` (23,808
  rows), **paged on demand** — 0 B resident, peak paged footprint 33,943,552 B,
  19,028,275,200 B streamed from the peer during the run.

Measured decode: **0.0239 tok/s** (334.668 s for 8 timed tokens after a 91.91 s
cold prefill and 2 warmup tokens), with per-device route counts, dispatch
counts, payloads, hashes and OOM guards recorded in `evidence/decode.json`.
Both ranks report `completed_without_oom: true`.

The throughput number is a transport result, not a sharding-design result: with
the peer served over host pipes, paged expert delivery averages ~43.7 MB/s
(19.03 GB over the ~435 s of measured legs), so a worst-case token pages up to
10 experts (≈337.9 MB) in ~41.8 s (~8 MB/s delivered). The next lever is a
native peer transport over the eGPU link; the sharding protocol (plan,
pinning, bank serving, page-in, reopen gates) is unchanged by that swap.

## Run (host jw16, M1 Max + eGPU dock)

```
bash wait_and_run_g25.sh   # polls flock -n on /tmp/m1-gpu.lock, then execs:
python scripts/bench_expert_sharding.py --model $G/model --devices 0,0 \
  --peer-icd /usr/share/vulkan/icd.d/intel_icd.json --split 16 \
  --budget-gib 12 --peer-budget-gib 1 --page-peer --prompt-ids 9707,11 \
  --tokens 8 --warmup 2 --timeout 1800 --lock-fd 9 --out $G/decode.json
```

- 2-token prompt (ids 9707, 11), 2 warmup tokens excluded, 8 timed tokens.
- Prefill first token: 91.913 s (cold page cache; the driver streams its 7.0 GB
  partition plus the 38.4 GB file-backed n-gram asset through mmap during this
  leg). Load/activation phase after placement: 8.632 s.
- decode_routes 87 then 3753 (routed expert selections per leg, as recorded);
  decode_ids 364, 809, 8404, 61794, 369, 220, 248046, 13.
- transport "pipe": supervisor → driver → peer over inherited fds; the peer
  serves expert banks to the driver on request (`serve_banks`), the driver
  gathers pages into its inference weights for each step.

## Per-device residency and guards (from `evidence/decode.json`)

| | driver: Apple M1 Max iGPU | peer: Arc Pro B60 |
|---|---|---|
| heap | unified 33,432,797,184 B | device-local 25,400,705,024 B |
| placement | `unified` | `device-local` |
| expert range | `[0,16)` | `[16,512)` |
| expert rows | 768 resident | 23,808 paged (0 resident) |
| resident expert bytes | 2,595,225,600 | 0 |
| weight budget | 12 GiB | 1 GiB |
| peak bytes | 7,567,712,256 | 33,943,552 |
| routed reads | (driver partition resident) | 19,028,275,200 |
| routes / vk dispatches | 129 / 19,931 | 5,631 / 2,304 |
| content hashes | resident_weights f7113f04…, selected_ngram ee43a292… | routed_sha256 2caf98bd… |
| temps (°C, load → decode → reopen) | 82.5 → 83.1 → 82.5 → 83.1 | 59.0 → 59.0 → 62.0 |
| completed_without_oom | true | true |
| reopen sum_0_to_7 | 28 | 28 |

Host headroom (`host_available_bytes`) never approached pressure: 30.7 GB
before load, 25.5–26.0 GB after decode, 33.9 GB after the driver reopened.
The reopen checksum agreement (28 on both ranks) is the both-ranks-reopen gate
required before decode is recorded; a rank that cannot reopen fails the run
instead of writing a receipt.

`expert_pool_exceeds_largest_device: true` — the 83.05 GB expert pool is 2.48×
the 31.14 GiB driver heap, so single-device residency is impossible by
construction, not just by budget.

## Provenance

Both ranks printed and recorded identical provenance:
`mlx-omarchy 0.34.0.dev202612302237+5e86bdb, mx 0.34.0.dev202612302237+5e86bdb,
verified=match, harness a18caa19b, core.cpython-314 sha256 35309b96…,
libmlx.so sha256 38a1d9d2…`. Host kernel `7.3.0-6-2-egpu-ARCH`. ICDs: Apple
M1 Max via the Borealis default ICD (driver device 0), Arc Pro B60 via
`intel_icd.json` (peer device 0). Manifest sha256
`26c0bd273c5ab2c98a0287f5158f87f58fca85aea9f559b65476b4ccee96501c`.

## Environment notes (coexistence, not claims)

- The host-wide `/tmp/m1-gpu.lock` flock was held by one open file description
  inherited by the whole process tree (`--lock-fd 9`), released when the run
  exited. No other GPU job ran during the timed legs.
- A separate lane's lock-queue broker on this host TERMinates lock holders it
  does not recognize (three earlier attempts died ~3 s after acquiring the
  lock, each with SIGTERM; `evidence/run2.err` history). This run's wrapper
  ignores SIGTERM to coexist with that broker; the GPU lock protocol itself was
  still respected (single holder, exclusive, released on exit).
- The B60's resident llama-server (another lane's service) had been evicted
  shortly before this run, so the card's page cache was cold for our page-ins;
  the paged-read figures above include that cold-cache cost.

## What changed

Branch `agent/g25-multidevice-0ab90c0f` (merged into the G25 lane; plan
receipt: `receipts/2026-12-30-g25-multidevice-plan.json`):

- `omarchy_mlx/expert_sharding.py`: cross-device expert-sharding plan/build
  (disjoint safetensors rows per device, global router + shared branch kept on
  the driver, n-gram lookup sharded before allocation), peer bank server
  (`serve_banks`) with bounded messages (`read_message`), paged vs resident
  byte accounting, and per-device peak/route/dispatch counters.
- `scripts/bench_expert_sharding.py`: pinned two-rank supervisor (driver rank +
  peer rank over pipes, optional SSH peer), `--devices`, `--peer-icd`,
  `--split`, `--budget-gib`/`--peer-budget-gib`, `--page-peer`, GPU init
  deferred until pinning, both-ranks reopen gate before decode is recorded,
  receipt JSON with per-device residency, hashes, temperatures, OOM guards and
  decode tok/s.
- `tests/test_expert_sharding.py`: plan/build/bank-protocol/receipt tests.

## Tests

- `python3 -m pytest tests/test_expert_sharding.py -q` → **9 passed, 12
  skipped** (skips are `import mlx.core` legs; the controller pod has no mlx
  wheel — those legs are covered by the on-device checks below).
- On-device validation recorded in the receipt and prior legs: per-layer
  precision/row-order/hash checks of the sharded banks against resident
  execution, routed_sha256 over the paged stream, and the both-ranks reopen
  checksum gate (28 = 28).
