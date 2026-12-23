# Receipt: G14C admitted to inkling_rel_attention_coopmat8 — +50% median (+42%..+64% per-pair) Inkling-2-Mini e2e at pp2048

Date: 2026-12-12. Hardware: Apple M2 Max (`Apple M2 Max (G14C B1)`,
96 GB unified memory), Linux `7.3.0-6-1-egpu-ARCH`, Borealis driver
`mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1` (Mesa
26.3.0-devel git-a47a8a6766b, `asahi_icd.aarch64.json`). Host is a lab
placeholder; all bench legs ran one-at-a-time under the host GPU lock.

## Claim

`inkling_rel_attention_coopmat8_default_part` admits `G14C` —
Inkling-2 relative-bias prefill attention takes the 8x8x8 bf16
cooperative-matrix kernel instead of the composed f32 route.

- Env-forced 4-pair interleaved ABBA (`MLX_OMARCHY_INKLING_REL_ATTN=1`
  vs unset), `mlx-community/Inkling-2-Mini-4bit`, `--tokens 32
  --prompt-tokens 2048`, one fresh process per leg, release wheel
  `0.32.4.dev202612102027+a69305b`. Leg tok/s, run order:
    - base:  3.33, 3.35, 3.30, 2.77 → median 3.31
    - rel:   5.25, 5.27, 4.69, 4.54 → median 4.97 (+50% e2e;
      per-pair +57.7% / +57.3% / +42.1% / +63.9%; min-B 4.54 >
      max-A 3.35 — the a4 base leg already sagged under ambient drift
      and still loses by 1.6x)
  Steady-state decode unchanged (`ms_tok_med` ~24.3 both arms at
  pp512; the gain is prefill attention). Greedy `toksha`
  `6db227bcb72ff567` identical on all 8 legs.
- Kernel dispatched is the **8x8x8** variant, not 16x16x16: a
  diagnostics-wheel per-dispatch GPU profile
  (`MLX_OMARCHY_GPU_PROFILE`, wheel
  `0.32.4.dev202612120334+diag.swigluf16`) records
  `InklingRelAttentionPrefillCoopmat8BF16` — this Borealis build does
  not advertise the 16x16x16 bf16 coopmat shape, so
  `cooperative_matrix_advertises()` routes the admission to coopmat8.
  `inkling_rel_attention_default_part` (coopmat16) stays G17C-only.
- Profile context (same run): the pre-ARM baseline spent its
  relative-attention work in the composed f32 route
  (`InklingRelLogitsMask2DBF16` + `DepthAttention*` + `Matmul*`
  fragments); under the arm one `InklingRelAttentionPrefillCoopmat8BF16`
  dispatch per attention site replaces them.

## Provenance

- Wheel A/B equivalence: same release wheel both arms;
  `MLX_OMARCHY_INKLING_REL_ATTN` overrides only the part gate — the
  two legs differ only in which kernel the dispatch selects.
- Profile wheel: `0.32.4.dev202612120334+diag.swigluf16` (diagnostics
  build, sibling experiment tree — used only to name the dispatched
  kernel and per-kernel GPU spans, not for the A/B numbers).
- Harness: `g13c-bench.py` (`generate_step` + prompt cache, greedy
  ids), `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`,
  raw legs `~/scratch/w82-g14c-relattn.jsonl`, profiles
  `/tmp/w82-ink-prof.json` + `/tmp/w82-ink-rel.json` on the bench host.
- The +50% figure is end-to-end (32 decode tokens + the 2048-token
  prompt in one wall clock). At pp512 the same arm measured +6.4%
  e2e (17.64 vs 16.57 tok/s); the gain scales with prompt share.
