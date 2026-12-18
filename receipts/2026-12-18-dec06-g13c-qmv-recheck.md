# DEC-06 recheck: the QMV premise reproduces on the current G13C wheel; both named arms stay refused

Row: CARD-QUEUE DEC-06 — 16-inch M1 Max (`G13C`) 4B decode, "cut `QmmVecQ4`
(`qmm_vec.comp`, `R2S8W2`) register pressure & memory-issue overhead". Lane
wAQ, 2026-12-18. Main re-dispatched the row with the `wB2
results-1b553848b/` figures (QMV 52.8% of step; `o_proj`/`down_proj` 159 GB/s,
`Swiglu` 224, `lm_head` 326; 82.97 vs 105 tok/s) and two arms: `QMM_W4` uvec4
weight loads, or an x-in-shared / hoisted-scales variant.

## What was run

Diagnostics wheel built at origin/main `da581661f51`
(`mlx_omarchy-0.32.4.dev202612181353+diag.da58166`, sha256 `ee6cc6d5…f693`),
profiled on jw16 (16-inch M1 Max, G13C/T6001, Omarchy Linux, kernel
`7.3.0-6-2-egpu-ARCH`, boot `1fd056df`, GPU work under `flock
/tmp/m1-gpu.lock`): the kernel-name-stamped decode profile
(`tools/profile_decode_driver.py`, `mlx-community/Qwen3-4B-4bit`, prompt 15
tokens, warmup 16, 64 measured tokens, Apple GPU) plus the R20 shaderdb leg
(`AGX_MESA_DEBUG=shaderdb`, `MESA_SHADER_CACHE_DISABLE=true`, prompt-15/gen-4).
Artifacts: private notebook `apple-silicon-lab/artifacts/wAQ/dec06-recheck/`
(profile ndjson `ca02246e`, analysis `8cd6e30b`, shaderdb log `6a5bc04c`,
build log `9b78e0bc`, SHA256SUMS); entry
`entries/wAQ/20261218T1339Z-jw16-dec06-qmv-premise-recheck.md`.

## Findings

1. **The observation reproduces in shape.** At the current wheel the 4B decode
   step is `QmmVecQ4`-dominated: the family holds 674.6 of 764.7 ms GPU time
   (**88%**; the row said 52.8% on the older wheel/profile). Per-family
   bandwidth from the same run: ResNorm-fold (o_proj+down) **142 GB/s**,
   Swiglu **226**, QKV multi **134**, lm_head **289** — the row's 159 / 224 /
   326 and the ~2x small-grid vs lm_head spread carry over. Wall this boot:
   13.407 ms/tok median = 74.58 tok/s (not comparable to the row's 82.97:
   different kernel and boot).
2. **`QMM_W4` stays refused.** wAN's 2026-11-27 receipt proved it negative on
   this chip: -7.2% decode-mix bandwidth (264.1 vs 284.0 GB/s, spread under
   0.3%) against the shipped `R2S8W2Fast`.
3. **Register pressure stays refuted.** All 21 decode pipelines compile with
   **0 spills, 0 fills, 0 scratch**; max pressure is 127 gprs (the two
   member-specialized `Multi` compiles added since R20; R20's table at
   `9a521a9` topped at 95). The row's named `R2S8W2` is not the current G13C
   default (`R2S16W2UpfrontFast3M` is).
4. **x-in-shared / hoisted scales: refused without a screen.** Its premise —
   memory-issue overhead — is excluded on this silicon by the 2026-09-24
   t6001 split-K receipt: the same 140–172 GB/s gap on these GEMVs is
   dispatch-geometry latency at 2k–12k subgroups per GEMV, "not load width,
   not dequant ALU, not threadgroup shape", and split-K — the only lever that
   adds subgroups — loses at every S (-11% at S=2). Neither x-in-shared nor
   scale hoisting adds subgroups; a screen would re-measure an excluded
   mechanism with no new discriminator.

## Verdict

Proved negative / superseded, per the row's own done-when ("or proved negative
receipt"). No kernel change merges, no selection changes, no ABBA: a close-out
has no bit contract to pin, and the 2026-11-27 receipt already bounds any
end-to-end tok/s outcome for the W4 arm to a loss.

## Not checked

- The literal `x-in-shared` / hoisted-scales kernel was not compiled or run
  (refusal reasoned above, not measured today).
- Metal `qmv_fast` side: no macOS capture in this row; the 105 tok/s target is
  carried from the row text, and the standing bit-exactness contract
  (`receipts/2026-09-09-q4-gemv-order`) is untouched by a close-out.
- jw16 ran the eGPU kernel boot (`7.3.0-6-2-egpu-ARCH`), not R20's lab
  kernel; kernel-family shares and per-shape bandwidth are internally
  consistent within the one run, but absolute tok/s is not cross-boot.

Author-Model: minimax-code/MiniMax-M3.1-Flash
