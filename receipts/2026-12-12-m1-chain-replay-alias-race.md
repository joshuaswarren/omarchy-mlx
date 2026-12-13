# call_chain replay nondeterminism: cross-workgroup alias race on carried conv_state

## Platform

- Host: lab M1 machine (Asahi Linux, Honeykrisp Vulkan), serialized
  runs behind `/tmp/m1-gpu.lock`.
- Harness: `tools/step-shootout` chain mode — prefill capture +
  `call_chain` K=8 replayed copies per call, 64 tokens, compared
  against `out/chain-verify-ids.txt` expected tokens.
- Build: pr2090 worktree, bounce fix + replay audit probes.

## Symptom

Repeated identical chain runs occasionally diverged onto one of a few
fixed wrong-token trajectories (an "i=57" signature: first mismatch at
token index 57, 271->198 / 9764->9405 / 579->271; an "i=13" signature:
303->369 / 264->11362 / 4022->383). Clean runs were themselves not
byte-identical: the post-copy state buffers drifted by small (~ulp)
amounts starting at copy 1 of the first replayed call, on every run —
the token flips were the visible tail of that drift landing on an
argmax near-tie.

## Isolation that mattered

Every plausible seed was exonerated before the mechanism was found:

- `MLX_OMARCHY_NO_BUFFER_CACHE=1` (fresh zeroed allocations) still
  flipped — not recycled-memory content.
- `MLX_OMARCHY_POISON_FREED` runs flipped with the same subtle
  signatures — kernels are not reading freed/recycled bytes.
- Barriers are airtight; no atomics in the GDN path; push-constant
  params; descriptor sets never recycled mid-flight; leaf offsets all
  zero; carry pairing deterministic; temporaries pinned; identity
  self-copies correctly dropped.
- Copy 0 of every replayed call was byte-identical across runs; all
  tracked inputs of the first diverging dispatch were verified
  identical, yet its state output differed — whole-buffer low-mantissa
  fp perturbation, i.e. slightly-different computed data.
- `MLX_OMARCHY_GDN_DVSPLIT=0` (non-split kernel) runs were 100%
  token-clean AND produced zero leaf-window hash diffs run-to-run —
  the only fully deterministic arm.

## Root cause

The replay carry rebind in `call_chain` (`fused_chain.cpp`) makes a
state input share the buffer its consuming dispatch also writes — the
update runs in-place through two descriptor bindings. The captured
kernels were authored for the eager layout where in and out are
distinct arrays. Eager calls always bind distinct buffers; copy 0
binds runner args; only copies k>=1 alias — which is why divergence
always began at copy 1 of the first replayed call, and why nothing
barrier-level could fix it (the race is *inside* one dispatch).

The concrete cross-workgroup race is `conv_state` in
`gated_delta_decode_conv_norm_split4_bf16_sg32_fast`
(`gated_delta_decode_conv_coalesced.comp`, `-DGDN_DVSPLIT4`,
local_size 256): every slice workgroup runs the redundant conv
computation reading `conv_state`, while slice 0's workgroup alone
performs the state shift `conv_state_out[r] = conv_state[r+1]` for the
carry-out. With distinct buffers the sibling reads are harmless; under
aliasing a sibling can read a row slice 0 has already shifted —
stale-vs-shifted tearing that propagates as a low-mantissa
perturbation.

The same alias shape exists on the recurrent state (h0 leaf vs the
s_out binding) but is provably ordered: under `GDN_DVSPLIT4` each
workgroup reads and writes only its own 32-row slice
(`r = row_base + sg + {0,8,16,24}`, sg in 0..7), so aliased access
stays intra-workgroup and the kernel's barriers order it. It is
bounced anyway — the in-place two-binding shape is fragile and the
generic detection removes it for free.

## Fix

`fused_chain.cpp`: once per recipe (under `replay_mu`), detect carried
inputs whose held buffer is in a consuming dispatch's write set,
allocate a private bounce array per input, and per chained copy emit a
device copy `held -> bounce` and bind the leaf to the bounce. This
restores the eager in != out invariant generically — it covers the
conv_state race that no shader change could fix (there is no
cross-workgroup ordering primitive inside a dispatch), and any future
kernel with the same in-place assumption.

## Evidence

- Pre-fix: every split4 run diverged from a clean baseline at (call 3,
  copy 1) with ~46 leaf-window hash diffs; token flips in a large
  fraction of runs across >40 samples.
- Post-fix (BN arm, split4 + bounce): 12/12 runs token-clean, and all
  4,514 tracked leaf windows pairwise byte-identical across runs —
  replay is now byte-deterministic.
- `MLX_OMARCHY_TAPE_NO_REUSE=1` flipped twice pre-fix (i=13 signature)
  and is 4/4 clean and byte-identical post-fix (BNT arm).
- `MLX_OMARCHY_GDN_DVSPLIT=0`: 8/8 clean, byte-identical (control).
- The fixed wrong-trajectory signatures are consistent with a
  scheduler-dependent perturbation seed landing on near-tie argmax
  attractors: once state diverges slightly, the wrong continuations
  are deterministic given the seed.

## Performance note

The bounce copies add ~40 MB of device copies per chained copy for the
GDN state inputs (conv_state ~36 KB + h0 ~1 MB per node) — small
against the dispatch work they protect.

## Chain ABBA on the fixed build (13-inch M1, G13G)

`run-m1.sh chain` leg structure (a = step.mlxfn logits baseline,
b = step_pick K=1 per-token control, c = step_pick K=8 call_chain),
executed as six individual `step_cpp` invocations under
`/tmp/m1-gpu.lock` on the fixed lib (worktree head including the
bounce commit; box rebooted mid-suite so the last two legs ran in a
second lock session — leg interleave and contents unchanged):

```
a1: BITWISE-MATCH  (64 ids)   b1: BITWISE-MATCH  (64 ids)
c1: BITWISE-MATCH  (64 ids)   c2: BITWISE-MATCH  (64 ids)
b2: BITWISE-MATCH  (64 ids)   a2: BITWISE-MATCH  (64 ids)
c1==c2: true | a1==a2: true | b1==b2: true  ->  CHAIN-ABBA: PASS
```

62/64 rows of each c leg carry `host_ms:0` — replayed copies (the two
remainder are the recipe-priming eager calls); b legs are per-token
controls (K=1 declines by design). The same head's pre-fix run at
`517a0ffaf` DIVERGED c1/c2 at i=13; the fix makes both c legs bitwise
identical to the eager verify ids.

Per-leg raw timings from a second ABBA suite on the same fixed head
`c336ba951` (wheel `0.32.4.dev202612130745+c336ba951`, guard-arbitrated
single GPU session, 64 tokens per leg):

| leg | path                    | tok/s | median wall_ms/tok |
|-----|-------------------------|-------|--------------------|
| a1  | logits step.mlxfn       |  36.8 |             24.396 |
| b1  | step_pick K=1           |  37.7 |             23.220 |
| c1  | step_pick K=8 call_chain|  37.6 |             22.259 |
| c2  | step_pick K=8 call_chain|  34.5 |             23.318 |
| b2  | step_pick K=1           |  34.9 |             24.345 |
| a2  | logits step.mlxfn       |  36.7 |             24.232 |

All six legs BITWISE-MATCH the eager verify ids (64/64). K=8 call_chain
holds parity with the K=1 control and the logits baseline within run
noise — the bounce copies cost no measurable tok/s.

## Carried-input bounce coverage

`tools/step-shootout/chain_smoke.cpp` gained a synthetic
read/modify/write carried-state case: `bounce_state` shifts its carried
state by one slot (`take` + `concat`), so the same node reads and writes
the held state buffer — the dispatch-time R/W alias that triggers the
bounce path. The case runs `call_chain` with K=8 under
`MLX_OMARCHY_REPLAY_DEBUG=1` on captured stderr and asserts the
`[chain_bounce]` probe fires (copy>=1, carried input re-bound to the
bounce buffer), then compares all 8 tokens and the carried state against
sequential eager `call()` replays. `chain_smoke` passes on G13G
(asahi_icd, guard session 20261213T083027Z): bounce emitted, K=8
tokens/state identical to eager.
