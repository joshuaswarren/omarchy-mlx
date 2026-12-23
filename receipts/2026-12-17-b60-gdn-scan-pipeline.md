# Arc Pro B60 (BMG G21) prefill: software-pipelining the GDN single-pass scan (output chain of token t with the state chain of token t+1) — bit-identical, 1.6x to 1.8x slower; not shipped (receipts-only)

Question: the single-pass GDN prefill scan (#2564) costs about 3.1 us per token, two serial dependent-add chains
per token (the state chain `kv = sum state*k`, then after the update the output chain `o = sum new_state*q`).
After token t's state update, the output chain of t and the state chain of t+1 both read only the updated state,
so they are independent. Running both running sums in the same loop (two independent accumulators per lane,
`subgroupShuffleUp` hand-off of both) should shorten the critical path from two chains to about one.

## What was built (`gated_delta_prefill_pipelined.patch.txt`)

A pipelined output-pass loop in `gated_delta_prefill.comp`: the per-token shared staging moves one token ahead
into a 3-slot ring (so staging token t+1 before the iteration barrier cannot overwrite a slot a slower thread
still reads), `dual_chain()` advances the output chain of t and the state chain of t+1 together, and the
previous per-token form stays as the masked-token and non-output-pass path. Arithmetic per chain is the same
ascending-Dk lane-to-lane sum, so every rounded value is unchanged.

## Result (raw Vulkan bench on captured model inputs, hoisted shader pinned to 16-lane subgroups)

Bits: bf16 outputs and final state **identical** to the single-pass scan for the first 1024-token chunk and the
1008-token second chunk (nonzero state).

| inputs | single pass (shipped), us | pipelined, us |
|---|---|---|
| T=1024 | 3194 | 4985 (state kept in a separate array), 5747 (state folded into the decay array) |
| T=1008, nonzero state | 3143 | 4935, 5678 |

Both variants are slower. Folding the state array into the decay array (to cut live registers from 128 to 96
floats per lane) made it slower still, so register pressure is not the explanation by itself. The added
divergent two-accumulator chain and the prefetch of token t+1's operands before the barrier cost more than the
overlap of the two chains returns on this part.

## Conclusion

Interleaving the two chains did not shorten the per-token critical path on this part, and the cause was not
isolated (register pressure, the second shuffle hand-off in the divergent region, and the earlier operand
prefetch are all candidates). No further bit-exact scan lever was found beyond the hoist (#2544) and the single
pass (#2564).

## Files

`gated_delta_prefill_pipelined.patch.txt` (the measured change, against main at the time; not applied).
