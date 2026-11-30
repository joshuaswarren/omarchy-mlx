# torch-mlx-vulkan lowering coverage

Tracker for the PAR-41/PT-F op census: the 200 most-used aten ops
(receipts-ranked `ops-top200` list) run through `make_executor` with
torch OpInfo + hand samples on the omarchy wheel.

Latest run: head `96733c0a5d`, aarch64 lab host, `torch-mlx` venv
(torch 2.15 + mlx-omarchy wheel), 2026-11-30.

| Verdict | Count | Previous (2026-11-27 @d08a7e37f) |
|---|---|---|
| lowered | 159 | 95 |
| fallback | 29 | 97 |
| wrong | 6 | 2 |
| no-samples | 6 | 6 |

Verdicts: `lowered` = ran on mx and matched the CPU aten reference;
`fallback` = executed through torch on CPU (`stats["cpu"]`);
`wrong` = ran on mx but mismatched the reference; `no-samples` = no
working OpInfo or hand sample.

## Gap table

Each non-lowered op named once.

### Wrong result on mx — spec exists, numerics off (6)

Real bugs; highest priority.

| Op | Note |
|---|---|
| `aten.corrcoef.default` | lowers but mismatches reference |
| `aten.frexp.default` | lowers but mismatches reference |
| `aten.ldexp.default` | lowers but mismatches reference |
| `aten.matrix_exp.default` | lowers but mismatches reference |
| `aten.native_batch_norm.default` | lowers but mismatches reference |
| `aten._native_batch_norm_legit.default` | lowers but mismatches reference |

### Fallback — no lowering registered (11)

| Op | Note |
|---|---|
| `aten._batch_norm_with_update.default` | batch-norm path variant |
| `aten._softmax_backward_data.default` | softmax bwd overload (`_log_softmax_backward_data` lowers) |
| `aten.as_strided_copy.default` | sibling `as_strided` lowers |
| `aten.avg_pool1d.default` | pool family (2d covered) |
| `aten.broadcast_to.default` | broadcast family |
| `aten.combinations.default` | itertools-style combinatorics |
| `aten.complex.default` | complex construction from (re, im) |
| `aten.cross.default` | 3-D cross product (`linalg_cross` family) |
| `aten.equal.default` | whole-tensor equality → bool |
| `aten.geqrf.default` | QR family (`linalg_qr` unlowered too) |
| `aten.sum_to_size.default` | reduction-to-shape helper |

### Fallback — spec exists, sampled overload missed (8)

| Op | Note |
|---|---|
| `aten.bitwise_left_shift.Scalar_Tensor` | scalar-lhs overload unbound |
| `aten.bitwise_right_shift.Scalar_Tensor` | scalar-lhs overload unbound |
| `aten.bitwise_and.Scalar` | rhs-scalar overload unbound (.Tensor lowers) |
| `aten.bitwise_or.Scalar` | rhs-scalar overload unbound |
| `aten.bitwise_xor.Scalar` | rhs-scalar overload unbound |
| `aten.chunk.default` | `_chunk` spec exists; `.default` overload misses |
| `aten.unsafe_chunk.default` | same family |
| `aten.stft.default` | `_stft` spec exists; OpInfo sample fell back |

### Deliberate defer — CPU path is the contract (8)

Not gaps; named so they are not re-claimed.

| Op | Reason |
|---|---|
| `aten.item.default` | host scalar extraction, by design |
| `aten.uniform.default` | sampling family: mx.random cannot reproduce torch's generator-state contract (PT-U12, #907) |
| `aten.normal.Tensor_Tensor` | sampling family, same defer |
| `aten.cauchy.default` | sampling family, same defer |
| `aten.exponential.default` | sampling family, same defer |
| `aten.geometric.default` | sampling family, same defer |
| `aten.log_normal.default` | sampling family, same defer |
| `aten.as_strided.default` | spec lowers non-overlapping strides and defers overlapping ones by contract |

### Scalar-scalar overload artifacts (2)

`.default` on `(Scalar, Scalar)` never reaches a tensor path; the
`.Scalar`/`.Tensor` forms lower. Same class as the `eq/ne/ge` defaults
the Nov-27 census flagged.

| Op | Note |
|---|---|
| `aten.copysign.default` | `aten.copysign.Scalar` lowers |
| `aten.fmod.default` | `.Tensor` lowers |

### No working sample (6)

Census blind spots; spec status noted, verdict unknown.

| Op | Spec? | Note |
|---|---|---|
| `aten.broadcast_shapes.default` | no | host-shape helper, likely glue |
| `aten.gradient.array` | no | no sample built |
| `aten.imag.default` | yes | no sample built |
| `aten.isin.Scalar_Tensor` | yes | no sample built |
| `aten.istft.default` | yes | no sample built |
| `aten.view_as_real.default` | yes | no sample built |

## Regenerating

The census kit is the PAR-41 lineage `opinfo_census.py` (w7R rerun
kit): one single-node fx graph per target op through
`mlx_vulkan.make_executor`, OpInfo fp32 samples plus hand samples for
non-OpInfo ops, per-op verdict rows to `coverage.tsv`.

```
python opinfo_census.py <dir-with-mlx_vulkan.py> ops-top200.txt <out-dir>
```

Requires torch + the mlx-omarchy wheel (aarch64 lab host) plus
`expecttest` for OpInfo. `ops-top200.txt` is the receipts-ranked
target list from the PAR-41 kit.
