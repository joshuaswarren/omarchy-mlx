# Q-19 FUNC_TABLE census gap table (internal receipt)

Static complement to the sample census: `coverage_census.py` diffs
every `torch.ops.aten` base name against the `_FUNC_SPECS`/ATEN_TABLE
keys — no samples needed, so it sees ops the top-200 list misses.

Latest run: head `0993a18737`, 2026-12-02 — 131 aten base names
absent from the table, 44 in-scope after the noise filter. Each
missing op named once.

## Missing in-place variants — base op lowers, `*_` does not (10)

| Op | Canonical form in table |
|---|---|
| `aten.fmod_` | `fmod` |
| `aten.lerp_` | `lerp` |
| `aten.cumprod_` | `cumprod` |
| `aten.as_strided_` | `as_strided` |
| `aten.scatter_reduce_` | `scatter_reduce` |
| `aten.masked_scatter_` | `masked_scatter` |
| `aten.float_power_` | `float_power` |
| `aten.add_` | `add` (call_method routed via `_mutfns`; call_function `aten.add_.Tensor` misses) |
| `aten.subtract_` | `sub_`/`subtract` (aten alias name) |
| `aten.divide_` | `div_` (aten alias name) |
| `aten.multiply_` | `mul_` (aten alias name) |

## Missing non-in-place ops (6)

| Op | Note |
|---|---|
| `aten.cholesky` | legacy name; `linalg_cholesky` lowers |
| `aten.complex` | complex construction from (re, im); complex64 also outside `_MX_DT` |
| `aten.special_airy_ai` | special-function family |
| `aten.is_non_overlapping_and_dense` | layout introspection |
| `aten.normal_functional` | alias name for `normal` |
| `aten.binomial` | sampling op — see defer class below |

## Deliberate defer — named so they are not re-claimed

Sampling family (mx.random cannot reproduce torch's generator-state
contract; producers are CPU-routed by design): `aten.rand`,
`aten.randn`, `aten.randint`, `aten.randperm`, `aten.rand_like`,
`aten.randn_like`, `aten.randint_like`, `aten.normal`, `aten.uniform`,
`aten.bernoulli`, `aten.poisson`, `aten.cauchy`, `aten.exponential`,
`aten.geometric`, `aten.log_normal`, and their in-place forms
`aten.bernoulli_`, `aten.uniform_`, `aten.normal_`, `aten.cauchy_`,
`aten.exponential_`, `aten.geometric_`, `aten.log_normal_`, plus
`aten.rrelu_with_noise_` (noised activation, same family).

RNN family (large surface, likely defer): `aten.lstm`, `aten.gru`,
`aten.rnn_tanh`, `aten.rnn_relu`.

## Regenerating

```
python coverage_census.py   # from tools/torch-mlx-vulkan/; needs torch + importable mlx_vulkan
```
