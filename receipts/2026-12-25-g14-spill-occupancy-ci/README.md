# Metal-xray spill/occupancy CI bundle (2026-12-25, G14)

Tooling receipt, no code change and no speed claim. This directory holds the
committed **Coreglass v1 bundle** (`coreglass-v1-bundle.json`, schema
`coreglass/v1`) that the CI gate executes the omarchy-mlx spill/occupancy
spec suite against, plus the full report for the same invocation
(`xray-report.md`).

## What CI does with it

`.github/workflows/omarchy-syntax.yml`, `gate` job, each run:

1. Regenerates the bundle from the pinned receipts below with coreglass
   pinned to `f7cbf5931807ddc7be8e7136fb0fcaf3c4657b2b` (stdlib-only; the
   captures are parsed offline, no GPU needed).
2. `spill_occupancy_gate.py compare` — the regeneration must be JSON-equal
   to the committed bundle, so a receipt edit or a coreglass bump cannot
   silently move a ceiling or drop a metric.
3. `spill_occupancy_gate.py check` — the spec suite: bundle contract
   (schema, non-empty metrics, finite value/ceiling, unique ids), the
   ceiling rule (**any metric value over its ceiling fails the build**),
   and spill coverage (at least one `spill` metric must be present).
   Occupancy metrics from metal-xray occupancy-cliff receipts are held to
   the same ceiling rule when a capture emits them.

Exit contract: 0 pass, 1 gate failure, 2 usage error. Offline rules tests:
`tests/test_spill_occupancy_gate.py` (they also hold this committed file to
the rules, so it cannot rot past the suite).

## Provenance

Generated 2026-12-25 (jw16, M1 Max) with coreglass at
`f7cbf5931807ddc7be8e7136fb0fcaf3c4657b2b`:

```sh
python3 -m coreglass xray \
  receipts/2026-12-17-b60-prefill-xray/cs_shader_stats.txt \
  receipts/2026-12-21-m1-gdn-scan/shaderdb.log \
  --bundle coreglass-v1-bundle.json > xray-report.md
```

- `cs_shader_stats.txt`: the 23 Intel `CS SIMD32 shader:` lines of the Arc
  Pro B60 prefill capture (Mesa 26.3 `INTEL_DEBUG=cs`, Qwen3-4B-4bit
  N=2048; see that receipt's README).
- `shaderdb.log`: the 3 AGX `CS shader:` lines of the G13G B1
  m1-gdn-scan capture (the metal-xray/shaderdb lane receipt; 201/183/55
  gprs, all `0:0 spills:fills`).

## Bundle metrics (all carry a ceiling; the suite fails the build if any
value exceeds it)

| id | label | value | ceiling | unit | prov |
|---|---|---|---|---|---|
| xray.0.spill.free.shader.share | spill-free shader share | 90.909 | 100 | % | modeled |
| xray.1.spill.free.shader.share | spill-free shader share | 100.0 | 100 | % | modeled |
| xray.2.alu.instruction.share | ALU instruction share | 78.598 | 100 | % | measured |

`coreglass xray --bundle` emits only headroom rows that carry a ceiling;
rows without one (e.g. "largest register count", 201 gprs) stay
report-only in `xray-report.md` and are not gateable from the bundle.

## Refreshing the bundle

After a new capture: re-run the command above with the added receipt, put
the result here, and bump the pinned coreglass SHA in the workflow step in
the same commit if coreglass moved. The compare step then holds the new
bundle to the receipts, and the ceiling rule decides pass/fail.
