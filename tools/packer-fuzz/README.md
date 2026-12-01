# packer-fuzz — AGX3 binary-packer fuzz loop

R75: generate random small compute shaders and feed them through
`vkCreateComputePipelines`, so packer rejects like #662 (AGX3 `icmpsel` on
16-bit register halves, G18G-only) get caught before shaders ship.

## Parts

- `gen_fuzz_shader.py SEED` — deterministic random GLSL generator. Grammar is
  weighted toward the #662 trigger class: i64/u64 compare-and-select
  (`cond ? a : b` — the backend's select lowering produces the refused
  `icmpsel`), sign-fixup `if` blocks shared across helpers, div/mod sign
  correction, and pack/unpack idioms. The interface is fixed at two SSBOs
  (binding 0 readonly `uint ina.v[]`, binding 1 writeonly `uint o[]`) so the
  probe descriptor layout never varies.
- `packfuzz.cpp` — the probe. Same shape as the #662 `compilecheck`/`cc4`
  harness: contiguous SSBO bindings, no features, `vkCreateComputePipelines`
  once; exit 0 created, 1 refused, 2 setup failure.
- `packfuzz.py` — the driver. Compiles each generated shader with
  `glslc --target-env=vulkan1.3` (the repo build flag), probes it, and logs
  `{seed, result, spv_sha256, spv_bytes}` to `out/run.jsonl`. Refuses keep
  their `.comp`+`.spv` in `out/refused/` for replay; ok blobs are deleted
  unless `--keep-all`.

## Run (on a G18G host — m6 today)

```
g++ -O2 -o packfuzz packfuzz.cpp -lvulkan
python3 packfuzz.py --start 0 --count 500
```

Exit 0 = ran clean, 1 = refuses found, 2 = harness/sentinel failure. A refuse
is a `vkCreateComputePipelines != VK_SUCCESS` — the G18G packer reject. The
sentinel (empty shader must create a pipeline) runs first so a dead device
can't masquerade as a fuzz result.

Generator failures (`genfail` in the log) mean the generator emitted GLSL
glslc rejected — a fuzzer bug, not a packer result.

## Limits

- Refuse != proof the packer rejected the blob: the driver can also refuse
  for unsupported SPIR-V features. Replay any hit with `packfuzz s<seed>.spv 2`
  and check the driver's debug output (`HK_DEBUG=ir,shader` family) before
  filing.
- Only the pipeline-creation surface is exercised — a compiled-but-wrong
  shader (#655 class) is out of scope.
