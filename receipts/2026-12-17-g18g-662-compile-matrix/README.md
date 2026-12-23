# G18G (Apple M6) #662: every int64 repro compiles on the installed driver; the one single-op i64 refusal left (`abs`, op 11) is closed at source level

Date: 2026-12-17 (UTC). Hardware: Apple M6 Mac mini, internal GPU `Apple M6 (G18G B1)`, kernel `7.3.0-m6-union+`, boot
`64fcdda3`. Driver: `vulkan-aurora 1:26.3.0_devel.20261207.235908.3f330c97708-1` (Mesa 26.3.0-devel, api 1.4.363), the
installed build that carries the `agx_lower_agx3_g18g_half_icmpsel` lowering. `glslc 2026.4`. Host idle during the run
(load 0.57, nothing holding the render node).

**Compile-only.** The probe (`compile-probe.c`, sha256 `cc551c4e...`, from the #662 thread's repro kit) opens the Apple
device, creates a compute pipeline from one SPIR-V file and exits. There is no dispatch and no queue submit, so these are not
GPU turns and did not go through the lab's GPU queue. The refusal under test is inside `vkCreateComputePipelines`. A layout
with fewer SSBO bindings than the shader declares also returns `VK_ERROR_UNKNOWN`, so the probe declares four.

Full output: `matrix.txt`.

## Result

| Set | Shaders | Created | Refused |
|---|---|---|---|
| A. #662 repro kit (`divmod_i64` 4152 B `6075312d`, `abs16`, `sign16`, `eq16`, `elementwise_i64`) | 5 | 5 | 0 |
| A. kit `vop_11` (4532 B `32d27943`) | 1 | 0 | 1 |
| B. `origin/main` `8a4b0540`: combined `elementwise_i64`, `elementwise_u64` | 2 | 2 | 0 |
| B. `origin/main`: 38 single-op `G18_OP_ONLY=0..18` x i64/u64 | 38 | 37 | 1 (`I64_op11`) |
| C. this change: combined i64/u64 and the 38 single-op variants | 40 | 40 | 0 |

The issue's own reproducers (`divmod_i64`, `abs16`, `sign16`, `eq16`, `elementwise_i64`) all create on the installed driver,
which confirms the Dec-7 and Dec-15 verification comments on #662.

## The refusal that remained

`vop_11.spv` in the repro kit is byte-identical to the repo's `-DUSE_I64=1 -DG18_OP_ONLY=11` build (same 4532 B, same
`32d27943`): the i64 `abs` pipeline. It is not an `icmpsel` refusal:

```
AGX3 binary packer refused asr [d32:reg14 s0=32:reg30.cache s1=16:imm#31]
```

`INT_ABS` for i64 is `(a ^ (a >> 63)) - (a >> 63)`, and the packer on this driver does not encode an `asr` whose shift is
the 16-bit immediate 31. The combined pipelines contain the same expression and create, so the fallback (#667) is not engaged
today. The single-op i64 abs pipeline that the fallback would use is the one that cannot be created, so on any driver where
the combined pipeline fails, abs would fail too.

## The change

`int_elementwise.comp`, `USE_I64` only: `INT_ABS(a)` becomes `(a ^ -int64_t(a < 0)) + int64_t(a < 0)`. Source-level
formulations tried on the device against `-DG18_OP_ONLY=11` (this driver): the original refuses; `abs(a)`, `a < 0 ? -a : a`,
the mask form and `max(a, -a)` all create. The mask form was chosen because it is plain wrapping arithmetic, so
`INT64_MIN` still maps to itself, as before.

`abs64_semantics.py` compares the old formula, the new one and the reference over 200,014 int64 values (the edges and
200,000 random): 0 mismatches. Compiled with `glslc -O --target-env=vulkan1.3`, the SPIR-V of the i32, u32, i8, u8, i16, u16
and u64 variants, and of the i64 single-op 7 and u64 single-op 11 builds, is byte-identical before and after; only the
combined i64 and the i64 op 11 pipelines change (24916 to 24964 B and 9600 to 9688 B with the local `glslc`).

## What this does not show

- No dispatch ran. This is pipeline creation only; the new `abs` was not executed on the GPU, and no 0-ULP or token run was
  done. The arithmetic equivalence is the Python check above.
- Only G18G was probed; the change touches only i64 `abs`, which created on G13G before, but G13G was not re-run.
- The kit's other five shaders created before this change as well; `vop_11` is the only kit shader that refused, and it is the shape this change fixes.
