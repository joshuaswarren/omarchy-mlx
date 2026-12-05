# Apple M1 Max (G13C): admit the ragged-K causal-flash tail twins at any k_len

## Summary

`sdpa_causal_flash_tail_default()` previously bounded the ragged-K tail
twins of the prefill causal flash SDPA to `k_len <= 1024` on G13C and
G14C, from the BEY-06 ABBA (-2.8% ctx 2048 on G14C, -3.0% on G13C).
Re-measured on the current kernel set: on G13C the tail twin wins at
every ragged k_len past 1024 and its lead grows with K. G13C now takes
the twins at any k_len like G16S; G14C keeps the <= 1024 bound until
re-measured there. `MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=0/1` unchanged.

The composed fallback at pf2048 materializes a 32-head q_len x k_len
f32 score matrix through `MatmulF32CoopmatQkBF16` + `SoftmaxF32` +
`MatmulF32CoopmatPvBF16` (~125M elements); the fused kernel never
writes scores to memory.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), Vulkan api 1.4.363, Mesa/Borealis
  `26.3.0-devel (git-a47a8a6766)` via system ICD
  `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab M1 Max (placeholder)
- Python 3.14.10, mlx_lm 0.31.3, wheel
  `mlx_omarchy-0.32.4.dev202612051306+cafdb490f` (installed via `pip
  install --force-reinstall --no-deps`; `import mlx.core` prints the
  stamp — the gate flip is host-side only, so
  `MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=1` on this wheel dispatches the
  identical kernel the new default picks)
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, HF snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`; quantization
  `{"group_size": 64, "bits": 4}`; `config.json` sha256
  `574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849`,
  `model.safetensors.index.json` sha256
  `388d811b8b7c2608dd04cce1bcb04a8bf715d19b42790894e6d3427ff429a777`

## Interleaved ABBA x3, pf2048 (ragged k_len ~1974, greedy 12-token sha identical every arm)

| arm | prefill tok/s | decode tok/s |
|---|---:|---:|
| composed (unset) | 638.60 / 636.65 / 636.97 (avg 637.4) | ~89 |
| `TAIL=1` | 686.41 / 683.52 / 686.64 (avg 685.5) | ~83-89 |

**+7.5% prefill**, sha `df2507606165abbc` in all 6 arms.

## Length scan (single runs, same model/bench)

| ragged k_len ~ | composed | tail | delta |
|---|---:|---:|---:|
| 1039 | 684.6 (ABBA x3) | 684.7 | wash |
| 1974 | 637.4 | 685.5 | **+7.5%** |
| 4040 | 518.1 | 598.4 | **+15.5%** |

The ~1039 ABBA's r3 tail arm (403.7) is a thermal outlier — its decode
tok/s collapsed identically (59 vs ~95), a machine-level event, not the
kernel. Steel twin at ~4040: +12.1% (581.1) — tail stays the pick.

## Routing

`MLX_OMARCHY_TRACE_DISPATCH=1`: stock dispatches kernel=33 (SoftmaxF32)
x35 + kernel=477 (MatmulF32CoopmatQkBF16) x35 + kernel=478
(MatmulF32CoopmatPvBF16) x35; `TAIL=1` replaces all three with
kernel=840 (`SdpaCausalFlashCoopmatBF16Qchunk8Tail`) x35 plus the
kernel=1107 CopyGeneralU128 transpose x35.

## Commands

Exact bench invocation (per arm, run under the GPU lock):

```bash
exec 9>/tmp/m1-gpu.lock && flock 9
# arm {on,off} -> MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL={1,unset}
PF_TOK=2048 GEN_TOK=12 MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=1 python3 bench.py
# bench.py: mlx_lm.load("mlx-community/Qwen3-4B-Instruct-2507-4bit"),
#   then mlx_lm.stream_generate(prompt, max_tokens=12, greedy);
#   prints ARM_RESULT pf_tps gen_tps sha.
# Prompt construction (exact, from bench.py):
#   base = "The history of the apple orchard spans centuries of
#     careful cultivation, grafting, and selection of cultivars
#     suited to the local climate. "
#   ids = tk.encode(base); while len(ids) < PF_TOK: ids += ids
#   prompt = tk.decode(ids[:PF_TOK])
```

ABBA loop: 3 reps of `tail=0 tail=1` (interleaved) at PF_TOK=2048; each
arm a fresh process (fresh model load, fresh Vulkan device
open/close). Length scan: single arms at PF_TOK=1040 / 2048 / 4050
(k_len = PF_TOK-1 chunked by mlx_lm, all ragged).

Routing trace: `MLX_OMARCHY_TRACE_DISPATCH=1 ... 2>trace.err` emits
`[rtmod] DISPATCH kernel=<enum> count=N gx=G` per dispatch.

### Thermal procedure

- Arms interleaved on the same wall clock (0 1 0 1 ...), so slow
  thermal drift averages into both arms equally; deltas are
  arm-vs-arm, not cold-vs-hot.
- `/tmp/m1-gpu.lock` held for the whole run — no other GPU job on the
  host for the duration.
- Host idle-thermal baseline: SoC thermal zones 57-66 °C
  (`thermal_zone*/temp`, no GPU zone on this driver — CPU zones are
  the ambient proxy; they rise equally under both arms).
- Each arm is a separate ~90 s process (model load + 12-token
  generate); the per-arm cycle keeps sustained die temperature out of
  the throttle band. The one observed throttle event (pf1040 r3 tail
  arm, decode tps collapsed to 59) is marked as an outlier above.

### Device reopen result

Every arm is a separate process — 6 device open/close cycles for the
ABBA plus the scan arms, all completing with zero Vulkan errors; the
packaged Honeykrisp ICD reported no supported device and fell back to
the system `asahi_icd.aarch64.json` (line 1 of every arm's stderr).

## Verification

- `omarchy_sdpa_prefill_select_tests` updated: G13C asserted admitted
  at k_len 2047 and 4095; G14C pins unchanged (still bounded at 1024);
  env pins and G16S pins unchanged. x86 run: exit 0.
- Bit-identity: greedy 12-token sha `df2507606165abbc` identical
  across all composed/tail arms — the tail twin's epilogue contract
  (zero-padded final block, same add order) is already pinned by
  `test_sdpa_prefill_flash.cpp`.
