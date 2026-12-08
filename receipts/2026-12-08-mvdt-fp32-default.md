# torch-mlx-vulkan: fp32 activation default on all non-Apple vendors

CloudRift Wave-1 (RTX 5090, fp64 parity oracle) flagged `gemv_qmm` on the
`mlx_vulkan` torch.compile backend as **INCORRECT**: 4.2 ms (fastest leg)
but `max_abs_err = 1.42` — see
`~/scratch/cloudrift-grant/results-wave1-rtx5090/RECEIPT.md` on the bench
host. Root-caused and fixed here.

## Root cause

Not a Vulkan kernel defect. `tools/torch-mlx-vulkan/mlx_vulkan.py`
`_default_dt()` picked the activation dtype for every lowered op: fp32 on
Intel (added after the PT-D5 bisect showed bf16 casts flip greedy ids),
**bf16 on every other vendor**. On RTX 5090 the harness's fp32
`(w_q.float() * scale) @ x` (int8 dequant matvec, 4096x4096) was silently
downcast to bf16 at the matmul lowering — err 1.42 is bf16 input rounding,
not accumulation drift.

## Reproduction on B60 (Intel ANV)

Same probe shape, fp64 numpy oracle, wheel `+diag.06a23b8`,
`torch 2.15.0+cpu`, backend `mlx_vulkan`:

| path | max_abs_err |
|---|---|
| direct `mx.matmul` fp32 | 0.00053 |
| bf16 lowering simulation (`wb16 @ xb16`) | 1.067 |
| `torch.compile` + `MV_DT=bf16` (the RTX default arm) | **1.323** |
| `torch.compile` + `MV_DT=fp32` | 0.0005 |
| `torch.compile`, `MV_DT` unset, pre-fix shim | 0.0005 (Intel guard) |
| `torch.compile`, `MV_DT` unset, **patched shim** | **0.0005** |

The forced-bf16 leg reproduces the Wave-1 error class through the exact
compiled path; fp32 collapses it to the 5e-4 noise floor.

## Fix

`_default_dt()` now returns bf16 **only** where it was measured faster
(Apple/Honeykrisp: driver name contains `honeykrisp`/`borealis` or vendor
`0x106b` — the documented ~2x Qwen3-0.6B decode win); **fp32 on every
other vendor**, including Intel (unchanged behavior), NVIDIA, and unknown
drivers. `MV_DT=bf16|fp32` still forces either arm. Applied identically to
`tools/torch-mlx-vulkan/mlx_vulkan.py` and its packaged twin
`overlay/python/mlx/omarchy_torch.py`.

Contract test: `tools/torch-mlx-vulkan/test_default_dtype.py` — fp32
default on Intel/NVIDIA/unknown, bf16 default on Honeykrisp/Borealis,
`MV_DT` override precedence. 5/5 pass on the bench host.

## Commands

Exact command as run on the bench host (add `MV_DT=bf16` or
`MV_DT=fp32` to the env line for the forced arms):

```bash
flock /tmp/b60-gpu.lock env \
  VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  MLX_OMARCHY_FOREIGN_ICD=intel_icd.json MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  PYTHONPATH=$PWD/tools/torch-mlx-vulkan \
  ~/.venvs/w80-b60/bin/python - <<'PY'
import os, torch, numpy as np
import mlx_vulkan
rng = np.random.default_rng(0)
w_q = rng.integers(-127, 127, (4096, 4096)).astype(np.int8)
scale = np.abs(rng.standard_normal((4096, 1))) * 0.01 + 0.001
x = rng.standard_normal(4096)
ref = (w_q.astype(np.float64) * scale) @ x
wt = torch.tensor(w_q.astype(np.float32))
sc = torch.tensor(scale.astype(np.float32))
xt = torch.tensor(x.astype(np.float32))
fn = torch.compile(lambda: (wt * sc) @ xt, backend="mlx_vulkan")
out = fn()
err = float(np.abs(np.asarray(out.double()) - ref).max())
print("MV_DT=%s  max_abs_err=%.4f" % (os.environ.get("MV_DT", "<unset>"), err))
PY
```

## Provenance

Same venv/wheel as `receipts/2026-12-08-b60-sdpa-online.md`
(`mlx-omarchy 0.32.4.dev202612080200+diag.06a23b8`,
`scripts/mlx_provenance.py` verified match, libmlx.so
`28806a1c...`). `torch 2.15.0+cpu` added to that venv for the
torch.compile legs. Intel Arc Pro B60 (BMG G21), ANV via the pinned ICD.
