# DSpark confidence cutoff on M1 Max

Python source 66e2c566bfc7bac5394659c35247bee3996d9471 → 85b69e375a782fa3e50796bb7047ae3dce748654. Same release binaries for both Python revisions.
Apple M1 Max G13C C0, Linux 7.3.0-11-1-ARCH, GPU firmware and ABI 13.5.0,
Borealis Mesa 26.3.0-devel 2ca4e495d9. MLX-LM 0.31.3 patched,
mlx-omarchy 0.32.4.dev202612181808+53062f88. The wheel RECORD matched both
loaded binaries in each process. The device reopened after each run and
the kernel's refused allocation count stayed at zero.

- libmlx.so SHA-256 `fc125c54cbb46254b3ed32e90850f91b7dfb68258cabcaa59516013c9deb7364`
- mlx.core SHA-256 `bb56eabc4725e0fe7be9538460734491b1363d738a55215e5009672bf10502ce`

## Vulkan trace

One invocation per case and revision. These are command counts with tracing on.
No timing or throughput comparison. The fixtures use unquantized seeded weights.
The table counts dispatches and queue submissions between BEGIN and END.

| Case | Revision | Dispatches | Submissions |
| --- | --- | ---: | ---: |
| dspark | base | 294 | 6 |
| dspark | change | 285 | 3 |

Matching SHA-256 digests on both revisions, in the order printed below

- `e172f055ab7ab343b1e169a135bfec11325aa9998ac20091b30b34618424e60a`
- `dec70141ddad238d1db976da99cc7bcf4ba6c532f58e9c8b1cd44b709b9a3a24`

Both revisions returned `[[14, 17, 17, 17, 17, 17, 17], [], []]` for the three thresholds.

## Reproduce

Save this as `device_fixture.py` in each checkout and use the same MLX environment for both.

```python
import hashlib
import json

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten


def digest(model):
    h = hashlib.sha256()
    for name, arr in sorted(tree_flatten(model.parameters())):
        h.update(name.encode())
        h.update(np.asarray(arr).tobytes())
    return h.hexdigest()

import test_hybrid_dspark as t

mx.random.seed(5)
model = t._qwen35(16)
drafter = t._drafter(model)
cache = drafter.make_cache()
drafter.observe(mx.random.normal((11, 3 * t.HIDDEN)), cache)
print("MODEL", digest(model), digest(drafter), flush=True)
mx.eval([c.state for c in cache])
mx.synchronize()
print("BEGIN", flush=True)
result = [drafter.draft(12, cache, confidence=cut) for cut in (0.01, 0.5, 0.99)]
mx.synchronize()
print("END", flush=True)
print("RESULT", json.dumps(result), flush=True)
```

```sh
export PYTHONPATH=".:tests:$PYTHONPATH" HF_HUB_OFFLINE=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_DISABLE_COMPILE=1
python scripts/mlx_provenance.py
python -m unittest -v test_ane_prefill test_hybrid_dspark
export MLX_OMARCHY_TRACE_DISPATCH=1
python device_fixture.py >dspark.trace 2>&1
mlx-omarchy-info
```
