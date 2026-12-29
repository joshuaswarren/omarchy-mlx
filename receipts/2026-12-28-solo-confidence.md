# SoloSpec fused proposal tail on M1 Max

Python source 66e2c566bfc7bac5394659c35247bee3996d9471 → cf18181c822571a84fc64f77992d5295aedcca68. Same release binaries for both Python revisions.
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
| fixed | base | 504 | 37 |
| fixed | change | 498 | 33 |
| adaptive | base | 723 | 40 |
| adaptive | change | 723 | 37 |

Matching SHA-256 digests on both revisions, in the order printed below

- `b4951558e8fb3ae95609ab363f14d65b1881a85ce7eecee0b3ee721a105244d3`
- `445cbe0e09d9d95af092c9218c6824b3c2e875025844faa5982b1483de0217c4`

Both policies emitted token 87 exactly 25 times. The complete RESULT lines matched across revisions within each policy, including proposals, accepted lengths and prefix choices.

## Reproduce

Save this as `device_fixture.py` in each checkout and use the same MLX environment for both.

```python
import hashlib
import json
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten


def digest(model):
    h = hashlib.sha256()
    for name, arr in sorted(tree_flatten(model.parameters())):
        h.update(name.encode())
        h.update(np.asarray(arr).tobytes())
    return h.hexdigest()

which = sys.argv[1]
import test_solospec as t

model = t._echo_model()
print("MODEL", digest(model), flush=True)
path = t._adapter_dir(gain=0.0)
print("ADAPTER", hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest(), flush=True)
adapter = t.SoloSpecAdapter.load(path).attach(model)
prefix = mx.array([4, 8, 15], dtype=mx.int32)
mx.synchronize()
print("BEGIN", flush=True)
got = t.decode(model, t._NoStop(), prefix, adapter, width=8, max_new_tokens=25,
               fused=True, prefix_policy=8 if which == "fixed" else None)
result = [got.tokens, [[r.proposal, r.accepted, r.prefix] for r in got.rounds]]
mx.synchronize()
print("END", flush=True)
print("RESULT", json.dumps(result), flush=True)
```

```sh
export PYTHONPATH=".:tests:$PYTHONPATH" HF_HUB_OFFLINE=1
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
export MLX_OMARCHY_DEFER_TOKENS=0 MLX_DISABLE_COMPILE=1
python scripts/mlx_provenance.py
python -m unittest -v test_solospec test_solospec_snapshot
export MLX_OMARCHY_TRACE_DISPATCH=1
python device_fixture.py fixed >fixed.trace 2>&1
python device_fixture.py adaptive >adaptive.trace 2>&1
mlx-omarchy-info
```
