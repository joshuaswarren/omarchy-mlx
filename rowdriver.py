import hashlib
from importlib.util import spec_from_file_location, module_from_spec
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns, thread_time_ns

sys.path.insert(0, sys.argv[1])
import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import greedy_sampler

if os.environ.get('PK03_GPU') == '1':
    mx.set_default_device(mx.gpu)
print(mx.device_info(), flush=True)

def load(name, source):
    full_name = 'mlx_lm.' + name
    spec = spec_from_file_location(full_name, source)
    mod = module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod

sources = [Path(s) / 'mlx_lm/generate.py' for s in sys.argv[1:3]]
hashes = [hashlib.sha256(s.read_bytes()).hexdigest() for s in sources]
assert hashes[0] != hashes[1]
print('sources', hashes, flush=True)
mods = [load(arm, p) for arm, p in zip(('stock', 'rows'), sources)]

for width in (1, 4):
    import struct
    def run(arm, n, v):
        mod = mods[arm]
        values = mx.arange(v)
        def model(inputs, cache):
            return -mx.abs(((inputs + 1) % v)[..., None] - values).astype(mx.float32)
        batch = mod.GenerationBatch(model, list(range(width)), mx.zeros(width, mx.uint32), [],
                                    [[0]*4095 for _ in range(width)], [None]*width,
                                    greedy_sampler, [[] for _ in range(width)],
                                    [mod.StopSequences() for _ in range(width)], [n]*width)
        nextstep = batch.next if arm == 0 else lambda: batch.next(lambda _: False)
        digest = hashlib.sha256()
        begin_wall = perf_counter_ns()
        begin_cpu = thread_time_ns()
        for _ in range(n):
            responses = nextstep()
            digest.update(struct.pack('I'*width, *(r.token for r in responses)))
        return ((thread_time_ns()-begin_cpu)/n/1000,
                (perf_counter_ns()-begin_wall)/n/1000, digest.hexdigest())
    for v in (128, 32768):
        digests = set()
        for arm in (0, 1):
            run(arm, 24, v)
        for arm in (0,1,1,0):
            rows = [run(arm, 256, v) for _ in range(3)]
            digests.update(r[2] for r in rows)
            print(json.dumps({'arm':arm,'batch':width,'vocab':v,
                              'median_cpu_us':statistics.median(r[0] for r in rows),
                              'median_wall_us':statistics.median(r[1] for r in rows),
                              'runs':rows}), flush=True)
        assert len(digests) == 1, digests
