# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

import pytest

from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


@pytest.mark.parametrize("version", VERSIONS)
def test_batch_cache_export_is_optional(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).parent))
import mlx.core as mx
from mlx_lm.generate import BatchGenerator, GenerationBatch
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov
mx.set_default_device(mx.cpu)


class Model:
    layers = [None]

    def __call__(self, inputs, cache):
        keys = mx.broadcast_to(inputs[:, None, :, None], (*inputs.shape[:1], 1, inputs.shape[1], 8))
        keys = keys.astype(mx.float32)
        cache[0].update_and_fetch(keys, keys)
        return mx.broadcast_to(mx.arange(16, dtype=mx.float32), (*inputs.shape, 16))


def run(**opts):
    batch = BatchGenerator(Model(), completion_batch_size=4, prefill_batch_size=4,
                           prefill_step_size=4, **opts)
    rows = batch.insert_segments(
        [[[i + 1] * n, [2, 1]] for i, n in enumerate((6, 7, 8, 9))],
        max_tokens=[1, 2, 3, 4],
    )
    exports = []
    extract = GenerationBatch.extract_cache

    def record(self, idx):
        exports.append(self.uids[idx])
        return extract(self, idx)

    progress, responses = [], []
    try:
        with patch.object(GenerationBatch, "extract_cache", record):
            for _ in range(20):
                prompts, tokens = batch.next()
                progress.extend((r.uid, r.progress, r.end_of_segment, r.end_of_prompt)
                                for r in prompts)
                responses.extend(tokens)
                if sum(r.finish_reason is not None for r in responses) == len(rows):
                    break
        assert len(responses) == 10
        return progress, responses, exports
    finally:
        batch.close()


progress, retained, exports = run()  # Preserve offline/public default.
without_progress, without, without_exports = run(retain_prompt_caches=False)
assert without_progress == progress
assert [r.uid for r in retained if r.finish_reason] == exports == [0, 1, 2, 3]
assert without_exports == []
assert all(r.prompt_cache and r.all_tokens for r in retained if r.finish_reason)
assert all(r.prompt_cache is None and r.all_tokens is None for r in without)
assert [(r.uid, r.token, r.finish_reason) for r in without] == [
    (r.uid, r.token, r.finish_reason) for r in retained
]
assert all(mx.array_equal(a.logprobs, b.logprobs).item() for a, b in zip(retained, without))
''', site)
