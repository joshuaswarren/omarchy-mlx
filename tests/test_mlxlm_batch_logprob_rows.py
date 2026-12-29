# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched


def test_logprob_rows_follow_uids_after_batch_join_and_filter(tmp_path):
    site = _patched_mlx_lm(tmp_path, "0.32.0").parent
    _run_patched(r'''
import sys

sys.path.insert(0, sys.argv[1])
import mlx.core as mx
from mlx_lm.generate import GenerationBatch, StopSequences
from mlx_lm.sample_utils import greedy_sampler


def model(inputs, cache):
    return -mx.abs(inputs[..., None] - mx.arange(4)).astype(mx.float32)


def batch(uids, tokens, counts):
    n = len(uids)
    return GenerationBatch(model, uids, mx.array(tokens), [], [[] for _ in uids],
                           [None] * n, greedy_sampler, [[] for _ in uids],
                           [StopSequences() for _ in uids], counts)


first = batch([3, 7], [0, 1], [1, 2])
first.extend(batch([11], [3], [2]))
# Omit the middle row's logprobs even though its neighbors want them.
for expected, responses in [([(3, 0, "length"), (7, 1, None), (11, 3, None)],
                              first.next(lambda uid: uid != 7)),
                             ([(7, 1, "length"), (11, 3, "length")], first.next())]:
    assert [(r.uid, r.token, r.finish_reason) for r in responses] == expected
    for r in responses:
        if r.uid == 7 and r.finish_reason is None:
            assert r.logprobs is None
        else:
            row = model(mx.array([[r.token]]), None)[0, 0, :]
            assert r.logprobs.tolist() == (row - mx.logsumexp(row)).tolist()
assert first.next() == []
''', site)
