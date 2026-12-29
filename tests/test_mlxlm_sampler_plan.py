# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Compare pinned GenerationBatch dispatch and outputs across a merge and filter."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO / "patches/mlx-lm-0.32/mlx-lm-batch-sampler-plan.patch"


def test_sampler_plan(tmp_path):
    from tests.test_apply_mlxlm_series import _pristine_venv

    mx = pytest.importorskip("mlx.core")
    if not hasattr(mx, "new_thread_local_stream"):
        pytest.skip("requires the mlx-lm 0.32 stream API")
    stock = _pristine_venv(tmp_path / "base", "0.32.0") / "lib/python3.11/site-packages"
    plan = tmp_path / "plan"
    shutil.copytree(stock, plan)
    subprocess.run(["patch", "-d", str(plan), "-p1", "--fuzz=0", "-i", str(PATCH)],
                   check=True, capture_output=True)
    a, b = [], []
    for where, result in ((stock, a), (plan, b)):
        run = subprocess.run([sys.executable, __file__, str(where)], text=True,
                             capture_output=True, timeout=120, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        print(run.stdout, end="")
        result.extend(json.loads(run.stdout.splitlines()[-1]))
    assert a == b  # IDs, logprobs, finish reasons and sampler call shapes.
    assert ["fallback", [2, 8]] in b[-1]  # two equal resolved samplers fused
    assert ["other", [1, 8]] in b[-1]  # mixed rows get individual calls


def _fixture(site):
    sys.path[:0] = [site, str(REPO / "scripts")]
    import mlx.core as mx
    from mlx_lm.generate import GenerationBatch, StopSequences
    from mlx_provenance import native_provenance, provenance_line

    print(provenance_line(native_provenance(upstream_cpu=True)), flush=True)
    calls = []

    def fallback(logprobs):
        calls.append(("fallback", logprobs.shape))
        return mx.argmax(logprobs, axis=-1)

    def other(logprobs):
        calls.append(("other", logprobs.shape))
        return mx.argmin(logprobs, axis=-1)

    def model(tokens, cache):
        return -(tokens[..., None].astype(mx.float32) - mx.arange(8)) ** 2

    def batch(uids, samplers, processors, limits):
        return GenerationBatch(
            model=model, uids=uids, inputs=mx.array(uids), prompt_cache=[],
            tokens=[[] for _ in uids], samplers=samplers, fallback_sampler=fallback,
            logits_processors=processors, stop_sequences=[StopSequences() for _ in uids],
            max_tokens=limits,
        )

    events = []

    def step(g):
        events.append([(r.uid, r.token, r.finish_reason, r.logprobs.tolist()) for r in g.next()])

    g = batch([1, 2], [None, fallback], [[], []], [2, 5])
    step(g)
    arriving = batch([3], [other], [[lambda t, x: x + mx.arange(8)]], [6])
    g.extend(arriving)
    if hasattr(g, "_plan_shared"):
        assert not g._plan_shared and g._plan_processors
    step(g)
    assert g.uids == [2, 3]
    if hasattr(g, "_plan_shared"):
        assert g._plan_samplers == [fallback, other]
    while g.uids:
        step(g)
    if hasattr(g, "_plan_shared"):
        assert g._plan_shared and g._plan_sampler is fallback and not g._plan_processors
    print(json.dumps([events, calls]))


if __name__ == "__main__":
    _fixture(sys.argv[1])
