"""Exercise MLX-LM 0.32.0 decode admission without downloading model weights."""

import __future__
import ast
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches/mlx-lm-0.32/mlx-lm-batch-decode-history.patch"


def load_batch(site, mx):
    # Execute the pinned classes without importing the model/Hub stack.
    globals_ = {"__name__": __name__, "mx": mx, "dataclass": dataclass}
    for name, symbols in (
        ("models/cache.py", {"TokenBuffer"}),
        ("generate.py", {"_extend_cache", "StopSequences", "GenerationBatch"}),
    ):
        path = site / "mlx_lm" / name
        nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) in symbols]
        assert {n.name for n in nodes} == symbols
        exec(compile(ast.Module(nodes, []), str(path), "exec", __future__.annotations.compiler_flag), globals_)
    return globals_


@pytest.fixture(scope="module")
def batch_source(tmp_path_factory):
    mx = pytest.importorskip("mlx.core")
    root = tmp_path_factory.mktemp("mlxlm-decode-history")
    wheel = os.environ.get("MLX_LM_032_WHEEL")
    if wheel is None:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-deps",
             "-d", str(root), "mlx-lm==0.32.0"],
            capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            pytest.skip(f"pinned MLX-LM wheel unavailable: {result.stderr.strip()[-160:]}")
        wheel, = root.glob("mlx_lm-0.32.0-*.whl")
    site = root / "site"
    with ZipFile(wheel) as archive:
        archive.extractall(site)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(PATCH)], cwd=site, check=True
    )
    return mx, load_batch(site, mx)


def make_batch(mx, source, uids, histories, processors):
    def model(inputs, cache):
        return mx.broadcast_to(mx.array([0., 1., 2.]), (*inputs.shape, 3))

    return source["GenerationBatch"](
        model, uids, mx.array([1] * len(uids)), [], histories, [None] * len(uids),
        lambda logits: mx.argmax(logits, axis=-1), processors,
        [source["StopSequences"]()] * len(uids), [2] * len(uids),
    )


def test_batch_only_materializes_histories_used_by_processors(batch_source, monkeypatch):
    mx, source = batch_source
    real_buffer = source["TokenBuffer"]
    allocations = []
    contexts = []

    def track(tokens):
        allocations.append(len(tokens))
        return real_buffer(tokens)

    def ban_last_token(history, logits):
        contexts.append(history.tolist())
        return logits - 10 * (mx.arange(3) == history[-1])

    monkeypatch.setitem(source, "TokenBuffer", track)
    with mx.stream(mx.cpu):
        greedy = make_batch(mx, source, [10], [[42] * 32767], [[]])
        processed = make_batch(mx, source, [20], [[7, 8]], [[ban_last_token]])
        greedy.extend(processed)
        first = greedy.next()
        greedy.filter([1])
        last = greedy.next()

    assert [(r.uid, r.token, r.finish_reason) for r in first] == [(10, 2, None), (20, 2, None)]
    assert [(r.uid, r.token, r.finish_reason) for r in last] == [(20, 1, "length")]
    assert last[0].all_tokens == [7, 8, 1, 2, 1]
    assert contexts == [[7, 8, 1], [7, 8, 1, 2], [7, 8, 1, 2, 1]]
    assert allocations == [2]
