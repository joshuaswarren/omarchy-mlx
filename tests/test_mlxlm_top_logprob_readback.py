# Copyright © 2026 Joshua Warren / omarchy-mlx contributors.
# SPDX-License-Identifier: MIT
"""The installed server gathers selected scores before the host join."""

import ast
from types import SimpleNamespace as NS

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv


@pytest.fixture(scope="module")
def score_helper(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("top-logprobs"), "0.32.0")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
    src = root / "lib/python3.11/site-packages/mlx_lm/server.py"
    tree = ast.parse(src.read_text())
    helper = next(n for n in tree.body if getattr(n, "name", None) == "_format_top_logprobs")
    tree.body = ast.parse("from __future__ import annotations").body + [helper]
    return compile(tree, str(src), "exec")


@pytest.mark.parametrize("selected", [[], [3], [3, 1, 2], [2, 3, 1, 0]])
def test_top_scores_join_once(score_helper, selected):
    top_n = len(selected)
    events = []

    class Array:
        def __init__(self, data):
            self.data = data
            self.ready = False

        def __neg__(self):
            return Array([-x for x in self.data])

        def __getitem__(self, index):
            if isinstance(index, slice):
                return Array(self.data[index])
            if isinstance(index, list):
                events.append("host indices")
            else:
                index = index.data
            return Array([self.data[i] for i in index])

        def tolist(self):
            if not self.ready:
                events.append("implicit join")
            return self.data

    def evaluate(*arrays):
        events.append("joint eval")
        for array in arrays:
            array.ready = True

    scores = [-6.0, -0.1, -3.0, -0.1]

    def partition(array, kth):
        assert array.data == [-score for score in scores]
        assert kth == top_n - 1
        # argpartition does not sort the prefix or break ties by token id.
        return Array(selected + [i for i in range(len(scores)) if i not in selected])

    ns = {"mx": NS(eval=evaluate, argpartition=partition)}
    exec(score_helper, ns)  # noqa: S102 - extracted from the installed test fixture.
    tokenizer = NS(convert_ids_to_tokens=lambda ids: [f"token-{i}" for i in ids])
    assert ns["_format_top_logprobs"](Array(scores), top_n, tokenizer) == tuple(
        {"id": i, "token": f"token-{i}", "logprob": scores[i]}
        for i in selected
    )
    assert events == (["joint eval"] if top_n else [])
