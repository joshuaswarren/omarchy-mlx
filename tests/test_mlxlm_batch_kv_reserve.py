# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""The batched prefill route must reserve KV like the single-stream route.

generate_step sets KVCache.reserve so the first prefill chunk allocates the
whole prompt at once (mlx-lm-kv-presize.patch). PromptProcessingBatch.prompt,
the route BatchGenerator uses at decode_concurrency > 1, did the same
step-block growth with the reserve never set, so a long prompt joining a
batch (32768-token prompt at concurrency 4) paid an old-plus-new transient on
every growth step, could fail the allocation, and the server reported the
whole batch as generation_failed. Pin the contract: the patched batched
prompt() sets reserve = offset + prompt length + bounded decode reserve on
every KVCache, and never on quantized caches.

Needs network for `pip download --no-deps` of the pinned wheels; skips when
pip or the network cannot provide them. No GPU: the assertion is AST only.
"""

import ast
import pathlib
import subprocess

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv, VERSIONS

REPO = pathlib.Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("version", VERSIONS)
def test_batched_prompt_sets_kv_reserve(version, tmp_path):
    root = _pristine_venv(tmp_path, version)
    r = _apply(root)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    source = root / "lib" / "python3.11" / "site-packages" / "mlx_lm" / "generate.py"
    tree = ast.parse(source.read_text())

    cls = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "PromptProcessingBatch"
    )
    prompt = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "prompt"
    )
    text = ast.unparse(prompt)
    assert "decode_reserve = _OMARCHY_KV_DECODE_RESERVE" in text
    assert "isinstance(c, KVCache)" in text
    assert "c.reserve = c.offset + max_length + decode_reserve" in text
    # The reserve is set before the chunked processing loop, not after it.
    assert text.index("c.reserve = c.offset") < text.index("while tokens.shape[1] > 0")
