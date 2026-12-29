# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

import pytest

from omarchy_mlx.stream_frames import text_delta_encoder
from tests.test_apply_mlxlm_series import VERSIONS, _patched_mlx_lm, _run_patched


def test_unknown_envelope_falls_back():
    assert text_delta_encoder(lambda text, reason: {"unexpected": text}) is None


@pytest.mark.parametrize("version", VERSIONS)
def test_stock_stream_frames_are_byte_identical(tmp_path, version):
    site = _patched_mlx_lm(tmp_path, version)
    _run_patched(r'''
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).parent))
from mlx_lm import server
from mlx_provenance import native_provenance, provenance_line

prov = native_provenance(upstream_cpu=True)
print(provenance_line(prov), flush=True)
assert prov["verified"] == "match", prov


def stream(kind, use_fast_path):
    handler = object.__new__(server.APIHandler)
    handler.requested_model = 'model-\0-☃'
    handler.requested_draft_model = None
    handler.adapter = handler.logit_bias = handler.seed = handler.chat_template_kwargs = None
    handler.request_id = 'id-"\\\n'
    handler.system_fingerprint = 'fixture'
    handler.created = 5
    handler.object_type = kind
    handler.stream = True
    handler.stream_options = {"include_usage": True}
    handler.top_p = 1.0
    handler.top_logprobs = -1
    handler.logprobs = False
    handler.headers = {}
    for name in ('temperature top_k min_p xtc_probability xtc_threshold '
                 'repetition_penalty repetition_context_size presence_penalty '
                 'presence_context_size frequency_penalty frequency_context_size '
                 'max_tokens num_draft_tokens').split():
        setattr(handler, name, 0)
    handler.wfile = io.BytesIO()
    handler._set_stream_headers = lambda code: None
    handler.end_headers = lambda: None
    used = []
    stopped = []
    ctx = SimpleNamespace(initial_state="normal", prompt=[1, 2], prompt_cache_count=0,
                          stop=lambda: stopped.append(True), tool_parser=lambda text, tools: {
                              "id": "fixture", "name": "lookup", "arguments": {"q": text},
                          })
    if hasattr(server, "TextStateMachine"):
        ctx.text_sm = server.TextStateMachine({
            "normal": [("<think>", "reasoning"), ("<tool>", "tool")],
            "reasoning": [("</think>", "normal")],
            "tool": [("</tool>", "normal")],
        })
        rows = [("normal", 'quote " slash \\ \x00 \n 雪 😀'),
                ("reasoning", "<think>thought"), ("normal", "</think>[ok]"),
                ("tool", "<tool>query"), ("normal", "</tool>done")]
    else:
        rows = [("normal", 'quote " slash \\ \x00 \n 雪 😀'),
                ("reasoning", "thought"), ("normal", "[ok]"),
                ("tool", "query"), ("normal", "done")]
    responses = [SimpleNamespace(state=state, text=text, token=i,
                                 finish_reason="length" if i == len(rows) - 1 else None)
                 for i, (state, text) in enumerate(rows)]
    handler.response_generator = SimpleNamespace(generate=lambda *a, **k: (ctx, iter(responses)))
    real = server.text_delta_encoder

    def factory(make_response):
        if not use_fast_path:
            return None
        frame = real(make_response)
        assert frame is not None

        def counted(text):
            used.append(text)
            return frame(text)

        return counted

    with patch.object(server, "text_delta_encoder", factory):
        handler.handle_completion(SimpleNamespace(tools=[]), [])
    assert stopped == [True]
    assert bool(used) == use_fast_path
    data = handler.wfile.getvalue()
    assert data.endswith(b"data: [DONE]\n\n")
    assert b"generation_failed" not in data
    events = [json.loads(line[6:]) for line in data.splitlines()
              if line.startswith(b"data: {")]
    assert events[-2]["choices"][0]["finish_reason"] == "length"
    assert events[-1]["usage"]["completion_tokens"] == len(rows)
    if kind.startswith("chat"):
        assert any("reasoning" in e["choices"][0]["delta"] for e in events[:-1])
        assert any("tool_calls" in e["choices"][0]["delta"] for e in events[:-1])
    return data


for kind in ("chat.completion.chunk", "text_completion"):
    assert stream(kind, True) == stream(kind, False)
''', site)
