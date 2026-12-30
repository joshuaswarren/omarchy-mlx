# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT

from tests.test_apply_mlxlm_series import _patched_mlx_lm, _run_patched


def test_consumer_detokenizes_tokens_and_preserves_finish_semantics(tmp_path):
    site = _patched_mlx_lm(tmp_path, "0.32.0").parent
    _run_patched(r'''
import sys
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, sys.argv[1])
from mlx_lm.server import GenerationContext, Response, ResponseGenerator


class Detokenizer:
    def __init__(self):
        self.events = []
        self.pending = ""

    def add_token(self, token):
        self.events.append((get_ident(), token))
        self.pending += str(token)

    def finalize(self):
        self.events.append((get_ident(), "flush"))
        self.pending += "!"

    @property
    def last_segment(self):
        segment, self.pending = self.pending, ""
        return segment


def run(finish_reason, detokenizer):
    progress = []

    def produce(generator):
        queue, _, _ = generator.requests.get(timeout=5)
        queue.put(GenerationContext(False, False, None, None, "normal", [],
                                    _detokenizer=detokenizer))
        queue.put((8, 8))
        queue.put(Response("ready", 1, -0.25, None, ()))
        queue.put(Response("end", 2, -0.5, finish_reason, ()))
        queue.put(None)

    provider = SimpleNamespace(cli_args=SimpleNamespace())
    with patch.object(ResponseGenerator, "_generate", produce):
        generator = ResponseGenerator(provider, None)
    try:
        _, tokens = generator.generate(None, None, lambda *p: progress.append(p))
        responses = list(tokens)
    finally:
        generator.join()
    assert progress == [(8, 8)]
    assert [(r.token, r.logprob, r.finish_reason) for r in responses] == [
        (1, -0.25, None), (2, -0.5, finish_reason),
    ]
    return [r.text for r in responses]


for finish, text, events in [("stop", "!", [1, "flush"]),
                             ("length", "2!", [1, 2, "flush"])]:
    detok = Detokenizer()
    assert run(finish, detok) == ["1", text]
    assert detok.events == [(get_ident(), event) for event in events]
assert run("length", None) == ["ready", "end"]
''', site)
