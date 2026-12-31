#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/moe-decode-bench (live MoE decode benchmark).

Everything here runs offline: no mlx, no mlx_lm, no GPU. The measurement
loop, the perf leg and the tool-call leg are driven through the same
functions the live path uses, with a stub generate_step and a stub
logits-processor factory, so what is under test is the arithmetic and the
contracts (pinned length, pass-rate counting, receipt shape), not timings.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent / "moe-decode-bench"
sys.path.insert(0, str(HERE))

import moe_checkpoint as ck  # noqa: E402
import moe_trained as cp  # noqa: E402
import moe_decode_bench as mdb  # noqa: E402
import moe_fixture as fx  # noqa: E402
import validate_receipt as vr  # noqa: E402


# -- stubs shared by the leg tests -----------------------------------------

class _StubMX:
    def array(self, xs):
        return list(xs)

    def eval(self, *_):
        return None


def _stub_generate_step(prompt, model, *, max_tokens, sampler=None,
                        logits_processors=None, prompt_cache=None, **_):
    script = getattr(logits_processors[0], "_script_ids", None) if logits_processors else None
    for n in range(max_tokens):
        tok = script[n] if script is not None and n < len(script) else (prompt[0] + n) % fx.VOCAB_SIZE
        yield tok, None


class _StubModel:
    def make_prompt_cache(self):
        return object()


def _stub_processor_factory(script, prompt_len, vocab=fx.VOCAB_SIZE):
    return type("P", (), {"_script_ids": list(script)})()


def _stub_measure(**overrides):
    def measure(prompt_ids, n_tokens, *, sampler=None, logits_processors=None, eos_id=None):
        return mdb.measure_decode(_stub_generate_step, _StubMX(), _StubModel(), prompt_ids,
                                  n_tokens, sampler=sampler,
                                  logits_processors=logits_processors, eos_id=eos_id, **overrides)
    return measure


# -- fixture ---------------------------------------------------------------

def test_fixture_config_refuses_impossible_shapes_by_name():
    fx.FixtureConfig().validate()
    with pytest.raises(ValueError, match="top_k"):
        fx.FixtureConfig(experts=4, top_k=8).validate()
    with pytest.raises(ValueError, match="divisible by heads"):
        fx.FixtureConfig(dim=130, heads=4).validate()
    with pytest.raises(ValueError, match="heads \\(3\\) must be divisible by kv_heads"):
        fx.FixtureConfig(dim=120, heads=3, kv_heads=2).validate()
    with pytest.raises(ValueError, match="positive int"):
        fx.FixtureConfig(experts=0).validate()
    with pytest.raises(ValueError, match="positive int"):
        fx.FixtureConfig(experts=True).validate()
    with pytest.raises(ValueError, match="seed"):
        fx.FixtureConfig(seed=-1).validate()
    cfg = fx.FixtureConfig()
    assert cfg.head_dim == 32 and cfg.n_params > 0
    ident = fx.fixture_identity(cfg)
    assert ident["kind"] == "sparse-moe-fixture" and ident["experts"] == 32
    assert ident["top_k"] == 4 and "switch_glue" not in ident["experts_impl"]


def test_byte_tokenizer_round_trips_utf8_and_hides_specials():
    tok = fx.ByteTokenizer()
    assert tok.vocab_size == fx.VOCAB_SIZE == 260
    text = "héllo wörld — 東京 🫠"
    ids = tok.encode(text)
    assert all(0 <= i < 256 for i in ids)
    assert tok.decode(ids) == text
    assert tok.encode(text, add_special_tokens=True) == [fx.BOS_ID] + ids
    assert tok.decode([fx.BOS_ID, 65, fx.EOS_ID]) == "A"
    # with specials kept, ids above 255 wrap to their low byte
    assert tok.decode([65, fx.EOS_ID], skip_special_tokens=False) == "A\x01"


def test_chat_template_renders_tools_and_generation_prompt():
    tok = fx.ByteTokenizer()
    case = fx.default_tool_cases()[0]
    out = tok.apply_chat_template(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        tools=case.tools, add_generation_prompt=True)
    assert out.startswith("<|im_start|>system\ns\n")
    assert "Available tools:" in out and "get_weather" in out and "set_timer" in out
    assert out.count('"parameters"') == 3
    assert "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n" in out
    assert out.count("<|im_start|>system") == 1
    no_gen = tok.apply_chat_template([{"role": "user", "content": "u"}],
                                     add_generation_prompt=False)
    assert not no_gen.endswith("<|im_start|>assistant\n")
    non_text = tok.apply_chat_template([{"role": "tool", "content": {"a": 1}}])
    assert '{"a": 1}' in non_text and "<|im_start|>tool" in non_text


@pytest.mark.parametrize("text, expected", [
    (fx.tool_call_text("f", {"a": 1}), {"name": "f", "arguments": {"a": 1}}),
    ("prefix " + fx.tool_call_text("f", {}) + " suffix", {"name": "f", "arguments": {}}),
    ("no call", None),
    ("<tool_call>x</tool_call>", None),
    ("<tool_call>not json</tool_call>", None),
    ("<tool_call>[1, 2]</tool_call>", None),
    ("<tool_call>a</tool_call><tool_call>b</tool_call>", None),
    ("</tool_call><tool_call>{}</tool_call>", None),
    ("<tool_call></tool_call>", None),
])
def test_parse_tool_call_accepts_exactly_one_json_body(text, expected):
    assert fx.parse_tool_call(text) == expected


def test_validate_tool_call_enforces_required_type_enum_and_names():
    cases = fx.default_tool_cases()
    tools = cases[0].tools
    ok = {"name": "get_weather", "arguments": {"city": "Paris", "units": "celsius"}}
    assert fx.validate_tool_call(ok, tools) == []
    assert fx.validate_tool_call("str", tools) == ["not an object"]
    assert fx.validate_tool_call({"arguments": {}}, tools) == ["missing name"]
    assert fx.validate_tool_call({"name": 7, "arguments": {}}, tools) == ["missing name"]
    missing = fx.validate_tool_call({"name": "get_weather", "arguments": {"city": "Paris"}}, tools)
    assert missing == ["missing required argument 'units'"]
    enum = fx.validate_tool_call({"name": "get_weather",
                                  "arguments": {"city": "Paris", "units": "kelvin"}}, tools)
    assert enum == ["argument 'units' not in enum"]
    typed = fx.validate_tool_call({"name": "set_timer", "arguments": {"seconds": "90"}}, tools)
    assert typed == ["argument 'seconds' expected integer, got str"]
    assert fx.validate_tool_call({"name": "set_timer", "arguments": {"seconds": True}}, tools) == [
        "argument 'seconds' expected integer, got bool"]
    extra = fx.validate_tool_call({"name": "set_timer", "arguments": {"seconds": 5, "x": 1}}, tools)
    assert extra == ["undeclared argument 'x'"]
    assert fx.validate_tool_call({"name": "nope", "arguments": {}}, tools) == ["unknown tool 'nope'"]
    assert fx.validate_tool_call({"name": "get_weather"}, tools) == [
        "arguments is not an object", "missing required argument 'city'",
        "missing required argument 'units'"]
    assert fx.validate_tool_call({"name": "get_weather", "arguments": None}, tools)[0] == \
        "arguments is not an object"


def test_default_tool_cases_pass_their_own_schemas_and_are_distinct():
    cases = fx.default_tool_cases()
    assert len(cases) == 4 and len({c.name for c in cases}) == 3
    for case in cases:
        parsed = fx.parse_tool_call(fx.tool_call_text(case.name, case.arguments))
        assert parsed is not None and fx.validate_tool_call(parsed, case.tools) == []
        assert case.user_text and case.tools
    # the multi-byte case keeps UTF-8 intact through the tokenizer
    tok = fx.ByteTokenizer()
    body = fx.tool_call_text(cases[3].name, cases[3].arguments)
    assert fx.parse_tool_call(tok.decode(tok.encode(body))) == {
        "name": cases[3].name, "arguments": cases[3].arguments}


# -- arithmetic ------------------------------------------------------------

def test_decode_rate_needs_an_inter_token_gap():
    assert mdb.decode_rate(64, 1.0) == 63.0
    assert mdb.decode_rate(2, 0.5) == 2.0
    assert mdb.decode_rate(1, 1.0) is None
    assert mdb.decode_rate(0, 1.0) is None
    assert mdb.decode_rate(64, 0.0) is None
    assert mdb.decode_rate(64, -1.0) is None


def test_summarize_keeps_every_sample_and_reports_n():
    s = mdb.summarize([5.0, 1.0, 3.0])
    assert s["median"] == 3.0 and s["mean"] == 3.0 and s["n"] == 3
    assert s["all"] == [5.0, 1.0, 3.0] and s["min"] == 1.0 and s["max"] == 5.0
    assert mdb.summarize([2.0])["stdev"] == 0.0
    assert mdb.summarize([])["median"] is None and mdb.summarize([])["n"] == 0


def test_pass_rate_is_never_vacuously_one():
    assert mdb.pass_rate(4, 4) == 1.0
    assert mdb.pass_rate(1, 4) == 0.25
    assert mdb.pass_rate(0, 0) is None


def test_peak_rss_bytes_normalizes_linux_kib():
    assert mdb.peak_rss_bytes(2048, "Linux") == 2 * 1024 * 1024
    assert mdb.peak_rss_bytes(2048, "Darwin") == 2048
    with pytest.raises(ValueError):
        mdb.peak_rss_bytes(-1, "Darwin")


def test_ids_digest_is_over_the_exact_ids():
    assert mdb.ids_digest([1, 2, 3]) == mdb.ids_digest([1, 2, 3])
    assert mdb.ids_digest([1, 2, 3]) != mdb.ids_digest([3, 2, 1])
    assert len(mdb.ids_digest([])) == 64


# -- measurement loop and legs ---------------------------------------------

def test_measure_decode_pins_length_and_times_the_window():
    run = mdb.measure_decode(_stub_generate_step, _StubMX(), _StubModel(), [1, 2, 3], 16)
    assert run.n_tokens == 16 and run.ids[0] == 1
    assert run.decode_tok_s == 15 / run.decode_s and run.decode_s >= 0 and run.ttft_s >= 0
    with pytest.raises(ValueError, match="inter-token"):
        mdb.measure_decode(_stub_generate_step, _StubMX(), _StubModel(), [1], 1)


def test_measure_decode_stops_at_eos():
    # script of 3 ids then EOS: generation must stop at EOS even with a
    # longer budget.
    proc = _stub_processor_factory([10, 11, 12, fx.EOS_ID, 99, 98], 3)
    run = mdb.measure_decode(_stub_generate_step, _StubMX(), _StubModel(), [1, 2, 3], 6,
                             logits_processors=[proc], eos_id=fx.EOS_ID)
    assert run.ids == [10, 11, 12, fx.EOS_ID]


def test_decode_materializes_array_tokens_until_native_eos():
    evaluated = []
    mx = SimpleNamespace(array=list, eval=evaluated.append)

    def generate(*args, **kwargs):
        yield from [(1.0,), (2.0,), (3.0,)]

    run = mdb.measure_decode(generate, mx, _StubModel(), [1], 5, eos_id={2, 4})
    assert run.ids == [1, 2] and evaluated == [1.0, 2.0]


def test_native_model_stops_even_on_first_eos():
    run = mdb.measure_decode(_stub_generate_step, _StubMX(), _StubModel(), [42], 6,
                             eos_id={41, 42})
    assert run.ids == [42] and run.decode_tok_s is None


def test_run_perf_leg_refuses_a_short_generation():
    def short(prompt_ids, n_tokens, **_):
        return mdb.DecodeRun(ttft_s=0.0, decode_s=0.0, n_tokens=n_tokens - 1, ids=[1])
    with pytest.raises(SystemExit) as e:
        mdb.run_perf_leg(short, [1, 2, 3], 8, warmup=0, rounds=1)
    assert e.value.code == 1


def test_run_perf_leg_records_cold_start_apart_from_warm_rounds():
    perf = mdb.run_perf_leg(_stub_measure(), [1, 2, 3], 8, warmup=1, rounds=3)
    assert perf["tokens"] == 8 and perf["warmup"] == 1 and perf["rounds"] == 3
    assert perf["decode_tok_s"]["n"] == 3 and len(perf["decode_tok_s"]["all"]) == 3
    assert perf["ttft_ms"]["n"] == 3
    assert set(perf["cold_start"]) == {"ttft_ms", "decode_tok_s"}
    assert perf["cold_start"]["decode_tok_s"] is not None
    assert len(perf["ids_sha256"]) == 3 and len(set(perf["ids_sha256"])) == 1
    assert len(perf["decode_digest"]) == 64


def test_run_tool_leg_counts_passes_and_names_violations():
    tok = fx.ByteTokenizer()
    cases = fx.default_tool_cases()
    good = mdb.run_tool_leg(_stub_measure(), tok, cases, processor_factory=_stub_processor_factory)
    assert good["pass_rate"] == 1.0 and good["passed"] == good["total"] == 4
    assert good["parser"] == "mlx_lm.tool_parsers.json_tools"
    for c in good["cases"]:
        assert c["pass"] and c["violations"] == [] and c["decode_tok_s"] > 0
        assert c["text"].count("<tool_call>") == 1 and c["text"].count("</tool_call>") == 1
        assert c["prompt_tokens"] > c["tokens"] > 2

    def corrupt(script, prompt_len, vocab=fx.VOCAB_SIZE):
        s = list(script)
        s[7] = (s[7] + 1) % fx.BYTE_VOCAB  # inside the JSON body
        return _stub_processor_factory(s, prompt_len, vocab)

    bad = mdb.run_tool_leg(_stub_measure(), tok, cases[:2], processor_factory=corrupt)
    assert bad["pass_rate"] == 0.0 and bad["passed"] == 0 and bad["total"] == 2
    for c in bad["cases"]:
        assert not c["pass"] and "scripted ids diverged" in c["violations"]

    # one good case and one corrupted case: 1 of 2 passes
    calls = {"n": 0}

    def corrupt_second(script, prompt_len, vocab=fx.VOCAB_SIZE):
        calls["n"] += 1
        if calls["n"] == 2:
            s = list(script)
            s[2] = (s[2] + 1) % fx.BYTE_VOCAB
            return _stub_processor_factory(s, prompt_len, vocab)
        return _stub_processor_factory(script, prompt_len, vocab)

    mixed = mdb.run_tool_leg(_stub_measure(), tok, cases[:2], processor_factory=corrupt_second)
    assert mixed["pass_rate"] == 0.5 and mixed["passed"] == 1
    assert [c["pass"] for c in mixed["cases"]] == [True, False]

    empty = mdb.run_tool_leg(_stub_measure(), tok, [], processor_factory=_stub_processor_factory)
    assert empty["pass_rate"] is None and empty["total"] == 0


def test_checkpoint_scores_unforced_calls_including_failed_generations():
    cases = fx.default_tool_cases()
    # Correct, wrong offered tool, malformed, duplicate.
    bodies = ["weather", "weather", "bad", "weather"]
    calls = [f"<tool_call><function={body}></function></tool_call>" for body in bodies]
    calls[-1] *= 2

    class Tokenizer:
        eos_token_ids = {42}

        def apply_chat_template(self, messages, *, tools, add_generation_prompt, enable_thinking):
            assert tools[0]["function"]["name"] == "get_weather"
            assert add_generation_prompt and not enable_thinking
            return [len(messages[-1]["content"])]

        def tool_parser(self, body, tools):
            if body == "<function=bad></function>":
                raise ValueError("malformed")
            return {"name": "get_weather", "arguments": cases[0].arguments}

        def decode(self, ids):
            return calls[ids[0]]

    def measure(prompt, limit, *, eos_id):
        # No sampler, scripted ids or logits_processors accepted.
        assert eos_id == {42} and limit == 128
        i = next(indices)
        return mdb.DecodeRun(0.1, 0.2, 2, [i, 42])

    indices = iter(range(4))
    tools = mdb.run_tool_leg(measure, Tokenizer(), cases, processor_factory=None)
    assert tools["pass_rate"] == 0.25
    assert [c["pass"] for c in tools["cases"]] == [True, False, False, False]
    assert tools["cases"][0]["call"]["arguments"] == cases[0].arguments
    assert all(c["violations"] for c in tools["cases"][1:])
    receipt = mdb.build_receipt(perf=_perf(), tools=tools, memory=_memory(),
                                model={"kind": "sparse-moe-checkpoint"},
                                prompt={}, provenance={}, env={})
    assert mdb.validate_receipt_shape(receipt) == []
    assert receipt["tool_calls"]["decoding"] == "greedy"
    assert receipt["tool_calls"]["cases"][0]["call"] == tools["cases"][0]["call"]
    assert "text" not in receipt["tool_calls"]["cases"][0]


def test_checkpoint_load_binds_weights_config_and_parser(tmp_path, monkeypatch):
    files = {"model.safetensors": b"weights", "config.json": b"{}"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    # A snapshot's identity must not depend on filesystem iteration order.
    snapshot = SimpleNamespace(iterdir=lambda: (tmp_path / name for name in files))
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(cp, "MANIFEST_SHA256", manifest)
    bank = SimpleNamespace(gate_proj=SimpleNamespace(bits=2), up_proj=SimpleNamespace(bits=2),
                           down_proj=SimpleNamespace(bits=4))
    block = SimpleNamespace(num_experts=256, top_k=8, switch_mlp=bank)
    cast, cache_limits = [], []
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=block)], set_dtype=cast.append)
    mx = SimpleNamespace(cpu="cpu", default_device=lambda: "cpu", float32="float32",
                         set_cache_limit=cache_limits.append)
    parser = SimpleNamespace(__module__=cp.PARSER)
    tokenizer = SimpleNamespace(has_tool_calling=True, tool_parser=parser)

    def load(_, *, lazy):
        assert lazy  # avoid materializing the whole checkpoint twice
        return model, tokenizer

    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, "mlx_lm.utils",
                        SimpleNamespace(get_total_parameters=lambda _: 122_111_522_304))
    info = cp.load_checkpoint(snapshot, mx)[2]
    assert info["manifest_sha256"] == manifest
    assert info["floating_dtype"] == "float32" and cast == ["float32"]
    mx.default_device = lambda: "gpu"
    assert cp.load_checkpoint(snapshot, mx)[2]["floating_dtype"] == "bfloat16"
    assert cast == ["float32"]
    assert cache_limits == [1 << 30]
    parser.__module__ = mdb.TOOL_PARSER
    with pytest.raises(ValueError, match="parser"):
        cp.load_checkpoint(snapshot, mx)
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint must match"):
        cp.load_checkpoint(snapshot, mx)


def test_checkpoint_measures_only_routed_expert_precision(tmp_path):
    q2, q4 = SimpleNamespace(bits=2), SimpleNamespace(bits=4)
    bank = SimpleNamespace(gate_proj=q2, up_proj=q2, down_proj=q4)
    mlp = SimpleNamespace(num_experts=256, top_k=1, switch_mlp=bank, shared_expert=q4)
    model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])
    identity = cp.identity(model, 95_000_000_000)
    assert identity["expert_bank_bits"] == {"2": 2, "4": 1}
    assert identity["experts"] == 256 and identity["top_k"] == 1
    with pytest.raises(ValueError, match="95B"):
        cp.identity(model, 35_000_000_000)
    bank.down_proj = q2
    with pytest.raises(ValueError, match="mixed"):
        cp.identity(model, 122_000_000_000)
    bank.down_proj = q4
    for k in (0, mlp.num_experts):
        mlp.top_k = k
        with pytest.raises(ValueError, match="sparse"):
            cp.identity(model, 122_000_000_000)
    with pytest.raises(ValueError, match="checkpoint"):
        cp.load_checkpoint(tmp_path, None)


@pytest.mark.parametrize("text", [
    "<tool_call><function=x></function>",
    "<tool_call><tool_call><function=x></function></tool_call>",
    "<function=x></function></tool_call>",
    "</tool_call><tool_call><function=x></function>",
    "<tool_call><function=x><function=y></function></tool_call>",
    "<tool_call><function=x></function></function></tool_call>",
])
def test_checkpoint_rejects_incomplete_or_multiple_calls(text):
    assert cp.parse_call(text, lambda *_: pytest.fail("ambiguous call"), []) is None


def test_checkpoint_grades_schema_and_requested_values():
    weather, timer, search, _ = fx.default_tool_cases()
    assert cp.violations({"name": timer.name, "arguments": {"seconds": True}}, timer)
    assert cp.violations({"name": weather.name, "arguments": {
        "city": "London", "units": "celsius"}}, weather)
    assert cp.violations({"name": search.name, "arguments": {
        "query": "moe routing", "max_results": 5}}, search) == []


def test_perf_prompt_ids_is_deterministic_and_pinned():
    tok = fx.ByteTokenizer()
    a = mdb.perf_prompt_ids(tok, "abc", 7)
    b = mdb.perf_prompt_ids(tok, "abc", 7)
    assert a == b and len(a) == 7 and a == [97, 98, 99, 97, 98, 99, 97]
    with pytest.raises(ValueError):
        mdb.perf_prompt_ids(tok, "", 4)


# -- receipt ---------------------------------------------------------------

def _perf():
    return mdb.run_perf_leg(_stub_measure(), [1, 2, 3], 8, warmup=1, rounds=3)


def _tools():
    return mdb.run_tool_leg(_stub_measure(), fx.ByteTokenizer(), fx.default_tool_cases(),
                            processor_factory=_stub_processor_factory)


def _memory():
    return {"peak_vram_bytes": 123456789, "peak_ram_bytes": 987654321}


def test_build_receipt_puts_the_five_fields_at_the_top_level():
    receipt = mdb.build_receipt(perf=_perf(), tools=_tools(), memory=_memory(),
                                fixture=fx.fixture_identity(fx.FixtureConfig()),
                                prompt={"tokens": 3}, provenance={"verified": "match"},
                                env={"chip": "Apple M1"}, generated_at="2026-01-01T00:00:00Z")
    for key in mdb.REQUIRED_FIELDS:
        assert key in receipt and receipt[key] is not None, key
    assert receipt["schema"] == "moe-decode-bench/1" and receipt["engine"] == "moe_decode_bench"
    assert receipt["tool_call_pass_rate"] == 1.0
    assert receipt["tool_calls"]["total"] == 4
    assert "text" not in receipt["tool_calls"]["cases"][0]  # bodies stay out of the receipt
    # greedy identity is decided on the ids: per-round digests travel with the receipt
    assert len(receipt["ids_sha256"]) == 3 and all(len(d) == 64 for d in receipt["ids_sha256"])
    assert len(receipt["first_ids"]) == 3 and all(len(i) == 8 for i in receipt["first_ids"])
    assert receipt["decode_tokens"] == 8 and receipt["rounds"] == 3 and receipt["warmup"] == 1
    assert mdb.validate_receipt_shape(receipt) == []
    assert mdb.redaction_errors(receipt, socket.gethostname()) == []
    assert mdb.redaction_errors({"env": {"x": socket.gethostname()}}, socket.gethostname())
    assert json.dumps(receipt, sort_keys=True)


def test_build_receipt_refuses_an_unmeasured_field():
    zero = {"passed": 0, "total": 0, "pass_rate": None, "cases": [], "parser": "x"}
    with pytest.raises(ValueError, match="unmeasured"):
        mdb.build_receipt(perf=_perf(), tools=zero, memory=_memory(), fixture={}, prompt={},
                          provenance={}, env={})
    perf = _perf()
    perf["ttft_ms"]["median"] = None
    with pytest.raises(ValueError, match="unmeasured"):
        mdb.build_receipt(perf=perf, tools=_tools(), memory=_memory(), fixture={}, prompt={},
                          provenance={}, env={})


def test_validate_receipt_shape_is_fail_closed():
    receipt = mdb.build_receipt(perf=_perf(), tools=_tools(), memory=_memory(),
                                fixture={"kind": "sparse-moe-fixture", "experts": 32, "top_k": 4},
                                prompt={}, provenance={}, env={})
    assert mdb.validate_receipt_shape(receipt) == []
    # an empty fixture block is not a sparse MoE description
    empty = mdb.build_receipt(perf=_perf(), tools=_tools(), memory=_memory(),
                              fixture={}, prompt={}, provenance={}, env={})
    assert any("sparse MoE block" in e for e in mdb.validate_receipt_shape(empty))
    # exactly one of fixture / model
    both = dict(receipt, model={"kind": "banked-moe-checkpoint"})
    assert any("exactly one" in e for e in mdb.validate_receipt_shape(both))
    neither = dict(receipt)
    del neither["fixture"]
    assert any("exactly one" in e for e in mdb.validate_receipt_shape(neither))
    for key in mdb.REQUIRED_FIELDS:
        bad = dict(receipt)
        del bad[key]
        assert any(key in e for e in mdb.validate_receipt_shape(bad)), key
    for key, value in (("ttft_ms", 0), ("decode_tok_s", -1.5), ("peak_vram_bytes", None),
                       ("peak_ram_bytes", True), ("tool_call_pass_rate", 1.01),
                       ("tool_call_pass_rate", "1.0")):
        bad = dict(receipt)
        bad[key] = value
        assert mdb.validate_receipt_shape(bad), (key, value)
    bad = dict(receipt)
    bad["schema"] = "other/1"
    assert any("schema" in e for e in mdb.validate_receipt_shape(bad))


# -- environment -----------------------------------------------------------

def test_is_m_series_is_by_name_not_by_hostname():
    assert mdb.is_m_series("Darwin", "arm64", "Apple M1") == []
    assert mdb.is_m_series("Darwin", "arm64", "Apple M4 Pro") == []
    assert mdb.is_m_series("Darwin", "arm64", "Apple M3 Max") == []
    assert mdb.is_m_series("Linux", "x86_64", "x86_64")
    assert mdb.is_m_series("Darwin", "x86_64", "Intel Core i7")
    assert all("not" in r for r in mdb.is_m_series("Linux", "aarch64", "Apple M1"))
    assert len(mdb.is_m_series("Windows", "x86_64", "x86_64")) == 3
    assert mdb.is_m_series("Linux", "aarch64", "Apple M1") == [
        "os is Linux, not macOS", "machine is aarch64, not arm64"]


def test_chip_identity_and_env_block_carry_no_host_name():
    host = socket.gethostname()
    chip = mdb.chip_identity(sys.platform, "arm64")
    assert chip and host not in chip
    # env_block tolerates an mx module without the optional attributes,
    # but a block with no device identity fails its own shape (fail closed)
    class _NoDev:
        __version__ = None
    env = mdb.env_block(_NoDev(), system="Linux")
    assert env["system"] == "Linux" and host not in json.dumps(env)
    assert set(env) == mdb.ENV_KEYS and env["device"] is None
    assert mdb.validate_env_shape(env) == ["env.device must look like Device(gpu, 0), gpu or cpu"]
    assert mdb.redaction_errors({"env": env}, host) == []
    assert mdb.redaction_errors({"env": {**env, "chip": host}}, host)

    class _CpuDev(_NoDev):
        @staticmethod
        def default_device():
            return "Device(cpu, 0)"
    env = mdb.env_block(_CpuDev(), system="Linux")
    assert mdb.validate_env_shape(env) == []  # the producer's block is exactly the shape
    assert env["device"] == "Device(cpu, 0)" and env["mlx"] is None
    assert env["machine"] == platform.machine() and env["chip"] == mdb.chip_identity("Linux", platform.machine())


def test_validate_env_shape_is_an_allowlist_on_any_host():
    good = {"platform": "macOS-15.8.3-arm64-arm-64bit", "system": "Darwin", "machine": "arm64",
            "chip": "Apple M1 (Virtual)", "python": "3.11.9", "mlx": "0.32.4",
            "mlx_lm": "0.31.3", "device": "Device(gpu, 0)", "load1": 1.5}
    assert mdb.validate_env_shape(good) == []
    linux = {**good, "platform": "Linux-7.0.14-x86_64-with-glibc2.36", "system": "Linux",
             "machine": "x86_64", "chip": "x86_64", "device": "Device(cpu, 0)", "mlx_lm": None,
             "load1": None}
    assert mdb.validate_env_shape(linux) == []
    dev = {**good, "device": "gpu", "mlx": "0.32.4.dev202610101808+158fee60"}
    assert mdb.validate_env_shape(dev) == []
    assert mdb.validate_env_shape(None) == ["env block is missing"]
    assert mdb.validate_env_shape("Darwin") == ["env block is missing"]
    # an undeclared key is rejected whatever its value, on whatever host validates
    errors = mdb.validate_env_shape({**good, "host": "some-other-machine"})
    assert errors == ["env carries undeclared keys ['host']"]
    assert mdb.validate_env_shape({**good, "hostname": "x"}) == [
        "env carries undeclared keys ['hostname']"]
    two = mdb.validate_env_shape({**good, "zeta": 1, "alpha": 2})
    assert two == ["env carries undeclared keys ['alpha', 'zeta']"]
    missing = mdb.validate_env_shape({k: v for k, v in good.items() if k != "chip"})
    assert missing == ["env is missing keys ['chip']", "env.chip must be a non-empty string under 120 chars"]
    for key, value, msg in [
            ("platform", "", "env.platform must be a non-empty string"),
            ("chip", "x" * 121, "under 120 chars"),
            ("system", "darwin", "env.system must be one of"),
            ("machine", "ARM64", "env.machine must be one of"),
            ("python", "3", "env.python must be a version string"),
            ("python", 3.11, "env.python must be a version string"),
            ("mlx", "lab-box", "env.mlx must be a version string or null"),
            ("mlx_lm", 0.31, "env.mlx_lm must be a version string or null"),
            ("device", "Device(gpu, zero)", "env.device must look like"),
            ("device", "metal", "env.device must look like"),
            ("load1", -0.1, "env.load1 must be a non-negative number or null"),
            ("load1", True, "env.load1 must be a non-negative number or null")]:
        errors = mdb.validate_env_shape({**good, key: value})
        assert errors and msg in errors[0], (key, value, errors)
        assert len(errors) == 1, (key, value, errors)
    # a null mlx_lm and a null load are declared shapes
    assert mdb.validate_env_shape({**good, "mlx_lm": None, "load1": None}) == []


def test_modules_import_without_mlx_even_when_mlx_is_installed():
    code = ("import sys; import moe_fixture, moe_decode_bench, validate_receipt; "
            "print(sorted(m for m in sys.modules if m.startswith('mlx')))")
    # runs in a fresh interpreter: the three modules import lazily, so
    # even a machine with mlx installed never loads it at import time
    out = subprocess.run([sys.executable, "-c", code], cwd=str(HERE), capture_output=True,
                         text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


# -- CLI -------------------------------------------------------------------

def test_harness_and_validator_self_tests_exit_zero():
    for script in ("moe_decode_bench.py", "validate_receipt.py"):
        out = subprocess.run([sys.executable, str(HERE / script), "--self-test"],
                             capture_output=True, text=True, timeout=120, check=False)
        assert out.returncode == 0, (script, out.stdout, out.stderr)
        assert "self-test: ok" in out.stdout


def test_harness_rejects_bad_invocation_before_touching_mlx():
    out = subprocess.run([sys.executable, str(HERE / "moe_decode_bench.py"), "--rounds", "0"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 2 and "--rounds" in out.stderr
    out = subprocess.run([sys.executable, str(HERE / "moe_decode_bench.py"), "--experts", "0"],
                         capture_output=True, text=True, timeout=120, check=False)
    # provenance runs first and reports no mlx here; never a traceback
    assert out.returncode in (2, 3) and "Traceback" not in out.stderr


def test_validator_cli_rejects_missing_and_broken_receipts(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_good_receipt()))
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(good)],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0 and out.stdout.startswith("accepted:"), out.stderr
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(good),
                          "--require-m-series"], capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0

    bad = json.loads(good.read_text())
    del bad["peak_ram_bytes"]
    bad["tool_call_pass_rate"] = 0.5
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(bad))
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(broken)],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 1
    assert "missing peak_ram_bytes" in out.stderr and "required 1.0" in out.stderr
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(tmp_path / "nope.json")],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 1 and "cannot read receipt" in out.stderr


def _good_receipt():
    return vr._good_receipt()


# -- checkpoint leg (G25): banked frontier checkpoint, mixed expert bits -----

import struct  # noqa: E402

from omarchy_mlx.moe_expert_placement import LayerPlan, PlacementPlan  # noqa: E402

_ITEMS = {"U32": 4, "F16": 2, "I32": 4}


def _fake_checkpoint(tmp_path, *, layers=2, experts=16, bits=(4, 3), vram=8,
                     plan=True, name="ckpt"):
    """A banked checkpoint the way scripts/moe_expert_banks.py lays it out,
    shrunk to headers-only sizes (identity never reads tensor data)."""
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({
        "model_type": "qwen3_moe", "num_hidden_layers": layers, "num_experts": experts,
        "num_experts_per_tok": 4, "hidden_size": 256, "moe_intermediate_size": 128,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        "vocab_size": 1024, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }))
    (d / "expert_bits.json").write_text(json.dumps({
        "schema": "omarchy-mlx/moe-expert-bits/v1", "model_type": "qwen3_moe",
        "mode": "affine", "group_size": 64,
        "layers": {f"model.layers.{l}": bits[l % len(bits)] for l in range(layers)},
    }))
    (d / "planted_hot_experts.json").write_text("{}")
    header: dict[str, dict] = {}
    offset = 0
    for l in range(layers):
        words = 2 * bits[l % len(bits)]  # in_dim 64: words = 64 * bits / 32
        for mod in ("gate_proj", "up_proj", "down_proj"):
            base = f"model.layers.{l}.mlp.switch_mlp.{mod}"
            for bank, count in (("vram", vram), ("ram", experts - vram)):
                for leaf, dtype, shape in (
                        ("weight", "U32", (count, 4, words)),
                        ("scales", "F16", (count, 4, 1)),
                        ("biases", "F16", (count, 4, 1))):
                    size = 1
                    for dim in shape:
                        size *= dim
                    size *= _ITEMS[dtype]
                    header[f"{base}.banks.{bank}.{leaf}"] = {
                        "dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + size]}
                    offset += size
            for leaf in ("weight_placement", "bank_index"):
                size = experts * _ITEMS["I32"]
                header[f"{base}.{leaf}"] = {
                    "dtype": "I32", "shape": [experts],
                    "data_offsets": [offset, offset + size]}
                offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))
    if plan:
        plan_obj = PlacementPlan(
            experts,
            tuple(LayerPlan(f"model.layers.{l}", tuple(range(vram)),
                            tuple(range(vram, experts))) for l in range(layers)),
            1, 1, 1000)
        (d / "placement_plan.json").write_text(json.dumps(plan_obj.to_json()))
    return d


def test_checkpoint_identity_is_read_from_headers_alone(tmp_path):
    d = _fake_checkpoint(tmp_path)
    ident = ck.read_identity(d)
    assert ident["kind"] == ck.CHECKPOINT_KIND
    assert ident["model_type"] == "qwen3_moe" and ident["banked"] is True
    assert ident["banked_modules"] == 6  # 2 layers x gate/up/down
    assert ident["expert_bits"] == [4, 3] and ident["distinct_expert_bits"] == [3, 4]
    assert ident["n_params"] == (2 * 16 * 3 * 128 * 256 + 2 * (2 * 128 * 256 + 2 * 64 * 256)
                                 + 2 * 16 * 256 + 1024 * 256)
    assert ident["hot_experts"] == [8, 8] and ident["router"] == "planted"
    assert ident["tokenizer"] == "byte-level" and ident["shards"] == 1
    assert len(ident["checkpoint_sha256"]) == 64
    # the identity is a pure function of the bytes: a second build matches
    again = ck.read_identity(_fake_checkpoint(tmp_path, name="again"))
    assert again["checkpoint_sha256"] == ident["checkpoint_sha256"]
    assert ck.identity_errors(ident) == []
    assert ck.identity_errors(ident, min_params=ck.FRONTIER_MIN_PARAMS) != []


def test_checkpoint_identity_rejects_broken_checkpoints(tmp_path):
    d = _fake_checkpoint(tmp_path, name="nomod")
    (d / "config.json").unlink()
    with pytest.raises(ck.CheckpointError):
        ck.read_identity(d)
    # a layer whose modules disagree on the bit width
    d = _fake_checkpoint(tmp_path, name="mixed-layer")
    blob = (d / "model.safetensors").read_bytes()
    (header_len,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + header_len])
    key = "model.layers.0.mlp.switch_mlp.up_proj.banks.vram.weight"
    # one fewer U32 word: that bank now describes a different bit width
    header[key]["shape"][2] = header[key]["shape"][2] // 2
    start, end = header[key]["data_offsets"]
    header[key]["data_offsets"][1] = start + (end - start) // 2
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    data = blob[8 + header_len:]
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    with pytest.raises(ck.CheckpointError, match="disagree"):
        ck.read_identity(d)
    # banks that do not sum to the declared expert count (missing ram bank)
    d = _fake_checkpoint(tmp_path, name="noram")
    blob = (d / "model.safetensors").read_bytes()
    (header_len,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + header_len])
    dropped = [k for k in header if ".banks.ram." in k]
    for k in dropped:
        del header[k]
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded)
    with pytest.raises(ck.CheckpointError, match="experts"):
        ck.read_identity(d)
    # a bit width outside 2..8
    d = _fake_checkpoint(tmp_path, bits=(1,), name="tiny-bits")
    with pytest.raises(ck.CheckpointError, match="2..8"):
        ck.read_identity(d)


def test_validator_expect_checkpoint_rules(tmp_path):
    ident = ck.read_identity(_fake_checkpoint(tmp_path))
    receipt = _good_receipt()
    del receipt["fixture"]
    receipt["model"] = ident
    base = dict(require_m_series=False, min_tool_pass=1.0, min_decode_tok_s=0.0)
    assert vr.validate(receipt, **base) == []
    assert vr.validate(receipt, **base, expect_checkpoint=True) == []
    frontier = {**base, "expect_checkpoint": True, "min_model_params": ck.FRONTIER_MIN_PARAMS}
    assert any("below the required" in e for e in vr.validate(receipt, **frontier))
    bumped = dict(receipt)
    bumped["model"] = dict(ident, n_params=ck.FRONTIER_MIN_PARAMS + 1)
    assert vr.validate(bumped, **frontier) == []
    uniform = dict(receipt)
    uniform["model"] = dict(ident, expert_bits=[4, 4], distinct_expert_bits=[4])
    assert any("mixed precision" in e for e in vr.validate(uniform, **frontier))
    both = dict(receipt, fixture={"kind": "sparse-moe-fixture", "experts": 32, "top_k": 4})
    assert vr.validate(both, **frontier)
    assert vr.validate(_good_receipt(), **frontier)
    lone = {**base, "min_model_params": 1}
    assert any("--expect-checkpoint" in e for e in vr.validate(receipt, **lone))


def test_validator_cli_checkpoint_and_provenance_flags(tmp_path):
    receipt = _good_receipt()
    del receipt["fixture"]
    receipt["model"] = ck.read_identity(_fake_checkpoint(tmp_path))
    path = tmp_path / "ckpt.json"
    path.write_text(json.dumps(receipt))
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(path),
                          "--expect-checkpoint"], capture_output=True, text=True,
                         timeout=120, check=False)
    assert out.returncode == 0, out.stderr
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(path),
                          "--expect-checkpoint", "--min-model-params", "95000000000"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 1 and "below the required" in out.stderr
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(path),
                          "--min-model-params", "5"], capture_output=True, text=True,
                         timeout=120, check=False)
    assert out.returncode == 2 and "--expect-checkpoint" in out.stderr
    receipt["provenance"] = {"verified": "no-record", "harness_commit": "abc1234"}
    path.write_text(json.dumps(receipt))
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(path),
                          "--expect-checkpoint"], capture_output=True, text=True,
                         timeout=120, check=False)
    assert out.returncode == 1 and "'match'" in out.stderr
    out = subprocess.run([sys.executable, str(HERE / "validate_receipt.py"), str(path),
                          "--expect-checkpoint", "--allow-unverified-provenance"],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 0, out.stderr


def test_run_tool_leg_pins_selection_within_the_checkpoint_vocab():
    seen: dict[str, int] = {}

    def factory(script, prompt_len, vocab=0):
        seen["vocab"] = vocab
        return type("P", (), {"_script_ids": list(script)})()

    tok = fx.ByteTokenizer()
    leg = mdb.run_tool_leg(_stub_measure(), tok, fx.default_tool_cases()[:2],
                           processor_factory=factory)
    assert seen["vocab"] == fx.VOCAB_SIZE and leg["total"] == 2
    leg = mdb.run_tool_leg(_stub_measure(), tok, fx.default_tool_cases()[:2],
                           processor_factory=factory, vocab=151936)
    assert seen["vocab"] == 151936 and leg["pass_rate"] == 1.0


def test_checkpoint_mode_refuses_cleanly_without_mlx(tmp_path):
    d = _fake_checkpoint(tmp_path)
    out = subprocess.run([sys.executable, str(HERE / "moe_decode_bench.py"),
                          "--checkpoint", str(d), "--min-model-params", "95000000000",
                          "--out", str(tmp_path / "x.json")],
                         capture_output=True, text=True, timeout=120, check=False)
    # provenance runs first: no mlx here, so the run refuses before the
    # checkpoint is even described — never a traceback
    assert out.returncode in (2, 3) and "Traceback" not in out.stderr
    out = subprocess.run([sys.executable, str(HERE / "moe_decode_bench.py"),
                          "--min-model-params", "5", "--out", str(tmp_path / "y.json")],
                         capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 2 and "--min-model-params needs --checkpoint" in out.stderr


def test_trained_cli_excludes_scripted_checkpoint_and_partial_suite(tmp_path, monkeypatch):
    monkeypatch.setattr(mdb, "_live", lambda args: args)
    parsed = mdb.main(["--trained-checkpoint", str(tmp_path)])
    assert parsed.trained_checkpoint == tmp_path and parsed.checkpoint is None
    for args in (["--checkpoint", "banked"], ["--tool-cases", "2"]):
        with pytest.raises(SystemExit) as exc:
            mdb.main(["--trained-checkpoint", str(tmp_path), *args])
        assert exc.value.code == 2


def test_checkpoint_gate_rejects_scripted_and_rescores_normalized_calls():
    kw = dict(expect_trained=True, require_m_series=False,
              min_tool_pass=0.0, min_decode_tok_s=0.0)
    r = _good_receipt()
    assert vr.validate(r, **kw)
    r["fixture"] = {"kind": "sparse-moe-checkpoint", "model": cp.MODEL, "revision": cp.REVISION,
                    "manifest_sha256": cp.MANIFEST_SHA256, "n_params": 122_111_522_304,
                    "layers": 48, "experts": 256, "top_k": 8, "tool_max_tokens": 128,
                    "floating_dtype": "bfloat16",
                    "expert_bank_bits": {"2": 113, "4": 31}}
    cases = [{"tool": c.name, "call": {"name": c.name, "arguments": c.arguments},
              "pass": True, "violations": [], "decode_tok_s": 10, "tokens": 20}
             for c in fx.default_tool_cases()]
    r["tool_calls"] = {"passed": 4, "total": 4, "parser": cp.PARSER, "cases": cases,
                       "decoding": "greedy"}
    assert vr.validate(r, **kw) == []
    assert "fixture" in r  # the first measured run predates the model block
    current = r.copy()
    current["model"] = current.pop("fixture")
    assert vr.validate(current, **kw) == []
    assert vr.validate({**current, "fixture": r["fixture"]}, **kw)
    assert vr.validate({**current, "provenance": {"verified": "unverified", "harness_commit": "a"}},
                       allow_unverified_provenance=True, **kw)
    assert vr.validate(current, **{**kw, "expect_trained": False, "expect_checkpoint": True})
    for key, value in [("n_params", 94_999_999_999), ("top_k", 256),
                       ("expert_bank_bits", {"2": 144}), ("revision", "main")]:
        assert vr.validate({**r, "fixture": {**r["fixture"], key: value}}, **kw)
    for key, value in [("decoding", "scripted"), ("parser", mdb.TOOL_PARSER),
                       ("cases", cases[:1])]:
        assert vr.validate({**r, "tool_calls": {**r["tool_calls"], key: value}}, **kw)
    partial = {**r["tool_calls"], "cases": cases[:1], "passed": 1, "total": 1}
    assert vr.validate({**r, "tool_calls": partial}, **kw)
    for mutation in ({"tool": "other"}, {"pass": False}, {"call": None}):
        changed = [{**cases[0], **mutation}, *cases[1:]]
        assert vr.validate({**r, "tool_calls": {**r["tool_calls"], "cases": changed}}, **kw)
    cases[0]["call"] = None
    cases[0].update({"pass": False, "violations": cp.violations(None, fx.default_tool_cases()[0]),
                     "tokens": 1, "decode_tok_s": None})
    assert vr.validate(r, **kw)  # stale 4/4
    r["tool_call_pass_rate"] = 0.75
    assert vr.validate(r, **kw)  # stale numerator even when the rate agrees
    r["tool_calls"]["passed"] = 3
    assert vr.validate(r, **kw) == []
    saved = cases[0]["violations"]
    cases[0]["violations"] = ["not the replayed violation"]
    assert vr.validate(r, **kw)
    cases[0]["violations"] = saved
    del cases[0]["call"]
    assert vr.validate(r, **kw)


def test_gate_handles_zero_trials_and_immediate_eos():
    assert vr.tool_errors({"cases": [], "total": 0, "passed": 0}, 0)
    case = {"pass": False, "violations": ["bad call"], "tokens": 2, "decode_tok_s": 0.5}
    tc = {"cases": [case], "total": 1, "passed": 0}
    assert not vr.tool_errors(tc, 0)
    for tokens, rate in ((2, 0), (2, None), (1, 0)):
        case.update(tokens=tokens, decode_tok_s=rate)
        assert vr.tool_errors(tc, 0)


@pytest.mark.parametrize("key,value", [
    ("total", True), ("total", 0), ("total", 2), ("passed", True),
    ("cases", [None]), ("cases", [{"pass": 1, "decode_tok_s": 1}]),
    ("cases", [{"pass": False, "decode_tok_s": 1}]),
    ("cases", [{"pass": True, "decode_tok_s": True}]),
])
def test_tool_gate_requires_consistent_counts_and_typed_results(key, value):
    r = _good_receipt()
    r["tool_calls"][key] = value
    assert vr.validate(r, require_m_series=False, min_tool_pass=0, min_decode_tok_s=0)


def test_validator_gate_rules():
    kw = dict(require_m_series=True, min_tool_pass=1.0, min_decode_tok_s=0.0)
    assert vr.validate(_good_receipt(), **kw) == []
    r = _good_receipt()
    r["env"]["system"] = "Linux"
    assert vr.validate(r, **kw) and not vr.validate(r, **{**kw, "require_m_series": False})
    r = _good_receipt()
    r["provenance"]["verified"] = "mismatch"
    assert any("'match'" in e for e in vr.validate(r, **kw))
    r = _good_receipt()
    r["decode_tok_s"] = 1.0
    assert any("median" in e for e in vr.validate(r, **kw))
    # the env allowlist holds in the gate too, on the validating host
    r = _good_receipt()
    r["env"]["host"] = "some-other-machine"
    assert any("undeclared keys ['host']" in e for e in vr.validate(r, **kw))
    r = _good_receipt()
    del r["env"]
    assert any("env block is missing" in e for e in vr.validate(r, **kw))
    r = _good_receipt()
    r["env"]["mlx"] = None
    assert any("env.mlx version is missing" in e for e in vr.validate(r, **kw))
