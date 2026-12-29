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

import ctypes
import json
import platform
import socket
import subprocess
import sys
from pathlib import Path
from threading import Event, current_thread, main_thread
from types import SimpleNamespace

import pytest

HERE = Path(__file__).parent / "moe-decode-bench"
sys.path.insert(0, str(HERE))

import moe_decode_bench as mdb  # noqa: E402
import moe_fixture as fx  # noqa: E402
import moe_memory as mem  # noqa: E402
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
                                fixture={}, prompt={}, provenance={}, env={})
    assert mdb.validate_receipt_shape(receipt) == []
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


# -- Apple Silicon memory --------------------------------------------------


def test_expert_snapshot_uses_the_three_banks_in_every_layer(monkeypatch):
    cfg = fx.FixtureConfig(layers=2, experts=2, top_k=1, dim=32, ffn=64)

    class Bank(((ctypes.c_float * cfg.dim) * cfg.ffn) * cfg.experts):
        def __dlpack_device__(self):
            return (self.device, 0)

    def layer(device):
        banks = [Bank() for _ in range(3)]
        for bank in banks:
            bank.device = device
        mlp = SimpleNamespace(**{name: SimpleNamespace(weight=w) for name, w in
                                 zip(("gate_proj", "up_proj", "down_proj"), banks)})
        return SimpleNamespace(block_sparse_moe=SimpleNamespace(switch_mlp=mlp))

    calls = []

    def query(address, length, page_size):
        assert address % page_size == 0
        calls.append(length)
        # One whole projection, not an entire expert, was paged out.
        flag = 0xA0 if len(calls) == 5 else 0x81
        return bytes([flag]) * ((length + page_size - 1) // page_size)

    monkeypatch.setattr(mem, "_mincore", query)
    model = SimpleNamespace(layers=[layer(8), layer(1)])
    rows = mem.expert_residency(model, cfg)
    assert len(calls) == 6
    assert [(r["layer"], r["expert"], r["tier"]) for r in rows] == [
        (0, 0, "VRAM"), (0, 1, "VRAM"), (1, 0, "swap"), (1, 1, "swap")]
    assert rows[2]["paged_out_bytes"] == 8192 and rows[2]["resident_bytes"] == 16384
    assert all(r["weight_bytes"] == 24576 for r in rows)
    assert mem.expert_residency(model, cfg)[2]["tier"] == "RAM"
    model.layers[0].block_sparse_moe.switch_mlp.down_proj.weight.device = 1
    with pytest.raises(mem.MeasurementError, match="mixed"):
        mem.expert_residency(model, cfg)


def test_shared_boundary_pages_only_count_the_expert_overlap():
    flags = bytes([1, 0x20, 1])
    assert mem._paged_bytes(flags, 1024, 16384, 16384) == 1024
    assert mem._paged_bytes(flags, 17408, 16384, 16384) == 15360
    assert mem._paged_bytes(flags, 0, 16384, 16384) == 0
    for unknown in (0, 0x80, 0x21):
        with pytest.raises(mem.MeasurementError, match="indeterminate"):
            mem._paged_bytes(bytes([unknown]), 0, 1, 4096)


def _vm_text(active=524288, page_size=16384):
    return f"""Mach Virtual Memory Statistics: (page size of {page_size} bytes)
Pages active:                         {active}.
Pages wired down:                     196608.
Pages stored in compressor:           312456.
Pages occupied by compressor:          65536.
Swapouts:                             123456.
"""


def test_48_gib_peak_uses_an_in_run_vm_stat_sample_and_independent_kernel_level(monkeypatch):
    observed = Event()

    def read(*cmd):
        if cmd == ("sysctl", "-n", "hw.memsize"):
            return "51539607552\n"
        if cmd == ("vm_stat",):
            return _vm_text(1 if current_thread() is main_thread() else 524288)
        assert cmd == ("sysctl", "-n", "kern.memorystatus_vm_pressure_level")
        if current_thread() is main_thread():
            return "4"
        observed.set()
        return "1"

    monkeypatch.setattr(mem, "_read", read)
    monkeypatch.setattr(mem.os, "sysconf", lambda key: 16384)
    with mem.sample_pressure() as peak:
        assert observed.wait(5)
    assert peak["samples"] >= 3 and peak["peak_level"] == "critical"
    assert peak["physical_bytes"] == 48 << 30
    assert peak["peak_bytes"] == 12 << 30 and peak["peak_percent"] == 25
    assert peak["peak_vm_stat"] == {"Pages active": 524288, "Pages wired down": 196608,
                                    "Pages occupied by compressor": 65536}
    assert mem._valid_pressure(peak)


def test_bad_or_failed_native_probes_never_become_zero_pressure(monkeypatch):
    for text in (_vm_text(-1), _vm_text(page_size=4096), _vm_text() + "Pages active: 1.",
                 _vm_text().replace("Pages wired down:", "Unknown:"), ""):
        with pytest.raises(mem.MeasurementError):
            mem._vm_stat(text, 16384)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("vm_stat", 2)

    monkeypatch.setattr(mem.subprocess, "run", timeout)
    with pytest.raises(mem.MeasurementError, match="vm_stat"):
        mem._read("vm_stat")


def test_mac_receipt_gate_checks_coverage_tiers_and_pressure():
    kw = dict(require_m_series=True, min_tool_pass=1, min_decode_tok_s=0)
    assert not vr.validate(_good_receipt(), require_memory_gib=48, **kw)
    assert vr.validate(_good_receipt(), require_memory_gib=64, **kw)
    linux = _good_receipt()
    linux["env"]["system"] = "Linux"
    assert vr.validate(linux, require_memory_gib=48, **{**kw, "require_m_series": False})
    for mutate in (
        lambda m: m.pop("expert_residency"),
        lambda m: m["expert_residency"].pop(),
        lambda m: m["expert_residency"][1].update(expert=0),
        lambda m: m["expert_residency"][0].update(layer=False),
        lambda m: m["expert_residency"][0].update(tier="SSD"),
        lambda m: m["expert_residency"][0].update(tier="swap"),
        lambda m: m["expert_residency"][0].update(paged_out_bytes=1),
        lambda m: m.pop("peak_unified_memory_pressure"),
        lambda m: m["peak_unified_memory_pressure"].update(samples=1),
        lambda m: m["peak_unified_memory_pressure"].update(sample_interval_ms=0),
        lambda m: m["peak_unified_memory_pressure"].update(peak_level="low"),
        lambda m: m["peak_unified_memory_pressure"].update(peak_percent=50),
        lambda m: m["peak_unified_memory_pressure"]["peak_vm_stat"].update({"Pages active": 0}),
    ):
        receipt = _good_receipt()
        mutate(receipt["memory"])
        assert vr.validate(receipt, **kw)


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
