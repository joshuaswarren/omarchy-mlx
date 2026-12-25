# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""A decode that leaves the GPU chain must show in the transcribe report.

Audio longer than 30 seconds decodes in chunks, and one chunk can exhaust the
chain's slot budget while the others do not. These tests run the real chunk
loop, routing and `decode_control` check without mlx; only the GPU entry points
are stand-ins.
"""

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "overlay" / "tools"
CLI = TOOLS / "mlx-omarchy-parakeet" / "mlx_omarchy_parakeet.py"
FRAMES = 4
BLANK = 8192


def _module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def tdt(monkeypatch):
    """`coreml.parakeet_tdt` with the default routing environment."""
    monkeypatch.delenv("MLX_OMARCHY_TDT_HOST", raising=False)
    monkeypatch.delenv("MLX_OMARCHY_TDT_CHAIN", raising=False)
    monkeypatch.syspath_prepend(str(TOOLS))
    import coreml.parakeet_tdt as parakeet_tdt

    return parakeet_tdt


@pytest.fixture
def cli(monkeypatch, tdt):
    core = _module(
        monkeypatch, "mlx.core",
        float32=np.float32, int32=np.int32, gpu=None, zeros=np.zeros,
        eval=lambda *_: None, stream=lambda _: contextlib.nullcontext())
    _module(monkeypatch, "mlx", core=core)
    features = SimpleNamespace(
        mel=np.zeros((1, 1)), mask=None, encoder_features=None, encoder_mask=None)
    _module(
        monkeypatch, "coreml.vulkan_mel", CHUNK_SAMPLES=1, trace_snapshot=dict,
        extract_chunk_features=lambda wave, duration_aware: features)
    spec = importlib.util.spec_from_file_location("_parakeet_cli_under_test", CLI)
    module = importlib.util.module_from_spec(spec)
    # dataclass() looks its module up by name.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _config(tdt):
    return tdt.TdtConfig(blank_token_id=BLANK, durations=[0, 1, 2, 3, 4],
                         max_symbols_per_step=10, vocab_size=8193)


def _host_callbacks(tdt):
    """Callbacks that decode every frame as blank."""
    return {
        "run_decoder": lambda token, hidden, cell: tdt.DecoderStep(None, hidden, cell),
        "run_joint": lambda frame, state: tdt.JointDecision(BLANK, 1),
    }


def _decoded(**extra):
    return SimpleNamespace(token_ids=[1], frame_indices=[0], durations=[1],
                           hidden=None, cell=None, **extra)


def _raise(message):
    raise ValueError(message)


def _decode_control_check(cli, tdt, monkeypatch, chain_failures):
    """Decode one chunk per entry; a string makes that chunk's chain fail."""
    outcomes = iter(chain_failures)

    def run_tdt_chain(**_):
        failure = next(outcomes)
        return _decoded(final_frame=FRAMES, slots_used=1) if failure is None else _raise(failure)

    _module(monkeypatch, "coreml.vulkan_tdt_chain", run_tdt_chain=run_tdt_chain)
    callbacks = _host_callbacks(tdt)
    control = SimpleNamespace(
        fused_packed=None, begin_chunk=lambda hidden: None,
        decoder_callback=callbacks["run_decoder"], joint_callback=callbacks["run_joint"])
    runner = SimpleNamespace(cpu_tensor_events=0, run=lambda **_: {
        "encoder_hidden": np.zeros((1, FRAMES, 640), np.float32),
        "encoder_mask": np.ones((1, FRAMES), np.int32),
    })
    lock = SimpleNamespace(tdt=_config(tdt))
    count = len(chain_failures)
    single = count == 1
    chunk = cli._decode_chunks(
        SimpleNamespace(close=lambda: None), runner, control,
        lambda name, snapshot, work: work(), lock, np.zeros(count, np.float32),
        list(range(count)), single, False)
    output, mel, hidden, mask = cli._collect_tdt(chunk, single)
    checks = cli._pin_checks(
        False, {"decode_control": "gpu-chain"},
        SimpleNamespace(nan_count_allowed=0, inf_count_allowed=0),
        output, "", mel, hidden, mask, runner, None, chunk, lock, count, None)
    return next(item for item in checks if item["check"] == "decode_control")


@pytest.mark.parametrize("chain_failures, reason", [
    (["slots", None], "chunk 1 of 2: gpu chain launch failed: slots"),
    ([None, "slots", None], "chunk 2 of 3: gpu chain launch failed: slots"),
    ([None, "slots"], "chunk 2 of 2: gpu chain launch failed: slots"),
    (["slots", "memory"], "chunk 1 of 2: gpu chain launch failed: slots"),
    (["slots"], "gpu chain launch failed: slots"),
])
def test_any_chunk_that_falls_back_fails_the_check(cli, tdt, monkeypatch, chain_failures, reason):
    check = _decode_control_check(cli, tdt, monkeypatch, chain_failures)

    assert check["pass"] is False
    assert check["detail"] == {
        "expected": "gpu-chain", "actual": "host", "fallback_reason": reason}


def test_the_check_passes_when_every_chunk_stays_on_the_chain(cli, tdt, monkeypatch):
    check = _decode_control_check(cli, tdt, monkeypatch, [None, None, None])

    assert check["pass"] is True
    assert check["detail"]["fallback_reason"] is None


def _decode_after_chain_failure(tdt, monkeypatch, run_tdt_loop, **callbacks):
    _module(monkeypatch, "coreml.vulkan_tdt_chain", run_tdt_chain=lambda **_: _raise("slots"))
    _module(monkeypatch, "coreml.vulkan_tdt_loop", run_tdt_loop=run_tdt_loop,
            device_blockers=list)
    return tdt.tdt_decode(
        packed=None, encoder=None, valid_frames=FRAMES, config=_config(tdt),
        initial_hidden=None, initial_cell=None, **callbacks)


def test_the_gpu_loop_reports_why_the_chain_failed(tdt, monkeypatch):
    output = _decode_after_chain_failure(tdt, monkeypatch, lambda **_: _decoded())

    assert output.decode_path == "gpu-loop"
    assert output.fallback_reason == "gpu chain launch failed: slots"


def test_the_host_loop_reports_both_gpu_failures(tdt, monkeypatch):
    monkeypatch.setenv("MLX_OMARCHY_TDT_HOST", "0")
    output = _decode_after_chain_failure(
        tdt, monkeypatch, lambda **_: _raise("memory"), **_host_callbacks(tdt))

    assert output.decode_path == "host"
    assert output.fallback_reason == (
        "gpu chain launch failed: slots; gpu loop launch failed: memory")
