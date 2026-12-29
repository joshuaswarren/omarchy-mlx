# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Exercise Parakeet's encoder and decoder fallbacks without accelerator hardware.

Audio longer than 30 seconds decodes in chunks, and one chunk can exhaust the
chain's slot budget while the others do not. These tests run the real chunk
loop, routing and `decode_control` check without mlx; only the GPU entry points
are stand-ins.
"""

import contextlib
import importlib.metadata
import importlib.util
import json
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


def test_m2_pro_transcribe_falls_back_before_worker_start(cli, tmp_path, monkeypatch, capsys):
    """Run the demo including the real chunk loop, fixture checks and report."""
    import coreml

    compatible = tmp_path / "compatible"
    compatible.write_bytes(b"apple,j416s\0apple,t6020\0")
    monkeypatch.setattr(cli, "_DEVICE_TREE_COMPATIBLE", compatible)
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "aarch64")
    monkeypatch.delenv("MLX_OMARCHY_ANE_DEVICE", raising=False)
    monkeypatch.delenv("MLX_OMARCHY_WHOLE_ENCODER_BUNDLE", raising=False)
    monkeypatch.setenv("MLX_OMARCHY_WHOLE_ENCODER", "1")
    monkeypatch.setenv("MLX_OMARCHY_PK_PREWARM", "off")
    monkeypatch.setenv("MLX_OMARCHY_PK_CACHE_MB", "0")
    monkeypatch.setattr(cli, "_worker_path", lambda: pytest.fail("ANE worker requested"))

    # The large whole bundle is staged only when building a wheel. Bind a
    # minimal H13 manifest to the pin, retaining the shipped libane digest.
    share = tmp_path / "share"
    bundle = share / "bundles" / "parakeet-encoder-whole"
    bundle.mkdir(parents=True)
    manifest = bundle / "manifest.json"
    manifest.write_text(json.dumps({"compiler": {"target": "h13"}, "driver_abi_major": 1}))
    shipped = CLI.parent / "share/mlx-omarchy/parakeet-1/parakeet-runtime-pin.json"
    pin = json.loads(shipped.read_text())
    pin["assets"]["bundles"][bundle.name]["manifest.json"] = cli._sha256_file(manifest)
    monkeypatch.setattr(cli, "_share_dir", lambda: share)
    monkeypatch.setattr(cli, "default_cache_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "_check_runtime_deps", lambda: None)
    monkeypatch.setattr(cli, "verify_cache_with_stamp", lambda *_: (True, []))
    lock = cli.ReferenceLock.load()
    cache = cli._cache_dir(lock)
    fixture = cli._fixture_path(cache)
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"fixture")
    source = cache / "encoder-source" / lock.model_revision / "model.mil"
    source.parent.mkdir(parents=True)
    source.write_text("test MIL")
    pin["encoder_source"]["mil_sha256"] = cli._sha256_file(source)
    expected = pin["e2e"]
    expected["audio_fixture_sha256"] = cli._sha256_file(fixture)
    expected["mel_sha256"] = cli._npy_sha(np.zeros((1, 1)))
    (share / "parakeet-runtime-pin.json").write_text(json.dumps(pin))

    devices = []
    mx = sys.modules["mlx.core"]
    mx.gpu = object()
    mx.set_default_device = devices.append
    mx.__version__, mx.__file__, mx.device_info = "test", str(CLI), dict
    monkeypatch.setattr(importlib.metadata, "distribution",
                        lambda _: SimpleNamespace(locate_file=lambda _: CLI))
    monkeypatch.setattr(cli, "_load_audio", lambda *_: (np.zeros(1), 1, "test", {}))
    _module(monkeypatch, "coreml.vulkan_decoder", load_decoder=lambda _: None)
    _module(monkeypatch, "coreml.vulkan_decoder_step", _WINDOW_SLOTS=6,
            pack_step_weights=lambda *_: None)

    def gpu_runner(mil, root, island):
        assert mil == source and island is None
        return SimpleNamespace(executed=1, gpu_ops=1, ane_ops=0, layers=1,
                               cpu_tensor_events=0, run=lambda **_: {
                                   "encoder_hidden": np.zeros((1, FRAMES, 640), np.float32),
                                   "encoder_mask": np.ones((1, FRAMES), np.int32),
                               })

    encoder = _module(monkeypatch, "coreml.vulkan_encoder", EncoderRunner=gpu_runner)
    monkeypatch.setattr(coreml, "vulkan_encoder", encoder, raising=False)
    _module(monkeypatch, "coreml.vulkan_tdt_chain", run_tdt_chain=lambda **_: SimpleNamespace(
        **expected, hidden=None, cell=None, final_frame=FRAMES, slots_used=1))
    tokenizer = SimpleNamespace(sha256="test", vocab_size=8193)
    monkeypatch.setattr(cli, "_detokenize", lambda *_: (tokenizer, expected["transcript"]))

    out = tmp_path / "out"
    assert cli.main(["transcribe", "-o", str(out), "--repeat", "2"]) == 0
    error = capsys.readouterr().err
    assert error.count("ANE ABI mismatch") == 1
    assert "M2 Pro" in error and "H14" in error and "ABI 2" in error
    assert "H13" in error and "ABI 1" in error and "libane" in error
    assert "falling back" in error and "GPU" in error
    assert devices == [mx.gpu, mx.gpu]
    report = json.loads((tmp_path / "out-r2/transcribe-report.json").read_text())
    assert report["mode"] == "gpu-reference" and report["ane"] is None
    assert report["execution"]["ane_mode"] is False
    assert "encoder_gpu" in {s["stage"] for s in report["stages"]}
    checks = {item["check"] for item in report["verification"]["checks"]}
    assert {"gpu_encoder", "finite_hidden", "decode_control", "cpu_tensor_events",
            "mel_sha256", "token_ids", "transcript"} <= checks
    assert report["transcript"] == expected["transcript"]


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
