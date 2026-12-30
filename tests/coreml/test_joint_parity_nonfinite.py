"""Joint parity must not certify decisions from NaN or infinite tensors."""

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "overlay" / "tools"

TOKEN = "joint_token_logits"
DURATION = "joint_duration_logits"


@pytest.fixture
def paired_traces(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    joint = ModuleType("coreml.vulkan_joint")
    joint.run_joint = None  # avoid importing the model loader; the runner is injected below
    monkeypatch.setitem(sys.modules, "coreml.vulkan_joint", joint)
    spec = importlib.util.spec_from_file_location(
        "_joint_comparison_under_test", TOOLS / "coreml" / "compare_vulkan_joint_golden.py",
    )
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    capture = tmp_path / "capture"
    capture.mkdir()
    package = tmp_path / "package.mlpackage"
    arrays = {key: np.ones(shape, dtype=dtype) for key, (shape, dtype) in comparison._KEYS.items()}
    for key in (TOKEN, DURATION):
        arrays[key][0, 0] = 3  # both recorded decisions select index zero
    actual = {key: arrays[key].copy() for key in (TOKEN, DURATION)}
    paths = {key: f"{key}.npy" for key in arrays}
    traces = [{"index": idx, "token_id": 0, "duration_index": 0, "tensor_paths": paths} for idx in range(16)]
    index = json.dumps({"schema": "parakeet-tdt-tensors/1", "limit": 16, "traces": traces}).encode()

    def load_manifest(_):
        snapshots = {"tdt_tensors.json": index}
        for key, array in arrays.items():
            with io.BytesIO() as buf:
                np.save(buf, array, allow_pickle=False)
                snapshots[paths[key]] = buf.getvalue()
        entries = {name: hashlib.sha256(raw).hexdigest() for name, raw in snapshots.items()}
        return entries, snapshots, "fixture-manifest"

    counts = comparison._EXPECTED_CAPTURE_COUNTS
    validation = json.dumps(dict(counts, manifest_hashes_valid=True)).encode()
    (capture / "validation.json").write_bytes(validation)
    (tmp_path / "receipt.json").write_text(json.dumps({
        "model_revision": "fixture-model",
        "capture": "ane",
        "compute_units_requested": "ane",
        "backend_claim": "synthetic fixture",
        "counts": counts,
        "capture_sha256": {
            "manifest.sha256": "fixture-manifest",
            "validation.json": hashlib.sha256(validation).hexdigest(),
        },
    }), encoding="utf-8")
    monkeypatch.setattr(comparison, "_load_manifest", load_manifest)
    monkeypatch.setattr(comparison, "ReferenceLock", SimpleNamespace(
        load=lambda: SimpleNamespace(model_revision="fixture-model"),
    ))
    mlx = ModuleType("mlx")
    mx = ModuleType("mlx.core")
    mlx.core = mx
    mx.array = np.asarray
    mx.eval = lambda *_: None
    mx.device_info = lambda: {}
    mx.__version__ = "offline-fixture"
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    dispatches = []

    def run_joint(*_, **__):
        dispatches.append(True)
        return SimpleNamespace(token_logits=actual[TOKEN], duration_logits=actual[DURATION])

    monkeypatch.setattr(comparison, "run_joint", run_joint)
    return SimpleNamespace(comparison=comparison, capture=capture, package=package,
                           golden=arrays, actual=actual, dispatches=dispatches)


@pytest.mark.parametrize(("key", "bad"), [(TOKEN, np.nan), (TOKEN, np.inf), (DURATION, -np.inf)])
def test_runtime_nonfinite_logits_refuse_even_if_argmax_matches(paired_traces, key, bad):
    comparison = paired_traces.comparison
    paired_traces.actual[key][0, 0 if bad != -np.inf else 1] = bad
    assert paired_traces.actual[key].argmax() == 0
    with pytest.raises(comparison.ComparisonError, match=f"runtime {key}.*non-finite"):
        comparison.compare(paired_traces.capture, paired_traces.package)


@pytest.mark.parametrize("key", [TOKEN, DURATION, "joint_encoder_frame", "joint_decoder_state"])
def test_nonfinite_native_capture_refuses_before_dispatch(paired_traces, key):
    comparison = paired_traces.comparison
    paired_traces.golden[key][0, 0] = np.nan
    with pytest.raises(comparison.ComparisonError, match=f"captured {key}.*non-finite"):
        comparison.compare(paired_traces.capture, paired_traces.package)
    assert not paired_traces.dispatches


def test_finite_captured_decisions_still_qualify(paired_traces):
    result = paired_traces.comparison.compare(paired_traces.capture, paired_traces.package)
    assert len(paired_traces.dispatches) == 16
    assert result["parity_verdict"]["captured_joint_decisions_exact"] is True
    assert result["parity_verdict"]["full_tensor_bit_exact"] is True
    assert result["aggregate"]["duration_logits"]["max_absolute_error"] == 0


def test_cli_does_not_write_a_receipt_for_nonfinite_results(paired_traces, tmp_path, monkeypatch, capsys):
    paired_traces.actual[TOKEN][0, 0] = np.nan
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["compare_vulkan_joint_golden.py", "--capture-dir",
                                      str(paired_traces.capture), "--package", str(paired_traces.package),
                                      "--output", str(output)])
    with pytest.raises(SystemExit) as refused:
        paired_traces.comparison.main()
    assert refused.value.code == 2
    assert "runtime joint_token_logits" in capsys.readouterr().err
    assert not output.exists()
