"""G24: BF16 plain decode against the combined speculative + layerwise-quantized
path, in matched ABBA legs (scripts/spec_quant_abba.py)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import REPO, _patched_mlx_lm, _run_patched

SCRIPT = REPO / 'scripts' / 'spec_quant_abba.py'


def test_self_test_needs_no_gpu_or_model():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--self-test'],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'self-test: OK' in result.stdout


def test_decode_clock_excludes_first_token_and_includes_stream_drain(monkeypatch):
    from scripts import spec_quant_abba as bench

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bench.time, 'perf_counter', lambda: clock.now)

    def rows():
        clock.now += 20  # prompt and first token
        yield SimpleNamespace(token=1, from_draft=False)
        for token in (2, 3, 4):
            clock.now += 1
            yield SimpleNamespace(token=token, from_draft=token == 2)

    def drain():
        clock.now += 1

    leg, tokens = bench.time_decode(rows(), 4, drain)
    assert tokens == [1, 2, 3, 4]
    assert leg['ttft_s'] == 20
    assert leg['decode_tokens'] == 3 and leg['decode_s'] == 4
    assert leg['tok_s'] == 0.75 and leg['tokens_from_draft'] == 1


def test_short_decode_cannot_produce_a_rate():
    from scripts.spec_quant_abba import time_decode

    with pytest.raises(ValueError, match='incomplete decode'):
        time_decode(iter([object()]), 4, lambda: None)


def _cycle(prompt, durations):
    return [
        {"arm": arm, "prompt": [prompt], "decode_s": seconds, "decode_tokens": 10,
         "first_token": 3, "decode_sha256": "same"}
        for arm, seconds in zip("ABBA", durations)
    ]


def test_paired_bootstrap_uses_effective_elapsed_rates_and_timed_exact_matches():
    from scripts.spec_quant_abba import gate, summarize

    # Pairing preserves the 2x ratio even when the second cycle is much slower.
    legs = _cycle(1, [2, 1, 1, 2]) + _cycle(2, [6, 3, 3, 6])
    result = summarize(legs, 1000, 24)
    assert result["ratio_b_over_a_bootstrap"] == {"low": 2, "mean": 2, "high": 2}
    assert result["A"]["effective_tps_bootstrap"]["mean"] == 40 / 16
    assert all(gate(result, True).values())
    assert not all(gate(result, False).values())
    legs[5]["decode_sha256"] = "different"
    result = summarize(legs, 1000, 24)
    assert result["exact_match_bootstrap"] == {"low": 0, "mean": 0.5, "high": 1}
    assert not gate(result, True)["exact_match_parity"]
    legs[5]["decode_sha256"] = "same"
    legs[1]["first_token"] += 1
    assert not gate(summarize(legs, 1000, 24), True)["exact_match_parity"]
    assert not gate(summarize(_cycle(1, [2, 1, 1.01, 2]), 100, 0), True)["speedup_at_least_2x"]


def test_reject_mismatched_cycles(tmp_path):
    from scripts.spec_quant_abba import read_prompts, summarize

    legs = _cycle(1, [1] * 4)
    for change in ({"prompt": [2]}, {"decode_tokens": 9}, {"arm": "A"},
                   {"decode_s": float("nan")}, {"decode_s": 0}):
        with pytest.raises(ValueError):
            summarize([legs[0], {**legs[1], **change}, *legs[2:]], 100, 0)
    with pytest.raises(ValueError, match="distinct"):
        summarize(legs * 2, 100, 0)
    path = tmp_path / 'ids.json'
    for prompts in ([[1]], [[1], [1]], [[1], []], [[1], [128]], [[1], [True]], [[1], [-1]]):
        path.write_text(json.dumps(prompts))
        with pytest.raises(ValueError, match="token IDs"):
            read_prompts(path, 2, 128)


@pytest.mark.parametrize('version', ['0.31.3', '0.32.0'])
def test_combined_abba_writes_matched_legs_cis_and_parity(tmp_path, monkeypatch, version):
    monkeypatch.setenv('MLX_OMARCHY_DFLASH2_KERNELS', '0')
    monkeypatch.setenv('MLX_TEST_UPSTREAM_CPU', '1')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '1')
    site = _patched_mlx_lm(tmp_path, version)
    out = tmp_path / 'g24' / 'result.json'
    _run_patched(f'''
import sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]).parent), {str(REPO / 'overlay/python')!r}, {str(REPO)!r}]
from tests.test_spec_quant_abba import _exercise_installed
_exercise_installed({str(out)!r})
''', site)
    r = json.loads(out.read_text())
    assert r['schema'] == 'spec-quant-abba/4'
    draft = r['config']['draft']
    assert draft['suffix_mode'] == 'calibrated'
    calibration = draft['calibration']
    assert calibration['seconds'] > 0
    assert (calibration['sequences'], calibration['length']) == (32, 32)
    assert r['environment']['provenance']['verified'] == 'match'
    assert [leg['arm'] for leg in r['legs']] == ['A', 'B', 'B', 'A']
    for leg in r['legs']:
        assert leg['ttft_s'] > 0 and leg['decode_tokens'] == 5
        assert leg['tok_s'] == 5 / leg['decode_s']
        if leg['arm'] == 'A':
            assert not leg['verify'] and not leg['tokens_from_draft']
            assert not leg['suffix_calls'] and not leg['neural_calls']
        else:
            verify = leg['verify']
            assert leg['suffix_calls'] and leg['neural_calls']
            assert leg['suffix_calls'] + leg['neural_calls'] == verify['passes']
            assert verify['rows'] > verify['passes'] > 0
            assert verify['stq_projections'] == 3 * verify['passes']
            assert verify['stq_decodes'] > 0
            assert verify['stq_reuses'] > 0
    quant = r['config']['layerwise']['quantization']
    assert quant['model.language_model.layers.0.mlp.experts.down_proj']['bits'] == 3
    assert quant['model.language_model.layers.11.mlp.experts.down_proj']['mode'] == 'pair1-w16-v1'
    assert r['config']['target']['weight_dtype'].endswith('bfloat16')
    assert not r['valid_for_comparison'] and not r['passed']


def _exercise_installed(out):
    """Runs inside the patched wheel. Spy on actual verify calls, not prefill."""
    from contextlib import contextmanager
    from unittest.mock import patch

    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.generate import generate_step
    from mlx_lm.models.inkling2.checkpoint import sanitize

    from scripts import spec_quant_abba as bench
    from tests.stq4_fixture import reference_decode, reference_gather_mm

    assert mx.default_device() == mx.cpu
    # A reconstructed BF16 target and the quantized release use identical
    # expert keys. Only the byte-packed version needs the uint32 view.
    for name, projection in (('w13', 'gate_up_proj'), ('w2', 'down_proj')):
        src = f'model.llm.layers.0.mlp.experts.{name}_weight'
        dst = f'model.language_model.layers.0.mlp.experts.{projection}.weight'
        dense = mx.arange(48).reshape(2, 3, 8).astype(mx.bfloat16)
        assert sanitize(None, {src: dense})[dst] is dense
        packed = dense.astype(mx.uint8)
        raw = sanitize(None, {src: packed})[dst]
        assert raw.dtype == mx.uint32 and mx.array_equal(raw, packed.view(mx.uint32))
    # Validate both input layouts against the stock FP32 gather on small
    # integer-valued data. All sums are exactly representable in BF16.
    bank = mx.arange(24, dtype=mx.float32).reshape(3, 4, 2)
    indices = mx.array([[[2, 0], [0, 1]]], dtype=mx.uint32)
    for slots in (1, 2):
        x = mx.arange(8 * slots, dtype=mx.float32).reshape(1, 2, slots, 1, 4) % 3
        expected = mx.gather_mm(x, bank, rhs_indices=indices)
        actual = reference_gather_mm(x.astype(mx.bfloat16), bank.astype(mx.bfloat16),
                                     rhs_indices=indices)
        assert actual.dtype == mx.bfloat16 and mx.array_equal(actual, expected)
    mx.fast.stq_decode = reference_decode
    mx.gather_mm = reference_gather_mm
    root = Path(out).parent
    dense_path = root / "target"
    dense_path.mkdir(parents=True)
    draft_path = root / "draft"
    draft_path.mkdir()
    build = bench.build_targets
    mixed = None

    def capture(*args):
        nonlocal mixed
        plain, mixed, layout = build(*args)
        # Re-export this fixture with the HF expert keys for the strict
        # local-checkpoint path. No second seed or reference tokens.
        weights = dict(tree_flatten(plain.parameters()))
        for layer in range(plain.args.text.num_hidden_layers):
            for key, proj in (("w13", "gate_up_proj"), ("w2", "down_proj")):
                name = f"model.language_model.layers.{layer}.mlp.experts.{proj}.weight"
                weights[f"model.llm.layers.{layer}.mlp.experts.{key}_weight"] = weights.pop(name)
        mx.save_safetensors(str(dense_path / "model.safetensors"), weights)
        (dense_path / "config.json").write_bytes((args[2] / "A/config.json").read_bytes())
        scope = mixed._omarchy_mixed_verify

        @contextmanager
        def check_verify(stats):
            with scope(stats), patch.object(mx, "gather_qmm", wraps=mx.gather_qmm) as qmm:
                yield
                assert len(qmm.call_args_list) == 2
                assert all(c.kwargs["bits"] == 3 and c.kwargs["group_size"] == 64
                           for c in qmm.call_args_list)

        mixed._omarchy_mixed_verify = check_verify
        return plain, mixed, layout

    calibrate = bench.calibrate_suffix
    inputs = []

    def check_calibration(target):
        assert target is mixed

        class Teacher:
            args = target.args

            def __call__(self, ids):
                inputs.extend(ids.tolist())
                return target(ids)

        suffix, info = calibrate(Teacher())
        rows = np.asarray(inputs, dtype='<u4')
        assert hashlib.sha256(rows.tobytes()).hexdigest() == info["input_sha256"]
        assert np.all(np.sort(rows.reshape(8, 128)) == np.arange(128))
        # No calibration context contains a measured prompt, even as a substring.
        windows = np.lib.stride_tricks.sliding_window_view(rows, len(bench.PROMPT), axis=1)
        assert not np.any(np.all((np.diff(windows, axis=-1) % 128) == 1, axis=-1))

        def frozen(*_):
            raise AssertionError("learned from a warmup or measured leg")

        suffix.learn = frozen
        return suffix, info

    sys.argv = ['spec_quant_abba', '--cycles', '1', '--tokens', '6', '--bootstrap', '200', '--out', out]
    with patch.object(bench, "build_targets", capture), \
            patch.object(bench, "calibrate_suffix", side_effect=check_calibration) as fit:
        assert bench.main() == 0
        fit.assert_called_once()
    # Speculation must preserve the mixed model's own greedy result, irrespective
    # of how much lossy quantization changed it relative to the dense model.
    tokens = [int(t) for t, _ in generate_step(mx.array(bench.PROMPT), mixed, max_tokens=6)]
    digest = hashlib.sha256(np.asarray(tokens[1:], dtype="<u4").tobytes()).hexdigest()
    with open(out) as file:
        for leg in json.load(file)["legs"]:
            if leg["arm"] == "B":
                assert (leg["first_token"], leg["decode_sha256"]) == (tokens[0], digest)

    # The local mode must use the supplied neural drafter on every block,
    # without a fitted suffix table or a truncated draft vocabulary.
    bench.build_drafter(mixed, draft_path)
    prompt_path = root / "prompts.json"
    local = root / "local.json"
    prompt_path.write_text(json.dumps([bench.PROMPT]))
    sys.argv = ['spec_quant_abba', '--cycles', '1', '--tokens', '6', '--bootstrap', '200',
                '--target', str(dense_path), '--bf16-origin', 'native', '--drafter', str(draft_path),
                '--prompt-ids', str(prompt_path), '--out', str(local)]
    with patch.object(bench, "calibrate_suffix", side_effect=AssertionError):
        assert bench.main() == 0
    result = json.loads(local.read_text())
    assert str(root) not in local.read_text()
    assert result["config"]["draft"]["suffix_mode"] == "neural"
    assert result["config"]["draft"]["block_size"] == 8
    assert result["config"]["target"]["bf16_origin"] == "native"
    assert result["config"]["draft"]["vocab"] == mixed.args.text.unpadded_vocab_size
    assert result["config"]["draft"]["calibration"] is None
    assert result["config"]["layerwise"]["B_packed_delta_sha256"]
    assert "native" in result["config"]["target"]["init"]
    assert not result["valid_for_comparison"] and not result["passed"]
    for leg in result["legs"]:
        assert not leg["suffix_calls"]
        assert leg["prompt"] == hashlib.sha256(np.asarray(bench.PROMPT, dtype="<u4").tobytes()).hexdigest()
        if leg["arm"] == "B":
            assert leg["neural_calls"] == leg["verify"]["passes"] > 0
            assert (leg["first_token"], leg["decode_sha256"]) == (tokens[0], digest)
        else:
            assert not leg["neural_calls"]
    cfg = dense_path / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "quantization": {"bits": 4}}))
    with pytest.raises(ValueError, match="dense Inkling"):
        bench.load_dense_pair(dense_path, root)
