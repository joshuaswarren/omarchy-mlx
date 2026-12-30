"""Bit-exact five-value storage and verify arithmetic, no mlx or GPU required."""

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from overlay.tests.omarchy import fv5_ref as fv5
from tests.shader_on_cpu.build import CPU, as_cxx, needs_cpu_runner

SHADER = (Path(__file__).resolve().parents[1] / "overlay/benchmarks/omarchy/glsl/fv5_verify.comp")


def same_bits(actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_canonical_words_and_endian_order():
    w = np.array([[-2, -1, 0, 1, 2], [2, 1, 0, -1, -2]], dtype=np.int8)
    packed = fv5.pack_weights(w)
    assert packed.dtype == np.uint32
    # Reverse order has a different code: 0*1+1*5+2*25+3*125+4*625 = 2930.
    assert packed.astype("<u4").tobytes() == bytes.fromhex("720b0000 c2000000")
    np.testing.assert_array_equal(fv5.unpack_weights(packed, 5), w)
    edge = fv5.pack_weights(np.full((2, 13), 2, dtype=np.uint8))
    np.testing.assert_array_equal(edge[:, 0], [5**13 - 1] * 2)


@pytest.mark.parametrize("n,k", [(1, 1), (3, 12), (5, 13), (17, 14), (2, 25), (7, 26), (9, 27), (3, 4097)])
def test_pack_roundtrip_aligned_and_partial_rows(n, k):
    rng = np.random.default_rng(seed=k)
    w = rng.integers(-2, 3, size=(n, k * 2), dtype=np.int8)[:, ::2]
    packed = fv5.pack_weights(w)
    assert packed.shape == (n, (k + 12) // 13)
    assert packed.nbytes == 4 * packed.shape[0] * packed.shape[1]
    # An independent polynomial oracle, including every final partial word.
    expect = [[sum((int(v) + 2) * 5**i for i, v in enumerate(row[start:start+13]))
               for start in range(0, k, 13)] for row in w]
    np.testing.assert_array_equal(packed, expect)
    decoded = fv5.unpack_weights(packed, k)
    assert decoded.dtype == np.int8
    np.testing.assert_array_equal(decoded, w)
    np.testing.assert_array_equal(fv5.pack_weights(decoded), packed)


def test_single_vector_and_explicit_m1_have_matching_bits_and_distinct_shapes():
    w = np.array([[-2, 1, 0, 2, -1], [2, 0, 1, 1, 0]], np.int8)
    x = np.array([5, -2, 3, 5, 0], np.float32)
    p = fv5.pack_weights(w)
    actual = fv5.gemv(p, 5, x)
    batched = fv5.gemv(p, 5, x[None, :])
    assert actual.shape == (2,)
    assert batched.shape == (1, 2)
    same_bits(actual, x @ w.astype(np.float32).T)
    same_bits(batched[0], actual)


@pytest.mark.parametrize("bad,error", [
    (np.empty((0, 13), np.int8), ValueError), (np.empty((1, 0), np.int8), ValueError),
    (np.array([1]), ValueError), (np.zeros((1, 1, 1), np.int8), ValueError),
    (np.array([[3]], np.int8), ValueError), (np.array([[-3]], np.int64), ValueError),
    (np.array([[2**64-1]], np.uint64), ValueError), (np.array([[1.0]], np.float32), TypeError),
    (np.array([[False]]), TypeError),
])
def test_pack_rejects_invalid_shapes_values_and_dtypes(bad, error):
    with pytest.raises(error):
        fv5.pack_weights(bad)


@pytest.mark.parametrize("k,error", [(0, ValueError), (-1, ValueError), (True, TypeError),
                                     (np.bool_(False), TypeError), (1.0, TypeError), (2**32, ValueError)])
def test_packed_rejects_invalid_logical_width(k, error):
    with pytest.raises(error):
        fv5.unpack_weights(np.zeros((1, 1), np.uint32), k)


@pytest.mark.parametrize("bad,k,error,match", [
    ([0], 1, TypeError, "uint32"), (np.zeros(1, np.uint32), 1, ValueError, "shape"),
    (np.empty((0, 1), np.uint32), 1, ValueError, "shape"),
    (np.empty((1, 0), np.uint32), 13, ValueError, "shape"),
    (np.zeros((1, 1), np.uint32), 14, ValueError, "shape"),
    (np.array([[5**13]], np.uint32), 13, ValueError, "radix-5 range"),
    (np.array([[2**32-1]], np.uint32), 13, ValueError, "radix-5 range"),
    (np.array([[0, 5]], np.uint32), 14, ValueError, "tail padding"),
])
def test_unpack_and_gemv_reject_noncanonical_or_misshaped_storage(bad, k, error, match):
    with pytest.raises(error, match=match):
        fv5.unpack_weights(bad, k)
    with pytest.raises(error, match=match):
        fv5.gemv(bad, k, np.zeros(k, np.float32))
    with pytest.raises(error, match=match):
        fv5.prepare_verify(bad, k, np.zeros(k, np.float32))


@pytest.mark.parametrize("x,error", [
    (np.zeros((0, 1), np.float32), ValueError), (np.zeros((17, 1), np.float32), ValueError),
    (np.zeros((1, 2), np.float32), ValueError), (np.zeros((1, 1, 1), np.float32), ValueError),
    (np.array(1, np.float32), ValueError), (np.array([1], np.float16), TypeError),
    (np.array([1], np.float64), TypeError),
    (np.array([np.nan], np.float32), ValueError), (np.array([-np.inf], np.float32), ValueError),
])
def test_gemv_rejects_invalid_activation_contract(x, error):
    for verify in (fv5.gemv, fv5.prepare_verify):
        with pytest.raises(error):
            verify(np.array([[2]], np.uint32), 1, x)


@pytest.mark.parametrize("indices,error", [([-1], ValueError), ([1], ValueError),
    (np.array([2**64-1], np.uint64), ValueError), (np.array([], np.int32), ValueError),
    ([[0]], ValueError), (np.array(0), ValueError), ([0.0], TypeError), ([True], TypeError)])
def test_gemv_rejects_invalid_gather(indices, error):
    for verify in (fv5.gemv, fv5.prepare_verify):
        with pytest.raises(error):
            verify(np.array([[2]], np.uint32), 1, np.array([1], np.float32), rows=indices)


def test_prepare_verifies_index_span_before_reading_words():
    virtual = np.broadcast_to(np.uint32(0), (2, 2**31))
    with pytest.raises(ValueError, match="uint32 indexing"):
        fv5.prepare_verify(virtual, 1 + 13 * (2**31 - 1), np.empty((0,), np.float32))
    # A valid K per row, but too many packed rows to address in one dispatch.
    virtual = np.broadcast_to(np.uint32(0), (2**31, 2))
    with pytest.raises(ValueError, match="uint32 indexing"):
        fv5.prepare_verify(virtual, 14, np.zeros(14, np.float32))


def test_prepare_stages_contiguous_bindings_and_default_gather():
    packed = fv5.pack_weights(np.zeros((66, 15), np.int8))[::2]
    x = np.zeros((2, 30), np.float32)[:, ::2]
    dispatch = fv5.prepare_verify(packed, 15, x)
    assert dispatch.push_constants == (15, 2, 33, 33)
    assert dispatch.output_shape == (2, 33)
    assert dispatch.workgroups == (2, 1, 1)
    for binding in (dispatch.weights, dispatch.activations, dispatch.row_indices):
        assert binding.flags.c_contiguous
    np.testing.assert_array_equal(dispatch.weights, packed)
    np.testing.assert_array_equal(dispatch.activations, x)
    np.testing.assert_array_equal(dispatch.row_indices, np.arange(33, dtype=np.uint32))


def inputs(m):
    k = (1, 12, 13, 14, 25, 26, 27, 129)[(m - 1) % 8]
    rng = np.random.default_rng(1234 + m)
    weights = rng.integers(-2, 3, size=(65, k), dtype=np.int8)
    # Dyadic activation values keep products and sums exact for any FP32 reduction order.
    x = rng.integers(-32, 33, size=(m, k)).astype(np.float32) / np.float32(16)
    # Unsorted duplicates, last physical row, and a partial final workgroup.
    indices = np.concatenate(([64, 0, 64], rng.integers(0, 65, size=32))).astype(np.uint32)
    expected = x @ weights[indices].astype(np.float32).T
    return fv5.pack_weights(weights), x, indices, expected


@pytest.mark.parametrize("m", range(1, 17))
def test_cpu_gather_verification_matches_dense_fp32_for_all_m(m):
    packed, x, indices, expected = inputs(m)
    same_bits(fv5.gemv(packed, x.shape[1], x, rows=indices), expected)


@pytest.fixture(scope="module")
def shader_program(tmp_path_factory):
    d = tmp_path_factory.mktemp("fv5_shader")
    (d / "fv5_verify.inc").write_text(as_cxx(SHADER.read_text()))
    exe = d / "run"
    subprocess.run(["c++", "-std=c++20", "-O1", "-ffp-contract=off", "-I", str(d), "-I", str(CPU),
                    str(CPU / "fv5_verify.cpp"), "-o", str(exe)], check=True, timeout=75)
    return exe


@pytest.fixture(scope="module")
def shader_runner(shader_program):
    def run(packed, x, indices):
        call = fv5.prepare_verify(packed, x.shape[-1], x, rows=indices)
        data = struct.pack("<4I", *call.push_constants)
        data += (call.weights.astype("<u4").tobytes() + call.activations.astype("<f4").tobytes()
                 + call.row_indices.astype("<u4").tobytes())
        out = subprocess.run([str(shader_program)], input=data, capture_output=True, timeout=15)
        assert out.returncode == 0, out.stderr.decode()
        return np.frombuffer(out.stdout, dtype="<f4").reshape(call.output_shape)
    return run


@needs_cpu_runner
@pytest.mark.parametrize("header,message", [
    ((0, 1, 1, 1), b"invalid FV5 dispatch dimensions"),
    ((1, 0, 1, 1), b"invalid FV5 dispatch dimensions"),
    ((1, 17, 1, 1), b"invalid FV5 dispatch dimensions"),
    ((1, 1, 0, 1), b"invalid FV5 dispatch dimensions"),
    ((1, 1, 1, 0), b"invalid FV5 dispatch dimensions"),
    ((2**31, 2, 1, 1), b"exceeds uint32 indexing"),
    ((14, 1, 2**31, 1), b"exceeds uint32 indexing"),
    ((1, 2, 1, 2**31), b"exceeds uint32 indexing"),
])
def test_shader_fixture_rejects_invalid_header_without_dispatch(header, message, shader_program):
    out = subprocess.run([str(shader_program)], input=struct.pack("<4I", *header),
                         capture_output=True, timeout=15)
    assert out.returncode == 2 and not out.stdout
    assert message in out.stderr


@needs_cpu_runner
@pytest.mark.parametrize("m", range(1, 17))
def test_vulkan_shader_on_cpu_matches_dense_fp32_for_all_m(m, shader_runner):
    packed, x, indices, expected = inputs(m)
    same_bits(shader_runner(packed, x, indices), expected)


@needs_cpu_runner
def test_vulkan_and_cpu_preserve_fp32_accumulation_order(shader_runner):
    # Cancellation crosses word boundaries. A reassociation would preserve the lost 1.
    w = np.ones((1, 15), dtype=np.int8)
    p = fv5.pack_weights(w)
    x = np.zeros((2, w.shape[1]), np.float32)
    x[0, [0, 12, 13, 14]] = [2**24, 1, -2**24, 0.5]
    x[1, [0, 12, 13, 14]] = [2**24, -2**24, 1, -0.5]
    expected = np.array([[0.5], [0.5]], np.float32)
    same_bits(fv5.gemv(p, w.shape[1], x), expected)
    same_bits(shader_runner(p, x, np.array([0], np.uint32)), expected)


@needs_cpu_runner
def test_fractional_inputs_match_ordered_scalar_fp32_oracle(shader_runner):
    rng = np.random.default_rng(199)
    w = rng.integers(-2, 3, size=(4, 41), dtype=np.int8)
    x = rng.standard_normal((16, 41), dtype=np.float32) * np.float32(0.31)
    rows = np.array([1, 3, 1], np.uint32)
    expected = np.zeros((16, 3), np.float32)
    for r, vector in enumerate(x):
        for col, idx in enumerate(rows):
            value = np.float32(0)
            for activation, digit in zip(vector, w[idx], strict=True):
                value = np.float32(value + np.float32(activation * np.float32(digit)))
            expected[r, col] = value
    p = fv5.pack_weights(w)
    same_bits(fv5.gemv(p, x.shape[1], x, rows=rows), expected)
    same_bits(shader_runner(p, x, rows), expected)


@needs_cpu_runner
def test_gather_at_model_scale_k_with_a_tail(shader_runner):
    k = 4097
    rng = np.random.default_rng(365)
    weights = rng.integers(-2, 3, size=(4, k), dtype=np.int8)
    x = rng.integers(-8, 9, size=(16, k)).astype(np.float32)
    rows = np.array([3, 0, 3], np.uint32)
    expected = x @ weights[rows].astype(np.float32).T
    packed = fv5.pack_weights(weights)
    same_bits(fv5.gemv(packed, k, x, rows=rows), expected)
    same_bits(shader_runner(packed, x, rows), expected)


def test_vulkan_shader_compiles_and_validates_spirv(tmp_path):
    compiler = shutil.which("glslc") or shutil.which("glslangValidator")
    validator = shutil.which("spirv-val")
    if not compiler or not validator:
        pytest.skip("requires a GLSL compiler and spirv-val")
    out = tmp_path / "fv5.spv"
    args = ["-O", "--target-env=vulkan1.3"] if Path(compiler).name == "glslc" else [
        "-V", "-Os", "--target-env", "vulkan1.3",
    ]
    subprocess.run([compiler, *args, str(SHADER), "-o", str(out)], check=True, timeout=15)
    subprocess.run([validator, "--target-env", "vulkan1.3", str(out)], check=True, timeout=15)
