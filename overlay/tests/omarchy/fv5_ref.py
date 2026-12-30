"""Offline reference for the five-value packed GEMV benchmark.

This local layout is not an FV5/FV5B checkpoint reader. In each row, a
uint32 word stores up to 13 little-endian radix-5 digits (lane 0 is least
significant), with digit d representing weight d - 2. Unused tail digits
must be zero. Use little-endian uint32 when serializing words. An aligned
row takes 32/13 bits per weight: this is fixed-width, not sub-2-bit coding.
"""

import operator
from dataclasses import dataclass

import numpy as np

DIGITS_PER_WORD = 13
MAX_VERIFY_ROWS = 16
U32_MAX = (1 << 32) - 1


def _words_per_row(k):
    return (k + DIGITS_PER_WORD - 1) // DIGITS_PER_WORD


def _check_span(*dims):
    # Shader indices and push constants are uint32, not host-size integers.
    size = 1
    for d in dims:
        size *= d
    if size > U32_MAX:
        raise ValueError("shape exceeds uint32 indexing")


def pack_weights(weights):
    """Pack a positive [N, K] integer matrix containing only -2 through 2."""
    weights = np.asarray(weights)
    if weights.ndim != 2 or not all(weights.shape):
        raise ValueError("weights must have nonzero shape [N, K]")
    if weights.dtype.kind not in "iu":
        raise TypeError("weights must have integer dtype")
    n, k = weights.shape
    _check_span(k)
    columns = _words_per_row(k)
    _check_span(n, columns)
    if np.any(weights < -2) or np.any(weights > 2):
        raise ValueError("weights must be in [-2, 2]")

    words = np.zeros((n, columns), dtype=np.uint32)
    # One lane at a time, so no power-of-five multiplication reaches 2**32.
    for lane in range(DIGITS_PER_WORD):
        digits = weights[:, lane::DIGITS_PER_WORD].astype(np.int16) + 2
        words[:, :digits.shape[1]] += digits.astype(np.uint32) * (5 ** lane)
    return words


def _checked_packed(words, k):
    if isinstance(k, (bool, np.bool_)):
        raise TypeError("K must be an integer")
    k = operator.index(k)
    if k < 1:
        raise ValueError("K must be positive")
    _check_span(k)
    words = np.asarray(words)
    if words.dtype != np.uint32:
        raise TypeError("packed weights must have uint32 dtype")
    if words.ndim != 2 or not words.shape[0] or words.shape[1] != _words_per_row(k):
        raise ValueError("packed weights must have shape [N, ceil(K/13)] with N > 0")
    _check_span(*words.shape)
    if np.any(words >= 5 ** DIGITS_PER_WORD):
        raise ValueError("packed word is outside the radix-5 range")
    tail = k % DIGITS_PER_WORD
    if tail and np.any(words[:, -1] >= 5 ** tail):
        raise ValueError("tail padding digits must be zero")
    return words, k


def unpack_weights(words, k):
    """Decode canonical words to a dense [N, K] int8 reference matrix."""
    words, k = _checked_packed(words, k)
    _check_span(words.shape[0], k)
    weights = np.empty((words.shape[0], k), dtype=np.int8)
    for lane in range(DIGITS_PER_WORD):
        dst = weights[:, lane::DIGITS_PER_WORD]
        dst[:] = ((words[:, :dst.shape[1]] // (5 ** lane)) % 5).astype(np.int8) - 2
    return weights


def _checked_verify_inputs(words, k, x, rows):
    words, k = _checked_packed(words, k)
    x = np.asarray(x)
    if x.dtype != np.float32:
        raise TypeError("activations must have float32 dtype")
    vector = x.ndim == 1
    if vector:
        x = x[None, :]
    if x.ndim != 2 or not 1 <= x.shape[0] <= MAX_VERIFY_ROWS or x.shape[1] != k:
        raise ValueError("activations must have shape [K] or [M,K] (1 <= M <= 16)")
    _check_span(*x.shape)
    if not np.isfinite(x).all():
        raise ValueError("activations must be finite")

    if rows is not None:
        rows = np.asarray(rows)
        if rows.dtype.kind not in "iu":
            raise TypeError("row indices must have integer dtype")
        if rows.ndim != 1 or not rows.size or np.any(rows < 0) or np.any(rows >= words.shape[0]):
            raise ValueError("row indices must be a nonempty vector within the weight matrix")
    output_rows = words.shape[0] if rows is None else rows.size
    _check_span(x.shape[0], output_rows)
    return words, k, x, rows, output_rows, vector


@dataclass(frozen=True)
class VerifyDispatch:
    """Contiguous shader bindings, in descriptor order 0, 1, 2; output is FP32."""

    weights: np.ndarray
    activations: np.ndarray
    row_indices: np.ndarray

    @property
    def output_shape(self):
        return (self.activations.shape[0], self.row_indices.size)

    @property
    def push_constants(self):
        return (self.activations.shape[1], self.activations.shape[0],
                self.weights.shape[0], self.row_indices.size)

    @property
    def workgroups(self):
        return ((self.row_indices.size + 31) // 32, 1, 1)


def prepare_verify(words, k, x, *, rows=None):
    """Validate and stage inputs for the benchmark shader; do not mutate them after staging.

    The caller must still enforce device-specific limits on descriptor ranges
    and workgroup counts before submitting.
    """
    words, _, x, rows, output_rows, _ = _checked_verify_inputs(words, k, x, rows)
    indices = (np.arange(output_rows, dtype=np.uint32) if rows is None
               else np.ascontiguousarray(rows, dtype=np.uint32))
    return VerifyDispatch(np.ascontiguousarray(words), np.ascontiguousarray(x), indices)


def gemv(words, k, x, *, rows=None):
    """FP32 [M,K] @ selected(W).T, decoding packed words without a dense W.

    A single [K] vector returns [R]; [M,K] returns [M,R] for 1 <= M <= 16.
    `rows` selects a common ordered set of weight rows for all M inputs.
    Repeated indices are valid. Without `rows`, project onto all weight rows.
    Each output accumulates left-to-right with separate FP32 multiply and add.
    """
    words, k, x, rows, output_rows, vector = _checked_verify_inputs(words, k, x, rows)
    out = np.zeros((x.shape[0], output_rows), dtype=np.float32)
    for word, base in enumerate(range(0, k, DIGITS_PER_WORD)):
        code = words[:, word].copy() if rows is None else words[rows, word]
        for col in range(base, min(base + DIGITS_PER_WORD, k)):
            weight = (code % 5).astype(np.float32) - 2
            out += x[:, col, None] * weight[None, :]
            code //= 5
    return out[0] if vector else out
