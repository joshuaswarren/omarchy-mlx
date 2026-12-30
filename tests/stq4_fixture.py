# SPDX-License-Identifier: Apache-2.0
"""Offline PAIR1-w16-v1 K4 encoder for the G24 micro-model expert banks.

Each 16x16 tile is a circular path of 128 bytes. Adjacent bytes select
one pair of weights, not two independent affine Q4 values. Layout and
binary16 arithmetic follow backend/omarchy/shaders/exl3_decode.comp.
"""

import numpy as np


def _codebook():
    def half_sum(bits):
        lo = bits.astype(np.uint16).view(np.float16)
        hi = (bits >> 16).astype(np.uint16).view(np.float16)
        return ((lo + hi) * np.float16(4096)).astype(np.float32)

    h = np.arange(65536, dtype=np.uint32) * np.uint32(0xE2C7FC0D)
    rotated = (h << 19) | (h >> 13)
    return np.stack((half_sum(h & 0x8F408FA0), half_sum(rotated & 0x8F118FC9)), axis=-1).reshape(256, 256, 2)


_PAIRS = _codebook()
# permOf: thread high/low bits, then column half, row half, row parity.
_PERM = np.arange(256).reshape(2, 4, 2, 2, 8).transpose(4, 1, 3, 0, 2).ravel()
_H = np.array([[(-1) ** (i & j).bit_count() for i in range(128)] for j in range(128)],
              dtype=np.float32) / np.sqrt(np.float32(128))


def _hadamard(bank):
    e, k, n = bank.shape
    blocks = bank.reshape(e, k // 128, 128, n // 128, 128).swapaxes(2, 3)
    return (_H @ blocks @ _H).swapaxes(2, 3).reshape(bank.shape)


def pack(weights):
    """Return packed uint16 trellises and FP16 input/output scale vectors.

    Input is [expert, out, in]. Pad the micro model's 64-wide axes to H128;
    the caller crops after reconstruction and counts the padding as storage.
    """
    e, out_dim, in_dim = weights.shape
    bank = np.pad(weights.transpose(0, 2, 1), ((0, 0), (0, -in_dim % 128), (0, -out_dim % 128)))
    _, k, n = bank.shape
    scale = np.sqrt(np.mean(bank ** 2, axis=(1, 2))) / _PAIRS.std()
    scale = np.maximum(scale, np.finfo(np.float16).tiny).astype(np.float16)
    transformed = _hadamard(bank) / scale[:, None, None]
    tiles = transformed.reshape(e, k // 16, 16, n // 16, 16).swapaxes(2, 3).reshape(-1, 256)
    pairs = tiles[:, _PERM].reshape(-1, 128, 2)

    # Greedy nearest successor; close the loop by minimizing the joint
    # distortion of the last and first pair over all possible final bytes.
    path = np.zeros(pairs.shape[:2], dtype=np.uint8)
    for i in range(128):
        candidates = _PAIRS[path[:, i - 1]]
        cost = ((candidates[:, :, 0] - pairs[:, i, 0, None]) ** 2
                + (candidates[:, :, 1] - pairs[:, i, 1, None]) ** 2)
        if i == 127:
            first = _PAIRS[:, path[:, 0]].transpose(1, 0, 2)
            cost += np.sum((first - pairs[:, :1]) ** 2, axis=-1)
        path[:, i] = cost.argmin(axis=1)
    # Decoder consumes each little-endian uint32 word most-significant byte first.
    words = path.reshape(e, -1, 4)[:, :, ::-1].copy().view(np.uint16).reshape(e, -1)
    return words, np.repeat(scale[:, None], k, axis=1), np.ones((e, n), dtype=np.float16)


def unpack_reference(words, suh, svh):
    """Offline inverse for the upstream CPU development wheel (no Vulkan op)."""
    e, k = suh.shape
    n = svh.shape[1]
    path = words.view(np.uint8).reshape(-1, 4)[:, ::-1].reshape(-1, 128)
    pairs = _PAIRS[np.roll(path, 1, axis=1), path]
    tiles = np.empty((len(path), 256), dtype=np.float32)
    tiles[:, _PERM] = pairs.reshape(-1, 256)
    bank = tiles.reshape(e, k // 16, n // 16, 16, 16).swapaxes(2, 3).reshape(e, k, n)
    return _hadamard(bank) * suh[:, :, None] * svh[:, None, :]


def reference_gather_mm(x, bank, *, rhs_indices, sorted_indices=False):
    """BF16 expert oracle for Inkling's two RHS-only gather shapes.

    Upstream CPU GatherMM supports FP32 only. Select the expert matrices
    explicitly, then let batched matmul broadcast over the top-k axis.
    """
    import mlx.core as mx

    assert mx.default_device() == mx.cpu and bank.ndim == 3
    return mx.matmul(x, mx.take(bank, rhs_indices, axis=0))


def reference_decode(t, u, v, k, n, bits, table, *, out_dtype, stream):
    """Test-only replacement for the missing upstream CPU primitive."""
    import mlx.core as mx

    assert mx.default_device() == mx.cpu
    assert (k, n, bits, table, stream) == (128, 128, 4, 'pair1-w16-v1', mx.gpu)
    bank = unpack_reference(*(np.asarray(x)[None, :] for x in (t, u, v)))
    return mx.array(bank[0], dtype=out_dtype)
