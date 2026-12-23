# SPDX-License-Identifier: MIT
"""A request-local projection of the drafter head. The verifier always scores every token."""

import struct
from pathlib import Path

import mlx.core as mx


def _static_ids(path, vocab_size):
    if path == 'auto':
        return range(min(32768, vocab_size))
    # Project Maya data/draft-vocab-ik2mini.bin: raw little-endian int32 token ids.
    data = Path(path).read_bytes()
    if not data or len(data) % 4:
        raise ValueError('Expected a nonempty file of int32 draft token IDs')
    ids = dict.fromkeys(t for t, in struct.iter_unpack('<i', data))
    if min(ids) < 0 or max(ids) >= vocab_size:
        raise ValueError('Draft vocabulary contains an ID outside the target vocabulary')
    return list(ids)


class DraftShortlist:
    def __init__(self, head, valid_vocab, path='auto', *, dynamic=4096):
        self.head = head
        self.valid_vocab = min(valid_vocab, head.weight.shape[0])
        static = _static_ids(path, self.valid_vocab)
        self.id_set = set(static)
        self.capacity = min(len(static) + dynamic, self.valid_vocab)
        self.rows = {}
        self.full = len(static) == self.valid_vocab
        if self.full:
            return
        ids = mx.arange(len(static), dtype=mx.int32) if path == 'auto' else mx.array(static, mx.int32)
        self.ids = mx.zeros(self.capacity, mx.int32)
        self.ids[:len(static)] = ids
        for name in ('weight', 'scales', 'biases', 'bias'):
            src = getattr(head, name, None)
            if src is not None:
                rows = mx.zeros((self.capacity, *src.shape[1:]), src.dtype)
                rows[:len(static)] = src[ids]
                self.rows[name] = rows
        mx.eval(self.ids, self.rows)

    def observe(self, tokens):
        if self.full:
            return
        start = len(self.id_set)
        new = []
        for token in tokens:
            if token in self.id_set or not 0 <= token < self.valid_vocab:
                continue
            if len(self.id_set) == self.capacity:
                self.full = True
                self.rows.clear()
                return
            self.id_set.add(token)
            new.append(token)
        if new:
            ids = mx.array(new, mx.int32)
            span = slice(start, start + len(new))
            self.ids[span] = ids
            for name, rows in self.rows.items():
                rows[span] = getattr(self.head, name)[ids]

    def logits_and_ids(self, hidden, full=False):
        if full or self.full:
            return self.head(hidden)[..., :self.valid_vocab], None
        # Only expose populated rows. Never return a filler ID to the selector.
        n = len(self.id_set)
        weight = self.rows['weight'][:n]
        if 'scales' in self.rows:
            logits = mx.quantized_matmul(
                hidden, weight, scales=self.rows['scales'][:n],
                biases=self.rows['biases'][:n] if 'biases' in self.rows else None,
                transpose=True, group_size=self.head.group_size, bits=self.head.bits, mode=self.head.mode,
            )
        else:
            logits = hidden @ weight.T
        if 'bias' in self.rows:
            logits = logits + self.rows['bias'][:n]
        return logits, self.ids[:n]
