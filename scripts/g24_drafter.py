# SPDX-License-Identifier: MIT
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
"""G24: tiny block drafter distilled from a pinned target, trained inside CI.

The DFlash2 drafter for the full-stack ABBA benchmark is a one-layer
pre-LN decoder-only trunk with per-position readout heads over a tied
embedding, trained to predict the CANDIDATE arm's own teacher-forced greedy
argmax on GSM8K train text (never the pinned test questions). One propose
call runs the trunk once and reads every head, matching the DFlash2
contract: a whole suffix block per small-model call, not a token-by-token
draft forward.

Head i is trained on the true-path continuation, so acceptance is
front-loaded (head 1 agrees most often), which is the shape the k=3 verify
window wants. The verifying target still confirms every drafted token, so
the drafter cannot change the decoded distribution - it only decides how
many verify calls the target needs.

Determinism: fixed seed for weight init, shuffles and label order, no
dropout, so one (checkpoint revision, corpus hash, config) trains to one set
of weights on a given device.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

# Fixed shape budget so all three pinned families train inside the CI timeout.
HIDDEN = 256
ATTENTION_HEADS = 4
DRAFT_WIDTH = 3
WINDOW = 64
BATCH = 32
EPOCHS = 3
SEED = 0
LR = 2e-3
TRAIN_SHA = '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
TRAIN_URL = ('https://raw.githubusercontent.com/openai/grade-school-math/'
             '3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl')


class TinyDrafter(nn.Module):
    """One-layer trunk with per-position heads over a tied embedding.

    ``__call__`` returns ``width`` logits tensors [B, T', vocab] (T' =
    T-width+1). Head i reads the hidden state ``width-1-i`` steps before the
    end plus a learned per-head shift, so all heads come from ONE trunk pass.
    """

    def __init__(self, vocab: int, hidden: int = HIDDEN, width: int = DRAFT_WIDTH):
        super().__init__()
        self.vocab = int(vocab)
        self.width = int(width)
        self.att_heads = int(ATTENTION_HEADS)
        self.embed = nn.Embedding(vocab, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(),
                                 nn.Linear(2 * hidden, hidden))
        self.head_shift = mx.zeros((width, hidden))
        self.heads = [nn.Linear(hidden, vocab, bias=False) for _ in range(self.width)]

    def _attend(self, x):
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.split(3, axis=-1)
        hd = C // self.att_heads
        q = q.reshape(B, T, self.att_heads, hd).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.att_heads, hd).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.att_heads, hd).transpose(0, 2, 1, 3)
        mask = mx.tril(1e9 * mx.ones((T, T))) + mx.triu(mx.full((T, T), -1e9), k=1)
        att = mx.softmax((q @ k.transpose(0, 1, 3, 2)) / hd ** 0.5 + mask, axis=-1)
        out = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, C)
        return x + self.proj(out)

    def trunk(self, tokens):
        x = self.embed(tokens)
        x = self._attend(x)
        return x + self.mlp(self.ln2(x))

    def __call__(self, tokens):
        h = self.trunk(tokens)
        w = self.width
        h = h[:, : h.shape[1] - w + 1, :]
        return [head(h + self.head_shift[i]) for i, head in enumerate(self.heads)]


def training_questions():
    """The pinned GSM8K train split; a hash mismatch refuses to train."""
    with urllib.request.urlopen(TRAIN_URL, timeout=60) as response:
        raw = response.read(5_000_000)
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise ValueError('GSM8K training data hash mismatch')
    return [json.loads(line)['question'] for line in raw.decode().splitlines()]


def build_label_windows(tokenizer, questions, prefix_ids):
    """Token windows (prefixed with the benchmark prefix) for labelling."""
    windows = []
    for question in questions:
        ids = (list(prefix_ids) + tokenizer.encode(question, add_special_tokens=False))[:WINDOW + 1]
        if len(ids) >= WINDOW:
            windows.append(ids[:WINDOW])
    return windows


def label_windows(candidate, windows):
    """The candidate's own teacher-forced greedy argmax per window position."""
    from mlx_lm.models.cache import KVCache

    labels = []
    t0 = time.time()
    for i, window in enumerate(windows):
        cache = [KVCache() for _ in candidate.layers]
        logits = candidate(mx.array([window]), cache=cache)
        labels.append(logits[0].argmax(axis=-1).astype(mx.int32).tolist())
        if (i + 1) % 1000 == 0:
            print(f'  distilled labels {i + 1}/{len(windows)} ({time.time() - t0:.0f}s)', flush=True)
    return labels


EVAL_CHUNK = 64


def _block_loss_and_head1_agreement(drafter, xs, ys):
    """CE summed over the block heads, plus head-1 top-1 agreement.

    Chunks rows: logits for one chunk are [chunk, T', vocab], and an
    unchunked holdout pass (10% of the corpus) overflowed Metal's 4 GB
    buffer at llama's vocabulary.
    """
    xs, ys = mx.array(xs), mx.array(ys)
    w = drafter.width
    losses = []
    agree = total = 0
    chunks = 0
    for b in range(0, xs.shape[0] - w + 1, EVAL_CHUNK):
        logits = drafter(xs[b:b + EVAL_CHUNK])
        for i in range(w):
            targets = ys[b:b + EVAL_CHUNK, w - 1 - i: xs.shape[1] - i]
            losses.append(nn.losses.cross_entropy(
                logits[i].reshape(-1, drafter.vocab), targets.reshape(-1), reduction='mean'))
            pred = logits[0].argmax(axis=-1)
            agree += int((pred == ys[b:b + EVAL_CHUNK, w - 1: xs.shape[1]]).sum())
            total += pred.size
        chunks += 1
    if not chunks:
        raise ValueError('agreement batch smaller than the block width')
    return sum(losses) / chunks, agree, total


def train_distillation(candidate, tokenizer, prefix_ids, questions, corpus=None):
    """Train the block drafter on the candidate's greedy choices.

    Returns (drafter, holdout head-1 agreement). ``questions`` is the pinned
    GSM8K train split (hash-checked by the caller); tests may pass tiny
    synthetic ``corpus`` windows instead.
    """
    vocab = int(candidate.model.embed_tokens.weight.shape[0])
    windows = corpus if corpus is not None else build_label_windows(tokenizer, questions, prefix_ids)
    if len(windows) < BATCH + 1:
        raise ValueError('distillation corpus too small')
    labels = label_windows(candidate, windows)
    xs = np.array(windows, dtype=np.int32)
    ys = np.array(labels, dtype=np.int32)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(xs))
    n_eval = max(len(xs) // 10, BATCH)
    eval_idx, train_idx = order[:n_eval], order[n_eval:]

    mx.random.seed(SEED)
    drafter = TinyDrafter(vocab)
    mx.eval(drafter.parameters())
    opt = optim.Adam(learning_rate=LR)

    def loss_fn(m, x, y):
        loss, _, _ = _block_loss_and_head1_agreement(m, x, y)
        return loss

    loss_and_grad = nn.value_and_grad(drafter, loss_fn)
    t0 = time.time()
    step = 0
    for epoch in range(EPOCHS):
        perm = rng.permutation(len(train_idx))
        for b in range(0, len(perm) - BATCH, BATCH):
            idx = [int(train_idx[p]) for p in perm[b:b + BATCH]]
            loss, grads = loss_and_grad(drafter, mx.array(xs[idx]), mx.array(ys[idx]))
            opt.update(drafter, grads)
            mx.eval(drafter.parameters())
            step += 1
            if step % 100 == 0:
                print(f'  distilled step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)',
                      flush=True)
    _, agree, total = _block_loss_and_head1_agreement(drafter, xs[eval_idx], ys[eval_idx])
    score = agree / max(total, 1)
    print(f'  distilled drafter holdout head-1 agreement {score:.3f} ({time.time() - t0:.0f}s)',
          flush=True)
    return drafter, score


class DistilledSuffixDrafter:
    """SuffixDrafter: one trunk pass per propose, one head per drafted token."""

    DRAFTER_CONTEXT = WINDOW

    def __init__(self, trained):
        self.net = trained
        self.calls = 0

    def propose(self, context, k):
        self.calls += 1
        if int(k) > self.net.width:
            raise ValueError(f'distilled drafter proposes {self.net.width} tokens, got {k}')
        ctx = list(context)[-self.DRAFTER_CONTEXT:]
        logits = self.net(mx.array([ctx]))
        return [int(logits[i][0, -1].argmax().item()) for i in range(int(k))]
