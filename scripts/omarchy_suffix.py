# SPDX-License-Identifier: MIT
"""Device-resident suffix speculation for the single-sequence mlx-lm verifier.

Design adapted from vLLM MRV2 suffix decoding (vllm-project/vllm#60339,
Apache-2.0): 2/4-token hash entry points, eight document ways, exact backward
extension, and a continuation vote. The MLX implementation uses a boundary
sentinel instead of the MRV2 document metadata table; all token and index
reads and writes use arrays on the request's generation stream.

Pass a ``SuffixCorpus()`` as ``suffix_corpus=`` to the patched
``mlx_lm.stream_generate``. Reuse that object only with the same model,
tokenizer and trust domain on one stream. Only completed greedy requests
with a full token prompt enter the corpus; no draft model is required.
"""

import math
import os
from dataclasses import dataclass

import mlx.core as mx


def _use_native_suffix():
    return (
        os.environ.get("MLX_OMARCHY_SUFFIX_VULKAN", "1") != "0"
        and hasattr(mx.fast, "suffix_propose")
        and hasattr(mx.fast, "suffix_ingest")
    )

MAX_DEPTH = 24
MAX_DRAFT = 7  # Seven proposals plus the existing verifier's anchor row.
RING_TOKENS = 1 << 20
BUCKETS = 1 << 19
WAYS = 8
REQUEST_TOKENS = 1 << 15
_BOUNDARY = 0xFFFFFFFF  # Private delimiter (outside the supported vocabulary).
_VOTE_SCALE = math.lcm(*range(1, 2 * WAYS + 1))


def _hash(tokens, mask):
    # A non-cryptographic bucket index, newest token first.
    h = mx.zeros(tokens.shape[:-1], dtype=mx.uint32)
    for i in range(tokens.shape[-1] - 1, -1, -1):
        h = (h ^ tokens[..., i]) * 16777619
    return (h & mask).astype(mx.int32)


@mx.compile
def _ingest(ring, table, data, start, way):
    positions = start + mx.arange(data.size, dtype=mx.uint32)
    # Each ring position appears once because the caller bounds the document.
    ring = mx.array(ring)
    ring[(positions & (ring.size - 1)).astype(mx.int32)] = data
    buckets = table.size // (2 * WAYS)
    slots, records = [], []
    for tier, width in enumerate((2, 4)):
        if data.size <= width + 1:
            continue
        end = mx.arange(width, data.size - 1)
        before = data[end[:, None] - mx.arange(width, 0, -1)[None, :]]
        slots.append((_hash(before, buckets - 1) * WAYS + way) + tier * buckets * WAYS)
        records.append(positions[end])
    # Repeated keys within a document deterministically keep the newest hit.
    if slots:
        table = table.at[mx.concatenate(slots)].maximum(mx.concatenate(records))
    return ring, table


def _prefix_count(matches, axis=-1):
    return mx.sum(mx.cumprod(matches.astype(mx.int32), axis=axis), axis=axis)


def _local(history, length, tail, depth, rows):
    ends = mx.arange(history.size, dtype=mx.int32)
    left = ends[:, None] - depth[None, :]
    count = _prefix_count((left >= 0) & (history[mx.maximum(left, 0)] == tail))
    score = mx.where((ends < length) & (count >= 2), count * history.size + ends, 0)
    best = mx.max(score)
    end = best % history.size
    return best // history.size, history[mx.minimum(end + rows, history.size - 1)], mx.where(
        best > 0, mx.minimum(rows.size, length - end), 0
    )


def _vote(positions, match, continuation, visible):
    # All distinct thresholds (one row per hit, with harmless duplicate rows)
    # compete. A surviving occurrence contributes one vote, even if both hashes hit it.
    active = (match[:, None] > 0) & (match[None, :] >= match[:, None])
    score = mx.zeros_like(match)
    count = mx.zeros_like(match)
    chain = []
    for i in range(continuation.shape[1]):
        ids = continuation[:, i]
        active = active & visible[None, :, i]
        same = ids[:, None] == ids[None, :]
        votes = mx.sum(active[:, None, :] & same[None, :, :], axis=-1)
        votes = mx.where(active, votes, 0)
        winning_votes = mx.max(votes, axis=-1)
        newest = mx.argmax(mx.where(votes == winning_votes[:, None], positions[None, :], 0), axis=-1)
        token = ids[newest]
        population = mx.sum(active, axis=-1)
        # Exact integer comparison of the sums of vote shares (denominators <= 16).
        score = score + winning_votes * (_VOTE_SCALE // mx.maximum(population, 1))
        count = count + (winning_votes > 0)
        active = active & (ids[None, :] == token[:, None])
        chain.append(token)
    row = mx.argmax(score * (MAX_DEPTH + 1) + match)
    return match[row], mx.stack(chain, axis=1)[row], count[row]


def _corpus(tail, ring, table, first, stop, depth, rows):
    buckets = table.size // (2 * WAYS)
    ways = mx.arange(WAYS, dtype=mx.int32)
    addresses = mx.concatenate([
        (_hash(tail[:width][::-1], buckets - 1) + tier * buckets) * WAYS + ways
        for tier, width in enumerate((2, 4))
    ])
    positions = table[addresses]
    slot = mx.arange(2 * WAYS)
    duplicate = mx.any(
        (positions[:, None] == positions[None, :]) & (slot[:, None] > slot[None, :]),
        axis=-1,
    )
    left = positions[:, None] - depth.astype(mx.uint32)
    earlier = ring[(left & (ring.size - 1)).astype(mx.int32)]
    boundary = mx.array(_BOUNDARY, dtype=mx.uint32)
    match = _prefix_count(
        (left >= first) & (left < positions[:, None]) & (earlier != boundary)
        & (tail != boundary) & (earlier == tail)
    )
    # Check the hash key as well as the exact extension. An overwritten match
    # or a collision contributes no votes, even when a shorter suffix matches.
    valid = (positions >= first) & (positions < stop) & (match >= mx.where(slot < WAYS, 2, 4))
    # A hit from the 4-token table can share an entry with the 2-token table;
    # the 2-token entry comes first and is valid whenever the 4-token one is.
    match = mx.where(valid & ~duplicate, match, 0)
    rhs = positions[:, None] + rows.astype(mx.uint32)
    tokens = ring[(rhs & (ring.size - 1)).astype(mx.int32)]
    visible = mx.cumprod(((rhs < stop) & (tokens != boundary)).astype(mx.int32), axis=-1) != 0
    return _vote(positions, match, tokens, visible)


def _layout(history, length):
    depth = mx.arange(1, MAX_DEPTH + 1, dtype=mx.int32)
    rows = mx.arange(MAX_DRAFT, dtype=mx.int32)
    at = length - depth
    tail = mx.where(at >= 0, history[mx.maximum(at, 0)], mx.array(_BOUNDARY, mx.uint32))
    return tail, depth, rows


@mx.compile
def _propose_local(history, length):
    match, draft, count = _local(history, length, *_layout(history, length))
    return draft, mx.stack([mx.zeros_like(match), match, count])


@mx.compile
def _propose(history, length, ring, table, first, stop):
    tail, depth, rows = _layout(history, length)
    lmatch, local, ln = _local(history, length, tail, depth, rows)
    cmatch, shared, cn = _corpus(tail, ring, table, first, stop, depth, rows)
    use_corpus = (cn > 0) & ((ln == 0) | (cmatch > lmatch))
    result = mx.where(use_corpus, shared, local)
    return result, mx.stack([use_corpus.astype(mx.int32), mx.where(use_corpus, cmatch, lmatch),
                             mx.where(use_corpus, cn, ln)])


@dataclass(frozen=True)
class VerificationCost:
    """Relative cost of one target pass: fixed + KV read + per extra row."""

    fixed: float = 1.0
    extra_row: float = 0.18
    per_kv_token: float = 0.0

    def __call__(self, rows, context):
        return self.fixed + self.per_kv_token * context + self.extra_row * (rows - 1)


class AdaptiveVerification:
    """Maximize (1 + sum of prefix survival) / expected step cost, at batch one.

    For trimmable caches (pure attention), step cost is the single target verify
    pass. For non-trimmable hybrid caches (GDN / recurrent state), a rejection
    at position j < k triggers a synchronous replay of j + 1 tokens; the
    controller includes the expected replay cost sum_{j<k} (S_j - S_{j+1}) *
    C_replay(j) using measured replay timings.
    """

    def __init__(self, cost=VerificationCost()):
        self.cost = cost
        self.stats = {}
        self.timings = {}
        self.replay_timings = {}
        self.steps = 0

    @staticmethod
    def bucket(source, match):
        return source, min(4, match.bit_length() - 1)

    def choose(self, source, match, available, context, *, trimmable=True):
        if not available:
            return 0
        # Small, infrequent probes avoid permanently censoring tail positions.
        if self.steps % 64 == 63:
            return available
        table = self.stats.get(self.bucket(source, match), ())
        # On non-trimmable (hybrid GDN) caches, the neutral 0.5 prior sits just
        # below the replay break-even; probe each unseen bucket once so
        # high-acceptance code buckets activate immediately while misses turn off.
        if not trimmable and (not table or table[0][1] == 0):
            return min(available, 2 if match >= 4 else 1)
        ctx_key = context.bit_length()
        timings = self.timings.get(ctx_key, {})
        replay_timings = self.replay_timings.get(ctx_key, {})
        # Bootstrap with the cost profile, then compare observed target-pass
        # time at this context scale. Convert unobserved widths into seconds
        # using the median relative cost of the sampled widths.
        scales = sorted(
            elapsed / self.cost(k + 1, context)
            for k, (elapsed, count) in timings.items() if count >= 4
        )
        scale = scales[len(scales) // 2] if scales else 1.0

        def cost(k):
            elapsed, count = timings.get(k, (0.0, 0))
            return elapsed if count >= 4 else scale * self.cost(k + 1, context)

        def replay_cost(j):
            elapsed, count = replay_timings.get(j, (0.0, 0))
            return elapsed if count >= 4 else 0.85 * cost(j)

        best_k = 0
        best = 1.0 / cost(0)
        survival = expected = 1.0
        replay_expected = 0.0
        for i in range(available):
            hits, seen = table[i] if i < len(table) else (0, 0)
            next_survival = survival * ((hits + 1) / (seen + 2))
            if not trimmable:
                replay_expected += (survival - next_survival) * replay_cost(i)
            survival = next_survival
            expected += survival
            score = expected / (cost(i + 1) + replay_expected)
            if score > best:
                best_k, best = i + 1, score
        # On non-trimmable caches, an unseen or 100%-accepting next frontier
        # slot has a pessimistic Laplace replay prior; probe one slot further
        # while the frontier has zero rejections so repeating code ramps to k=7.
        if not trimmable and 0 < best_k < available:
            nxt_hits, nxt_seen = table[best_k] if best_k < len(table) else (0, 0)
            if nxt_hits == nxt_seen:
                return best_k + 1
        return best_k

    def observe(self, source, match, verified, accepted, *, context=0, elapsed=None,
                replay_elapsed=None):
        self.steps += 1
        ctx_key = context.bit_length()
        if elapsed is not None and elapsed > 0:
            timings = self.timings.setdefault(ctx_key, {})
            average, count = timings.get(verified, (elapsed, 0))
            timings[verified] = (0.875 * average + 0.125 * elapsed, count + 1)
        if replay_elapsed is not None and replay_elapsed > 0:
            rtimings = self.replay_timings.setdefault(ctx_key, {})
            average, count = rtimings.get(accepted, (replay_elapsed, 0))
            rtimings[accepted] = (0.875 * average + 0.125 * replay_elapsed, count + 1)
        if self.steps % 1024 == 0:
            for table in self.stats.values():
                table[:] = [(hits // 2, seen // 2) for hits, seen in table]
        if not verified:
            return
        table = self.stats.setdefault(self.bucket(source, match), [(0, 0)] * MAX_DRAFT)
        for i in range(min(verified, accepted + 1)):
            hits, seen = table[i]
            table[i] = hits + (i < accepted), seen + 1


class SuffixCorpus:
    """One model/tokenizer and one trust domain; ordered on one generation stream.

    The default persistent corpus is exactly 36 MiB: 4 MiB tokens + two
    16 MiB indices. Per-request history and transient dispatches are separate.
    """

    def __init__(self, ring_tokens=RING_TOKENS, buckets=BUCKETS, *, adaptive=True,
                 cost=VerificationCost()):
        if not 8 <= ring_tokens <= RING_TOKENS or ring_tokens & (ring_tokens - 1):
            raise ValueError("ring_tokens must be a power of two (8 to 1 Mi tokens)")
        if not 1 <= buckets <= BUCKETS or buckets & (buckets - 1):
            raise ValueError("buckets must be a power of two (up to 512 Ki buckets)")
        self.ring_tokens = ring_tokens
        self.buckets = buckets
        self.adaptive = adaptive
        self.cost = cost
        self.reset()

    @property
    def nbytes(self):
        return self.ring.nbytes + self.table.nbytes

    def reset(self):
        self.ring = mx.zeros(self.ring_tokens, dtype=mx.uint32)
        self.table = mx.zeros(2 * self.buckets * WAYS, dtype=mx.uint32)
        self.cursor = 1  # Zero is never a live index entry.
        self.way = 0
        self.controller = AdaptiveVerification(self.cost)

    def begin(self, prompt):
        return SuffixSession(self, prompt)

    def ingest(self, tokens):
        data = mx.concatenate([tokens[-(self.ring_tokens - 1):].astype(mx.uint32),
                               mx.array([_BOUNDARY], dtype=mx.uint32)])
        if self.cursor + data.size + MAX_DRAFT >= 1 << 32:
            self.reset()
        if _use_native_suffix():
            # Hand off sole ownership so SuffixIngest donates the 36 MiB ring
            # and hash table buffers in place instead of copying them.
            ring, table = self.ring, self.table
            self.ring = self.table = None
            self.ring, self.table = mx.fast.suffix_ingest(
                ring, table, data, int(self.cursor), int(self.way)
            )
            del ring, table
        else:
            self.ring, self.table = _ingest(
                self.ring, self.table, data,
                mx.array(self.cursor, mx.uint32), mx.array(self.way, mx.int32),
            )
        self.cursor += data.size
        self.way = (self.way + 1) % WAYS
        mx.eval(self.ring, self.table)


class SuffixSession:
    def __init__(self, corpus, prompt, *, trimmable=True):
        self.corpus = corpus
        self.controller = corpus.controller
        self.trimmable = bool(trimmable)
        self.context = prompt.size
        prompt = prompt[-REQUEST_TOKENS:].astype(mx.uint32)
        self.length = prompt.size
        self.history = mx.pad(prompt, [(0, self._storage(self.length) - self.length)])
        self.pending = []
        self.generated = 0
        self.source = self.match = 0
        self.verified = self.accepted = self.rounds = 0

    def set_trimmable(self, trimmable):
        self.trimmable = bool(trimmable)

    @staticmethod
    def _storage(length):
        return max(64, 1 << max(0, length - 1).bit_length())

    def append(self, token):
        self.pending.append(token)
        self.generated += 1
        self.context += 1

    def _flush(self):
        if not self.pending:
            return
        rows = mx.array(self.pending, dtype=mx.uint32)
        end = self.length + rows.size
        if end > REQUEST_TOKENS:
            self.history = mx.concatenate([self.history[end - REQUEST_TOKENS:self.length], rows])
            self.length = REQUEST_TOKENS
        else:
            if end > self.history.size:
                self.history = mx.pad(self.history, [(0, self._storage(end) - self.history.size)])
            self.history[self.length:end] = rows
            self.length = end
        self.pending.clear()

    def propose(self, limit):
        self._flush()
        if limit <= 0 or self.length < 2:
            self.source = self.match = 0
            return self.history[:0]
        corpus = self.corpus
        if _use_native_suffix():
            draft, meta = mx.fast.suffix_propose(
                self.history,
                int(self.length),
                corpus.ring,
                corpus.table,
                int(max(1, corpus.cursor - corpus.ring_tokens)),
                int(corpus.cursor),
                include_corpus=(corpus.cursor > 1),
            )
        else:
            length = mx.array(self.length, mx.int32)
            if corpus.cursor == 1:
                draft, meta = _propose_local(self.history, length)
            else:
                draft, meta = _propose(
                    self.history, length, corpus.ring, corpus.table,
                    mx.array(max(1, corpus.cursor - corpus.ring_tokens), mx.uint32),
                    mx.array(corpus.cursor, mx.uint32),
                )
        # The host verifier needs the row count, not the candidate token IDs.
        self.source, self.match, available = meta.tolist()
        k = min(available, limit)
        if corpus.adaptive:
            k = self.controller.choose(
                self.source, self.match, k, self.context, trimmable=self.trimmable
            )
        return draft[:k]

    def observe(self, verified, accepted, elapsed=None, replay_elapsed=None):
        if self.corpus.adaptive:
            # Append callbacks already advanced the history for accepted rows.
            self.controller.observe(
                self.source, self.match, verified, accepted,
                context=self.context - accepted, elapsed=elapsed,
                replay_elapsed=replay_elapsed,
            )
        self.verified += verified
        self.accepted += accepted
        self.rounds += 1

    def finish(self):
        if self.generated:
            self._flush()
            self.corpus.ingest(self.history[max(0, self.length - self.generated - 3):self.length])
            self.generated = 0
