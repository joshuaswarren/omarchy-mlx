"""Salted multi-tenant prompt-prefix cache index: radix-tree lookup (WB #361-adjacent Track 3).

``NamespacedKV`` in ``dory2`` gives point lookups on the
``(model, loop_depth, tenant_salt)`` triple; a prompt cache needs
*longest-prefix* matching over token sequences, where a flat dict degenerates
to an O(entries * prompt_len) scan per request under multi-tenant load.

``PrefixRadixIndex`` keeps one compressed trie per salted namespace
(``dory2.kv_key``), so a lookup walks only the query's own tokens - O(prefix
len) and independent of how many tenants or entries the cache holds.
Matched KV blocks come back as the stored tuple itself: block reuse is
zero-copy, never a slice or rebuild. A tenant can only ever walk its own
tree, so salts isolate prefixes the same way the point-key hash does.

``NaivePrefixIndex`` implements the identical API over a flat dict for the
before/after benchmark; ``scripts/bench_prefix_radix.py`` measures both.

Pure Python: no mlx import, no GPU, no weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .dory2 import kv_key


@dataclass(frozen=True)
class PrefixMatch:
    """Result of one longest-prefix lookup.

    ``matched_tokens`` is the shared prefix length actually walked (including
    a partial edge); ``reusable_tokens`` is the prefix covered by stored KV
    blocks, always <= ``matched_tokens`` because blocks live only at node
    boundaries. ``blocks`` is the exact tuple stored at insert time.
    """

    namespace: str
    matched_tokens: int
    reusable_tokens: int
    blocks: tuple | None

    @property
    def hit(self) -> bool:
        return self.blocks is not None


class _Node:
    __slots__ = ("edges", "blocks")

    def __init__(self) -> None:
        self.edges: dict[int, _Edge] = {}
        self.blocks: tuple | None = None


class _Edge:
    __slots__ = ("label", "child")

    def __init__(self, label: tuple[int, ...], child: _Node) -> None:
        self.label = label
        self.child = child


def _tokens(tokens: Sequence[int], where: str) -> tuple[int, ...]:
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ValueError(f"{where}: tokens must be a non-empty sequence")
    t = tuple(tokens)
    if any(type(x) is not int for x in t):
        raise ValueError(f"{where}: token ids must be ints")
    return t


def _match_run(label: tuple[int, ...], tokens: tuple[int, ...], i: int) -> int:
    """Common prefix length of ``label`` and ``tokens[i:]``.

    The hot path is the full-edge hit: one tuple-slice compare (a C-level
    memcmp) instead of a per-token Python loop. The binary search only runs
    on a partial edge, which is rare once the tree is warm.
    """
    m = len(label)
    rem = len(tokens) - i
    if m <= rem and tokens[i:i + m] == label:
        return m
    lo, hi = 0, min(m, rem)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokens[i:i + mid] == label[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class PrefixRadixIndex:
    """One compressed radix tree of token sequences per salted namespace.

    ``store`` maps a token sequence to a tuple of KV block references;
    ``longest_match`` returns the deepest stored prefix, with the stored
    block tuple itself (zero-copy reuse). Namespaces are ``kv_key`` hashes,
    so tenant prefixes are isolated exactly like the point-key cache.
    """

    def __init__(self) -> None:
        self._trees: dict[str, _Node] = {}
        self._sizes: dict[str, int] = {}

    def _ns(self, model: str, loop_depth: int, tenant_salt: str) -> str:
        return kv_key(model, loop_depth, tenant_salt)

    def store(self, model: str, loop_depth: int, tenant_salt: str,
              tokens: Sequence[int], blocks: Iterable[Any]) -> None:
        ns = self._ns(model, loop_depth, tenant_salt)
        toks = _tokens(tokens, "store")
        blk = tuple(blocks)
        if not blk:
            raise ValueError("store: blocks must be a non-empty iterable")
        root = self._trees.get(ns)
        if root is None:
            root = self._trees[ns] = _Node()
        node, i, n = root, 0, len(toks)
        while i < n:
            edge = node.edges.get(toks[i])
            if edge is None:
                node.edges[toks[i]] = _Edge(toks[i:], _Node())
                node = node.edges[toks[i]].child
                i = n
                break
            j = _match_run(edge.label, toks, i)
            if j == len(edge.label):
                node = edge.child
                i += j
                continue
            # partial edge: split it at j so the shared run stays one edge
            mid = _Node()
            mid.edges[edge.label[j]] = _Edge(edge.label[j:], edge.child)
            edge.label, edge.child = edge.label[:j], mid
            node, i = mid, i + j
            break
        if i < n:
            node.edges[toks[i]] = _Edge(toks[i:], _Node())
            node = node.edges[toks[i]].child
        if node.blocks is None:
            self._sizes[ns] = self._sizes.get(ns, 0) + 1
        node.blocks = blk

    def longest_match(self, model: str, loop_depth: int, tenant_salt: str,
                      tokens: Sequence[int]) -> PrefixMatch:
        ns = self._ns(model, loop_depth, tenant_salt)
        toks = _tokens(tokens, "longest_match")
        node = self._trees.get(ns)
        matched = reusable = 0
        blocks = None
        if node is not None:
            i, n = 0, len(toks)
            while i < n:
                edge = node.edges.get(toks[i])
                if edge is None:
                    break
                j = _match_run(edge.label, toks, i)
                i += j
                if j < len(edge.label):
                    break
                node = edge.child
                if node.blocks is not None:
                    reusable, blocks = i, node.blocks
            matched = i
        return PrefixMatch(ns, matched, reusable, blocks)

    def match_batch(self, model: str, loop_depth: int, tenant_salt: str,
                    prompts: Iterable[Sequence[int]]) -> list[PrefixMatch]:
        """Per-prompt longest match over one tenant's tree."""
        return [self.longest_match(model, loop_depth, tenant_salt, p)
                for p in prompts]

    def drop_namespace(self, model: str, loop_depth: int,
                       tenant_salt: str) -> None:
        self._trees.pop(self._ns(model, loop_depth, tenant_salt), None)
        self._sizes.pop(self._ns(model, loop_depth, tenant_salt), None)

    def __len__(self) -> int:
        return sum(self._sizes.values())


class NaivePrefixIndex:
    """The flat-dict baseline: same API, longest prefix by full scan.

    What a (tenant -> {token-tuple: blocks}) map costs per lookup today:
    every stored key is compared against the prompt, so the lookup is
    O(entries * shared_len) and slows down as the cache fills.
    """

    def __init__(self) -> None:
        self._maps: dict[str, dict[tuple[int, ...], tuple]] = {}

    def _ns(self, model: str, loop_depth: int, tenant_salt: str) -> str:
        return kv_key(model, loop_depth, tenant_salt)

    def store(self, model: str, loop_depth: int, tenant_salt: str,
              tokens: Sequence[int], blocks: Iterable[Any]) -> None:
        ns = self._ns(model, loop_depth, tenant_salt)
        toks = _tokens(tokens, "store")
        blk = tuple(blocks)
        if not blk:
            raise ValueError("store: blocks must be a non-empty iterable")
        self._maps.setdefault(ns, {})[toks] = blk

    def longest_match(self, model: str, loop_depth: int, tenant_salt: str,
                      tokens: Sequence[int]) -> PrefixMatch:
        ns = self._ns(model, loop_depth, tenant_salt)
        toks = _tokens(tokens, "longest_match")
        best_len = 0
        blocks = None
        for key, blk in (self._maps.get(ns) or {}).items():
            if len(key) > len(toks) or key[:best_len] != toks[:best_len]:
                continue
            j = _match_run(key, toks, 0)
            if j == len(key) and j > best_len:
                best_len, blocks = j, blk
        return PrefixMatch(ns, best_len, best_len, blocks)

    def match_batch(self, model: str, loop_depth: int, tenant_salt: str,
                    prompts: Iterable[Sequence[int]]) -> list[PrefixMatch]:
        return [self.longest_match(model, loop_depth, tenant_salt, p)
                for p in prompts]

    def drop_namespace(self, model: str, loop_depth: int,
                       tenant_salt: str) -> None:
        self._maps.pop(self._ns(model, loop_depth, tenant_salt), None)

    def __len__(self) -> int:
        return sum(len(m) for m in self._maps.values())
