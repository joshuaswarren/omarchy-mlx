"""Pre-allocated KV page-index scratchpool for the decode loop (Joshua #17938, Track 3).

A paged-KV decode step hands the attention kernel, per batch, each sequence's
physical page ids plus its live token count. The straightforward path materializes
that index from scratch every token: one fresh list per sequence plus a fresh
flat batch array, so a step costs O(batch * live_pages) Python work and hands the
interpreter a whole index's worth of new objects to garbage-collect. At page=16
and 8k tokens that is 512 slots rewritten per sequence per step even though
page membership changes at most once every 16 steps.

Reference semantics, pure Python, no mlx import: page payloads are opaque and a
"page" is an integer id handed out by the caller's allocator. ``ScratchPool``
keeps one fixed-capacity index row per batch slot — ``max_pages`` slots,
allocated once — and a sequence only touches it on a page crossing, when the
allocator mints a page id. ``materialize()`` returns the same ``(flat, lengths)``
objects every call: a step costs O(batch) bookkeeping plus O(1) amortized index
writes, not O(batch * pages).

1. Write-on-crossing index. ``append(slot)`` mints a page id into the slot's
   resident row only when the token crosses a page boundary (the first token
   of a sequence included). Between crossings the row is untouched, so the
   flat index never rewrites data the previous step already published.
2. Fixed stride layout. Slot ``s`` owns ``flat[s*stride : s*stride + lengths[s]]``
   where ``stride == max_pages`` — stable addresses, so a consumer binding the
   index once per batch (the way paged-attention bindings work) never chases a
   new list object.
3. Stale-tail contract. Slots past ``lengths[s]`` may hold ids from a finished
   sequence that reused the row; ``begin`` resets ``lengths`` but does not zero
   the row, and readers must honor ``lengths`` — exactly like a device-side
   page table's valid-length field.
4. Parity contract. ``page_ids(slot)`` equals ``NaivePageIndex.pages(seq)`` at
   every token count, on every crossing boundary, including rows reused after
   ``release``. ``NaivePageIndex`` models the rebuild-every-step path and is the
   honest baseline for the benchmark.
"""

from collections import deque


def _check_len(name, value, limit):
    if not isinstance(value, int) or isinstance(value, bool) or not (0 < value <= limit):
        raise ValueError(f"{name}: expected an int in 1..{limit}")
    return value


class NaivePageIndex:
    """Per-step rebuild: every materialization copies the whole index."""

    def __init__(self, page_size, alloc):
        self.page_size = _check_len("page_size", page_size, 1 << 30)
        self._alloc = alloc
        self._seqs = {}          # seq -> {"pages": [...], "tokens": int}
        self.order = deque()     # materialization order (append order)

    def begin(self, seq):
        if seq in self._seqs:
            raise ValueError(f"sequence already active: {seq}")
        self._seqs[seq] = {"pages": [], "tokens": 0}
        self.order.append(seq)

    def append(self, seq):
        state = self._seqs[seq]
        if state["tokens"] % self.page_size == 0:
            state["pages"].append(self._alloc())
        state["tokens"] += 1

    def release(self, seq):
        self._seqs.pop(seq)
        self.order.remove(seq)

    def pages(self, seq):
        return list(self._seqs[seq]["pages"])

    def materialize(self):
        """Fresh (flat, offsets, lengths): a full copy of every live index."""
        flat, offsets, lengths = [], [], []
        for seq in self.order:
            pages = self._seqs[seq]["pages"]
            offsets.append(len(flat))
            lengths.append(len(pages))
            flat.extend(pages)
        return flat, offsets, lengths


class ScratchPool:
    """Fixed-capacity resident page index: one row per batch slot."""

    def __init__(self, batch_size, page_size, max_pages, alloc):
        self.batch_size = _check_len("batch_size", batch_size, 1 << 16)
        self.page_size = _check_len("page_size", page_size, 1 << 30)
        self.max_pages = _check_len("max_pages", max_pages, 1 << 24)
        self._alloc = alloc
        self._flat = [0] * (self.batch_size * self.max_pages)
        self._lengths = [0] * self.batch_size
        self._tokens = [0] * self.batch_size
        self._alive = [False] * self.batch_size
        self.page_allocs = 0

    def _slot(self, slot):
        if not isinstance(slot, int) or isinstance(slot, bool) or not (0 <= slot < self.batch_size):
            raise ValueError(f"slot: expected an int in 0..{self.batch_size - 1}")
        return slot

    def begin(self, slot):
        slot = self._slot(slot)
        if self._alive[slot]:
            raise ValueError(f"slot {slot} already holds a live sequence")
        self._alive[slot] = True
        self._lengths[slot] = 0
        self._tokens[slot] = 0
        return slot

    def append(self, slot):
        """One decode token. Mints a page id only on a page crossing."""
        slot = self._slot(slot)
        if not self._alive[slot]:
            raise ValueError(f"slot {slot} is not active")
        if self._tokens[slot] % self.page_size == 0:
            npages = self._lengths[slot]
            if npages == self.max_pages:
                raise OverflowError(f"slot {slot} exhausted its {self.max_pages}-page row")
            self._flat[slot * self.max_pages + npages] = self._alloc()
            self._lengths[slot] = npages + 1
            self.page_allocs += 1
        self._tokens[slot] += 1

    def release(self, slot):
        """Free the slot for a new sequence. Row bytes stay for reuse."""
        slot = self._slot(slot)
        if not self._alive[slot]:
            raise ValueError(f"slot {slot} is not active")
        self._alive[slot] = False
        self._lengths[slot] = 0
        self._tokens[slot] = 0

    def page_ids(self, slot):
        """A list copy for tests and tooling; the hot path uses materialize()."""
        slot = self._slot(slot)
        base = slot * self.max_pages
        return self._flat[base:base + self._lengths[slot]]

    def tokens(self, slot):
        return self._tokens[self._slot(slot)]

    def materialize(self):
        """The same (flat, stride, lengths) objects on every call — no rebuild."""
        return self._flat, self.max_pages, self._lengths
