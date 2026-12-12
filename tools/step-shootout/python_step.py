#!/usr/bin/env python3
"""Stock-Python reference leg + .mlxfn exporter for step-shootout.

Model: parity contract's SiddhJagani/Qwen3.8-2B-mlx-4Bit (hybrid:
linear-attention conv+recurrent state + full-attention KV every 4th layer).

Graphs (shapeless => KV growth replays):
  prefill(ids[1,L]) -> (logits_last, *state)   fresh cache; self-contained
  step(tok, pos, *state) -> (logits, *state)   recurrent threading; pos is
                                             the token position as an array
                                             input (stock KVCache.offset is
                                             a python int and would bake in)

Modes:
  smoke-export <out.mlxfn>
  smoke-run <out.mlxfn> <n> <ndjson>
  export <model_dir> <prefill.mlxfn> <step.mlxfn> [prompt_ids.txt]
  export-pick <model_dir> <prefill.mlxfn> <step_pick.mlxfn> [prompt_ids.txt]
      step_pick(t, pos, *st) -> (next_tok, *state): the greedy pick is
      inside the graph so a chained replay feeds the token device-side.
  run <model_dir> <n> <ndjson> [prompt_ids.txt]   stock mlx_lm greedy leg
  verify <prefill> <step> <ids.txt> <n>           imported graphs via Python
"""
import json, os, sys, time
import mlx.core as mx

DEFAULT_PROMPT = "The quick brown fox jumps over the lazy dog."

def _arrays_in(state):
    """Ordered mx.array leaves of a cache .state: nested lists flatten,
    scalar/meta entries (ints, Nones, strings) drop. mlx-lm cache states
    are tuples that can carry non-array members — KVCache ends
    (keys, values, offset) and ArraysCache is (list, left_padding,
    lengths)."""
    out = []
    def walk(x):
        if isinstance(x, mx.array):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
    walk(state)
    return out


def _flat(cache):
    return [x for c in cache for x in _arrays_in(c.state)]


def _assign(cache, st):
    i = 0
    for c in cache:
        n = len(c.state)
        c.state = list(st[i:i + n])
        i += n


class _StepKV:
    """KVCache-shaped wrapper whose offset is a graph input and whose
    keys/values grow by concatenate, so the exported step graph bakes no
    positions or slice bounds. With cap > 0 the state is a fixed-capacity
    [B,H,CAP,D] buffer: update_and_fetch pastes one row via
    mx.slice_update (DynamicSliceUpdate — in-place under donation) and
    attention runs over the full window behind a pos-keyed mask, so every
    step replays one fixed-shape plan."""

    def __init__(self, pos, cap=0):
        self._pos = pos
        self.keys = None
        self.values = None
        self._cap = cap

    @property
    def offset(self):
        return self._pos

    @property
    def lengths(self):
        return None

    @property
    def meta_state(self):
        return ()

    def make_mask(self, N, **kw):
        if not self._cap:
            return None
        # Decode writes at index pos and attends [0, pos]: bool mask over
        # the fixed window, broadcastable to [B,H,N,CAP].
        return (self._pos >= mx.arange(self._cap, dtype=mx.int32))[
            None, None, None]

    def is_trimmable(self):
        return False

    def advance(self, n):
        pass

    def update_and_fetch(self, keys, values):
        if self._cap:
            st = self._pos.reshape(1)
            self.keys = mx.slice_update(self.keys, keys, st, axes=(2,))
            self.values = mx.slice_update(self.values, values, st, axes=(2,))
        elif self.keys is None:
            self.keys, self.values = keys, values
        else:
            self.keys = mx.concatenate([self.keys, keys], axis=2)
            self.values = mx.concatenate([self.values, values], axis=2)
        return self.keys, self.values

    @property
    def state(self):
        return [self.keys, self.values]

    @state.setter
    def state(self, v):
        self.keys, self.values = v

    @state.deleter
    def state(self):
        self.keys = self.values = None


class _StepArrays:
    """ArraysCache-shaped wrapper; state arrays thread through the graph."""

    def __init__(self, n):
        self._s = [None] * n

    def __getitem__(self, i):
        return self._s[i]

    def __setitem__(self, i, v):
        self._s[i] = v

    @property
    def state(self):
        return self._s

    @state.setter
    def state(self, v):
        self._s = list(v)

    @state.deleter
    def state(self):
        self._s = [None] * len(self._s)

    @property
    def lengths(self):
        return None

    @property
    def offset(self):
        return 0

    def advance(self, n):
        pass

    def make_mask(self, N, **kw):
        return None


def _load(model_dir):
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    model, tok = load(model_dir)
    mx.eval(model.parameters())
    return model, tok, make_prompt_cache


def smoke_export(path):
    def step(tok, pos):
        return [mx.arange(8, dtype=mx.float32) * 0 +
                (tok.astype(mx.float32) + pos.astype(mx.float32))]
    mx.export_function(path, step,
                       (mx.array(0, mx.int32), mx.array(0, mx.int64)))


def smoke_run(path, n, ndjson):
    n = int(n)
    fn = mx.import_function(path)
    tok = 0
    wall = host = 0.0
    with open(ndjson, "w") as f:
        for i in range(n):
            a = time.perf_counter()
            logits = fn(mx.array(tok, mx.int32), mx.array(i, mx.int64))[0]
            nxt = mx.argmax(logits, -1)
            b = time.perf_counter()
            mx.eval(nxt)
            tok = nxt.item()
            c = time.perf_counter()
            wall += c - a
            host += c - b
            f.write(json.dumps({"runner": "python", "i": i, "id": tok,
                                "wall_ms": (c - a) * 1e3,
                                "host_ms": (c - b) * 1e3}) + "\n")
    print(f"python: n={n} wall={wall * 1e3 / n:.3f}ms/tok "
          f"host={host * 1e3 / n:.3f}ms/tok tok/s={n / wall:.1f}",
          file=sys.stderr)


def _cap_state(caches, flat, cap):
    """Embed each KVCache k/v into a fixed [B,H,cap,D] buffer via
    slice_update; non-KV state passes through. Order matches _flat."""
    st = []
    it = iter(flat)
    for c in caches:
        arrs = _arrays_in(c.state)
        if _is_kvcache(c) and arrs and arrs[0].ndim == 4:
            for _ in range(2):
                x = next(it)
                sh = list(x.shape)
                sh[2] = cap
                z = mx.zeros(sh, x.dtype)
                st.append(mx.slice_update(
                    z, x, mx.array([0], mx.int32), axes=(2,)))
            arrs = arrs[2:]
        st.extend(next(it) for _ in arrs)
    return st


def _is_kvcache(c):
    from mlx_lm.models.cache import KVCache
    return isinstance(c, KVCache)


def export(model_dir, prefill_path, step_path, ids_out=None, cap=None):
    _export(model_dir, prefill_path, step_path, ids_out, cap, pick=False)


def export_pick(model_dir, prefill_path, step_path, ids_out=None, cap=None):
    _export(model_dir, prefill_path, step_path, ids_out, cap, pick=True)


def _export(model_dir, prefill_path, step_path, ids_out, cap, pick):
    cap = int(cap or os.environ.get("STEP_CAP", 0))
    model, tok, make_prompt_cache = _load(model_dir)
    prompt = tok.encode(DEFAULT_PROMPT)
    if ids_out:
        with open(ids_out, "w") as f:
            f.write(" ".join(map(str, prompt)))

    cache_p = make_prompt_cache(model)

    def prefill(ids):
        logits = model(ids, cache=cache_p)
        flat = _flat(cache_p)
        if cap:
            flat = _cap_state(cache_p, flat, cap)
        return [logits[0, -1]] + flat

    mx.export_function(prefill_path, prefill,
                       (mx.array(prompt, mx.int32)[None],), shapeless=True)

    cache_s = make_prompt_cache(model)
    l0 = model(mx.array(prompt)[None], cache=cache_s)
    mx.eval(l0, *_flat(cache_s))
    seeded = _flat(cache_s)
    if cap:
        seeded = _cap_state(cache_s, seeded, cap)
        mx.eval(*seeded)
    proto = cache_s
    from mlx_lm.models.cache import KVCache

    def step(t, pos, *st):
        caches = []
        it = iter(st)
        for c in proto:
            if isinstance(c, KVCache):
                nc = _StepKV(pos, cap)
                nc.keys, nc.values = next(it), next(it)
            else:
                nc = _StepArrays(len(_arrays_in(c.state)))
                nc.state = [next(it) for _ in nc.state]
            caches.append(nc)
        logits = model(t.reshape(1, 1), cache=caches)
        head = mx.argmax(logits[0, -1], -1).astype(mx.int32) \
            if pick else logits[0, -1]
        return [head] + _flat(caches)

    pos_ex = mx.array([len(prompt)], mx.int32) if pick \
        else mx.array(len(prompt), mx.int32)
    mx.export_function(step_path, step,
                       (mx.array(0, mx.int32), pos_ex, *seeded),
                       shapeless=True)
    print(f"exported prefill={prefill_path} step={step_path} cap={cap} "
          f"pick={pick} state_arrays={len(seeded)}", file=sys.stderr)


def run(model_dir, n, ndjson, ids_file=None):
    """Stock-Python greedy leg: mlx_lm generate_step (the A side)."""
    from mlx_lm.generate import generate_step
    n = int(n)
    model, tok, _ = _load(model_dir)
    prompt = [int(x) for x in open(ids_file).read().split()] if ids_file \
        else tok.encode(DEFAULT_PROMPT)
    ids = []
    wall = 0.0
    gen = generate_step(mx.array(prompt), model)
    with open(ndjson, "w") as f:
        for i in range(n):
            a = time.perf_counter()
            t, _lp = next(gen)
            c = time.perf_counter()
            ids.append(t)
            wall += c - a
            f.write(json.dumps({"runner": "python", "i": i, "id": t,
                                "wall_ms": (c - a) * 1e3}) + "\n")
    print(f"python-stock: n={n} wall={wall * 1e3 / n:.3f}ms/tok "
          f"tok/s={n / wall:.1f}", file=sys.stderr)


def verify(prefill_path, step_path, ids_file, n):
    """Drive imported graphs from Python; print token ids (bitwise check)."""
    n = int(n)
    pf = mx.import_function(prefill_path)
    st_fn = mx.import_function(step_path)
    prompt = [int(x) for x in open(ids_file).read().split()]
    out = pf(mx.array(prompt, mx.int32)[None])
    logits = out[0]
    state = list(out[1:])
    ids = []
    nxt = -1
    pos = len(prompt)
    for i in range(n):
        if nxt >= 0:
            o = st_fn(mx.array(nxt, mx.int32), mx.array(pos, mx.int32),
                      *state)
            logits = o[0]
            state = list(o[1:])
            pos += 1
        nxt = mx.argmax(logits, -1).item()
        ids.append(nxt)
    print(" ".join(map(str, ids)))


if __name__ == "__main__":
    mode = sys.argv[1]
    getattr(sys.modules[__name__], mode.replace("-", "_"))(*sys.argv[2:])
