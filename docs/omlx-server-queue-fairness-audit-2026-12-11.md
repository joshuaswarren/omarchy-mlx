# omlx-server request-queue fairness audit (head-of-line blocking) — 2026-12-11

Row R72. Scope: the request path of the packaged `omlx-server` (`omarchy-mlx serve` →
`serve/mlx_omarchy_serve/__main__.py:server_argv` → `serve/mlx_omarchy_serve/_mlxlm_server.py`
around the pinned `mlx_lm.server`).

Read, not run: I audited source, not a live server. The server source I read line-by-line is the
installed wheel `mlx_lm 0.32.2` (`~/.local/lib/python3.11/site-packages/mlx_lm/server.py`, the
0.32-series API the pin `94cdcae13b` and `patches/mlx-lm-0.32/` target; installed line numbers
below refer to that file), plus our shim and launcher at `origin/main` `654bd102f`. I did not
probe a running server or run a load test; every claim below is from reading that code.

Deployment shape the audit assumes (what `server_argv` actually launches, `__main__.py:753-772`):
`--decode-concurrency 1 --prompt-concurrency 1 --prompt-cache-size 0`, host default `127.0.0.1`.
With concurrency 1 there is exactly one generation slot; every fairness statement is about who
waits for that slot and for how long.

## Findings

### 1. A client that walks away keeps the slot to the end of its answer (no disconnect cancellation)

The HTTP layer is `ThreadingHTTPServer` (`server.py:17`): one thread per connection. A handler
enqueues `(rqueue, request, args)` on an unbounded `queue.Queue` (`ResponseGenerator.__init__`,
`server.py:531`) and blocks in `_await_response` (`server.py:1155-1164`, 1 s poll). The single
worker thread (`_run_generate`) owns generation end to end:

- Sequential path `_serve_single` (`server.py:1028+`) streams tokens into `rqueue` and never
  checks the consumer: nothing reads the handler's liveness, `rqueue` is unbounded so `put`
  never blocks, and there is no cancel surface. If the client disconnects (the handler generator
  is closed at the first failed `wfile.write`), the worker finishes the whole answer into a
  queue nobody reads.
- Batched path: `BatchGenerator.remove(uids)` (`server.py:1016`) is called only for uids that
  finished or hit `_should_stop` (`server.py:941-1017`). Client disconnects never reach it; the
  shim's `BatchGenerator` wrapper (`_mlxlm_server.py` `install_health_route`) only pops its own
  tps bookkeeping.

Head-of-line cost: the slot is held for the full remaining generation of a dead request. The
shim bounds that exposure to one request's `max_tokens`: the CLI default is
`min(512, context)` (`__main__.py:757`), but a client may set `max_tokens` up to the admitted
context minus its prompt, and the cap (`_mlxlm_server.py:745-772`) admits it. At desktop decode
speeds that is minutes of slot time for a client that is gone. This is the largest
head-of-line-blocker in the current design, and it is invisible: `/health`'s `queue_depth`
counts it as normal in-flight work.

### 2. The request queue is unbounded and strictly FCFS: no backpressure, no per-client fairness

`requests = Queue()` is unbounded (`server.py:531`) and there is no depth check anywhere in the
handler: an oversubscribed server accepts every connection, spawns a thread for each
(`ThreadingHTTPServer`), and answers them in arrival order. Consequences:

- No `503`/`Retry-After` path exists; clients experience unbounded queue latency as silence on
  their socket until the slot reaches them (the keepalive comments only cover prompt
  processing, `server.py:1560-1565`).
- Fairness is FCFS by arrival only. One client issuing serial requests keeps the slot busy
  indefinitely; interleaved clients wait behind every one of its requests. There is no aging,
  round-robin, or per-source limit, so a single chatty client starves the rest while behaving
  "politely" (one request at a time).
- `/health` does report honest depth (`in_flight` counts queued-and-waiting POST handlers,
  `_mlxlm_server.py:691-700`), so the condition is observable, but nothing acts on it.

### 3. A request naming any other model reloads — or downloads — it inside the worker

Upstream resolves the per-request `model` field through `ModelProvider.load(args.model.model, …)`
(`server.py:897`) → `get_model_path`, which downloads from the Hugging Face Hub when the path is
not local (`utils.py:270-291`, `snapshot_download` with no `local_files_only`). Our shim hooks
only `_tokenize` (`_mlxlm_server.py:722-779`) and the `/v1/models` GET
(`install_models_route`); nothing restricts the POST body's model to the served one. So a single
request can make the one worker thread:

1. drain the current batch (`drain_batch`, `server.py:919-926`),
2. download a foreign repo (network, minutes) or load multi-GB weights it never budgeted —
   the serve admission budget (`budget.py`) counted exactly one model — and
3. hold the slot for the whole load plus that request's answer.

Even a typo'd repo id stalls the queue for the resolution failure time. This both breaks the
shim's documented aggregate memory bound (the "exactly ONE request's tokens are resident"
invariant covers tokens, not swapped-in weights) and is the cheapest deliberate
head-of-line attack on the server. The API-key patch (`mlx-lm-server-alias-key.patch`) guards
the routes when a key is configured, but the default loopback dev bind (`--host 127.0.0.1`,
warned at `__main__.py:1357` when non-local) means any local process can do this.

### 4. What is already right (so the fixes stay small)

- Admission to the slot is FCFS and single-slot by design; the shim rejects
  `prompt + max_tokens > admitted context` at tokenization, before any generation
  (`_mlxlm_server.py:761-772`), so oversized requests fail fast instead of poisoning the queue.
- The default `max_tokens` is bounded to `min(512, context)` (`__main__.py:756-758`), which
  caps finding 1's blast radius for default clients.
- `/health` (`_mlxlm_server.py:549-720`) exposes queue depth and decode p50, so a fairness
  regression is measurable today.

## Recommended fixes (smallest first)

1. **Model lock (finding 3):** in the shim's `capped` `_tokenize` wrapper, compare the request's
   resolved model to the launched one and reject mismatches with 400. One check at the existing
   trust boundary; it also restores the admission budget's single-model premise.
2. **Disconnect cancellation (finding 1):** pass a close sentinel — the handler already notices
   the dead socket on its next write; pushing a sentinel `rqueue.put(_DISCONNECT)` from the
   handler's `finally`, checked by the worker between stream steps, cancels both paths. The
   batched path then calls the existing `remove(uids)`.
3. **Bounded queue (finding 2):** cap `requests` depth and return `503` + `Retry-After` at
   `do_POST` when full; a constant (e.g. 16) turns unbounded tail latency into fast rejection.
   Per-client fairness (round-robin over source) is worth it only after this.

## Not run / not checked

No live server, no load generator, no timing numbers: every statement is static reading of the
sources named above. The pinned production build (`94cdcae13b`) may differ from the installed
`0.32.2` wheel in line numbers; the audited structures (`Queue`, `_serve_single`,
`BatchGenerator.insert/remove`, `get_model_path`) are the same 0.32 API the pin and the patch
series target, and `mlx-lm==0.31.3` vendor locks (`requirements-lock.in`) use the same shapes on
the 0.31 line.
