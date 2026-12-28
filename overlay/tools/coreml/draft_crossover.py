# SPDX-License-Identifier: MIT
"""Overlap a prompt-conditioned FP16 draft projection with Vulkan verification.

The drafter has one dense layer. Its weights are normalized token embeddings
from the prompt; its input is the last window of embeddings, including the
currently proposed block. Each output diagonal scores a possible suffix
match. Vulkan reduces the scores after verification, excluding rejected rows.
Only the target's greedy predictions enter the committed stream.
"""

import math
from statistics import median
from time import monotonic_ns

from draft_projection import WIDTH, WINDOW


def verify(proposal, predictions):
    """Return new greedy IDs (including a bonus/correction) and KV rollback."""
    if len(predictions) != len(proposal) + 1:
        raise ValueError("one target prediction required per input")
    for i, token in enumerate(proposal):
        if token != predictions[i]:
            return predictions[: i + 1], len(proposal) - i
    return predictions, 0


def prefer_ane(gpu_ns, overlap):
    """Charge everything outside the independent GPU window, including IPC."""
    if len(gpu_ns) < 3 or len(gpu_ns) != len(overlap):
        return False
    if any(t <= 0 for t in gpu_ns) or any(
        row["join_wait_ns"] or row["exposed_ns"] <= 0 for row in overlap
    ):
        return False
    return median(row["exposed_ns"] for row in overlap) < median(gpu_ns)


class RetrievalDraft:
    def __init__(self, mx, model, prompt):
        self.mx = mx
        self.tokens = prompt[-WIDTH:]
        if len(self.tokens) != WIDTH:
            raise ValueError(f"need at least {WIDTH} prompt tokens")
        keys = model.model.embed_tokens(mx.array(self.tokens)).astype(mx.float32)
        if keys.shape != (WIDTH, WIDTH):
            raise ValueError("H13 draft projection requires embedding width 2048")
        norms = mx.sqrt(mx.sum(keys * keys, axis=1, keepdims=True))
        self.weight = (keys / mx.maximum(norms, 1e-8)).astype(mx.float16)
        mx.eval(self.weight)
        self.raw = memoryview(self.weight).tobytes()
        # Staging is a byte copy, not a host embedding kernel. Tokens unseen
        # in this retrieval dictionary contribute a zero score to all matches.
        self.rows = {
            token: self.raw[2 * i * WIDTH : 2 * (i + 1) * WIDTH]
            for i, token in enumerate(self.tokens)
        }
        self.zero = bytes(2 * WIDTH)

    def query(self, context):
        return b"".join(self.rows.get(tok, self.zero) for tok in context[-WINDOW:])

    def array(self, data):
        import numpy as np

        if len(data) != 2 * WINDOW * WIDTH:
            raise ValueError("short draft projection surface")
        return self.mx.array(np.frombuffer(data, dtype="<f2").reshape(WINDOW, WIDTH))

    def gpu(self, query):
        return self.array(query) @ self.weight.T

    def propose(self, scores, rejected, pending, room):
        mx = self.mx
        rows = WINDOW - rejected
        # A match must leave room for the known next token and a proposal.
        diagonals = mx.as_strided(scores, (rows, WIDTH - rows - 1), (WIDTH + 1, 1))
        best = mx.argmax(mx.sum(diagonals.astype(mx.float32), axis=0))
        start = int(best.item()) + rows
        if self.tokens[start] != pending:
            return []
        return self.tokens[start + 1 : start + 1 + room]


class Overlap:
    """Only the resident client's I/O runs off-thread. MLX stays on its stream."""

    def __init__(self, draft, worker, executor):
        self.draft = draft
        self.worker = worker
        self.executor = executor

    def run(self, query, verify_gpu):
        start = monotonic_ns()
        future = self.executor.submit(
            self.worker.submit, "head", "draft", {"x": query}, ["y"]
        )
        dispatched = monotonic_ns()
        result = verify_gpu()  # must return only after the Vulkan result is ready
        ready = monotonic_ns()
        late = not future.done()
        output = future.result(timeout=25)["y"]
        joined = monotonic_ns()
        scores = self.draft.array(output)
        self.draft.mx.eval(scores)
        end = monotonic_ns()
        trace = self.worker.log[-1]
        return (
            result,
            scores,
            {
                "join_wait_ns": joined - ready if late else 0,
                "verify_ns": ready - dispatched,
                "exposed_ns": dispatched - start + end - ready,
                "worker_ns": trace["elapsed_ns"],
                "write_ns": trace["write_ns"],
                "read_ns": trace["read_ns"],
                "input_bytes": trace["input_bytes"],
                "output_bytes": trace["output_bytes"],
            },
        )

    def calibrate(self, query, verify_gpu, rounds=5):
        """Warm both paths; compare staged score maps on the GPU, not NumPy."""
        mx = self.draft.mx
        gpu_ns, samples = [], []
        for i in range(rounds + 1):
            start = monotonic_ns()
            expected = self.draft.gpu(query)
            mx.eval(expected)
            elapsed = monotonic_ns() - start
            _, scores, trace = self.run(query, verify_gpu)
            ref = expected.astype(mx.float32)
            diff = scores.astype(mx.float32) - ref
            error = float(mx.sqrt(mx.sum(diff * diff) / mx.sum(ref * ref)).item())
            if not math.isfinite(error) or error > 0.01:
                raise ValueError(f"draft projection relative L2 {error} exceeds 0.01")
            if i:
                gpu_ns.append(elapsed)
                samples.append(dict(trace, relative_l2=error))
        return {
            "gpu_ns": gpu_ns,
            "overlap": samples,
            "use_ane": prefer_ane(gpu_ns, samples),
        }


def decode(
    mx, model, cache, trim, prompt, first, count, draft=None, overlap=None, depth=4
):
    """Warm decode only. `first` is the prefill prediction, not a timed token."""
    if not 0 < depth < WINDOW or count <= 0:
        raise ValueError("invalid draft depth or decode length")
    ids, proposal, traces = [first], [], []
    context = prompt[-WINDOW:]
    start = monotonic_ns()
    while len(ids) <= count:
        block = [ids[-1], *proposal]
        # This pass always produces at least one token. The next pass
        # needs room for its pending token AND at least one proposal.
        drafting = draft is not None and len(ids) + 1 < count
        query = draft.query(context + block) if drafting else None

        def target(block=block):
            logits = model(mx.array([block]), cache=cache)
            predictions = mx.argmax(logits[0], axis=-1)
            mx.eval(predictions)
            return predictions

        if drafting and overlap is not None:
            predictions, scores, trace = overlap.run(query, target)
            traces.append(dict(trace, device="ane"))
        else:
            if drafting:
                scores = draft.gpu(query)
                mx.async_eval(scores)
                traces.append({"device": "vulkan"})
            predictions = target()
        committed, rejected = verify(proposal, predictions.tolist())
        if drafting:
            traces[-1].update(proposed=len(proposal), accepted=len(proposal) - rejected)
        if rejected and trim(cache, rejected) != rejected:
            raise RuntimeError("target KV rollback incomplete")
        context = (context + block[: len(committed)])[-WINDOW:]
        ids.extend(committed)
        room = min(depth, count - len(ids))
        proposal = (
            draft.propose(scores, rejected, ids[-1], room)
            if drafting and room > 0
            else []
        )
    mx.synchronize()
    elapsed = monotonic_ns() - start
    return {"ids": ids, "decode_ns": elapsed, "draft_trace": traces}
