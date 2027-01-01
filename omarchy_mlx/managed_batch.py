"""Bound MLX-LM 0.31.3's eager batch admission to the resident slots."""

from threading import local


def install(server, *, governor=None):
    # The pinned server pulls another HTTP request before every generation
    # iteration. It fetches and copies cached state during insert_segments,
    # *not* when the row finally gets a prompt slot. Bound all three stages,
    # including that pending queue, before letting it dequeue another request.
    # _generate both constructs the batch and polls _next_request on its
    # generation thread. HTTP threads only enqueue requests.
    current = local()
    next_request = server.ResponseGenerator._next_request

    class BoundedBatch(server.BatchGenerator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            current.batch = self

        def close(self):
            current.batch = None
            return super().close()

    def next_admitted_request(self, timeout=None):
        batch = getattr(current, "batch", None)
        if batch is not None:
            if governor is not None and not getattr(self, "_is_distributed", False):
                decision = governor.observe()
                if decision.reject_prefill:
                    # Let the inner thermal hook update the batch cap and reject
                    # arriving prefill requests instead of stalling behind full.
                    return next_request(self, timeout)
                if (isinstance(decision.batch_size, int) and decision.batch_size > 0
                        and batch.completion_batch_size != decision.batch_size):
                    batch.completion_batch_size = decision.batch_size
            resident = (len(batch._unprocessed_sequences)
                        + len(batch._prompt_batch) + len(batch._generation_batch))
            if resident >= batch.completion_batch_size:
                return None  # pinned loop advances the batch on no request
        return next_request(self, timeout)

    server.BatchGenerator = BoundedBatch
    server.ResponseGenerator._next_request = next_admitted_request
