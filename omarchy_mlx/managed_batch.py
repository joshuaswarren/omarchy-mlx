"""Bound MLX-LM 0.31.3's eager batch admission to the resident slots."""

from threading import local


def install(server):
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
            prompt_rows = len(batch._unprocessed_sequences) + len(batch._prompt_batch)
            if prompt_rows + len(batch._generation_batch) >= batch.completion_batch_size:
                return None  # pinned loop advances the batch on no request
            # Resolve the prefix when a prompt row is available. An eager
            # lookup while all rows are occupied would miss checkpoints that
            # those rows publish before the waiting request can start.
            if self.prompt_cache.max_size and prompt_rows >= batch.prefill_batch_size:
                return None
        return next_request(self, timeout)

    server.BatchGenerator = BoundedBatch
    server.ResponseGenerator._next_request = next_admitted_request
