# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Opt-in NVMe checkpoint tier for one trusted stock MLX-LM worker."""

import os
from pathlib import Path

from omarchy_mlx.downshift_kv import PrefixKVStore


def install_prefix_kv(server, directory, version):
    generator = server.ResponseGenerator
    init = generator.__init__
    tokenize = generator._tokenize

    class PromptCache(server.LRUPromptCache):
        def __init__(self, hot, provider):
            args = provider.cli_args
            model = Path(args.model or "")
            if (args.host not in {"127.0.0.1", "::1"} or provider.is_distributed
                    or args.adapter_path or args.draft_model or args.trust_remote_code
                    or not args.model or not (model / "config.json").is_file()):
                raise ValueError("persistent prefix KV requires a loopback, local, single-model worker")
            super().__init__(hot.max_size, hot.max_bytes)
            files = []
            for path in sorted(model.iterdir()):
                if path.is_file():
                    stat = path.stat()
                    files.append((path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
            namespace = repr((str(model.resolve()), files, version, server.mx.__version__,
                              os.environ.get("MLX_OMARCHY_W8A8_PREFILL")))
            self.model_key = (args.model, None, None)
            self.store = PrefixKVStore(directory, namespace)

        def fetch_nearest_cache(self, model, tokens):
            cache, rest = super().fetch_nearest_cache(model, tokens)
            if model == self.model_key:
                # Always leave a token to drive sampling, including on an exact hit.
                if not rest:
                    cache, rest = None, tokens
                cold, tail = self.store.fetch(tokens, min_prefix=len(tokens) - len(rest))
                if cold is not None:
                    return cold, tail
            return cache, rest

        def insert_cache(self, model, tokens, prompt_cache, *, cache_type="assistant"):
            if model == self.model_key and cache_type != "assistant":
                self.store.put(tokens, prompt_cache)
            super().insert_cache(model, tokens, prompt_cache, cache_type=cache_type)

    def initialize(self, model_provider, prompt_cache):
        init(self, model_provider, PromptCache(prompt_cache, model_provider))

    def tokenize_with_prefix(self, tokenizer, request, args):
        prompt, segments, kinds, state = tokenize(self, tokenizer, request, args)
        if self.model_provider.model_key == self.prompt_cache.model_key and len(segments[-1]) > 1:
            # BatchGenerator already splits off the last token. Mark its preceding segment for storage.
            kinds = [*kinds[:-1], "user"]
        return prompt, segments, kinds, state

    generator.__init__ = initialize
    generator._tokenize = tokenize_with_prefix
