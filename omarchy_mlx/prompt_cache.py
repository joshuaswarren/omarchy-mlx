from collections import deque
from copy import deepcopy

from mlx_lm.models.cache import LRUPromptCache, can_trim_prompt_cache, trim_prompt_cache


def _nearest_entry(node):
    pending = deque([(node, 0)])
    while True:
        node, depth = pending.popleft()
        entry = node.get("__value__")
        if entry is not None:
            return entry, depth
        # At equal depth, preserve mlx-lm's reverse insertion order.
        for child in reversed(node.values()):
            pending.append((child, depth + 1))


class FastPromptCache(LRUPromptCache):
    def fetch_nearest_cache(self, model, tokens):
        node = self._trie._trie.get(model)
        if node is None:
            return None, tokens

        shorter = None
        short_length = 0
        for common, tok in enumerate(tokens):
            child = node.get(tok)
            if child is None:
                break
            node = child
            entry = node.get("__value__")
            if entry is not None:
                shorter, short_length = entry, common + 1
        else:
            entry = node.get("__value__")
            if entry is not None:
                return deepcopy(entry.prompt_cache), []
            common = len(tokens)

        # The pinned cache does not use a one-token entry as a shorter fallback.
        if short_length == 1:
            shorter, short_length = None, 0
        if common > short_length:
            entry, extra = _nearest_entry(node)
            if can_trim_prompt_cache(entry.prompt_cache):
                cache = deepcopy(entry.prompt_cache)
                prefix = min(len(tokens) - 1, common)
                trim_prompt_cache(cache, common + extra - prefix)
                return cache, tokens[prefix:]

        if shorter is not None:
            return deepcopy(shorter.prompt_cache), tokens[short_length:]
        return None, tokens
