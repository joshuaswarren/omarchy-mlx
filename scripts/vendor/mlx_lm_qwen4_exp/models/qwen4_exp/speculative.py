"""Greedy speculative steps for the packed Qwen4 verifier."""

import mlx.core as mx
from mlx_lm.models.omarchy_dflash2_tree import greedy_commit


def speculative_step(model, tree, cache):
    """Return accepted proposals plus one bonus token, and the committed cache.

    The anchor was already emitted; the returned cache includes the anchor
    and accepted proposals, but not the bonus token (the next anchor).
    """
    if len(tree.tokens) == 1:
        prediction = model(mx.array([tree.tokens], dtype=mx.uint32), cache=cache)
        return (mx.argmax(prediction).item(),), cache

    logits, states = model.verify_tree(tree, cache)
    commit = greedy_commit(tree, mx.argmax(logits[0], axis=-1).tolist())
    emitted = tuple(tree.tokens[row] for row in commit.rows[1:]) + (commit.next_token,)
    return emitted, states[commit.rows[-1]]
