# SPDX-License-Identifier: MIT
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
"""G24: the distilled block drafter trains deterministically and proposes one
block per call (scripts/g24_drafter.py)."""
import pytest

mx = pytest.importorskip('mlx.core')
pytest.importorskip('mlx_lm.models.qwen3')

from scripts import g24_drafter


@pytest.fixture
def candidate():
    qwen3 = pytest.importorskip('mlx_lm.models.qwen3')
    mx.random.seed(7)
    model = qwen3.Model(qwen3.ModelArgs(
        model_type='qwen3', hidden_size=64, num_hidden_layers=1, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
        vocab_size=128, max_position_embeddings=512, rope_theta=10000, tie_word_embeddings=True,
    ))
    model.set_dtype(mx.float32)
    model.eval()
    return model


def rule_windows(count, vocab=128):
    """Deterministic windows over a two-token rule: next = (7a + 3b + 1) % v.

    Rows carry WINDOW trunk tokens plus DRAFT_WIDTH continuation tokens, the
    label depth the labeller reads from the candidate's forward.
    """
    windows = []
    for i in range(count):
        left, right = (i * 11 + 3) % vocab, (i * 5 + 1) % vocab
        row = [left, right]
        for _ in range(g24_drafter.WINDOW + g24_drafter.DRAFT_WIDTH - 2):
            row.append((row[-2] * 7 + row[-1] * 3 + 1) % vocab)
        windows.append(row)
    return windows


def test_distilled_drafter_learns_the_candidate_and_proposes_deterministically(candidate):
    import numpy as np

    corpus = rule_windows(300)
    trained, score = g24_drafter.train_distillation(
        candidate, tokenizer=None, prefix_ids=[], questions=[], corpus=corpus)
    drafter = g24_drafter.DistilledSuffixDrafter(trained)

    # Head-1 agreement with the candidate's own greedy labels on held-out
    # windows must beat an untrained drafter on the same data.
    from scripts.g24_drafter import TinyDrafter, _block_loss_and_head1_agreement
    mx.random.seed(g24_drafter.SEED)
    untrained = TinyDrafter(128)
    xs = np.array([row[:g24_drafter.WINDOW] for row in corpus[-30:]], dtype=np.int32)
    ys = np.array(g24_drafter.label_windows(candidate, corpus[-30:]), dtype=np.int32)
    assert ys.shape[1] == g24_drafter.DRAFT_WIDTH
    _, agree_after, total = _block_loss_and_head1_agreement(trained, xs, ys)
    _, agree_before, _ = _block_loss_and_head1_agreement(untrained, xs, ys)
    assert agree_after / total > agree_before / total
    assert score > 1.0 / 128

    # One propose call, one block of at most width tokens, deterministic.
    context = list(range(40))
    block = drafter.propose(context, 3)
    assert len(block) == 3
    assert all(isinstance(tok, int) and 0 <= tok < 128 for tok in block)
    assert drafter.propose(context, 3) == block
    assert drafter.calls == 2
    with pytest.raises(ValueError, match='proposes'):
        drafter.propose(context, 4)


def test_distillation_refuses_a_tiny_corpus(candidate):
    with pytest.raises(ValueError, match='corpus too small'):
        g24_drafter.train_distillation(candidate, tokenizer=None, prefix_ids=[],
                                       questions=[], corpus=rule_windows(4))
