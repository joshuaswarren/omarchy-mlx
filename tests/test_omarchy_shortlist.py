"""Compare compact logits with exactly the same rows of the verifier's full head."""

import struct

import pytest

mx = pytest.importorskip('mlx.core')
nn = pytest.importorskip('mlx.nn')
from scripts.omarchy_shortlist import DraftShortlist


@pytest.mark.parametrize('bits', [None, 4, 8])
def test_draft_rows_and_dynamic_capacity(tmp_path, bits):
    mx.random.seed(1)
    head = nn.Linear(64, 128, bias=True)
    if bits:
        head = nn.QuantizedLinear.from_linear(head, group_size=32, bits=bits)
    x = mx.random.uniform(shape=(1, 2, 64))
    reference = head(x)[..., :100]
    path = tmp_path / 'draft.bin'
    path.write_bytes(struct.pack('<4i', 87, 4, 87, 2))
    shortlist = DraftShortlist(head, 100, path, dynamic=2)
    for tokens, expected in [([], [87, 4, 2]), ([7, 7, 2, 99], [87, 4, 2, 7, 99])]:
        shortlist.observe(tokens)
        logits, ids = shortlist.logits_and_ids(x)
        assert ids.tolist() == expected
        assert mx.allclose(logits, reference[..., ids], atol=1e-5).item()
    shortlist.observe([8])
    logits, ids = shortlist.logits_and_ids(x)
    assert ids is None and mx.array_equal(logits, reference).item()
    independent = DraftShortlist(head, 100, path)
    assert independent.logits_and_ids(x)[1].tolist() == [87, 4, 2]
    assert independent.logits_and_ids(x, full=True)[1] is None


def test_auto_never_scores_padding_or_unfilled_rows():
    head = nn.Linear(2, 32800, bias=False)
    x = mx.ones((1, 2))
    shortlist = DraftShortlist(head, 32770, dynamic=4096)
    shortlist.observe([32769])
    logits, ids = shortlist.logits_and_ids(x)
    assert logits.shape == (1, 32769)
    assert ids[-1].item() == 32769
    assert DraftShortlist(head, 32).logits_and_ids(x)[0].shape == (1, 32)


@pytest.mark.parametrize('data', [b'', b'bad', struct.pack('<i', -1), struct.pack('<i', 32)])
def test_invalid_vocabulary(tmp_path, data):
    path = tmp_path / 'draft.bin'
    path.write_bytes(data)
    with pytest.raises(ValueError):
        DraftShortlist(nn.Linear(4, 64), 32, path)
