"""Exercise the 0.31.3 generation batch after pruning and admitting requests."""
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import _apply, _pristine_venv
from tests.test_mlxlm_generation_failure import extract


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    root = _pristine_venv(tmp_path_factory.mktemp("batch-slots"), "0.31.3")
    result = _apply(root)
    assert result.returncode == 0, result.stdout[-400:] + result.stderr[-400:]
    source = root / "lib/python3.11/site-packages/mlx_lm/generate.py"

    class Rows(list):
        def __getitem__(self, keep):
            return Rows(list.__getitem__(self, i) for i in keep)

    namespace = {
        "mx": SimpleNamespace(concatenate=lambda pair: Rows(pair[0] + pair[1])),
        "TokenBuffer": list,
        "_extend_cache": lambda left, right: left + right,
    }
    cls = extract(source, "GenerationBatch", {"__init__", "filter", "extend"}, namespace)
    # Stand in for the first model call. The next step dispatches by row index.
    cls._step = lambda self: self._next_logprobs.extend([None] * len(self.uids))
    stop = SimpleNamespace(make_state=lambda: None)

    def make(uids, samplers, processors):
        return cls(None, uids, Rows(uids), [], [[] for _ in uids], samplers,
                   None, processors, [stop] * len(uids), [3] * len(uids))

    return make


@pytest.mark.parametrize("keep", [[], [1]])
def test_plain_rows_do_not_displace_next_request(batch, keep):
    active = batch([10, 11], [None, None], [[], []])
    active.filter(keep)
    sampler, bias = object(), object()
    active.extend(batch([12], [sampler], [[bias]]))

    assert active.uids == [10 + i for i in keep] + [12]
    assert active.samplers == [None] * len(keep) + [sampler]
    assert active.logits_processors == [[] for _ in keep] + [[bias]]

    active.filter([len(keep)])
    assert active.uids == [12]
    assert active.samplers == [sampler]
    assert active.logits_processors == [[bias]]


def test_omitted_and_none_slots_are_safe_in_mixed_batches(batch):
    active = batch([10], [], [])
    bias = object()
    active.extend(batch([11, 12], [None, None], [None, [bias]]))
    assert active.samplers == [None, None, None]
    assert active.logits_processors == [[], [], [bias]]
