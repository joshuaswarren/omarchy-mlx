import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "serve")]

from mlx_omarchy_serve import __main__ as cli
from mlx_omarchy_serve import budget
from omarchy_mlx import managed_batch


@pytest.fixture
def server():
    class Batch:
        def __init__(self):
            self.completion_batch_size = 4
            self.prefill_batch_size = 1
            self._unprocessed_sequences = []
            self._prompt_batch = []
            self._generation_batch = []

        def close(self):
            return "closed"

    class ResponseGenerator:
        _next_request = Mock(return_value="request")

        def __init__(self):
            self.prompt_cache = SimpleNamespace(max_size=0)

    return SimpleNamespace(BatchGenerator=Batch, ResponseGenerator=ResponseGenerator)


def test_admission_counts_pending_prefill_and_decode_slots(server):
    managed_batch.install(server)
    response = server.ResponseGenerator()
    batch = server.BatchGenerator()
    batch._unprocessed_sequences.append(1)
    batch._prompt_batch.append(2)
    batch._generation_batch.extend([3, 4])
    assert response._next_request() is None
    batch._generation_batch.pop()
    assert response._next_request() == "request"
    batch._generation_batch.append(4)
    assert batch.close() == "closed"
    assert response._next_request() == "request"


def test_cache_lookup_waits_for_prompt_capacity_but_not_decode_completion(server):
    managed_batch.install(server)
    response = server.ResponseGenerator()
    batch = server.BatchGenerator()
    batch.prefill_batch_size = 2
    response.prompt_cache.max_size = 8
    batch._prompt_batch.append(1)
    assert response._next_request() == "request"  # one prefill row is still free
    batch._unprocessed_sequences.append(2)
    assert response._next_request() is None
    batch._prompt_batch.pop()
    batch._generation_batch.append(1)
    assert response._next_request() == "request"  # can see row 1's checkpoints
    batch._prompt_batch.append(3)
    response.prompt_cache.max_size = 0
    assert response._next_request() == "request"  # no cache, no lookup deferral


def test_32k_plan_and_launch_share_prefill_cap_and_full_reservation(monkeypatch):
    memory = {"weights_bytes": 8 << 30, "kv_bytes_per_token": 1024,
              "peak_estimate_bytes": 20 << 30}
    resolved = cli.Resolved("test", {"memory": memory, "availability": {"size_bytes": None}},
                            None, None, None, named=True)
    monkeypatch.setattr(budget, "admit", lambda n, _: SimpleNamespace(required=n, fits=True, lines=[]))
    monkeypatch.setattr(budget, "disk_check", lambda *_: (True, 100 << 30, "/"))
    ctx = 32768
    opts = {"prompt_cache_size": 2, "prefill_step_tokens": 512,
            "decode_concurrency": 4, "prompt_concurrency": 2}
    _, adm, _ = cli.plan_lines(resolved, ctx, "mlx-lm", None, "127.0.0.1", 8080,
                               None, None, **opts)
    argv = cli.server_argv("mlx-lm", None, Path("/m"), "127.0.0.1", 8080, ctx, **opts)
    step = int(argv[argv.index("--prefill-step-size") + 1])
    assert step == 127
    assert argv[argv.index("--decode-concurrency") + 1] == "4"
    assert argv[argv.index("--prompt-concurrency") + 1] == "2"
    baseline = budget.estimate_required(memory, ctx, step)
    assert adm.required == (baseline.total + budget.prefill_scratch_bytes(step, ctx)
                            + 5 * ctx * memory["kv_bytes_per_token"])
    with pytest.raises(budget.BudgetError, match="score buffer"):
        budget.effective_prefill_step(512, ctx, rows=256)
    with pytest.raises(budget.BudgetError, match="prompt-concurrency"):
        cli.plan_lines(resolved, ctx, "mlx-lm", None, "127.0.0.1", 8080,
                       None, None, decode_concurrency=2, prompt_concurrency=4)
    memory["kv_bytes_per_token"] = None
    with pytest.raises(budget.BudgetError, match="KV-per-token"):
        cli.plan_lines(resolved, 4096, "mlx-lm", None, "127.0.0.1", 8080,
                       None, None, decode_concurrency=4)
