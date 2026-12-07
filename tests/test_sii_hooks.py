import pytest
import torch

from flashtopk import Selector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_scratch_initializes_sample_state_and_calls_finish():
    """Caller-owned scratch must initialize all sample buffers before pruning."""
    rows, keys = 4, 128
    torch.manual_seed(0)
    q = torch.randn(rows, 32, 128, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(keys, 128, dtype=torch.bfloat16, device="cuda")
    q, kv = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
    weights = torch.randn(rows, 32, dtype=torch.float32, device="cuda") / 32
    scales = torch.ones(keys, dtype=torch.float32, device="cuda")
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    called = 0

    def finish(*args):
        nonlocal called
        called += 1

    selector = Selector(pruning="always", finish=finish, observe_mask=True)
    scratch = torch.empty(selector.scratch_bytes(rows, keys), dtype=torch.uint8, device="cuda")
    indices = selector.run(q, kv, weights, ks, ke, scales, scratch=scratch)
    torch.cuda.synchronize()
    assert indices.shape == (rows, 2048)
    assert indices.dtype == torch.int32
    assert torch.unique(indices[0]).numel() == keys + 1
    assert called == 1
    assert selector._arena is None
