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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_finish_short_windows_and_explicit_force():
    """SII semantics on top of upstream: report every slice and honor explicit force above the caller threshold."""
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (9, 0):
        pytest.skip("Hopper integration sentinel")

    def make(rows, keys):
        torch.manual_seed(1234)
        q = torch.randn(rows, 32, 128, device=device).to(torch.float8_e4m3fn)
        kv = torch.randn(keys, 128, device=device).to(q.dtype)
        w = torch.randn(rows, 32, device=device).float() / 32
        start = torch.zeros(rows, device=device, dtype=torch.int32)
        end = torch.arange(keys - rows + 1, keys + 1, device=device, dtype=torch.int32)
        scale = torch.ones(keys, device=device)
        return q, kv, w, start, end, scale

    q, kv, w, start, end, scale = make(12, 4096)
    w.zero_()
    start[:] = torch.arange(12, device=device, dtype=torch.int32) * 11 + 101
    end[:] = start + torch.tensor([0, 1, 2047, 2048, 2049, 2121] * 2, device=device, dtype=torch.int32)
    calls = []

    def finish(query, weights, lo, hi, ids, health, *extra):
        calls.append(len(ids))
        ids.copy_(torch.where(ids >= 0, ids - lo[:, None], -1))

    short = Selector(2048, device=device, pruning="off", finish=finish, chunk_size=8)
    scratch = torch.empty(short.scratch_bytes(len(q), len(kv)), device=device, dtype=torch.uint8)
    out = short.run(q, kv, w, start, end, scale, scratch=scratch)
    arange = torch.arange(2048, device=device, dtype=torch.int32)[None, :].expand(len(q), -1)
    assert calls == [8, 4]
    assert torch.equal(out, torch.where(arange < (end - start)[:, None], arange, -1))

    x = make(512, 81920)
    regular = Selector(2048, device=device, pruning="adaptive", prune_min_keys=73728)
    forced = Selector(2048, device=device, pruning="adaptive", prune_min_keys=73728, force_prune=True)
    ref = regular.run(*x)
    got = forced.run(*x)
    assert forced.last_info.pruned
    assert torch.equal(ref, got)
