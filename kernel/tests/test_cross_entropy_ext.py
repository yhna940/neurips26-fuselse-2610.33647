"""Correctness of the repository's additions (cross_entropy, logsumexp_fp32; not upstream FuseLSE).

References are computed in float64 from the same (possibly bfloat16) inputs.
"""

import pytest
import torch
import torch.nn.functional as F


def _logits(shape, dtype, device, seed, scale=4.0):
    gen = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(shape, device=device, generator=gen) * scale).to(dtype)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 2), (3, 1000), (33, 1023), (64, 4097), (8, 128256)])
def test_logsumexp_fp32(fuselse, device, dtype, shape):
    x = _logits(shape, dtype, device, seed=shape[1])
    got = fuselse.logsumexp_fp32(x)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), torch.logsumexp(x.double(), -1), atol=1e-4, rtol=0)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_logsumexp_fp32_grad(fuselse, device, dtype):
    x = _logits((5, 7, 3001), dtype, device, seed=4).requires_grad_()
    ref = x.detach().double().requires_grad_()
    g = torch.randn(5, 7, device=device)
    fuselse.logsumexp_fp32(x).backward(g)
    torch.logsumexp(ref, -1).backward(g.double())
    assert x.grad.dtype == dtype
    # A bfloat16 gradient carries bfloat16 rounding (2^-8 relative) on top of the math.
    rtol = 1e-5 if dtype == torch.float32 else 8e-3
    torch.testing.assert_close(x.grad.double(), ref.grad, atol=1e-5, rtol=rtol)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("V", [1023, 32000, 128256])
def test_cross_entropy_matches_torch(fuselse, device, dtype, reduction, V):
    rows = 257
    x = _logits((rows, V), dtype, device, seed=V).requires_grad_()
    gen = torch.Generator(device=device).manual_seed(V + 1)
    y = torch.randint(0, V, (rows,), device=device, generator=gen)
    y[::7] = -100  # some ignored rows
    ref_x = x.detach().double().requires_grad_()
    out = fuselse.cross_entropy(x, y, reduction=reduction)
    ref = F.cross_entropy(ref_x, y, reduction=reduction)
    torch.testing.assert_close(out.double(), ref, atol=2e-4, rtol=1e-5)
    g = torch.rand_like(ref)
    out.backward(g.float())
    ref.backward(g)
    assert x.grad.dtype == dtype
    # --use_fast_math exp gives ~1e-6 relative error per element, so the absolute tolerance
    # scales with the upstream gradient; a bfloat16 gradient adds 2^-8 relative rounding.
    gmax = g.abs().max().item() if reduction != "mean" else 1.0
    atol = max((1e-5 if dtype == torch.float32 else 1e-4) * gmax, 1e-7)
    rtol = 1e-5 if dtype == torch.float32 else 8e-3
    torch.testing.assert_close(x.grad.double(), ref_x.grad, atol=atol, rtol=rtol)
    assert (x.grad[::7] == 0).all()


@pytest.mark.kernels_ci
def test_cross_entropy_3d_and_offset_storage(fuselse, device):
    # A view with a storage offset that is not a multiple of 16 bytes exercises the scalar paths.
    base = _logits((2 * 9 * 5003 + 3,), torch.bfloat16, device, seed=9)
    x = base[3:].view(2, 9, 5003).requires_grad_()
    y = torch.randint(0, 5003, (2, 9), device=device)
    ref_x = x.detach().double().requires_grad_()
    out = fuselse.cross_entropy(x, y)
    ref = F.cross_entropy(ref_x.view(-1, 5003), y.view(-1))
    torch.testing.assert_close(out.double(), ref, atol=2e-4, rtol=1e-5)
    out.backward()
    ref.backward()
    torch.testing.assert_close(x.grad.double(), ref_x.grad, atol=1e-5, rtol=8e-3)


@pytest.mark.kernels_ci
def test_cross_entropy_compiles(fuselse, device):
    x = _logits((64, 4096), torch.bfloat16, device, seed=5).requires_grad_()
    y = torch.randint(0, 4096, (64,), device=device)
    f = torch.compile(lambda a, b: fuselse.cross_entropy(a, b), fullgraph=True)
    out = f(x, y)
    torch.testing.assert_close(out, F.cross_entropy(x.float(), y), atol=2e-4, rtol=1e-5)
    out.backward()
    assert x.grad is not None and x.grad.dtype == torch.bfloat16
