"""Correctness of the packaged FuseLSE kernels against torch.logsumexp.

Tolerances follow the reproduction's pre-registered rule: max abs error
<= 1e-4 passes. Inputs are U(-100, 0) like the paper, plus N(0, 1).
"""

import math

import pytest
import torch

ATOL = 1e-4


def _uniform(shape, device, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(shape, device=device, generator=gen) * -100.0


@pytest.mark.kernels_ci
@pytest.mark.parametrize("shape", [(1, 2), (3, 1000), (64, 4097), (512, 128256)])
@pytest.mark.parametrize("name", ["onepass_lse_float", "onepass_lse_float_robust"])
def test_forward_matches_torch(fuselse, device, shape, name):
    x = _uniform(shape, device, seed=shape[1])
    got = getattr(fuselse, name)(x)
    torch.testing.assert_close(got, torch.logsumexp(x, dim=-1), atol=ATOL, rtol=0)


@pytest.mark.kernels_ci
def test_normal_inputs(fuselse, device):
    x = torch.randn(256, 32000, device=device, generator=torch.Generator(device=device).manual_seed(1))
    torch.testing.assert_close(fuselse.onepass_lse_float(x), torch.logsumexp(x, -1), atol=ATOL, rtol=0)


@pytest.mark.kernels_ci
def test_unaligned_rows(fuselse, device):
    # Odd row length makes every row after the first start off a 16-byte boundary,
    # which exercises the kernel's scalar prefix before the float4 loads.
    x = _uniform((33, 1023), device, seed=2)
    torch.testing.assert_close(fuselse.onepass_lse_float(x), torch.logsumexp(x, -1), atol=ATOL, rtol=0)


@pytest.mark.kernels_ci
def test_robust_special_values(fuselse, device):
    x = torch.zeros(4, 64, device=device)
    x[0, :] = -math.inf
    x[1, 3] = math.inf
    x[2, 5] = math.nan
    x[3, :32] = -math.inf
    torch.testing.assert_close(fuselse.onepass_lse_float_robust(x), torch.logsumexp(x, -1),
                               atol=ATOL, rtol=0, equal_nan=True)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("keepdim", [False, True])
def test_logsumexp_autograd(fuselse, device, keepdim):
    x = _uniform((2, 8, 3000), device, seed=3).requires_grad_()
    ref = x.detach().clone().requires_grad_()
    out = fuselse.logsumexp(x, dim=-1, keepdim=keepdim)
    expected = torch.logsumexp(ref, dim=-1, keepdim=keepdim)
    torch.testing.assert_close(out, expected, atol=ATOL, rtol=0)
    grad = torch.randn_like(out)
    out.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, ref.grad, atol=1e-5, rtol=1e-4)


def test_logsumexp_falls_back(fuselse, device):
    x = torch.randn(16, 100, device=device, dtype=torch.float16)
    torch.testing.assert_close(fuselse.logsumexp(x, dim=0), torch.logsumexp(x, dim=0))


def test_torch_compile(fuselse, device):
    x = _uniform((8, 5000), device, seed=4)
    compiled = torch.compile(fuselse.onepass_lse_float, fullgraph=True)
    torch.testing.assert_close(compiled(x), torch.logsumexp(x, -1), atol=ATOL, rtol=0)
