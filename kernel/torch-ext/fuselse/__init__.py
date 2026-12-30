"""FuseLSE: single-pass fused float32 logsumexp over the last dimension (CUDA).

`logsumexp` is a drop-in for `torch.logsumexp` with autograd. It runs the
fused kernel for float32 CUDA tensors reduced over the last dimension and
falls back to `torch.logsumexp` otherwise, as upstream's wrapper does.
The raw kernels take a contiguous float32 `[B, N]` tensor.

`cross_entropy` and `logsumexp_fp32` are additions of this repository, not
upstream FuseLSE (see `_ext.py`): they take float32 or bfloat16 logits and
accumulate in float32, so a bfloat16 model needs no float32 copy of its logits.
"""

import torch

from ._autograd import make_fuselse_logsumexp
from ._ext import cross_entropy, logsumexp_fp32
from ._ops import add_op_namespace_prefix, ops


def onepass_lse_float(x: torch.Tensor) -> torch.Tensor:
    """Row-wise logsumexp of a contiguous float32 [B, N] CUDA tensor (fast path, finite inputs)."""
    return ops.onepass_lse_float(x)


def onepass_lse_float_robust(x: torch.Tensor) -> torch.Tensor:
    """Like `onepass_lse_float`, with IEEE handling of NaN and +/-inf inputs."""
    return ops.onepass_lse_float_robust(x)


def onepass_lse_float_backward(grad_output: torch.Tensor, x: torch.Tensor,
                               lse_output: torch.Tensor) -> torch.Tensor:
    """Gradient of the row-wise logsumexp, reusing the forward output."""
    return ops.onepass_lse_float_backward(grad_output, x, lse_output)


@torch.library.register_fake(add_op_namespace_prefix("onepass_lse_float"))
def _onepass_lse_float_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[:1])


@torch.library.register_fake(add_op_namespace_prefix("onepass_lse_float_robust"))
def _onepass_lse_float_robust_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape[:1])


@torch.library.register_fake(add_op_namespace_prefix("onepass_lse_float_backward"))
def _onepass_lse_float_backward_fake(grad_output, x, lse_output) -> torch.Tensor:
    return torch.empty_like(x)


logsumexp = make_fuselse_logsumexp(ops, robust=True)
logsumexp.__doc__ = "Drop-in for torch.logsumexp(x, dim=-1, keepdim=False) with autograd (robust kernel)."

__all__ = [
    "cross_entropy",
    "logsumexp_fp32",
    "logsumexp",
    "onepass_lse_float",
    "onepass_lse_float_robust",
    "onepass_lse_float_backward",
]
