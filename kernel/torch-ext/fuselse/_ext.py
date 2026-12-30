"""bfloat16 logsumexp and a fused cross-entropy built on FuseLSE's single-pass merge.

Added in this repository; not part of upstream FuseLSE. The CUDA code is
fuselse_cuda/cross_entropy_ext.cu. Both functions accept float32 or bfloat16
logits, read them once per pass in their own dtype, and do all math in float32,
so a training step no longer has to materialize a float32 copy of the logits.
"""

from __future__ import annotations

import torch

from ._ops import add_op_namespace_prefix, ops

_SUPPORTED = (torch.float32, torch.bfloat16)


@torch.library.register_fake(add_op_namespace_prefix("lse_forward_ext"))
def _lse_forward_ext_fake(x, target, ignore_index, robust):
    rows = x.shape[0]
    lse = x.new_empty((rows,), dtype=torch.float32)
    loss = x.new_empty((rows if target is not None else 0,), dtype=torch.float32)
    return lse, loss


@torch.library.register_fake(add_op_namespace_prefix("lse_backward_ext"))
def _lse_backward_ext_fake(grad_rows, x, lse, target, ignore_index):
    return torch.empty_like(x)


class _LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        lse, _ = ops.lse_forward_ext(flat, None, -100, True)
        ctx.save_for_backward(flat, lse)
        ctx.shape = x.shape
        return lse.view(x.shape[:-1])

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        flat, lse = ctx.saved_tensors
        g = ops.lse_backward_ext(grad.reshape(-1).float().contiguous(), flat, lse, None, -100)
        return g.view(ctx.shape)


def logsumexp_fp32(x: torch.Tensor) -> torch.Tensor:
    """Logsumexp over the last dimension of a float32 or bfloat16 CUDA tensor, returned in float32.

    Unlike `torch.logsumexp`, a bfloat16 input gives a float32 result; the
    accumulation is float32 either way. The gradient has the input's dtype.
    """
    if not x.is_cuda or x.dtype not in _SUPPORTED or x.shape[-1] < 1:
        return torch.logsumexp(x.float(), dim=-1)
    return _LogSumExp.apply(x)


class _CrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target, ignore_index, reduction):
        x = logits.reshape(-1, logits.shape[-1]).contiguous()
        t = target.reshape(-1).contiguous()
        lse, loss = ops.lse_forward_ext(x, t, ignore_index, False)
        if reduction == "mean":
            count = (t != ignore_index).sum().clamp(min=1).float()
            out = loss.sum() / count
        elif reduction == "sum":
            count = None
            out = loss.sum()
        else:
            count = None
            out = loss.view(target.shape)
        ctx.save_for_backward(x, t, lse, *([] if count is None else [count]))
        ctx.ignore_index, ctx.reduction, ctx.shape = ignore_index, reduction, logits.shape
        return out

    @staticmethod
    def backward(ctx, grad):
        x, t, lse, *rest = ctx.saved_tensors
        rows = x.shape[0]
        if ctx.reduction == "mean":
            g = (grad.float() / rest[0]).expand(rows)
        elif ctx.reduction == "sum":
            g = grad.float().expand(rows)
        else:
            g = grad.reshape(-1).float()
        gx = ops.lse_backward_ext(g.contiguous(), x, lse, t, ctx.ignore_index)
        return gx.view(ctx.shape), None, None, None


def cross_entropy(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = -100,
                  reduction: str = "mean") -> torch.Tensor:
    """`F.cross_entropy(logits.float(), target)` over the last dimension, without the float32 copy.

    logits: float32 or bfloat16 CUDA tensor [..., V]; target: int64 [...].
    Forward is one pass over the logits (single-pass logsumexp plus the target
    logit); backward is one pass that writes softmax - one_hot, scaled, in the
    logits' dtype. Rows with target == ignore_index give loss 0 and gradient 0.
    Target values must lie in [0, V) or equal ignore_index.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction {reduction!r}")
    if not logits.is_cuda or logits.dtype not in _SUPPORTED:
        return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                 target.reshape(-1), ignore_index=ignore_index,
                                                 reduction=reduction)
    return _CrossEntropy.apply(logits, target.long(), ignore_index, reduction)
