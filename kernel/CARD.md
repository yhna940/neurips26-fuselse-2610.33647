---
library_name: kernels
license: mit
tags:
  - kernels
  - logsumexp
  - cuda
---

# FuseLSE: single-pass fused logsumexp

A CUDA kernel for **row-wise float32 logsumexp** that reads each row from memory once. Each thread folds its elements into a running log-sum-exp with the pairwise identity `max(x, y) + log(1 + exp(min - max))`, then warps and the block merge their partial results the same way. Standard implementations make two passes, one for the max and one for the sum of exponentials, so at large vocabulary sizes, where logsumexp is memory-bound, FuseLSE halves the traffic.

Paper: [Speeding up Log-Sum-Exp: Kernel Fusion at the Memory Wall, Integer Arithmetic at the Compute Wall](https://arxiv.org/abs/2610.33647). Kernel by the paper's authors, [lingyunyao/fuselse](https://github.com/lingyunyao/fuselse) at `5a4d912` (MIT), repackaged for the `kernels` library.

## Usage

This is a plain model repository, not a Kernel Hub (`kernel`-type) repository, so `kernels.get_kernel` cannot load it; download it and load it with `get_local_kernel` (tested with `kernels` 0.19.1). It holds one build, for PyTorch 2.14 with CUDA 13.0 on x86_64 Linux, under `build/`.

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

fuselse = get_local_kernel(Path(snapshot_download("yhna/fuselse-kernel")))

logits = torch.randn(512, 128256, device="cuda")
lse = fuselse.logsumexp(logits, dim=-1)          # drop-in for torch.logsumexp, with autograd
lse = fuselse.onepass_lse_float(logits)          # raw kernel: contiguous float32 [B, N]
```

| function | what it does |
|---|---|
| `logsumexp(x, dim=-1, keepdim=False)` | `torch.logsumexp` replacement with autograd. Uses the robust kernel for float32 CUDA tensors reduced over the last dim, and `torch.logsumexp` for anything else. |
| `onepass_lse_float(x)` | the fast kernel measured in the paper. Assumes finite inputs. |
| `onepass_lse_float_robust(x)` | same kernel with IEEE NaN and ±inf handling. |
| `onepass_lse_float_backward(grad, x, lse)` | gradient `grad * exp(x - lse)` using the saved forward output. |
| `cross_entropy(logits, target, ignore_index=-100, reduction="mean")` | **Addition, not upstream.** `F.cross_entropy(logits.float(), target)` for float32 or bfloat16 logits without a float32 copy: one single-pass read forward, one pass backward writing `softmax - one_hot` in the logits' dtype. |
| `logsumexp_fp32(x)` | **Addition, not upstream.** Logsumexp over the last dim of a float32 or bfloat16 tensor, accumulated and returned in float32 (robust merge), with autograd. |

The ops have fake implementations, so they work under `torch.compile(fullgraph=True)`.

## Measured (H100 80GB, Table 6 shape)

`(B, N) = (512, 128256)`, float32 `U(-100, 0)`. CUDA events around 100 calls after warmup, mean of 3 runs, compile time excluded.

| method | ms | FuseLSE speedup |
|---|---:|---:|
| FuseLSE `onepass_lse_float` | 0.0889 | — |
| `torch.compile(torch.logsumexp)` | 0.1636 | 1.84x |
| JAX/XLA `jax.nn.logsumexp` | 0.1851 | 2.08x |
| eager `torch.logsumexp` | 0.5807 | 6.53x |

Max abs error against `torch.logsumexp`: 9.5e-06. The numbers come from an independent reproduction of the paper's Table 6, which matched the paper's H100 row within 0.6%. That run built the kernel with `torch.utils.cpp_extension`; this package compiles the same source with the same `--use_fast_math` flag.

## Additions in this package (not upstream)

Upstream's kernel takes float32 input. In a bfloat16 training step that means materializing a float32 copy of the logits, which costs more than the logsumexp. `fuselse_cuda/cross_entropy_ext.cu` and `torch-ext/fuselse/_ext.py` are written for this package, not by the FuseLSE authors. They reuse upstream's design (one block per row, 16-byte vector loads, the pairwise merge, warp and block reduction) for float32 or bfloat16 input with float32 accumulation, and add a fused cross-entropy.

## Differences from upstream

- The CUDA source is upstream's `fused_fp32_kernel.cu` with `<torch/all.h>` in place of `<torch/extension.h>`. Its pybind11 module is replaced by Torch op registration.
- The autograd wrapper is upstream's `autograd.py`, unchanged.
- Only the float32 kernel is packaged. Upstream's FP16-input and Q16.16 integer variants are not.

## License

MIT. The upstream kernel is copyright 2026 the FuseLSE authors; the additions above are by this package's author.
