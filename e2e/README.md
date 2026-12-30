# FuseLSE end to end: an LLM training step and a scoring pass

Not part of the Table 6 reproduction. This measures what the packaged kernel does inside a
real workload, at the request of the Kernel Hub maintainers.

`fuselse_e2e.py` runs on one H100 80GB (PyTorch 2.14.1+cu130, kernels 0.19.3,
transformers 5.27.1, liger-kernel 0.8.7). The kernel is a `kernel-builder` 0.19.1 build of
this branch at commit `a540add` (`torch214-cu130`, `dirty: false`), loaded with
`get_local_kernel` through `FUSELSE_KERNEL_DIR`. Raw numbers: `results/fuselse_e2e.json`.

```bash
FUSELSE_KERNEL_DIR=path/to/kernel python e2e/fuselse_e2e.py --out e2e/results
```

## Setup

- Model: transformers `LlamaForCausalLM` with the Llama-3.2-1B config (vocab 128,256), random
  init, bfloat16, SDPA. Random token ids: logsumexp is a memory-bound reduction, so its time
  depends on shape, not values.
- Only the loss changes between arms:
  - `torch_ce`: `F.cross_entropy(logits.float(), y)` (what transformers does)
  - `torch_lse`: `torch.logsumexp(logits.float()) - logit[y]`
  - `fuselse`: the same with upstream's kernel (`fuselse.logsumexp`), so a float32 copy of the logits is still made
  - `compiled_ce`: `torch.compile` of `torch_ce`
  - `fuselse_ce_bf16`: `fuselse.cross_entropy` on the bfloat16 logits. **This path is this
    repository's addition (`kernel/fuselse_cuda/cross_entropy_ext.cu`), not upstream FuseLSE.**
  - `liger_flce`: Liger fused linear cross-entropy, as a reference point
- Train step: forward, backward, fused AdamW; median of 20 after 5 warm-up.
- Scoring: no-grad forward that returns per-token log-probs, as for a GRPO or DPO reference model.

## Results (ms)

| | torch_ce | torch_lse | fuselse (fp32 copy) | compiled_ce | fuselse_ce_bf16 | liger_flce |
|---|---:|---:|---:|---:|---:|---:|
| train step, 4,096 tokens | 97.3 | 103.2 | 97.4 | 91.1 | 90.9 | 111.9 |
| train step, 16,384 tokens | 356.4 | OOM | 357.6 | 330.6 | 330.0 | 338.6 |
| peak memory, 16,384 tokens (GiB) | 59.2 | OOM | 59.2 | 43.6 | 43.6 | 36.8 |
| loss fwd+bwd alone, 16,384 tokens | 35.5 | 58.4 | 34.6 | 5.45 | 4.79 | - |

| scoring | torch.logsumexp | log_softmax + gather | fuselse (fp32 copy) | torch.compile | fuselse_ce_bf16 |
|---|---:|---:|---:|---:|---:|
| 16,384 tokens | 126.7 | 120.4 | 113.6 | 107.3 | 106.2 |
| 32,768 tokens | 242.3 | 228.5 | 214.7 | 203.0 | 201.6 |

Correctness (same weights and batch): `fuselse_ce_bf16` loss within 5.7e-6 of
`F.cross_entropy`; lm_head and layer-0 q_proj gradients 1.5% relative L2 from `torch_ce`, the
same as every other arm (bfloat16 gradients). The packaged build passes all 47 tests in
`kernel/tests`.

## Reading

- Upstream's kernel needs float32 input, so in a bfloat16 step the cast and its backward stay;
  it only matches `F.cross_entropy` and is 7-8% slower than `torch.compile`.
- With the bfloat16 path, the loss block alone is 1.14x faster than `torch.compile` and 7.4x
  faster than `F.cross_entropy`. A full step is 1.07-1.08x faster than `F.cross_entropy` and
  ties `torch.compile` (within 0.3%), with the same memory as compile and no compile step;
  the matmuls dominate the step. Scoring: 1.13x over `log_softmax`, 1.01x over compile.
