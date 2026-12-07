# FuseLSE Table 6 reproduction

- Source file: `nvidia_h100_80gb_hbm3.json`
- GPU: NVIDIA H100 80GB HBM3
- Verdict: **verified**
- Reason: Correctness passed (max abs 9.537e-06 <= 1e-04). Eager speedup 6.53x (bar 4x). Torch.compile speedup 1.84x (bar 1.5x). JAX/XLA speedup 2.08x (bar 1.5x).

## Rule

Correctness fail line is max abs error > 1e-3 versus `torch.logsumexp` at (512, 128256). Pass line is <= 1e-4. Speedup fail lines are < 4x versus eager and < 1.5x versus each compiler baseline that ran (torch.compile, JAX/XLA). `verified` requires a V100, H100, or H200, a correctness pass, all three baselines, and speedups that clear those bars after subtracting one sample standard deviation. Any other GPU is `inconclusive` when the relative bars hold, because Table 6 did not publish milliseconds for it. A below-bar speedup or a failed correctness check is `falsified` on the measured GPU.

Paper bands (descriptive, not the fail line): 1.8–2.1x versus torch.compile / XLA and 6.3–6.9x versus eager. Eager milliseconds are not in Table 6.

## Paper shape (512, 128256) float32

| method | paper ms (this GPU family) | measured mean ± std ms |
|---|---:|---:|
| fuselse | 0.0894 | 0.0889 ± 2.41e-05 |
| fuselse_robust_wrapper | — | 0.1186 ± 9.55e-05 |
| eager | — | 0.5807 ± 0.00015 |
| torch_compile | 0.163 | 0.1636 ± 0.000425 |
| xla | 0.184 | 0.1851 ± 0.00123 |

| comparison | paper band | measured ratio of means | per-run mean ± std |
|---|---|---:|---:|
| FuseLSE vs eager | 6.3–6.9x | 6.53x | 6.53 ± 0.00329 |
| FuseLSE vs torch.compile | 1.8–2.1x | 1.84x | 1.84 ± 0.00466 |
| FuseLSE vs XLA | 1.8–2.1x | 2.08x | 2.08 ± 0.0138 |

## Other shapes

| B | N | eager ms | torch.compile ms | FuseLSE ms | vs eager | vs compile |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 128256 | 0.5807 | 0.1636 | 0.0889 | 6.532 | 1.84 |

## Failures

None recorded in this JSON.

## Environment

- GPU: NVIDIA H100 80GB HBM3
- capability: [9, 0]
- driver: None
- torch CUDA: 13.0
- nvcc: Cuda compilation tools, release 13.0, V13.0.88
- torch: 2.14.1+cu130
- triton: 3.8.0
- python: 3.12.15
- FuseLSE commit: `5a4d9129ab49efd7b916b9f5c2b0cdef0fd1ff4f`


# FuseLSE Table 6 reproduction

- Source file: `nvidia_h200.json`
- GPU: NVIDIA H200
- Verdict: **verified**
- Reason: Correctness passed (max abs 9.537e-06 <= 1e-04). Eager speedup 6.86x (bar 4x). Torch.compile speedup 1.8x (bar 1.5x). JAX/XLA speedup 1.99x (bar 1.5x).

## Rule

Correctness fail line is max abs error > 1e-3 versus `torch.logsumexp` at (512, 128256). Pass line is <= 1e-4. Speedup fail lines are < 4x versus eager and < 1.5x versus each compiler baseline that ran (torch.compile, JAX/XLA). `verified` requires a V100, H100, or H200, a correctness pass, all three baselines, and speedups that clear those bars after subtracting one sample standard deviation. Any other GPU is `inconclusive` when the relative bars hold, because Table 6 did not publish milliseconds for it. A below-bar speedup or a failed correctness check is `falsified` on the measured GPU.

Paper bands (descriptive, not the fail line): 1.8–2.1x versus torch.compile / XLA and 6.3–6.9x versus eager. Eager milliseconds are not in Table 6.

## Paper shape (512, 128256) float32

| method | paper ms (this GPU family) | measured mean ± std ms |
|---|---:|---:|
| fuselse | 0.0674 | 0.06701 ± 5.82e-05 |
| fuselse_robust_wrapper | — | 0.1139 ± 0.000153 |
| eager | — | 0.4597 ± 0.00019 |
| torch_compile | 0.12 | 0.1204 ± 0.000105 |
| xla | 0.134 | 0.1331 ± 0.000508 |

| comparison | paper band | measured ratio of means | per-run mean ± std |
|---|---|---:|---:|
| FuseLSE vs eager | 6.3–6.9x | 6.86x | 6.86 ± 0.00677 |
| FuseLSE vs torch.compile | 1.8–2.1x | 1.8x | 1.8 ± 0.000468 |
| FuseLSE vs XLA | 1.8–2.1x | 1.99x | 1.99 ± 0.00598 |

## Other shapes

| B | N | eager ms | torch.compile ms | FuseLSE ms | vs eager | vs compile |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 128256 | 0.4597 | 0.1204 | 0.06701 | 6.859 | 1.796 |

## Failures

None recorded in this JSON.

## Environment

- GPU: NVIDIA H200
- capability: [9, 0]
- driver: None
- torch CUDA: 13.0
- nvcc: Cuda compilation tools, release 13.0, V13.0.88
- torch: 2.14.1+cu130
- triton: 3.8.0
- python: 3.12.15
- FuseLSE commit: `5a4d9129ab49efd7b916b9f5c2b0cdef0fd1ff4f`


# IntLSE on CPU (Tables 4 and 5)

- Source file: `results/cpu/amd_ryzen_5_5600x_6_core_processor.json`
- CPU: AMD Ryzen 5 5600X 6-Core Processor, one thread (paper: Intel Xeon Gold 6148, one thread for both methods)
- Accuracy verdict: **verified**
- Timing pattern against Table 5: **consistent** constant_time yes, no_underflow_not_slower yes, underflow_5x yes

| input | underflow % (paper) | p95 error IntLSE (paper) | torch ms (paper) | IntLSE ms (paper) | speedup (paper) |
|---|---:|---:|---:|---:|---:|
| U(-1,0) | 0.0 (0.0) | 1.4e-04 (1.4e-04) | 45.6 (33.0) | 13.0 (27.6) | 3.5x (1.2x) |
| U(-100,0) | 12.7 (12.7) | 1.4e-03 (1.4e-03) | 119.9 (294.4) | 13.4 (27.6) | 9.0x (10.7x) |
| U(-500,0) | 82.5 (82.5) | 1.7e-03 (1.7e-03) | 188.6 (389.1) | 13.4 (27.6) | 14.1x (14.1x) |
| N(0,1) | 0.0 (0.0) | 6.7e-04 (6.5e-04) | 45.9 (34.2) | 13.1 (27.6) | 3.5x (1.2x) |
| N(0,20^2) | 52.5 (50.2) | 4.8e-03 (4.2e-03) | 261.6 (606.9) | 13.4 (27.6) | 19.5x (22.0x) |
| U(-1000,1000) | 95.6 (95.6) | 2.1e-03 (2.1e-03) | 180.7 (358.6) | 13.4 (27.6) | 13.5x (13.0x) |
| near ties N(0,1e-8) | 0.0 (0.0) | 4.8e-04 (4.8e-04) | 47.2 (36.3) | 13.0 (27.6) | 3.6x (1.3x) |
| one +1000 entry | 100.0 (100.0) | 0.0e+00 (6.1e-05) | 179.5 (304.5) | 13.2 (27.6) | 13.6x (11.0x) |
| 50% -inf mask (robust) | 0.0 (–) | 3.0e-04 (3.0e-04) | 93.1 (188.8) | 12.7 (29.9) | 7.3x (6.3x) |

Environment: PyTorch 2.14.1+cu130, NumPy 2.5.5, gcc 15.2.0. B = 128, N = 128,256, seeds [0, 1, 2], median of 10 calls after 3 warmups.


# Applications

**Particle filter (Figure 8), CPU: consistent** with the paper. AMD Ryzen 5 5600X 6-Core Processor, one thread (paper: Intel(R) Xeon(R) Gold 6134 CPU @ 3.20GHz); `particles` 0.4. IntLSE's speedup over each library, paper's in parentheses:

| N | vs SciPy | vs NumPy | vs torch | IntLSE mean error |
|---:|---:|---:|---:|---:|
| 50 | 28.6x (14.3x) | 2.1x (2.0x) | 3.5x (4.7x) | 1.2e-02 (1.5e-02) |
| 100 | 28.9x (15.4x) | 2.2x (2.1x) | 3.5x (5.2x) | 4.6e-02 (4.5e-02) |
| 200 | 29.0x (14.5x) | 2.2x (2.1x) | 3.5x (5.1x) | 1.1e-02 (1.1e-02) |
| 500 | 25.1x (12.7x) | 2.1x (1.8x) | 3.2x (4.3x) | 3.0e-02 (2.9e-02) |
| 1,000 | 23.0x (11.4x) | 2.1x (1.8x) | 2.9x (3.6x) | 1.2e-02 (1.2e-02) |
| 2,000 | 18.9x (9.1x) | 2.0x (1.5x) | 2.6x (2.8x) | 2.8e-03 (2.7e-03) |

**RLHF log-softmax, GPU: not consistent** with the paper. NVIDIA H100 80GB HBM3 (paper: Tesla V100-PCIE-32GB), TRL 1.0.0. Time of `selective_log_softmax` with each logsumexp, paper's speedups in parentheses:

| model (V, B) | torch ms | FuseLSE ms | FuseLSE speedup | GPU IntLSE speedup | IntLSE mean error |
|---|---:|---:|---:|---:|---:|
| Llama-2 (32,000, 8) | 2.51 | 0.39 | 6.5x (6.1x) | 5.5x (6.0x) | 5.9e-03 (5.4e-03) |
| GPT-2 (50,257, 8) | 3.77 | 0.59 | 6.4x (6.2x) | 6.0x (6.0x) | 1.3e-02 (1.3e-02) |
| Llama-3 (128,256, 4) | 4.54 | 0.70 | 6.5x (6.3x) | 6.2x (6.1x) | 1.1e-02 (9.9e-03) |
| Gemma (256,128, 2) | 4.45 | 0.69 | 6.5x (6.3x) | 6.3x (6.2x) | 1.3e-02 (1.5e-02) |

**Probabilistic circuits (PyJuice HCLT, MNIST), GPU: consistent** with the paper. NVIDIA H100 80GB HBM3 (paper: Tesla V100-PCIE-32GB), batch 512, PyJuice `328bf880`. Forward pass of the whole circuit with each sum-layer kernel, paper's values in parentheses:

| latents K | torch ms | PyJuice ms | FuseLSE ms | FuseLSE vs torch | FuseLSE vs PyJuice | GPU IntLSE vs torch | FuseLSE error | IntLSE error |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 12.62 | 2.61 | 1.93 | 6.5x (6.1x) | 1.35x (1.49x) | 6.6x (6.3x) | 3.3e-04 (4.0e-04) | 0.43 (0.45) |
| 8 | 13.68 | 2.74 | 2.04 | 6.7x (6.2x) | 1.34x (1.52x) | 6.7x (6.3x) | 3.5e-04 (4.2e-04) | 1.33 (1.24) |
| 16 | 13.65 | 2.69 | 2.04 | 6.7x (6.3x) | 1.32x (1.53x) | 6.7x (6.4x) | 2.9e-04 (3.3e-04) | 1.29 (1.25) |
| 32 | 12.94 | 2.69 | 1.96 | 6.6x (6.4x) | 1.37x (1.55x) | 6.6x (6.4x) | 2.7e-04 (3.0e-04) | 1.25 (1.26) |

# Kernel sweeps

**N sweep (Figure 3), GPU: consistent** with the paper. NVIDIA H100 80GB HBM3 (paper: Tesla V100-PCIE-32GB), B = 512. Speedup over `torch.logsumexp`, paper's in parentheses:

| input | N | FuseLSE | GPU IntLSE |
|---|---:|---:|---:|
| U(-1,0) | 2 | 9.0x (10.7x) | 9.6x (10.5x) |
| U(-1,0) | 1,024 | 9.3x (10.6x) | 6.3x (4.8x) |
| U(-1,0) | 16,384 | 10.2x (6.4x) | 5.8x (5.6x) |
| U(-1,0) | 32,000 | 6.3x (6.3x) | 5.1x (5.8x) |
| U(-1,0) | 65,536 | 6.4x (6.3x) | 5.4x (6.0x) |
| U(-1,0) | 128,256 | 6.5x (6.2x) | 5.6x (6.1x) |
| U(-100,0) | 2 | 9.2x (10.6x) | 9.4x (10.8x) |
| U(-100,0) | 1,024 | 9.5x (11.2x) | 9.7x (9.9x) |
| U(-100,0) | 16,384 | 9.7x (6.4x) | 7.3x (6.2x) |
| U(-100,0) | 32,000 | 6.3x (6.3x) | 5.5x (6.1x) |
| U(-100,0) | 65,536 | 6.4x (6.3x) | 5.6x (6.2x) |
| U(-100,0) | 128,256 | 6.5x (6.2x) | 5.7x (6.2x) |
| U(-500,0) | 2 | 9.5x (10.5x) | 9.7x (10.6x) |
| U(-500,0) | 1,024 | 9.1x (10.7x) | 9.6x (9.0x) |
| U(-500,0) | 16,384 | 9.3x (6.4x) | 7.0x (6.2x) |
| U(-500,0) | 32,000 | 6.3x (6.3x) | 5.6x (6.1x) |
| U(-500,0) | 65,536 | 6.4x (6.3x) | 5.7x (6.2x) |
| U(-500,0) | 128,256 | 6.5x (6.2x) | 5.8x (6.2x) |

18 values of N from 2 to 128,256 ran; the table shows six. Every error was within bound at every N, for all six methods including the CPU kernels.

**Reduced-bit kernels, GPU: not consistent** with the paper. NVIDIA H100 80GB HBM3 (paper: Tesla V100-PCIE-32GB), B = 512, U(-100,0). Speedup over `torch.logsumexp` and mean error, paper's in parentheses:

| N | FuseLSE fp32 | FuseLSE16 | IntLSE-Q10.6 | error fp16 | error Q10.6 |
|---:|---:|---:|---:|---:|---:|
| 2 | 8.8x (10.7x) | 9.6x (11.2x) | 9.7x (10.4x) | 5.9e-03 (5.9e-03) | 3.0e-03 (3.0e-03) |
| 1,024 | 8.8x (10.2x) | 8.9x (11.0x) | 9.1x (8.8x) | 2.7e-05 (2.7e-05) | 2.7e-02 (2.7e-02) |
| 16,384 | 10.2x (6.4x) | 10.5x (11.2x) | 8.1x (9.5x) | 6.5e-06 (6.5e-06) | 4.5e-02 (4.5e-02) |
| 32,000 | 6.4x (6.3x) | 12.1x (11.3x) | 9.1x (9.7x) | 4.7e-06 (4.7e-06) | 5.3e-02 (5.3e-02) |
| 65,536 | 6.4x (6.3x) | 9.8x (11.7x) | 7.6x (10.1x) | 3.4e-06 (3.4e-06) | 6.9e-02 (6.9e-02) |
| 128,256 | 6.5x (6.3x) | 10.1x (12.1x) | 7.7x (10.7x) | 3.3e-06 (3.3e-06) | 9.5e-02 (9.5e-02) |

Misses: q106 N=16384 not faster than fp32.
