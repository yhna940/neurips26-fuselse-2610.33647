---
title: FuseLSE, reproduced
emoji: ➕
colorFrom: gray
colorTo: blue
sdk: static
app_file: explainer/index.html
pinned: false
license: mit
short_description: Logsumexp in one read of memory, reproduced on H100 and H200
tags:
  - neurips-2026
  - reproducibility
  - modal
---

# FuseLSE reproduction (arXiv 2610.33647)

Independent reproduction of **Table 6 (Appendix A.2)** from
*Speeding up Log-Sum-Exp: Kernel Fusion at the Memory Wall, Integer Arithmetic at the Compute Wall*
([arXiv 2610.33647v3](https://arxiv.org/abs/2610.33647v3)), using the authors'
released kernel ([lingyunyao/fuselse](https://github.com/lingyunyao/fuselse) at `5a4d912`,
vendored unmodified in `third_party/fuselse`).

- Space (explainer page + this reproduction): [yhna/fuselse-repro-neurips26](https://huggingface.co/spaces/yhna/fuselse-repro-neurips26)
- Kernel package: [yhna/fuselse-kernel](https://huggingface.co/yhna/fuselse-kernel)
- Agent trace: [yhna/agent-trace-fuselse-repro-neurips26](https://huggingface.co/datasets/yhna/agent-trace-fuselse-repro-neurips26)
- Entry point: `reproduce.sh`; summary numbers: [`results.json`](results.json)

## TL;DR

**Verified on an H100 and an H200.** At `(B, N) = (512, 128256)` float32, the single-pass FuseLSE kernel is
1.84x faster than `torch.compile` and 2.08x faster than JAX/XLA on the H100 (paper: 1.82x and 2.06x), and
1.80x and 1.99x on the H200 (paper: 1.78x and 1.99x). Every absolute time lands within 1% of Table 6,
and the kernel matches `torch.logsumexp` to 1e-5.

The paper's other kernel, **IntLSE**, does the same single-pass reduction on a CPU in integer arithmetic.
Its accuracy matches Table 4 on all nine inputs, and its speed shows Table 5's pattern on a different
CPU: a constant time whatever the input, and 9–20x over one-thread `torch.logsumexp` once values underflow.

Across N from 2 to 128,256 (Figure 3), FuseLSE's speedup on an H100 follows the paper's V100 curve. The
reduced-bit kernels reproduce the authors' errors exactly but miss one cell of our pre-set rule (below).

![One logsumexp over a 512 × 128,256 float32 tensor (263 MB), with both kernels moving data at the same speed. Eager PyTorch runs four full-tensor kernels: max reads x; subtract reads x and writes x − m; exp reads that and writes another full-size copy; sum reads it. The tensor crosses GPU memory six times. FuseLSE reads x once, merging each element into one running value with lse(acc, x). Measured on an H100: eager 0.581 ms, FuseLSE 0.089 ms, 6.5× faster; torch.compile, which still reads twice, takes 0.164 ms, so FuseLSE is 1.84× faster there too](explainer/hero.gif)

![Dot plot of Table 6: milliseconds per call for FuseLSE, torch.compile, and JAX/XLA on the H100 and H200, our means against the paper's values, each within 1%](explainer/results.svg)

An illustrated walk-through of the method and these results is the page this Space opens on (source in [`explainer/`](explainer/)).

## Takeaway

FuseLSE holds up exactly as published: on both the H100 and the H200, every Table 6 time lands within 1% of the paper, and the 1.8–2.1x speedup over torch.compile and XLA reproduces.

## Why this concept

Logsumexp is about as simple and widely used as an operation gets, which is exactly why a 1.8x speedup over torch.compile caught my attention. What confused me was how it could be done in a single read, since the maximum seems to be needed before anything else can start. The page shows eager PyTorch reading the tensor six times while FuseLSE reads it once, and an interactive merge example lets you shuffle the values to see that the order doesn't change the result.

## Claim

At `(512, 128256)` float32, single-pass FuseLSE is 1.8–2.1x faster per call than `torch.compile` and XLA on V100, H100, and H200, with compile time excluded. It is 6.3–6.9x faster than eager `torch.logsumexp` (Table 6 does not print eager milliseconds).

| GPU | FuseLSE ms | torch.compile ms | XLA ms |
|---|---:|---:|---:|
| V100 | 0.310 | 0.605 | 0.651 |
| H100 | 0.0894 | 0.163 | 0.184 |
| H200 | 0.0674 | 0.120 | 0.134 |

This repository measures the H100 and H200 rows. Modal does not offer V100s.

## Result

<!-- RESULTS:START -->
- **Verified** on NVIDIA H100 80GB HBM3 (PyTorch 2.14.1+cu130, CUDA 13.0); max abs error vs torch.logsumexp 9.5e-06.
- **Verified** on NVIDIA H200 (PyTorch 2.14.1+cu130, CUDA 13.0); max abs error vs torch.logsumexp 9.5e-06.

| GPU | method | paper ms | measured ms (mean ± std, 3 runs) | FuseLSE speedup |
|---|---|---:|---:|---:|
| H100 | FuseLSE | 0.0894 | 0.0889 ± 0.0000 | — |
| H100 | torch.compile | 0.163 | 0.1636 ± 0.0004 | 1.84x |
| H100 | JAX/XLA | 0.184 | 0.1851 ± 0.0012 | 2.08x |
| H100 | eager torch.logsumexp | — | 0.5807 ± 0.0002 | 6.53x |
| H200 | FuseLSE | 0.0674 | 0.0670 ± 0.0001 | — |
| H200 | torch.compile | 0.12 | 0.1204 ± 0.0001 | 1.80x |
| H200 | JAX/XLA | 0.134 | 0.1331 ± 0.0005 | 1.99x |
| H200 | eager torch.logsumexp | — | 0.4597 ± 0.0002 | 6.86x |
<!-- RESULTS:END -->

Full detail, including the robust wrapper and every correctness case, is in [`REPORT.md`](REPORT.md). Raw numbers are in `results/<gpu>.json` and the run logs in `logs/<gpu>/bench.log`, one per GPU.

## IntLSE on CPU (Tables 4 and 5)

The paper's second kernel targets CPUs, which have no special function units: it converts each value to
Q16.16 fixed point and merges pairs with an integer add, a shift, and a 64-entry correction table (AVX2).
`scripts/intlse_cpu.py` builds the authors' `intlse/cpu` with their flags and measures both tables at
B=128, N=128,256, with one thread for both methods.

<!-- INTLSE:START -->
**Accuracy: verified.** Timing on AMD Ryzen 5 5600X 6-Core Processor (not the paper's CPU): **consistent** with Table 5's pattern. Values in parentheses are the paper's.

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
<!-- INTLSE:END -->

Accuracy does not depend on the CPU, so it is judged: each input's p95 error must be at most 2x Table 4.
Timing ran on an AMD Ryzen 5 5600X, not the paper's Xeon Gold 6148, so it is only checked for the paper's
pattern and never called verified. Where Table 4 leaves the base distribution open ("one +1000 entry",
"50% -inf mask"), the other entries are N(0, 1). Every underflow share lands on the paper's, which shows
the inputs match.

## Kernel sweeps on the GPU

Table 6 checks one shape. The paper also sweeps N from 2 to 128,256 (Figure 3) and adds two reduced-bit
kernels that read half the bytes: FuseLSE16 takes fp16 input, IntLSE-Q10.6 takes int16 fixed point. We ran
both authors' scripts, `experiment_microbenchmark/microbench` and `reduced_bit`, unchanged on an H100. The
paper used a V100, so speedups are compared, not milliseconds, against the authors' own result files (rule in
`scripts/make_report.py`, committed before the run):

<!-- SWEEPS:START -->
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
<!-- SWEEPS:END -->

The N sweep matches the paper: about 9–10x at small N, where launch overhead dominates, settling to 6.3–6.5x
for FuseLSE once memory bandwidth does, and every kernel's error is within bound at every N. The CPU timings in
the same script ran on Modal's 4-core container, not the paper's Xeon, and are reported only: at N=128,256,
IntLSE against 4-thread torch was 0.53x, 3.0x, and 4.2x on the three ranges (paper: 0.65x, 3.66x, 6.15x).

The reduced-bit kernels fall one cell short. Their errors equal the authors' at every N, and FuseLSE16 and
IntLSE-Q10.6 beat torch by more than half the paper's speedup everywhere, but at N=16,384 IntLSE-Q10.6 (8.1x)
was not faster than FuseLSE fp32 (10.2x), which the rule asked for. FuseLSE fp32 jumps to 9.3–10.2x at that one N in both
scripts and drops back to 6.3x at N=32,000. At N=16,384 the 32 MiB input fits in the H100's 50 MB L2 cache, which
the V100's 6 MB cannot hold, so the fp32 kernel likely stops being limited by memory there. We did not test this,
and the rule stays as written. From N=32,000 on, both reduced-bit kernels are faster than fp32, as in the paper.

## Applications

The paper also runs both kernels inside real workloads. We ran all three with the authors' scripts unchanged,
on hardware the paper did not use, so each is only checked for consistency with the authors' own result files
(rule in `scripts/make_report.py`, fixed before the runs):

- a bootstrap particle filter on a stochastic-volatility model (Figure 8, CPU, one thread), where IntLSE replaces
  the logsumexp of SciPy, NumPy, and torch (`scripts/particle_filter_cpu.py`);
- TRL's `selective_log_softmax`, the log-probability step of RLHF, on GPT-2 logits at four vocabulary sizes,
  with FuseLSE and the GPU IntLSE swapped in for `torch.logsumexp` (`scripts/rlhf_on_modal.py`; the paper used a V100);
- the forward pass of a probabilistic circuit (PyJuice HCLT on MNIST), whose sum layers are weighted logsumexps,
  with FuseLSE, the GPU IntLSE, `torch.logsumexp`, and PyJuice's own Triton kernel (`scripts/pyjuice_on_modal.py`).
  The script does not pin PyJuice, and later PyJuice changed the functions it patches, so the run pins `328bf880`
  (2026-10-08), the last commit that still has them.

<!-- APPS:START -->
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
<!-- APPS:END -->

The RLHF result reads "not consistent" because of one condition in our own rule, not because of the kernel.
Before the run we capped FuseLSE's mean error at 1e-5 without checking the authors' file. On GPT-2 our run gives
1.84e-5, and so does the authors' (1.841e-5). Every speedup and every other error lands next to the paper's.
The rule stays as it was fixed.

## Method

- **Kernel**: upstream `onepass_lse_float` (`fuselse/gpu/fused_fp32_kernel.cu`), built with `torch.utils.cpp_extension.load` and the same nvcc flags as upstream `benchmark.py` (`-O3 --use_fast_math`). The robust Python wrapper is timed too, but the verdict uses the kernel.
- **Inputs**: float32 `U(-100, 0)`, as in the paper and upstream benchmark.
- **Timing**: CUDA events around 100 calls after 20 warmup calls, repeated 3 times. The first `torch.compile` call is excluded.
- **JAX/XLA**: `jax.jit(jax.nn.logsumexp)` on an input already on the GPU. The copy from PyTorch and the compiling first call are outside the timed window. XLA runs on its own CUDA stream, so it is timed with a host clock around the same loops, ending with `block_until_ready`.
- **Correctness**: max absolute error against `torch.logsumexp` on four shapes, three seeds each, plus one `N(0, 1)` draw at the paper shape.

## Reproduce

Needs [`uv`](https://docs.astral.sh/uv/) and a Modal account (`modal token new`).

```bash
./reproduce.sh               # one Modal H100, about 5 minutes including the nvcc build
./reproduce.sh --gpu H200    # the H200 row
./reproduce.sh --local       # run on the local NVIDIA GPU instead (needs nvcc)
./reproduce.sh --check       # no GPU: personal data, vendored copies, generated files
uv run python scripts/intlse_cpu.py   # IntLSE on this CPU (needs gcc and AVX2), about a minute
uv run --with particles==0.4 --with scipy python scripts/particle_filter_cpu.py   # Figure 8, a few minutes
uv run modal run scripts/rlhf_on_modal.py   # RLHF log-softmax on an H100
uv run modal run scripts/sweeps_on_modal.py # N sweep and reduced-bit kernels on an H100
uv run modal run scripts/pyjuice_on_modal.py # probabilistic circuits (PyJuice) on an H100
```

A run writes `results/<gpu>.json`, `logs/<gpu>/`, and `REPORT.md`, and runs `scripts/redact.py` so no home paths, e-mail addresses, or tokens are written.

| path | role |
|---|---|
| `scripts/bench.py` | builds the kernel, checks correctness, times FuseLSE and the three baselines |
| `scripts/paper.py` | the published Table 6 values, and Tables 4 and 5 for IntLSE |
| `scripts/intlse_cpu.py` | builds IntLSE into `build/` and measures Tables 4 and 5 on this CPU |
| `scripts/particle_filter_cpu.py` | runs the authors' Figure 8 particle filter, unchanged, on this CPU |
| `scripts/rlhf_on_modal.py` | runs the authors' RLHF log-softmax benchmark, unchanged, on a Modal H100 |
| `scripts/pyjuice_on_modal.py` | runs the authors' PyJuice experiment, unchanged, on a Modal H100 with PyJuice pinned |
| `scripts/sweeps_on_modal.py` | runs the authors' N sweep and reduced-bit benchmarks, unchanged, on a Modal H100 |
| `scripts/run_on_modal.py` | one H100 or H200 container; saves results and the log locally |
| `scripts/make_report.py` | verdict rule, `REPORT.md`, and the result block above |
| `scripts/redact.py` | strips personal data from logs and results (`--check` scans tracked files) |
| `results/`, `logs/` | raw results and run logs, one per GPU; `results/cpu/` for IntLSE, `results/apps/` for the applications, `results/sweeps/` for the kernel sweeps |
| `third_party/fuselse/` | the authors' code, unmodified |
| `explainer/` | the explainer page (static Hugging Face Space), `hero.gif`, and `results.svg`; numbers generated from `results/` |
| `kernel/` | the FuseLSE kernel packaged for the Hugging Face `kernels` library, built and published to [`yhna/fuselse-kernel`](https://huggingface.co/yhna/fuselse-kernel) (a model repository: Kernel Hub access is pending); see `kernel/README.md` |
| `e2e/` | the packaged kernel inside a Llama-3.2-1B-shaped training step and scoring pass, including this repository's bfloat16 cross-entropy (not upstream); see `e2e/README.md` |

## Verdict rule

Fixed before the H100 run, in `scripts/make_report.py`, following the hackathon card's falsification bar:

- **falsified**: max abs error above 1e-3, or FuseLSE under 4x faster than eager, or under 1.5x faster than `torch.compile` or JAX/XLA.
- **verified**: on a V100, H100, or H200, correctness within 1e-4, all three baselines measured, and every speedup clears its bar even after subtracting one standard deviation.
- **inconclusive**: anything else, including any GPU not in Table 6.

## Limitations

- The V100 row was not run, because Modal does not offer V100s.
- The verdict covers one input shape, the one in Table 6. The N sweep and reduced-bit kernels ran on an H100 against the authors' V100 files, so they are checked for consistency only.
- IntLSE timing ran on a different CPU from the paper's, so only its pattern is compared. The three applications ran on hardware the paper did not use; the PyJuice run also uses a PyJuice commit we chose, since the paper does not name one.
- This run uses PyTorch 2.14.1 and JAX 0.12.1. Table 6 does not state its software versions, so baseline times could move with other versions.

## License

Code in this repository: MIT (see `LICENSE`). `third_party/fuselse`: MIT, copyright the FuseLSE authors (see `third_party/README.md`).
