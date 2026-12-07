# Vendored FuseLSE

`fuselse/` is a snapshot of the official repository, not a fork.

- Upstream: https://github.com/lingyunyao/fuselse
- Commit: `5a4d9129ab49efd7b916b9f5c2b0cdef0fd1ff4f`
- License: MIT (see `fuselse/LICENSE`). Copyright (c) 2026 The Authors.
- The snapshot is unmodified. `experiment_*/outputs/*.json` are the authors' published artifacts, not measurements from this reproduction.

This reproduction times the single-pass fp32 kernel in `fuselse/fuselse/gpu/fused_fp32_kernel.cu` through the same `torch.utils.cpp_extension.load` flags as upstream `benchmark.py` (`-O3`, `--use_fast_math`).
