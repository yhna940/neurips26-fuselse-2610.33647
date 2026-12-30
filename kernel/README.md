# Kernel package

This folder packages the FuseLSE CUDA kernel for the Hugging Face [`kernels`](https://github.com/huggingface/kernels) library.

The build is published as a plain Hugging Face model repository, [`yhna/fuselse-kernel`](https://huggingface.co/yhna/fuselse-kernel), and loaded with `get_local_kernel`:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

fuselse = get_local_kernel(Path(snapshot_download("yhna/fuselse-kernel")))
```

It is not on the Kernel Hub. Since `kernels` 0.14, `get_kernel` loads only `kernel`-type repositories, and creating one needs Kernel Hub publisher access, which this account does not have yet. The configuration here is ready for it: once access is granted, `kernel-builder build-and-upload` publishes to `yhna/fuselse` (`build.toml`), and `get_kernel("yhna/fuselse", version=1)` works.

| path | role |
|---|---|
| `fuselse_cuda/fused_fp32_kernel.cu` | the kernel, generated from `third_party/fuselse/fuselse/gpu/` by `sync_from_vendor.py` |
| `fuselse_cuda/cross_entropy_ext.cu`, `torch-ext/fuselse/_ext.py` | **added in this repository, not upstream**: bfloat16 input and a fused cross-entropy on the same single-pass merge |
| `torch-ext/torch_binding.{h,cpp}` | registers the three kernel functions as Torch ops |
| `torch-ext/fuselse/` | Python API; `_autograd.py` is generated from upstream `autograd.py` |
| `sync_from_vendor.py` | regenerates the vendored files (`--check` fails if they are stale) |
| `build.toml`, `flake.nix`, `flake.lock` | `kernel-builder` configuration, pinned to kernels v0.19.1 |
| `tests/` | correctness against `torch.logsumexp` |
| `benchmarks/benchmark.py` | `kernels benchmark` workload on the Table 6 shape |
| `CARD.md` | the model card of the Hub repository |
| `upload.py` | uploads `build/` and the card to the Hub repository |

## Build

Build without installing Nix, inside the official builder image. The kernel must sit in a git checkout, because the build records the commit. Building every Torch/CUDA variant takes hours, so build only the one you need (`torch214-cu130` matches `env/requirements.txt`). nvcc compiles for every supported CUDA architecture and can exhaust host memory when many jobs run at once, so cap the container's memory and the build's parallelism:

```bash
docker run --rm --memory 10g --memory-swap 10g -v "$PWD:/work" -w /work/kernel ghcr.io/huggingface/kernel-builder-job:latest bash -c '
  nix profile add github:huggingface/kernels/v0.19.1#packages.x86_64-linux.kernel-builder
  cachix use huggingface
  git config --global --add safe.directory "*"
  V=torch214-cu130-x86_64-linux
  nix build --accept-flake-config -L --max-jobs 1 --cores 4 .#redistributable.$V -o result
  mkdir -p build && rm -rf build/$V && cp -rL result/$V build/ && chmod -R u+w build'
```

`kernel-builder build-and-copy` builds every variant instead.

## Test and upload

Test the build exactly as users load it. `FUSELSE_KERNEL_DIR` points the tests at a local folder; without it they download `yhna/fuselse-kernel`:

```bash
FUSELSE_KERNEL_DIR=$PWD/kernel uv run --with kernels==0.19.1 --with pytest pytest kernel/tests
```

Upload (needs `hf auth login`; the repository is created private): `uv run --with huggingface_hub python kernel/upload.py`.
