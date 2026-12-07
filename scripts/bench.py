#!/usr/bin/env python3
"""Time single-pass FuseLSE against eager torch.logsumexp, torch.compile, and JAX/XLA.

The measured kernel is upstream ``onepass_lse_float`` at
third_party/fuselse commit 5a4d9129ab49efd7b916b9f5c2b0cdef0fd1ff4f.
Inputs are float32 U(-100, 0), matching the paper and upstream benchmark.py.
Timing uses CUDA events around a warmup loop and a timed loop. The first
torch.compile call is wall-clocked and is not inside the timed window.

JAX/XLA is timed when ``jax`` imports with a CUDA device (``jax[cuda13]``
is in the pinned environment). The XLA baseline is ``jax.jit`` of
``jax.nn.logsumexp`` on an input that is already on the GPU; the copy from
PyTorch and the first (compiling) call happen outside the timed window.
XLA runs on its own CUDA stream, so it is timed with a host clock around
the same warmup and timed loops, ending with ``block_until_ready``.

Writes ``results/<gpu>.json``. Numbers in that file are measurements or
constants copied from Table 6 / the hackathon card. Nothing is imputed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from paper import PAPER

ROOT = Path(__file__).resolve().parent.parent  # repository root
VENDOR = ROOT / "third_party" / "fuselse"
KERNEL = VENDOR / "fuselse" / "gpu" / "fused_fp32_kernel.cu"
AUTOGRAD = VENDOR / "fuselse" / "gpu" / "autograd.py"
PINNED_COMMIT = "5a4d9129ab49efd7b916b9f5c2b0cdef0fd1ff4f"

# Correctness covers these shapes; timing defaults to the Table 6 shape only.
DEFAULT_SHAPES = [(32, 4096), (128, 32768), (512, 256), (512, 128256)]


def parse_shape(text: str) -> tuple[int, int]:
    batch, width = text.lower().split("x")
    return int(batch), int(width)


def slug_gpu(name: str) -> str:
    out = []
    for ch in name.lower():
        out.append(ch if ch.isalnum() else "_")
    slug = "".join(out).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "gpu"


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def nvcc_version() -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    try:
        proc = subprocess.run(
            [nvcc, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"nvcc --version failed: {exc}"
    line = ""
    for row in (proc.stdout or "").splitlines():
        if "release" in row:
            line = row.strip()
    return line or (proc.stderr or "").strip() or None


def ensure_cuda_home() -> str | None:
    if os.environ.get("CUDA_HOME"):
        return os.environ["CUDA_HOME"]
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    home = str(Path(nvcc).resolve().parent.parent)
    os.environ["CUDA_HOME"] = home
    return home


def load_autograd():
    spec = importlib.util.spec_from_file_location("fuselse_autograd", AUTOGRAD)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {AUTOGRAD}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_fuselse_logsumexp


def load_extension(extra_flag: str | None = None):
    import torch
    from torch.utils.cpp_extension import load

    venv_bin = str(Path(sys.prefix) / "bin")
    if venv_bin not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    os.environ.setdefault("MAX_JOBS", "4")
    flags = ["-O3", "--use_fast_math"]
    if extra_flag:
        flags.append(extra_flag)
    print(f"Compiling FuseLSE with nvcc flags {flags}", flush=True)
    return load(
        name="fuselse_repro_fp32",
        sources=[str(KERNEL)],
        extra_cuda_cflags=flags,
        verbose=True,
    )


def compile_fuselse():
    """Compile the upstream kernel. Retry once if nvcc rejects the host gcc."""
    try:
        ext = load_extension()
        return ext, None
    except Exception as first:
        text = traceback.format_exc()
        unsupported = "unsupported" in text.lower() and "compiler" in text.lower()
        if not unsupported:
            raise
        print(
            "nvcc rejected the host compiler; retrying with "
            "--allow-unsupported-compiler",
            flush=True,
        )
        ext = load_extension("--allow-unsupported-compiler")
        return ext, "nvcc --allow-unsupported-compiler (host gcc was rejected)"


def make_input(batch: int, width: int, seed: int, low: float = -100.0, high: float = 0.0):
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    uniform = torch.rand(batch, width, generator=generator, dtype=torch.float32)
    return (uniform * (high - low) + low).cuda().contiguous()


def error_stats(output, reference) -> dict:
    diff = (output - reference).abs()
    max_abs = float(diff.max().item())
    denom = reference.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item())
    return {
        "max_abs": max_abs,
        "mean_abs": float(diff.mean().item()),
        "max_rel_vs_abs_ge_1e-6": max_rel,
    }


def time_cuda_ms(fn, data, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn(data)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(data)
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


def summarize(samples: list[float]) -> dict:
    mean = float(statistics.fmean(samples))
    std = float(statistics.stdev(samples)) if len(samples) >= 2 else 0.0
    return {"runs_ms": samples, "mean_ms": mean, "std_ms": std, "n": len(samples)}


def speedup(baseline: list[float], candidate: list[float]) -> dict:
    ratios = [b / c for b, c in zip(baseline, candidate)]
    mean_ratio = float(statistics.fmean(baseline) / statistics.fmean(candidate))
    return {
        "ratio_of_means": mean_ratio,
        "per_run": ratios,
        "per_run_mean": float(statistics.fmean(ratios)),
        "per_run_std": float(statistics.stdev(ratios)) if len(ratios) >= 2 else 0.0,
    }


def try_xla_call():
    """Return a jitted jax.nn.logsumexp, or a skip reason. Never installs jax."""
    # JAX preallocates most of the GPU by default; PyTorch shares this device.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    try:
        import jax
    except Exception as exc:
        return None, f"JAX/XLA was not timed: jax did not import ({exc})."
    try:
        devices = jax.devices()
    except Exception as exc:
        return None, f"jax imported but jax.devices() failed: {exc}"
    if not devices or "cuda" not in str(devices[0]).lower() and "gpu" not in str(devices[0]).lower():
        return None, f"jax imported but no GPU device was visible: {devices}"
    return jax.jit(lambda array: jax.nn.logsumexp(array, axis=-1)), None


def to_jax(tensor):
    """Copy a PyTorch tensor onto the JAX GPU device (outside any timed window)."""
    import jax

    return jax.device_put(tensor.detach().cpu().numpy(), jax.devices()[0])


def time_xla_ms(fn, array, warmup: int, iters: int) -> float:
    """Host-clock time per call of a jitted JAX function, matching time_cuda_ms loops."""
    out = None
    for _ in range(warmup):
        out = fn(array)
    out.block_until_ready()
    started = time.perf_counter()
    for _ in range(iters):
        out = fn(array)
    out.block_until_ready()
    return float((time.perf_counter() - started) * 1000.0 / iters)


def correctness_cases(ext, robust_fn) -> list[dict]:
    import torch

    cases = []
    specs = []
    for batch, width in DEFAULT_SHAPES:
        for seed in (0, 1, 2):
            specs.append((batch, width, seed, "uniform_-100_0"))
    specs.append((512, 128256, 0, "normal_0_1"))
    for batch, width, seed, kind in specs:
        if kind == "uniform_-100_0":
            data = make_input(batch, width, seed)
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(seed)
            data = torch.randn(batch, width, generator=generator, dtype=torch.float32).cuda().contiguous()
        reference = torch.logsumexp(data, dim=-1)
        kernel = ext.onepass_lse_float(data)
        wrapped = robust_fn(data, dim=-1)
        cases.append(
            {
                "B": batch,
                "N": width,
                "seed": seed,
                "distribution": kind,
                "fuselse_kernel": error_stats(kernel, reference),
                "fuselse_robust_wrapper": error_stats(wrapped, reference),
            }
        )
        print(
            f"correctness B={batch} N={width} seed={seed} {kind} "
            f"kernel_max_abs={cases[-1]['fuselse_kernel']['max_abs']:.3e} "
            f"robust_max_abs={cases[-1]['fuselse_robust_wrapper']['max_abs']:.3e}",
            flush=True,
        )
    return cases


def time_shape(ext, robust_fn, xla_fn, batch: int, width: int, runs: int, warmup: int, iters: int) -> dict:
    import torch

    data = make_input(batch, width, seed=0)
    eager = lambda tensor: torch.logsumexp(tensor, dim=-1)
    kernel = lambda tensor: ext.onepass_lse_float(tensor)
    robust = lambda tensor: robust_fn(tensor, dim=-1)

    compiled = None
    compile_time_s = None
    compile_error = None
    try:
        compiled = torch.compile(eager, dynamic=False)
        torch.cuda.synchronize()
        started = time.perf_counter()
        compiled(data)
        torch.cuda.synchronize()
        compile_time_s = time.perf_counter() - started
        print(
            f"torch.compile first call {compile_time_s:.2f}s (excluded from timing) "
            f"B={batch} N={width}",
            flush=True,
        )
    except Exception as exc:
        compile_error = traceback.format_exc()
        print(f"torch.compile failed for B={batch} N={width}: {exc}", flush=True)

    xla_error = None
    xla_input = None
    xla_compile_time_s = None
    xla_max_abs = None
    if xla_fn is not None:
        try:
            xla_input = to_jax(data)
            started = time.perf_counter()
            first = xla_fn(xla_input)
            first.block_until_ready()
            xla_compile_time_s = time.perf_counter() - started
            reference = torch.logsumexp(data, dim=-1).cpu()
            xla_max_abs = float((torch.tensor(first.__array__()) - reference).abs().max().item())
            print(
                f"XLA first call {xla_compile_time_s:.2f}s (excluded from timing) "
                f"B={batch} N={width} max_abs_vs_torch={xla_max_abs:.3e}",
                flush=True,
            )
        except Exception:
            xla_error = traceback.format_exc()
            print(f"XLA warmup failed for B={batch} N={width}", flush=True)

    methods = {
        "eager": [],
        "fuselse": [],
        "fuselse_robust_wrapper": [],
    }
    if compiled is not None and compile_error is None:
        methods["torch_compile"] = []
    if xla_fn is not None and xla_error is None:
        methods["xla"] = []

    call = {
        "eager": eager,
        "torch_compile": compiled,
        "fuselse": kernel,
        "fuselse_robust_wrapper": robust,
        "xla": xla_fn,
    }
    for run in range(runs):
        for name in list(methods):
            if name == "xla":
                sample = time_xla_ms(call[name], xla_input, warmup, iters)
            else:
                sample = time_cuda_ms(call[name], data, warmup, iters)
            methods[name].append(sample)
            print(
                f"time B={batch} N={width} run={run + 1}/{runs} {name}={sample:.4f} ms",
                flush=True,
            )

    result = {
        "B": batch,
        "N": width,
        "dtype": "float32",
        "distribution": "uniform(-100, 0)",
        "seed": 0,
        "paper_shape": batch == PAPER["shape"]["B"] and width == PAPER["shape"]["N"],
        "warmup": warmup,
        "iters": iters,
        "methods": {},
    }
    for name, samples in methods.items():
        block = summarize(samples)
        block["warmup"] = warmup
        block["iters"] = iters
        if name == "torch_compile":
            block["compile_time_s"] = compile_time_s
            block["compile_excluded"] = True
            block["compile_time_note"] = (
                "Wall clock of the first compiled call, before the timed runs. "
                "It can be an Inductor cache hit. It is not part of mean_ms."
            )
        if name == "xla":
            block["compile_time_s"] = xla_compile_time_s
            block["compile_excluded"] = True
            block["max_abs_vs_torch_logsumexp"] = xla_max_abs
            block["timer"] = "host perf_counter around the loop, ending with block_until_ready"
        result["methods"][name] = block
    if compile_error is not None:
        result["methods"]["torch_compile"] = {
            "error": compile_error,
            "compile_excluded": True,
        }
    if xla_fn is None:
        result["methods"]["xla"] = {"skipped": True}
    elif xla_error is not None:
        result["methods"]["xla"] = {"error": xla_error}
    if "fuselse" in methods and "eager" in methods:
        result["speedup_fuselse_vs_eager"] = speedup(methods["eager"], methods["fuselse"])
    if "fuselse" in methods and "torch_compile" in methods:
        result["speedup_fuselse_vs_torch_compile"] = speedup(
            methods["torch_compile"], methods["fuselse"]
        )
    if "fuselse" in methods and "xla" in methods:
        result["speedup_fuselse_vs_xla"] = speedup(methods["xla"], methods["fuselse"])
    return result


def environment() -> dict:
    import torch

    triton_version = None
    try:
        import triton

        triton_version = triton.__version__
    except Exception as exc:
        triton_version = f"unavailable: {exc}"
    driver = read_text(Path("/proc/driver/nvidia/version"))
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_memory_bytes": int(getattr(props, "total_memory", 0) or getattr(props, "total_mem", 0)),
        "driver": driver,
        "cuda_torch": torch.version.cuda,
        "nvcc": nvcc_version(),
        "torch": torch.__version__,
        "triton": triton_version,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "fuselse_commit": PINNED_COMMIT,
        "fuselse_license": "MIT",
    }


def build_payload(args) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; FuseLSE was not timed.")
    ensure_cuda_home()
    payload = {
        "paper": PAPER,
        "env": environment(),
        "config": {
            "runs": args.runs,
            "warmup": args.warmup,
            "iters": args.iters,
            "shapes": [{"B": b, "N": n} for b, n in args.shapes],
            "primary_method": "fuselse",
            "primary_method_meaning": (
                "onepass_lse_float, the non-robust single-pass kernel. "
                "experiment_microbenchmark calls this entry point. "
                "benchmark.py's public wrapper (robust=True) is fuselse_robust_wrapper."
            ),
            "timing": (
                "CUDA events. Each run warms up, then records one event range "
                "around `iters` calls and divides by iters. torch.compile's first "
                "call is outside that range."
            ),
            "independent_runs": (
                "Repeated warmup+timed loops in one process, same tensor, "
                "so std is measurement noise rather than input noise."
            ),
        },
        "compiler_retry": None,
        "correctness": [],
        "shapes": [],
        "failures": [],
        "xla": {},
    }
    print(json.dumps({"env": payload["env"]}, indent=2), flush=True)
    ext, retry_note = compile_fuselse()
    payload["compiler_retry"] = retry_note
    make_fuselse = load_autograd()
    robust_fn = make_fuselse(ext, robust=True)
    xla_fn, xla_reason = try_xla_call()
    payload["xla"] = {"skipped": xla_fn is None, "reason": xla_reason}
    if xla_reason:
        print(xla_reason, flush=True)
    payload["correctness"] = correctness_cases(ext, robust_fn)
    for batch, width in args.shapes:
        print(f"=== timing B={batch} N={width} ===", flush=True)
        try:
            payload["shapes"].append(
                time_shape(ext, robust_fn, xla_fn, batch, width, args.runs, args.warmup, args.iters)
            )
        except Exception:
            failure = {
                "B": batch,
                "N": width,
                "traceback": traceback.format_exc(),
            }
            payload["failures"].append(failure)
            print(failure["traceback"], flush=True)
    return payload


def write_payload(payload: dict) -> Path:
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    name = slug_gpu(payload.get("env", {}).get("gpu_name") or "unknown-gpu")
    path = results / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return path


def paper_shape_ok(payload: dict) -> bool:
    for shape in payload.get("shapes", []):
        if not shape.get("paper_shape"):
            continue
        methods = shape.get("methods", {})
        return "mean_ms" in methods.get("eager", {}) and "mean_ms" in methods.get("fuselse", {})
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=["512x128256"],
        help="BxN shapes to time. Table 6 is 512x128256; others are extra context.",
    )
    args = parser.parse_args()
    if args.runs < 3:
        print("--runs must be >= 3", file=sys.stderr)
        return 2
    args.shapes = [parse_shape(item) for item in args.shapes]
    payload: dict = {"paper": PAPER, "failures": [], "shapes": []}
    status = 1
    try:
        payload = build_payload(args)
        status = 0 if paper_shape_ok(payload) else 1
        if status != 0:
            print("paper shape (512, 128256) was not measured", file=sys.stderr)
    except Exception:
        payload["error"] = traceback.format_exc()
        payload.setdefault("failures", []).append({"traceback": payload["error"]})
        print(payload["error"], flush=True)
        status = 1
    finally:
        if payload.get("env") or payload.get("error") or payload.get("shapes"):
            write_payload(payload)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
