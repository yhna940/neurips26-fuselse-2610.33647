#!/usr/bin/env python3
"""Measure IntLSE, the paper's integer-arithmetic CPU kernel (Tables 4 and 5).

The kernel is upstream `intlse/cpu/lse_kernel_simd.c` (AVX2), compiled into
build/intlse/ with the flags of upstream build.sh, so the vendored tree stays
untouched. It is called through ctypes on the whole (B, N) array, one thread.

- Table 4 (accuracy): p95 absolute error against a float64 reference, over
  3 seeds, for each input of the table. Hardware does not change this.
- Table 5 (timing): torch.logsumexp with one thread against IntLSE (single
  threaded by design), median of 10 calls after 3 warmups, seed 0.

Shape: B = 128, N = 128,256, float32, as in both tables. The verdict rule is
in scripts/make_report.py (judge_intlse). Writes results/cpu/<cpu>.json.
"""

from __future__ import annotations

import ctypes
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from paper import INTLSE

ROOT = Path(__file__).resolve().parent.parent  # repository root
SOURCE = ROOT / "third_party" / "fuselse" / "intlse" / "cpu" / "lse_kernel_simd.c"
BUILD = ROOT / "build" / "intlse"
B, N = 128, 128256
SEEDS = (0, 1, 2)
WARMUP, ITERS = 3, 10
UNDERFLOW = float(np.log(np.finfo(np.float32).tiny))  # exp(x - max) below this is 0 in float32


def make_input(name: str, seed: int) -> np.ndarray:
    """The inputs of Tables 4 and 5. Where the paper leaves the base distribution open, N(0, 1) is used."""
    rng = np.random.default_rng(seed)
    if name == "U(-1,0)":
        x = rng.uniform(-1, 0, (B, N))
    elif name == "U(-100,0)":
        x = rng.uniform(-100, 0, (B, N))
    elif name == "U(-500,0)":
        x = rng.uniform(-500, 0, (B, N))
    elif name == "N(0,1)":
        x = rng.normal(0, 1, (B, N))
    elif name == "N(0,20^2)":
        x = rng.normal(0, 20, (B, N))
    elif name == "U(-1000,1000)":
        x = rng.uniform(-1000, 1000, (B, N))
    elif name == "near ties N(0,1e-8)":
        x = rng.normal(0, 1e-4, (B, N))  # standard deviation 1e-4, variance 1e-8
    elif name == "one +1000 entry":
        x = rng.normal(0, 1, (B, N))
        x[np.arange(B), rng.integers(0, N, B)] = 1000.0
    elif name == "50% -inf mask (robust)":
        x = rng.normal(0, 1, (B, N))
        x[rng.random((B, N)) < 0.5] = -np.inf
    else:
        raise KeyError(name)
    return np.ascontiguousarray(x, dtype=np.float32)


def build() -> ctypes.CDLL:
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = BUILD / "lse_kernel_simd.so"
    # Same command as upstream intlse/cpu/build.sh, with a different output path.
    subprocess.run(["gcc", "-O3", "-fPIC", "-shared", "-mavx2", "-mfma", "-mtune=haswell",
                    str(SOURCE), "-o", str(lib), "-lm"], check=True)
    so = ctypes.CDLL(str(lib))
    for fn in ("lse_q16_2d_simd", "lse_q16_2d_simd_neg_inf"):
        getattr(so, fn).argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_float)]
        getattr(so, fn).restype = None
    return so


def intlse(so: ctypes.CDLL, x: np.ndarray, robust: bool) -> np.ndarray:
    out = np.empty(x.shape[0], dtype=np.float32)
    fn = so.lse_q16_2d_simd_neg_inf if robust else so.lse_q16_2d_simd
    fn(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), x.shape[0], x.shape[1],
       out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def median_ms(fn) -> float:
    for _ in range(WARMUP):
        fn()
    samples = []
    for _ in range(ITERS):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown CPU"


def main() -> int:
    torch.set_num_threads(1)
    so = build()
    rows = []
    for name in INTLSE["inputs"]:
        robust = "-inf" in name
        errors_kernel, errors_torch = [], []
        for seed in SEEDS:
            x = make_input(name, seed)
            ref = torch.logsumexp(torch.from_numpy(x).double(), dim=-1).numpy()
            got = intlse(so, x, robust).astype(np.float64)
            errors_kernel.append(np.abs(got - ref))
            errors_torch.append(np.abs(torch.logsumexp(torch.from_numpy(x), dim=-1).numpy().astype(np.float64) - ref))
        x = make_input(name, 0)
        t = torch.from_numpy(x)
        finite = np.isfinite(x)
        shifted = x - np.max(np.where(finite, x, -np.inf), axis=-1, keepdims=True)
        underflow = float(np.mean(shifted[finite] < UNDERFLOW)) * 100
        torch_ms = median_ms(lambda: torch.logsumexp(t, dim=-1))
        intlse_ms = median_ms(lambda: intlse(so, x, robust))
        row = {
            "input": name,
            "robust": robust,
            "underflow_pct": underflow,
            "p95_abs_error": {"intlse": float(np.percentile(np.concatenate(errors_kernel), 95)),
                              "torch_fp32": float(np.percentile(np.concatenate(errors_torch), 95))},
            "torch_ms": torch_ms,
            "intlse_ms": intlse_ms,
            "speedup": torch_ms / intlse_ms,
        }
        rows.append(row)
        print(f"{name:24s} underflow {underflow:5.1f}%  p95 err {row['p95_abs_error']['intlse']:.2e}  "
              f"torch {torch_ms:7.2f} ms  IntLSE {intlse_ms:6.2f} ms  {row['speedup']:5.2f}x", flush=True)
    payload = {
        "paper": INTLSE,
        "env": {"cpu": cpu_name(), "python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "gcc": subprocess.run(["gcc", "-dumpfullversion"], capture_output=True,
                                                             text=True).stdout.strip(),
                "torch_threads": torch.get_num_threads()},
        "setting": {"B": B, "N": N, "seeds": list(SEEDS), "warmup": WARMUP, "iters": ITERS,
                    "timer": "time.perf_counter around one call; median", "kernel_call": "ctypes, whole array"},
        "rows": rows,
    }
    out_dir = ROOT / "results" / "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "_" for c in payload["env"]["cpu"].lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    out = out_dir / f"{slug}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
