#!/usr/bin/env python3
"""Run the paper's two GPU kernel sweeps on a Modal H100, unmodified.

Both are upstream scripts in experiment_microbenchmark/:

- microbench/run_microbenchmark.py (Figure 3): B = 512, N = 2..128,256, three
  input ranges. Accuracy of six kernels (torch, FuseLSE and IntLSE on GPU and
  CPU, IntLSE without its lookup table), then GPU and CPU timing.
- reduced_bit/run_bench.py: FuseLSE fp32, FuseLSE16 (fp16 input), and
  IntLSE-Q10.6 (int16 input) against torch.logsumexp, same N grid.

The paper ran both on a V100; Modal has none, so this is an H100 and the
speedups are compared, not the milliseconds. Thread counts follow the
authors' result files (OMP_NUM_THREADS = 4).

    modal run scripts/sweeps_on_modal.py

Writes results/sweeps/{microbench,reduced_bit}-<gpu>.json and logs/sweeps/.
The rules that compare them are judge_microbench and judge_reduced_bit in
scripts/make_report.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root
EXPERIMENTS = {  # name: (folder, output file)
    "microbench": ("microbench", "benchmark_results.json"),
    "reduced_bit": ("reduced_bit", "bench_results.json"),
}

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .add_local_dir(
        str(ROOT / "third_party" / "fuselse"),
        remote_path="/root/fuselse",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("fuselse-2610-33647-sweeps", image=image)


@app.function(gpu="H100", cpu=4.0, timeout=3 * 60 * 60, retries=0)
def run() -> dict:
    base = Path("/root/fuselse")
    env = {**os.environ, "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}
    subprocess.run(["bash", str(base / "intlse" / "cpu" / "build.sh")], check=True)  # as upstream submit_v100.sh
    out: dict = {}
    for name, (folder, result) in EXPERIMENTS.items():
        exp = base / "experiment_microbenchmark" / folder
        (exp / "outputs" / result).unlink(missing_ok=True)  # never return the authors' file by mistake
        script = "run_microbenchmark.py" if name == "microbench" else "run_bench.py"
        lines: list[str] = []
        with subprocess.Popen(["python", "-u", script], cwd=exp, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lines.append(line)
        path = exp / "outputs" / result
        out[name] = {"returncode": proc.returncode, "output": "".join(lines),
                     "result": path.read_text(encoding="utf-8") if proc.returncode == 0 and path.is_file() else None}
    import torch  # noqa: PLC0415  (version only)
    out["versions"] = {"torch": torch.__version__}
    return out


@app.local_entrypoint()
def main() -> None:
    payload = run.remote()
    failed = []
    for name in EXPERIMENTS:
        item = payload[name]
        result = json.loads(item["result"]) if item["result"] else None
        gpu = (result or {}).get("gpu_name") or (result or {}).get("config", {}).get("gpu") or "failed"
        slug = "".join(c if c.isalnum() else "_" for c in gpu.lower()).strip("_")
        while "__" in slug:
            slug = slug.replace("__", "_")
        if result is not None:
            result["versions"] = payload["versions"]
            path = ROOT / "results" / "sweeps" / f"{name}-{slug}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        log = ROOT / "logs" / "sweeps" / f"{name}-{slug}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(item["output"], encoding="utf-8")
        if item["returncode"] or result is None:
            failed.append(name)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "redact.py")], cwd=ROOT, check=False)
    if failed:
        raise SystemExit(f"failed: {failed}")
