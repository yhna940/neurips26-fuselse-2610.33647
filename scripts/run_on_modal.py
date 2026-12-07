#!/usr/bin/env python3
"""Run the Table 6 benchmark on a Modal H100 or H200 and save the results locally.

    modal run scripts/run_on_modal.py                # H100
    modal run scripts/run_on_modal.py --gpu H200

One GPU times the paper shape (512, 128256) float32: FuseLSE, eager
torch.logsumexp, torch.compile, and JAX/XLA. Output streams to the terminal.
When the call returns, results/<gpu>.json and logs/<gpu>/bench.log are
replaced with this run's files, then redact.py and make_report.py run.

It uses whichever Modal workspace the local CLI is logged in to
(`modal token new`); no token is stored here. The function stops after 20
minutes; a run takes about 5 minutes including the FuseLSE nvcc build.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root

# CUDA 13 devel image so nvcc matches the cu130 PyTorch wheel in the lockfile.
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .add_local_dir(
        str(ROOT),
        remote_path="/root/repro",
        ignore=[".git", ".venv", "**/__pycache__", "**/*.pyc", "results", "logs"],
    )
)

app = modal.App("fuselse-2610-33647", image=image)


@app.function(gpu="H100", timeout=20 * 60, retries=0)
def run_bench() -> dict:
    remote = Path("/root/repro")
    lines: list[str] = []
    with subprocess.Popen(
        ["python", "scripts/bench.py"],
        cwd=remote, env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
    results = {p.name: p.read_text(encoding="utf-8") for p in (remote / "results").glob("*.json")}
    return {"returncode": proc.returncode, "output": "".join(lines), "results": results}


@app.local_entrypoint()
def main(gpu: str = "H100") -> None:
    if gpu.upper() not in ("H100", "H200"):
        raise SystemExit("--gpu must be H100 or H200, the Table 6 GPUs that Modal offers")
    payload = run_bench.with_options(gpu=gpu.upper()).remote()
    log_dir = ROOT / "logs" / gpu.lower()
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "bench.log").write_text(payload["output"], encoding="utf-8")
    (ROOT / "results").mkdir(exist_ok=True)
    for name, text in payload["results"].items():
        (ROOT / "results" / name).write_text(text, encoding="utf-8")
    for script in ("redact.py", "make_report.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=False)
    if payload["returncode"] != 0:
        raise SystemExit(f"bench.py exited with {payload['returncode']}")
