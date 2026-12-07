#!/usr/bin/env python3
"""Run the paper's RLHF log-softmax experiment on a Modal H100, unmodified.

Upstream `experiment_rlhf_logsumexp/run_rlhf.py` builds GPT-2 logits for four
vocabulary sizes (Llama-2 32,000; GPT-2 50,257; Llama-3 128,256; Gemma
256,128) on Anthropic/hh-rlhf prompts, and times TRL's selective_log_softmax
with torch.logsumexp, FuseLSE, and the GPU IntLSE swapped in. The paper ran it
on a V100; Modal has none, so this is an H100 and only the speedups compare.

    modal run scripts/rlhf_on_modal.py

Writes results/apps/rlhf-<gpu>.json and logs/apps/. The paper's numbers are
upstream's outputs/rlhf_results.json; the rule that compares them is
judge_rlhf in scripts/make_report.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install("trl==1.0.0", "transformers", "datasets", "accelerate")  # upstream: pip install 'trl==1.0.0' transformers datasets
    .add_local_dir(
        str(ROOT / "third_party" / "fuselse"),
        remote_path="/root/fuselse",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("fuselse-2610-33647-rlhf", image=image)


@app.function(gpu="H100", timeout=40 * 60, retries=0)
def run() -> dict:
    exp = Path("/root/fuselse/experiment_rlhf_logsumexp")
    lines: list[str] = []
    with subprocess.Popen(["python", "-u", "run_rlhf.py"], cwd=exp, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
    out = exp / "outputs" / "rlhf_results.json"
    import torch, transformers  # noqa: E401, PLC0415  (versions only)
    return {"returncode": proc.returncode, "output": "".join(lines),
            "result": out.read_text(encoding="utf-8") if proc.returncode == 0 else None,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}


@app.local_entrypoint()
def main() -> None:
    payload = run.remote()
    result = json.loads(payload["result"]) if payload["result"] else {"gpu": "failed"}
    result["versions"] = payload["versions"]
    name = "".join(c if c.isalnum() else "_" for c in result["gpu"].lower()).strip("_").replace("__", "_")
    for folder, text in (("results", json.dumps(result, indent=2) + "\n"), ("logs", payload["output"])):
        path = ROOT / folder / "apps" / f"rlhf-{name}.{'json' if folder == 'results' else 'log'}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "redact.py")], cwd=ROOT, check=False)
    if payload["returncode"]:
        raise SystemExit(f"run_rlhf.py exited with {payload['returncode']}")
