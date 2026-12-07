#!/usr/bin/env python3
"""Run the paper's probabilistic-circuit experiment (PyJuice) on a Modal H100, unmodified.

Upstream `experiment_pyjuice/run_pyjuice.py` builds an HCLT circuit on MNIST
for 4, 8, 16, and 32 latents and times the forward pass with the sum layer's
sparse path swapped between PyJuice's Triton kernel, torch.logsumexp, FuseLSE,
and the GPU IntLSE. The paper ran it on a V100; Modal has none, so this is an
H100 and only the ratios compare.

The script expects PyJuice cloned next to it and does not pin a version.
PyJuice later changed the sum layer's `_forward` and `_forward_sparse`
signatures that the script patches, so this pins the last commit that still
has them (`local_ids`, `force_use_bf16`). Plain install: no CUTLASS extra, so
PyJuice uses its Triton kernels, as on a V100.

    modal run scripts/pyjuice_on_modal.py

Writes results/apps/pyjuice-<gpu>.json and logs/apps/. The rule that compares
it with the authors' file is judge_pyjuice in scripts/make_report.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root
PYJUICE = "https://github.com/Tractables/pyjuice.git"
PYJUICE_COMMIT = "328bf880e6fd935131181e31b818dc2e2d2953c4"  # 2026-10-08, last with the patched signatures
EXP = "/root/fuselse/experiment_pyjuice"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "ninja-build", "git")
    .env({"CUDA_HOME": "/usr/local/cuda"})
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install("torchvision", extra_index_url="https://download.pytorch.org/whl/cu130")
    .add_local_dir(
        str(ROOT / "third_party" / "fuselse"),
        remote_path="/root/fuselse",
        ignore=["**/__pycache__", "**/*.pyc"],
        copy=True,
    )
    .run_commands(  # as upstream submit_v100.sh: clone into the experiment folder, editable install
        f"git clone -q {PYJUICE} {EXP}/pyjuice && git -C {EXP}/pyjuice checkout -q {PYJUICE_COMMIT}",
        f"pip install -q -e {EXP}/pyjuice",
    )
)

app = modal.App("fuselse-2610-33647-pyjuice", image=image)


@app.function(gpu="H100", timeout=90 * 60, retries=0)
def run() -> dict:
    exp = Path(EXP)
    (exp / "outputs" / "pyjuice_results.json").unlink(missing_ok=True)  # never return the authors' file by mistake
    lines: list[str] = []
    env = {**os.environ, "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(["python", "-u", "run_pyjuice.py"], cwd=exp, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
    out = exp / "outputs" / "pyjuice_results.json"
    import torch, torchvision, triton  # noqa: E401, PLC0415  (versions only)
    commit = subprocess.run(["git", "-C", str(exp / "pyjuice"), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    return {"returncode": proc.returncode, "output": "".join(lines),
            "result": out.read_text(encoding="utf-8") if proc.returncode == 0 and out.is_file() else None,
            "pyjuice_commit": commit,
            "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                         "triton": triton.__version__}}


@app.local_entrypoint()
def main() -> None:
    payload = run.remote()
    result = json.loads(payload["result"]) if payload["result"] else {"gpu": "failed"}
    result["pyjuice_commit"] = payload["pyjuice_commit"]
    result["versions"] = payload["versions"]
    name = "".join(c if c.isalnum() else "_" for c in result["gpu"].lower()).strip("_")
    while "__" in name:
        name = name.replace("__", "_")
    for folder, text in (("results", json.dumps(result, indent=2) + "\n"), ("logs", payload["output"])):
        path = ROOT / folder / "apps" / f"pyjuice-{name}.{'json' if folder == 'results' else 'log'}"
        if folder == "results" and not payload["result"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "redact.py")], cwd=ROOT, check=False)
    if payload["returncode"] or not payload["result"]:
        raise SystemExit(f"run_pyjuice.py exited with {payload['returncode']}")
