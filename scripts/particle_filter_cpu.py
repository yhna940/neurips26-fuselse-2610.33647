#!/usr/bin/env python3
"""Run the paper's particle-filter experiment (Figure 8) on this CPU, unmodified.

Upstream `experiment_particle_filter/run_paper_experiment.py` runs a bootstrap
particle filter on a stochastic-volatility model (the `particles` library),
captures every log-weight vector, and times one logsumexp over them with
SciPy, NumPy, torch, and IntLSE, one thread each. It writes next to itself
and expects the IntLSE library in ../intlse/cpu, so it runs in a copy under
build/particle_filter/; the vendored tree is not touched.

    uv run --with particles==0.4 python scripts/particle_filter_cpu.py

Writes results/apps/particle_filter-<cpu>.json and logs/apps/. The paper's own
numbers are upstream's outputs/paper_results.json (Xeon Gold 6134); the rule
that compares them is judge_particle_filter in scripts/make_report.py.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root
VENDOR = ROOT / "third_party" / "fuselse"
WORK = ROOT / "build" / "particle_filter"


def slug(text: str) -> str:
    s = "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def main() -> int:
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(VENDOR / "experiment_particle_filter", WORK / "experiment_particle_filter")
    shutil.copytree(VENDOR / "intlse" / "cpu", WORK / "intlse" / "cpu")
    subprocess.run(["bash", str(WORK / "intlse" / "cpu" / "build.sh")], check=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONUNBUFFERED": "1"}  # as upstream submit_paper.sh
    exp = WORK / "experiment_particle_filter"
    proc = subprocess.run([sys.executable, "-u", "run_paper_experiment.py"], cwd=exp, env=env,
                          capture_output=True, text=True)
    sys.stdout.write(proc.stdout + proc.stderr)
    if proc.returncode:
        return proc.returncode
    payload = json.loads((exp / "outputs" / "paper_results.json").read_text(encoding="utf-8"))
    from importlib.metadata import version  # noqa: PLC0415
    payload["config"]["particles_version"] = version("particles")  # the installed distribution
    name = slug(payload["config"]["cpu_name"])
    for folder, text in (("results", json.dumps(payload, indent=2) + "\n"), ("logs", proc.stdout + proc.stderr)):
        out = ROOT / folder / "apps" / f"particle_filter-{name}.{'json' if folder == 'results' else 'log'}"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
