#!/usr/bin/env python3
"""Write explainer/data.js from the H100 result, so the page never carries hand-typed numbers.

Memory traffic per call is counted from the kernels each method launches,
inspected with torch.profiler and the Inductor source on PyTorch 2.14.1,
the version of the H100 run:

- eager torch.logsumexp launches 9 kernels. Four touch the full B x N tensor:
  max (read), subtract the max (read + write), exp (read + write), and sum
  (read), so 6 full-tensor transfers. The other five work on B values.
- torch.compile emits one Triton kernel with two loops over each row (max,
  then sum of exp), so 2 full-tensor reads.
- FuseLSE reads the tensor once.

These are lower bounds: the B-sized outputs and the small kernels are left out.

Usage: python explainer/build_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_report import (PAPER_FAMILIES, correctness_max_abs, judge, judge_intlse,  # noqa: E402
                         judge_microbench, judge_particle_filter, judge_pyjuice, judge_reduced_bit, judge_rlhf,
                         paper_shape)

RESULT = ROOT / "results" / "nvidia_h100_80gb_hbm3.json"
TRANSFERS = {"eager": 6, "torch_compile": 2, "fuselse": 1}  # full B x N float32 transfers per call
KERNELS = {"eager": 9, "torch_compile": 1, "fuselse": 1}
METHODS = ["eager", "torch_compile", "xla", "fuselse"]


def per_gpu() -> list[dict]:
    """Every paper-GPU result: the verdict and the paper-shape times, for the verdict and table."""
    rows = []
    for path in sorted((ROOT / "results").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        verdict = judge(payload)
        if verdict["gpu_family"] not in PAPER_FAMILIES:
            continue
        shape = paper_shape(payload)
        paper = payload["paper"]["latency_ms"][verdict["gpu_family"]]
        rows.append({
            "family": verdict["gpu_family"],
            "verdict": verdict["verdict"],
            "maxAbsError": correctness_max_abs(payload),
            "methods": {k: {"meanMs": shape["methods"][k]["mean_ms"], "stdMs": shape["methods"][k]["std_ms"],
                            "paperMs": paper.get(k)} for k in METHODS},
        })
    return sorted(rows, key=lambda row: PAPER_FAMILIES.index(row["family"]))


def apps() -> dict:
    """The two application experiments, as judged by make_report.py."""
    out = {}
    for name, judge_fn in (("particle_filter", judge_particle_filter), ("rlhf", judge_rlhf), ("pyjuice", judge_pyjuice)):
        paths = sorted((ROOT / "results" / "apps").glob(f"{name}-*.json"))
        if paths:
            ours = json.loads(paths[0].read_text(encoding="utf-8"))
            out[name] = {**judge_fn(ours), "device": ours.get("gpu") or ours["config"]["cpu_name"]}
    return out


def sweeps() -> dict:
    """The N sweep and the reduced-bit kernels, as judged by make_report.py, reduced to the ranges the page quotes."""
    out = {}
    span = lambda xs: [min(xs), max(xs)]  # noqa: E731
    for path in sorted((ROOT / "results" / "sweeps").glob("microbench-*.json"))[:1]:
        d = judge_microbench(json.loads(path.read_text(encoding="utf-8")))
        big = [r for r in d["rows"] if r["N"] >= 32000]
        out["microbench"] = {"pattern": d["pattern"], "large": span([r["fuselse"] for r in big]),
                             "paperLarge": span([r["paper_fuselse"] for r in big])}
        # The hero's N slider: one input range (the Table 6 distribution), every N.
        raw = json.loads(path.read_text(encoding="utf-8"))
        g = next(r for r in raw["ranges"] if r["range_label"] == "U(-100,0)")["gpu_timing"]
        paper_rows = {r["N"]: r for r in d["rows"] if r["range"] == "U(-100,0)"}
        out["curve"] = {"B": raw["B"], "range": "U(-100,0)", "N": g["N"], "torchMs": g["torch_ms"],
                        "fuselseMs": g["fuselse_ms"], "paperSpeedup": [paper_rows[n]["paper_fuselse"] for n in g["N"]]}
    for path in sorted((ROOT / "results" / "sweeps").glob("reduced_bit-*.json"))[:1]:
        ours = json.loads(path.read_text(encoding="utf-8"))
        d = judge_reduced_bit(ours)
        big = [r for r in ours["results"] if r["N"] >= 32000]
        out["reducedBit"] = {"pattern": d["pattern"], "misses": d["misses"],
                             "fp16": span([r["speedup_fp16"] for r in big]),
                             "paperFp16": span([d["paper"][r["N"]]["speedup_fp16"] for r in big]),
                             "q106": span([r["speedup_q106"] for r in big]),
                             "paperQ106": span([d["paper"][r["N"]]["speedup_q106"] for r in big]),
                             "rows": [{"N": r["N"], **{k: r[f"speedup_{k}"] for k in ("fp32", "fp16", "q106")},
                                       **{"paper_" + k: d["paper"][r["N"]].get(f"speedup_{k}") for k in ("fp32", "fp16", "q106")}}
                                      for r in ours["results"]]}
    return out


def intlse() -> dict | None:
    """IntLSE on CPU (Tables 4 and 5): per-input timing and accuracy, with the paper's values."""
    paths = sorted((ROOT / "results" / "cpu").glob("*.json"))
    if not paths:
        return None
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    paper, decision = payload["paper"], judge_intlse(payload)
    return {
        "cpu": payload["env"]["cpu"],
        "paperCpu": paper["cpu"],
        "accuracy": decision["accuracy"],
        "timingPattern": decision["timing_pattern"],
        "rows": [{
            "input": row["input"],
            "robust": row["robust"],
            "underflowPct": row["underflow_pct"],
            "torchMs": row["torch_ms"],
            "intlseMs": row["intlse_ms"],
            "speedup": row["speedup"],
            "p95": row["p95_abs_error"]["intlse"],
            "paperP95": paper["p95_abs_error"]["intlse"][i],
            "paperSpeedup": paper["speedup"][i],
        } for i, row in enumerate(payload["rows"])],
    }


def main() -> int:
    payload = json.loads(RESULT.read_text(encoding="utf-8"))
    shape = next(s for s in payload["shapes"] if s.get("paper_shape"))
    family = judge(payload)["gpu_family"]
    paper = payload["paper"]["latency_ms"][family]
    verdict = judge(payload)
    tensor_bytes = shape["B"] * shape["N"] * 4
    methods = {}
    for key in METHODS:
        m = shape["methods"][key]
        methods[key] = {
            "meanMs": m["mean_ms"],
            "stdMs": m["std_ms"],
            "paperMs": paper.get(key),
            "transfers": TRANSFERS.get(key),
            "kernels": KERNELS.get(key),
        }
    env = payload["env"]
    data = {
        "source": RESULT.relative_to(ROOT).as_posix(),
        "gpu": env["gpu_name"],
        "env": {k: env[k] for k in ("torch", "triton", "cuda_torch", "fuselse_commit")},
        "shape": {"B": shape["B"], "N": shape["N"], "dtype": shape["dtype"], "distribution": shape["distribution"]},
        "tensorBytes": tensor_bytes,
        "runs": payload["config"]["runs"],
        "iters": payload["config"]["iters"],
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
        "maxAbsError": correctness_max_abs(payload),
        "paperAll": payload["paper"]["latency_ms"],
        "methods": methods,
        "gpus": per_gpu(),
        "intlse": intlse(),
        "apps": apps(),
        "sweeps": sweeps(),
    }
    out = HERE / "data.js"
    out.write_text("// Generated by explainer/build_data.py. Do not edit by hand.\n"
                   f"window.FUSELSE = {json.dumps(data, indent=1)};\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} (verdict {verdict['verdict']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
