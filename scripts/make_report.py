#!/usr/bin/env python3
"""Turn ``results/*.json`` into ``REPORT.md``.

Verdict rule
------------
The gate is the paper shape only: (B, N) = (512, 128256), float32.
The primary latency is ``fuselse`` (``onepass_lse_float``).

Correctness, max absolute error versus ``torch.logsumexp`` on the finite
cases for that shape (U(-100, 0) seeds 0, 1, 2 and one N(0, 1) draw):

- pass: max abs <= 1e-4
- fail: max abs > 1e-3
- borderline: otherwise

Speedups are ratios of means across the independent runs.
Per-run speedups also supply a sample standard deviation.

Hackathon falsification bar (card for 2610.33647), applied to whatever
GPU produced the JSON:

- eager bar: speedup versus eager ``torch.logsumexp`` < 4
- compiler bar: speedup versus ``torch.compile`` or versus JAX/XLA < 1.5,
  for each of those baselines that actually ran

A baseline that was skipped is not a pass and not a fail.

Noise: sample stdev of the per-run speedup is more than 15% of its mean,
or mean - stdev falls below a bar that the mean itself clears.

Verdict:

- falsified: correctness fails, or a measured speedup mean is below its bar
- verified: GPU name contains V100, H100, or H200; correctness passes;
  eager and torch.compile and JAX/XLA all ran; both compiler speedups and
  the eager speedup clear their bars with mean - stdev still above the bar;
  and no compared speedup is noisy
- inconclusive: every other outcome, including a non-paper GPU whose
  relative speedups clear the falsification bar. Table 6's milliseconds
  were measured on V100, H100, and H200. A different GPU cannot verify
  those cells. Absolute milliseconds are reported beside the paper cells
  and are not scored when the GPU family does not match.

Paper bands 1.8–2.1x (compile) and 6.3–6.9x (eager) are descriptive.
They are not the pass/fail line. The card's line is ~1.5x and ~4x.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # repository root
RESULTS = ROOT / "results"
REPORT = ROOT / "REPORT.md"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"

PASS_ABS = 1e-4
FAIL_ABS = 1e-3
EAGER_BAR = 4.0
COMPILE_BAR = 1.5
NOISE = 0.15
PAPER_FAMILIES = ("V100", "H100", "H200")


def gpu_family(name: str) -> str | None:
    upper = name.upper()
    for family in ("H200", "H100", "V100", "B300"):
        if family in upper:
            return family
    return None


def paper_shape(payload: dict) -> dict | None:
    for shape in payload.get("shapes", []):
        if shape.get("paper_shape"):
            return shape
    return None


def correctness_max_abs(payload: dict) -> float | None:
    values = []
    for case in payload.get("correctness", []):
        if case.get("B") != 512 or case.get("N") != 128256:
            continue
        stats = case.get("fuselse_kernel") or {}
        if "max_abs" in stats:
            values.append(stats["max_abs"])
    if not values:
        return None
    return max(values)


def fmt(value, digits=4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def noise_note(block: dict | None, bar: float) -> str | None:
    if not block or "per_run_mean" not in block:
        return None
    mean = block["per_run_mean"]
    std = block["per_run_std"]
    if mean <= 0:
        return "non-positive speedup"
    if std > NOISE * mean:
        return f"noisy (per-run std {std:.3g} is more than 15% of mean {mean:.3g})"
    if mean >= bar and (mean - std) < bar:
        return f"mean {mean:.3g} clears {bar:g} but mean-std {mean - std:.3g} does not"
    return None


def as_prose(parts: list[str]) -> str:
    sentences = []
    for part in parts:
        text = part.strip().rstrip(".")
        if not text:
            continue
        sentences.append(text[0].upper() + text[1:] + ".")
    return " ".join(sentences)


def judge(payload: dict) -> dict:
    env = payload.get("env") or {}
    gpu = env.get("gpu_name") or "unknown GPU"
    family = gpu_family(gpu)
    shape = paper_shape(payload)
    reasons = []
    if payload.get("error") and not shape:
        return {
            "verdict": "inconclusive",
            "gpu_family": family,
            "reason": "The benchmark did not finish a paper-shape measurement. " + payload["error"].splitlines()[-1],
        }
    if shape is None:
        return {
            "verdict": "inconclusive",
            "gpu_family": family,
            "reason": "results JSON has no (512, 128256) timing, so the Table 6 claim was not measured.",
        }
    methods = shape.get("methods") or {}
    eager = methods.get("eager") or {}
    compiled = methods.get("torch_compile") or {}
    fuselse = methods.get("fuselse") or {}
    xla = methods.get("xla") or {}
    if "mean_ms" not in fuselse or "mean_ms" not in eager:
        return {
            "verdict": "inconclusive",
            "gpu_family": family,
            "reason": "Eager torch.logsumexp or FuseLSE has no mean latency at the paper shape.",
        }

    max_abs = correctness_max_abs(payload)
    if max_abs is None:
        return {
            "verdict": "inconclusive",
            "gpu_family": family,
            "reason": "No paper-shape correctness comparison against torch.logsumexp was recorded.",
        }
    if max_abs > FAIL_ABS:
        return {
            "verdict": "falsified",
            "gpu_family": family,
            "reason": (
                f"Paper-shape max abs error versus torch.logsumexp is {max_abs:.3e}, "
                f"above the fail line of {FAIL_ABS:.0e}."
            ),
        }
    if max_abs > PASS_ABS:
        reasons.append(
            f"correctness is borderline (max abs {max_abs:.3e}; pass <= {PASS_ABS:.0e}, fail > {FAIL_ABS:.0e})"
        )

    vs_eager = shape.get("speedup_fuselse_vs_eager") or {}
    vs_compile = shape.get("speedup_fuselse_vs_torch_compile") or {}
    vs_xla = shape.get("speedup_fuselse_vs_xla") or {}
    eager_ratio = vs_eager.get("ratio_of_means")
    compile_ratio = vs_compile.get("ratio_of_means")
    xla_ratio = vs_xla.get("ratio_of_means")

    below = []
    if eager_ratio is not None and eager_ratio < EAGER_BAR:
        below.append(f"eager speedup {eager_ratio:.3g}x is below {EAGER_BAR:g}x")
    if "mean_ms" in compiled and compile_ratio is not None and compile_ratio < COMPILE_BAR:
        below.append(f"torch.compile speedup {compile_ratio:.3g}x is below {COMPILE_BAR:g}x")
    if "mean_ms" in xla and xla_ratio is not None and xla_ratio < COMPILE_BAR:
        below.append(f"XLA speedup {xla_ratio:.3g}x is below {COMPILE_BAR:g}x")
    if below:
        return {
            "verdict": "falsified",
            "gpu_family": family,
            "reason": (
                "On "
                + gpu
                + " at (512, 128256) float32, "
                + "; ".join(below)
                + ". The hackathon card falsifies the claim below these bars "
                + "on V100, H100, or H200; the same bars failing on another GPU "
                + "also falsify the relative claim for this device. "
                + f"Correctness max abs error is {max_abs:.3e}."
            ),
        }

    missing = []
    if "mean_ms" not in compiled:
        missing.append("torch.compile did not produce a latency")
    if "mean_ms" not in xla:
        why = xla.get("reason") or (payload.get("xla") or {}).get("reason") or "XLA was skipped or failed"
        missing.append(f"JAX/XLA was not a measured baseline ({why})")
    noisy = [
        note
        for note in (
            noise_note(vs_eager, EAGER_BAR),
            noise_note(vs_compile, COMPILE_BAR) if "mean_ms" in compiled else None,
            noise_note(vs_xla, COMPILE_BAR) if "mean_ms" in xla else None,
        )
        if note
    ]
    if family not in PAPER_FAMILIES:
        reasons.append(
            f"{gpu} is not V100, H100, or H200, so Table 6's millisecond cells cannot be verified here"
        )
    if missing:
        reasons.append("; ".join(missing))
    if noisy:
        reasons.append("; ".join(noisy))
    if max_abs <= PASS_ABS:
        reasons.append(f"correctness passed (max abs {max_abs:.3e} <= {PASS_ABS:.0e})")
    if eager_ratio is not None:
        reasons.append(f"eager speedup {eager_ratio:.3g}x (bar {EAGER_BAR:g}x)")
    if compile_ratio is not None:
        reasons.append(f"torch.compile speedup {compile_ratio:.3g}x (bar {COMPILE_BAR:g}x)")
    if xla_ratio is not None:
        reasons.append(f"JAX/XLA speedup {xla_ratio:.3g}x (bar {COMPILE_BAR:g}x)")

    cleared = (
        family in PAPER_FAMILIES
        and max_abs <= PASS_ABS
        and not missing
        and not noisy
        and eager_ratio is not None
        and eager_ratio >= EAGER_BAR
        and compile_ratio is not None
        and compile_ratio >= COMPILE_BAR
        and xla_ratio is not None
        and xla_ratio >= COMPILE_BAR
    )
    if family not in PAPER_FAMILIES and eager_ratio is not None:
        eager_band = "inside" if 6.3 <= eager_ratio <= 6.9 else "outside"
        reasons.append(
            f"eager speedup is {eager_band} the paper's 6.3–6.9x band"
        )
    if family not in PAPER_FAMILIES and compile_ratio is not None:
        compile_band = "inside" if 1.8 <= compile_ratio <= 2.1 else "outside"
        reasons.append(
            f"torch.compile speedup is {compile_band} the paper's 1.8–2.1x band"
        )
    if cleared:
        return {
            "verdict": "verified",
            "gpu_family": family,
            "reason": as_prose(reasons),
        }
    return {
        "verdict": "inconclusive",
        "gpu_family": family,
        "reason": as_prose(reasons),
    }


# IntLSE on CPU (Tables 4 and 5), fixed before the first CPU run.
#
# Accuracy does not depend on the CPU, so it gets a verdict. For each input of
# Table 4, IntLSE's p95 absolute error against float64 "matches" when it is at
# most 2x the published value and is "far" above 10x.
# - verified: every input matches
# - falsified: any input is far
# - inconclusive: otherwise
#
# Timing ran on a different CPU from Table 5, so it is only checked for the
# paper's pattern, never verified:
# - IntLSE time is input-independent: every non-robust input within 10% of their median
# - IntLSE is at least as fast as one-thread torch on inputs Table 5 lists with no underflow
# - IntLSE is at least 5x faster on inputs Table 5 lists with 12% underflow or more
INTLSE_MATCH, INTLSE_FAR = 2.0, 10.0


def judge_intlse(payload: dict) -> dict:
    paper = payload["paper"]
    rows = payload["rows"]
    ratios = [row["p95_abs_error"]["intlse"] / max(paper["p95_abs_error"]["intlse"][i], 1e-12)
              for i, row in enumerate(rows)]
    if any(r > INTLSE_FAR for r in ratios):
        accuracy = "falsified"
    elif all(r <= INTLSE_MATCH for r in ratios):
        accuracy = "verified"
    else:
        accuracy = "inconclusive"
    plain = [row["intlse_ms"] for row in rows if not row["robust"]]
    mid = statistics.median(plain)
    checks = {
        "constant_time": all(abs(ms - mid) <= 0.10 * mid for ms in plain),
        "no_underflow_not_slower": all(row["speedup"] >= 1.0 for i, row in enumerate(rows)
                                       if paper["underflow_pct"][i] == 0.0),
        "underflow_5x": all(row["speedup"] >= 5.0 for i, row in enumerate(rows)
                            if (paper["underflow_pct"][i] or 0) >= 12.0),
    }
    return {"accuracy": accuracy, "error_ratios": ratios, "timing_checks": checks,
            "timing_pattern": "consistent" if all(checks.values()) else "not consistent"}


def render_intlse(payload: dict, source: Path) -> str:
    decision = judge_intlse(payload)
    paper, env = payload["paper"], payload["env"]
    lines = [
        "# IntLSE on CPU (Tables 4 and 5)",
        "",
        f"- Source file: `results/cpu/{source.name}`",
        f"- CPU: {env['cpu']}, one thread (paper: {paper['cpu']})",
        f"- Accuracy verdict: **{decision['accuracy']}**",
        f"- Timing pattern against Table 5: **{decision['timing_pattern']}** "
        + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in decision["timing_checks"].items()),
        "",
        "| input | underflow % (paper) | p95 error IntLSE (paper) | torch ms (paper) | IntLSE ms (paper) | speedup (paper) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, row in enumerate(payload["rows"]):
        pu = paper["underflow_pct"][i]
        lines.append(
            f"| {row['input']} | {row['underflow_pct']:.1f} ({'–' if pu is None else pu}) | "
            f"{row['p95_abs_error']['intlse']:.1e} ({paper['p95_abs_error']['intlse'][i]:.1e}) | "
            f"{row['torch_ms']:.1f} ({paper['torch_ms'][i]}) | {row['intlse_ms']:.1f} ({paper['intlse_ms'][i]}) | "
            f"{row['speedup']:.1f}x ({paper['speedup'][i]}x) |")
    lines += ["", f"Environment: PyTorch {env['torch']}, NumPy {env['numpy']}, gcc {env['gcc']}. "
              f"B = {payload['setting']['B']}, N = {payload['setting']['N']:,}, seeds {payload['setting']['seeds']}, "
              f"median of {payload['setting']['iters']} calls after {payload['setting']['warmup']} warmups.", ""]
    return "\n".join(lines)


# Applications (Figure 8 particle filter on CPU; RLHF log-softmax on GPU), fixed
# before either run. The paper's numbers are the authors' own result files in
# third_party/fuselse/experiment_*/outputs/. Both ran on hardware the paper did
# not use (its Xeon Gold 6134 and V100), so each is judged "consistent" or "not
# consistent" with the paper, never verified.
#
# Particle filter, for every N: IntLSE is faster than SciPy, NumPy, and torch,
# each speedup is at least half the paper's at that N, and IntLSE's mean error
# against float64 is at most 2x the paper's at that N.
#
# RLHF, for every vocabulary: FuseLSE's speedup over torch inside
# selective_log_softmax is at least half the paper's, its mean error is at most
# 1e-5, and the GPU IntLSE's mean error is at most 2x the paper's.
APP_SPEEDUP_FLOOR, APP_ERROR_CEILING = 0.5, 2.0
VENDOR_OUTPUTS = ROOT / "third_party" / "fuselse"


def judge_particle_filter(ours: dict) -> dict:
    paper = json.loads((VENDOR_OUTPUTS / "experiment_particle_filter" / "outputs" / "paper_results.json").read_text())
    by_n = {r["N"]: r for r in paper["results"]}
    rows, ok = [], True
    for r in ours["results"]:
        p = by_n[r["N"]]
        t = r["intlse_simd"]["time_us_med"]
        pt = p["intlse_simd"]["time_us_med"]
        row = {"N": r["N"], "err": r["intlse_simd"]["err_mean"], "paper_err": p["intlse_simd"]["err_mean"]}
        for base in ("scipy", "numpy", "torch"):
            row[base] = r[base]["time_us_med"] / t
            row["paper_" + base] = p[base]["time_us_med"] / pt
            ok &= row[base] > 1.0 and row[base] >= APP_SPEEDUP_FLOOR * row["paper_" + base]
        ok &= row["err"] <= APP_ERROR_CEILING * row["paper_err"]
        rows.append(row)
    return {"pattern": "consistent" if ok else "not consistent", "rows": rows, "paper_cpu": paper["config"]["cpu_name"]}


def judge_rlhf(ours: dict) -> dict:
    paper = json.loads((VENDOR_OUTPUTS / "experiment_rlhf_logsumexp" / "outputs" / "rlhf_results.json").read_text())
    by_model = {r["model"]: r for r in paper["results"]}
    def kernels(r):
        return {m["kernel"]: m for m in r["measurements"]}
    rows, ok = [], True
    for r in ours["results"]:
        m, pm = kernels(r), kernels(by_model[r["model"]])
        row = {"model": r["model"], "V": r["V"], "B": r["B"],
               "torch_ms": m["torch"]["time_ms"], "fused_ms": m["fused"]["time_ms"], "int_ms": m["int"]["time_ms"],
               "fused_speedup": m["torch"]["time_ms"] / m["fused"]["time_ms"],
               "paper_fused_speedup": pm["torch"]["time_ms"] / pm["fused"]["time_ms"],
               "int_speedup": m["torch"]["time_ms"] / m["int"]["time_ms"],
               "paper_int_speedup": pm["torch"]["time_ms"] / pm["int"]["time_ms"],
               "fused_err": m["fused"]["abs_err"], "int_err": m["int"]["abs_err"], "paper_int_err": pm["int"]["abs_err"]}
        ok &= (row["fused_speedup"] >= APP_SPEEDUP_FLOOR * row["paper_fused_speedup"]
               and row["fused_err"] <= 1e-5 and row["int_err"] <= APP_ERROR_CEILING * row["paper_int_err"])
        rows.append(row)
    return {"pattern": "consistent" if ok else "not consistent", "rows": rows, "paper_gpu": paper["gpu"]}


# Probabilistic circuits (PyJuice HCLT on MNIST), fixed before the run. Upstream
# run_pyjuice.py swaps the sum layer's sparse forward between PyJuice's own
# Triton kernel, torch.logsumexp, FuseLSE, and the GPU IntLSE, and reports the
# forward time and the per-sample log-likelihood error against the torch path.
# It ran on a V100 with an unpinned PyJuice; this run is an H100 with PyJuice
# pinned to the last commit whose sum-layer signatures match the script. For
# every number of latents K:
# - FuseLSE and IntLSE are faster than the torch path by at least half the
#   paper's speedup, and FuseLSE is faster than PyJuice's sparse Triton kernel
#   by at least half the paper's speedup over it;
# - FuseLSE's and IntLSE's mean error is at most 2x the paper's, or at most
#   1e-3 (two float32 steps at log-likelihoods near -4,500), whichever is larger.
PC_ERROR_FLOOR = 1e-3


def judge_pyjuice(ours: dict) -> dict:
    paper = json.loads((VENDOR_OUTPUTS / "experiment_pyjuice" / "outputs" / "pyjuice_results.json").read_text())
    by_k = {r["num_latents"]: r for r in paper["results"]}
    def kernels(r):
        return {m["kernel"]: m for m in r["measurements"]}
    rows, misses = [], []
    for r in ours["results"]:
        k = r["num_latents"]
        m, pm = kernels(r), kernels(by_k[k])
        row = {"K": k, **{f"{n}_ms": m[n]["time_ms"] for n in m}}
        for n in ("fused", "int"):
            row[f"{n}_speedup"] = m["torch_lse"]["time_ms"] / m[n]["time_ms"]
            row[f"paper_{n}_speedup"] = pm["torch_lse"]["time_ms"] / pm[n]["time_ms"]
            row[f"{n}_err"], row[f"paper_{n}_err"] = m[n]["err_mean"], pm[n]["err_mean"]
            if not (row[f"{n}_speedup"] > 1.0 and row[f"{n}_speedup"] >= APP_SPEEDUP_FLOOR * row[f"paper_{n}_speedup"]):
                misses.append(f"K={k} {n} speedup over torch")
            if not row[f"{n}_err"] <= max(APP_ERROR_CEILING * row[f"paper_{n}_err"], PC_ERROR_FLOOR):
                misses.append(f"K={k} {n} error")
        row["vs_pyjuice"] = m["pyjuice_sparse"]["time_ms"] / m["fused"]["time_ms"]
        row["paper_vs_pyjuice"] = pm["pyjuice_sparse"]["time_ms"] / pm["fused"]["time_ms"]
        if not (row["vs_pyjuice"] > 1.0 and row["vs_pyjuice"] >= APP_SPEEDUP_FLOOR * row["paper_vs_pyjuice"]):
            misses.append(f"K={k} fused speedup over PyJuice")
        rows.append(row)
    return {"pattern": "not consistent" if misses else "consistent", "misses": misses, "rows": rows,
            "paper_gpu": paper["gpu"]}


def render_apps() -> str:
    """REPORT.md and README section for the application experiments that have results."""
    parts = []
    for path in sorted((RESULTS / "apps").glob("particle_filter-*.json")):
        ours = json.loads(path.read_text(encoding="utf-8"))
        d = judge_particle_filter(ours)
        parts += [f"**Particle filter (Figure 8), CPU: {d['pattern']}** with the paper. {ours['config']['cpu_name']}, "
                  f"one thread (paper: {d['paper_cpu']}); `particles` {ours['config'].get('particles_version')}. "
                  "IntLSE's speedup over each library, paper's in parentheses:", "",
                  "| N | vs SciPy | vs NumPy | vs torch | IntLSE mean error |", "|---:|---:|---:|---:|---:|"]
        parts += [f"| {r['N']:,} | {r['scipy']:.1f}x ({r['paper_scipy']:.1f}x) | {r['numpy']:.1f}x ({r['paper_numpy']:.1f}x) | "
                  f"{r['torch']:.1f}x ({r['paper_torch']:.1f}x) | {r['err']:.1e} ({r['paper_err']:.1e}) |" for r in d["rows"]]
        parts.append("")
    for path in sorted((RESULTS / "apps").glob("rlhf-*.json")):
        ours = json.loads(path.read_text(encoding="utf-8"))
        if "results" not in ours:
            continue
        d = judge_rlhf(ours)
        parts += [f"**RLHF log-softmax, GPU: {d['pattern']}** with the paper. {ours['gpu']} (paper: {d['paper_gpu']}), "
                  f"TRL {ours.get('trl_version')}. Time of `selective_log_softmax` with each logsumexp, paper's speedups in parentheses:", "",
                  "| model (V, B) | torch ms | FuseLSE ms | FuseLSE speedup | GPU IntLSE speedup | IntLSE mean error |",
                  "|---|---:|---:|---:|---:|---:|"]
        parts += [f"| {r['model']} ({r['V']:,}, {r['B']}) | {r['torch_ms']:.2f} | {r['fused_ms']:.2f} | "
                  f"{r['fused_speedup']:.1f}x ({r['paper_fused_speedup']:.1f}x) | {r['int_speedup']:.1f}x ({r['paper_int_speedup']:.1f}x) | "
                  f"{r['int_err']:.1e} ({r['paper_int_err']:.1e}) |" for r in d["rows"]]
        parts.append("")
    for path in sorted((RESULTS / "apps").glob("pyjuice-*.json")):
        ours = json.loads(path.read_text(encoding="utf-8"))
        d = judge_pyjuice(ours)
        parts += [f"**Probabilistic circuits (PyJuice HCLT, MNIST), GPU: {d['pattern']}** with the paper. {ours['gpu']} "
                  f"(paper: {d['paper_gpu']}), batch {ours['batch_size']}, PyJuice `{ours.get('pyjuice_commit', '?')[:8]}`. "
                  "Forward pass of the whole circuit with each sum-layer kernel, paper's values in parentheses:", "",
                  "| latents K | torch ms | PyJuice ms | FuseLSE ms | FuseLSE vs torch | FuseLSE vs PyJuice | GPU IntLSE vs torch | FuseLSE error | IntLSE error |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        parts += [f"| {r['K']} | {r['torch_lse_ms']:.2f} | {r['pyjuice_sparse_ms']:.2f} | {r['fused_ms']:.2f} | "
                  f"{r['fused_speedup']:.1f}x ({r['paper_fused_speedup']:.1f}x) | {r['vs_pyjuice']:.2f}x ({r['paper_vs_pyjuice']:.2f}x) | "
                  f"{r['int_speedup']:.1f}x ({r['paper_int_speedup']:.1f}x) | {r['fused_err']:.1e} ({r['paper_fused_err']:.1e}) | "
                  f"{r['int_err']:.2f} ({r['paper_int_err']:.2f}) |" for r in d["rows"]]
        parts += ["", f"Misses: {', '.join(d['misses'])}." if d["misses"] else "", ""]
    return "\n".join(parts).strip()


# Kernel sweeps on the GPU, fixed before either run. Both are upstream scripts in
# third_party/fuselse/experiment_microbenchmark/, run unmodified on an H100; the
# paper's values are the authors' V100 result files next to them. Different GPU,
# so each is judged "consistent" or "not consistent" with the paper.
#
# Error bound, used by both: a mean absolute error against float64 is within
# bound when it is at most 2x the paper's value at the same cell, or at most
# 1e-6 (float32 resolution near the logsumexp values here), whichever is larger.
#
# N sweep (Figure 3, B = 512, N = 2..128,256, three input ranges): every
# method's error is within bound at every range and N; and at every range and
# every N >= 16,384 (where memory bandwidth dominates), FuseLSE and the GPU
# IntLSE are faster than torch.logsumexp by at least half the paper's speedup.
# The CPU timings run on Modal's CPU, not the paper's, and are reported only.
#
# Reduced-bit (B = 512, same N grid, U(-100,0)): FuseLSE fp32, FuseLSE16, and
# IntLSE-Q10.6 errors are within bound at every N; and at every N >= 16,384,
# FuseLSE16 and IntLSE-Q10.6 are faster than torch by at least half the paper's
# speedup, and each is faster than FuseLSE fp32 (half the bytes read).
SWEEP_ERROR_FLOOR, SWEEP_LARGE_N = 1e-6, 16384


def within(ours: float, paper: float) -> bool:
    return ours <= max(APP_ERROR_CEILING * paper, SWEEP_ERROR_FLOOR)


def judge_microbench(ours: dict) -> dict:
    paper = json.loads((VENDOR_OUTPUTS / "experiment_microbenchmark" / "microbench" / "outputs"
                        / "benchmark_results.json").read_text())
    by_range = {r["range_label"]: r for r in paper["ranges"]}
    misses, rows = [], []
    for r in ours["ranges"]:
        p = by_range[r["range_label"]]
        for method, acc in r["accuracy"].items():
            for i, n in enumerate(ours["N"]):
                if not within(acc["mean_abs_err"][i], p["accuracy"][method]["mean_abs_err"][i]):
                    misses.append(f"{r['range_label']} {method} N={n} error")
        g, pg = r["gpu_timing"], p["gpu_timing"]
        for i, n in enumerate(g["N"]):
            row = {"range": r["range_label"], "N": n}
            for k in ("fuselse", "intlse"):
                row[k] = g["torch_ms"][i] / g[f"{k}_ms"][i]
                row["paper_" + k] = pg["torch_ms"][i] / pg[f"{k}_ms"][i]
                if n >= SWEEP_LARGE_N and not (row[k] > 1.0 and row[k] >= APP_SPEEDUP_FLOOR * row["paper_" + k]):
                    misses.append(f"{r['range_label']} {k} N={n} speedup")
            rows.append(row)
    return {"pattern": "not consistent" if misses else "consistent", "misses": misses, "rows": rows,
            "paper_gpu": paper["gpu_name"]}


def judge_reduced_bit(ours: dict) -> dict:
    paper = json.loads((VENDOR_OUTPUTS / "experiment_microbenchmark" / "reduced_bit" / "outputs"
                        / "bench_results.json").read_text())
    by_n = {r["N"]: r for r in paper["results"]}
    misses = []
    for r in ours["results"]:
        p, n = by_n[r["N"]], r["N"]
        for k in ("fp32", "fp16", "q106"):
            if not within(r[f"abs_err_{k}"], p[f"abs_err_{k}"]):
                misses.append(f"{k} N={n} error")
        if n >= SWEEP_LARGE_N:
            for k, ms in (("fp16", "fuselse_fp16_ms"), ("q106", "intlse_q106_ms")):
                if not (r[f"speedup_{k}"] > 1.0 and r[f"speedup_{k}"] >= APP_SPEEDUP_FLOOR * p[f"speedup_{k}"]):
                    misses.append(f"{k} N={n} speedup")
                if not r[ms] < r["fuselse_fp32_ms"]:
                    misses.append(f"{k} N={n} not faster than fp32")
    return {"pattern": "not consistent" if misses else "consistent", "misses": misses,
            "paper": by_n, "paper_gpu": paper["config"]["gpu"]}


def render_sweeps() -> str:
    """REPORT.md and README section for the two GPU kernel sweeps that have results."""
    parts = []
    show = (2, 1024, 16384, 32000, 65536, 128256)
    for path in sorted((RESULTS / "sweeps").glob("microbench-*.json")):
        ours = json.loads(path.read_text(encoding="utf-8"))
        d = judge_microbench(ours)
        parts += [f"**N sweep (Figure 3), GPU: {d['pattern']}** with the paper. {ours['gpu_name']} "
                  f"(paper: {d['paper_gpu']}), B = {ours['B']}. Speedup over `torch.logsumexp`, paper's in parentheses:", "",
                  "| input | N | FuseLSE | GPU IntLSE |", "|---|---:|---:|---:|"]
        parts += [f"| {r['range']} | {r['N']:,} | {r['fuselse']:.1f}x ({r['paper_fuselse']:.1f}x) | "
                  f"{r['intlse']:.1f}x ({r['paper_intlse']:.1f}x) |" for r in d["rows"] if r["N"] in show]
        parts += ["", f"{len(ours['N'])} values of N from {ours['N'][0]} to {ours['N'][-1]:,} ran; the table shows six. "
                  + (f"Misses: {', '.join(d['misses'])}." if d["misses"] else
                     "Every error was within bound at every N, for all six methods including the CPU kernels."), ""]
    for path in sorted((RESULTS / "sweeps").glob("reduced_bit-*.json")):
        ours = json.loads(path.read_text(encoding="utf-8"))
        d = judge_reduced_bit(ours)
        parts += [f"**Reduced-bit kernels, GPU: {d['pattern']}** with the paper. {ours['config']['gpu']} "
                  f"(paper: {d['paper_gpu']}), B = {ours['config']['B']}, U(-100,0). Speedup over `torch.logsumexp` "
                  "and mean error, paper's in parentheses:", "",
                  "| N | FuseLSE fp32 | FuseLSE16 | IntLSE-Q10.6 | error fp16 | error Q10.6 |", "|---:|---:|---:|---:|---:|---:|"]
        for r in ours["results"]:
            if r["N"] in show:
                p = d["paper"][r["N"]]
                parts.append(f"| {r['N']:,} | {r['speedup_fp32']:.1f}x ({p['speedup_fp32']:.1f}x) | "
                             f"{r['speedup_fp16']:.1f}x ({p['speedup_fp16']:.1f}x) | {r['speedup_q106']:.1f}x ({p['speedup_q106']:.1f}x) | "
                             f"{r['abs_err_fp16']:.1e} ({p['abs_err_fp16']:.1e}) | {r['abs_err_q106']:.1e} ({p['abs_err_q106']:.1e}) |")
        parts += ["", f"Misses: {', '.join(d['misses'])}." if d["misses"] else
                  "Every error was within bound at every N.", ""]
    return "\n".join(parts).strip()


def method_row(shape: dict, name: str, paper_ms) -> str:
    block = (shape.get("methods") or {}).get(name) or {}
    if block.get("skipped"):
        measured = "skipped"
    elif "error" in block:
        measured = "failed (see JSON)"
    elif "mean_ms" in block:
        measured = f"{block['mean_ms']:.4g} ± {block['std_ms']:.3g}"
    else:
        measured = "—"
    return f"| {name} | {fmt(paper_ms)} | {measured} |"


def render(payload: dict, source: Path) -> str:
    decision = judge(payload)
    env = payload.get("env") or {}
    gpu = env.get("gpu_name") or "unknown"
    family = decision.get("gpu_family")
    paper_ms = (payload.get("paper") or {}).get("latency_ms", {}).get(family or "", {})
    shape = paper_shape(payload) or {"methods": {}}
    lines = [
        "# FuseLSE Table 6 reproduction",
        "",
        f"- Source file: `{source.name}`",
        f"- GPU: {gpu}",
        f"- Verdict: **{decision['verdict']}**",
        f"- Reason: {decision['reason']}",
        "",
        "## Rule",
        "",
        "Correctness fail line is max abs error > 1e-3 versus `torch.logsumexp` "
        "at (512, 128256). Pass line is <= 1e-4. Speedup fail lines are "
        "< 4x versus eager and < 1.5x versus each compiler baseline that ran "
        "(torch.compile, JAX/XLA). `verified` requires a V100, H100, or H200, "
        "a correctness pass, all three baselines, and speedups that clear those "
        "bars after subtracting one sample standard deviation. Any other GPU "
        "is `inconclusive` when the relative bars hold, because Table 6 did "
        "not publish milliseconds for it. A below-bar speedup or a failed "
        "correctness check is `falsified` on the measured GPU.",
        "",
        "Paper bands (descriptive, not the fail line): 1.8–2.1x versus "
        "torch.compile / XLA and 6.3–6.9x versus eager. Eager milliseconds "
        "are not in Table 6.",
        "",
        "## Paper shape (512, 128256) float32",
        "",
        "| method | paper ms (this GPU family) | measured mean ± std ms |",
        "|---|---:|---:|",
    ]
    paper_for = {
        "fuselse": paper_ms.get("fuselse"),
        "torch_compile": paper_ms.get("torch_compile"),
        "xla": paper_ms.get("xla"),
        "eager": None,
        "fuselse_robust_wrapper": None,
    }
    for name in ("fuselse", "fuselse_robust_wrapper", "eager", "torch_compile", "xla"):
        lines.append(method_row(shape, name, paper_for.get(name)))
    lines.extend(
        [
            "",
            "| comparison | paper band | measured ratio of means | per-run mean ± std |",
            "|---|---|---:|---:|",
        ]
    )
    for label, key, band in (
        ("FuseLSE vs eager", "speedup_fuselse_vs_eager", "6.3–6.9x"),
        ("FuseLSE vs torch.compile", "speedup_fuselse_vs_torch_compile", "1.8–2.1x"),
        ("FuseLSE vs XLA", "speedup_fuselse_vs_xla", "1.8–2.1x"),
    ):
        block = shape.get(key) or {}
        if "ratio_of_means" not in block:
            lines.append(f"| {label} | {band} | — | — |")
        else:
            lines.append(
                f"| {label} | {band} | {block['ratio_of_means']:.3g}x | "
                f"{block['per_run_mean']:.3g} ± {block['per_run_std']:.3g} |"
            )
    if family is None:
        lines.extend(
            [
                "",
                "Paper milliseconds above are blank because this GPU is not "
                "V100, H100, or H200. Table 6 cells are not copied in as if "
                "they belonged to this device.",
            ]
        )
    lines.extend(["", "## Other shapes", ""])
    lines.append("| B | N | eager ms | torch.compile ms | FuseLSE ms | vs eager | vs compile |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for item in payload.get("shapes") or []:
        methods = item.get("methods") or {}

        def mean(name: str) -> str:
            block = methods.get(name) or {}
            if "mean_ms" not in block:
                return "—"
            return f"{block['mean_ms']:.4g}"

        vs_e = (item.get("speedup_fuselse_vs_eager") or {}).get("ratio_of_means")
        vs_c = (item.get("speedup_fuselse_vs_torch_compile") or {}).get("ratio_of_means")
        lines.append(
            f"| {item.get('B')} | {item.get('N')} | {mean('eager')} | {mean('torch_compile')} | "
            f"{mean('fuselse')} | {fmt(vs_e)} | {fmt(vs_c)} |"
        )
    failures = payload.get("failures") or []
    lines.extend(["", "## Failures", ""])
    if not failures:
        lines.append("None recorded in this JSON.")
    else:
        for failure in failures:
            lines.append(f"- B={failure.get('B')} N={failure.get('N')}: see traceback in the JSON.")
    xla = payload.get("xla") or {}
    if xla.get("reason"):
        lines.extend(["", "## XLA", "", xla["reason"]])
    if payload.get("compiler_retry"):
        lines.extend(["", "## Compiler note", "", str(payload["compiler_retry"])])
    lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- GPU: {gpu}",
            f"- capability: {env.get('gpu_capability')}",
            f"- driver: {env.get('driver')}",
            f"- torch CUDA: {env.get('cuda_torch')}",
            f"- nvcc: {env.get('nvcc')}",
            f"- torch: {env.get('torch')}",
            f"- triton: {env.get('triton')}",
            f"- python: {env.get('python')}",
            f"- FuseLSE commit: `{env.get('fuselse_commit')}`",
            "",
        ]
    )
    return "\n".join(lines)


def summary(payloads: list[dict]) -> str:
    """Short result block for README.md: one verdict line and one table row per method per paper GPU."""
    lines = []
    for payload in payloads:
        decision = judge(payload)
        env = payload.get("env") or {}
        lines.append(f"- **{decision['verdict'].capitalize()}** on {env.get('gpu_name')} "
                     f"(PyTorch {env.get('torch')}, CUDA {env.get('cuda_torch')}); "
                     f"max abs error vs torch.logsumexp {correctness_max_abs(payload):.1e}.")
    lines += [
        "",
        "| GPU | method | paper ms | measured ms (mean ± std, 3 runs) | FuseLSE speedup |",
        "|---|---|---:|---:|---:|",
    ]
    keys = {"eager": "speedup_fuselse_vs_eager", "torch_compile": "speedup_fuselse_vs_torch_compile",
            "xla": "speedup_fuselse_vs_xla"}
    labels = {"fuselse": "FuseLSE", "torch_compile": "torch.compile", "xla": "JAX/XLA",
              "eager": "eager torch.logsumexp"}
    for payload in payloads:
        family = judge(payload).get("gpu_family")
        shape = paper_shape(payload) or {}
        methods = shape.get("methods") or {}
        paper_ms = paper_ms_for(payload, family)
        for name in ("fuselse", "torch_compile", "xla", "eager"):
            block = methods.get(name) or {}
            measured = f"{block['mean_ms']:.4f} ± {block['std_ms']:.4f}" if "mean_ms" in block else "—"
            ratio = (shape.get(keys.get(name, "")) or {}).get("ratio_of_means")
            lines.append(f"| {family} | {labels[name]} | {fmt(paper_ms.get(name))} | {measured} | "
                         f"{f'{ratio:.2f}x' if ratio else '—'} |")
    return "\n".join(lines)


def paper_ms_for(payload: dict, family: str | None) -> dict:
    return (payload.get("paper") or {}).get("latency_ms", {}).get(family or "", {})


def splice_readme(block: str, start: str = START, end: str = END) -> None:
    text = README.read_text(encoding="utf-8")
    if start in text and end in text:
        head, rest = text.split(start, 1)
        README.write_text(head + start + "\n" + block + "\n" + end + rest.split(end, 1)[1], encoding="utf-8")


def intlse_summary(payload: dict) -> str:
    """README block for the CPU kernel: verdict, pattern, and the per-input table."""
    table = render_intlse(payload, Path("x")).split("\n")
    rows = [line for line in table if line.startswith("|")]
    d = judge_intlse(payload)
    return "\n".join([
        f"**Accuracy: {d['accuracy']}.** Timing on {payload['env']['cpu']} (not the paper's CPU): "
        f"**{d['timing_pattern']}** with Table 5's pattern. Values in parentheses are the paper's.", "", *rows])


def main() -> int:
    paths = sorted(RESULTS.glob("*.json"))
    if not paths:
        REPORT.write_text(
            "# FuseLSE Table 6 reproduction\n\nNo `results/*.json` yet. Verdict: **inconclusive**.\n",
            encoding="utf-8",
        )
        print(f"wrote {REPORT} (no results)")
        return 1
    payloads = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    sections = [render(payload, path) for path, payload in payloads]
    sections += [render_intlse(json.loads(p.read_text(encoding="utf-8")), p) for p in sorted((RESULTS / "cpu").glob("*.json"))]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    paper_gpu = [payload for _, payload in payloads if judge(payload)["gpu_family"] in PAPER_FAMILIES]
    paper_gpu.sort(key=lambda payload: PAPER_FAMILIES.index(judge(payload)["gpu_family"]))
    if paper_gpu and README.is_file():
        splice_readme(summary(paper_gpu))
    apps = render_apps()
    if apps:
        REPORT.write_text(REPORT.read_text(encoding="utf-8") + "\n# Applications\n\n" + apps + "\n", encoding="utf-8")
        if README.is_file():
            splice_readme(apps, "<!-- APPS:START -->", "<!-- APPS:END -->")
    sweeps = render_sweeps()
    if sweeps:
        REPORT.write_text(REPORT.read_text(encoding="utf-8") + "\n# Kernel sweeps\n\n" + sweeps + "\n", encoding="utf-8")
        if README.is_file():
            splice_readme(sweeps, "<!-- SWEEPS:START -->", "<!-- SWEEPS:END -->")
    cpu = sorted((RESULTS / "cpu").glob("*.json"))
    if cpu and README.is_file():
        splice_readme(intlse_summary(json.loads(cpu[0].read_text(encoding="utf-8"))),
                      "<!-- INTLSE:START -->", "<!-- INTLSE:END -->")
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
