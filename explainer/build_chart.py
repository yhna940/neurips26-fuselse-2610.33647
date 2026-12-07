#!/usr/bin/env python3
"""Write explainer/results.svg, the static result chart under the README GIF.

A dot plot of Table 6 against this reproduction: for each GPU and method, the
measured mean (filled dot, with a one-standard-deviation whisker) and the
paper's value (ring). It reads explainer/data.js, which build_data.py
generates from results/, so the chart never holds a number by hand.

    python3 explainer/build_chart.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.svg"

# The explainer's palette (style.css), validated as a categorical set on the dark #1c1c1c surface.
COLOR = {"fuselse": "#3b82f6", "torch_compile": "#ec4899", "xla": "#16a34a"}
LABEL = {"fuselse": "FuseLSE", "torch_compile": "torch.compile", "xla": "JAX/XLA"}
INK, GRAPHITE, RULE, PAPER = "#ececec", "#a3a3a3", "#404040", "#1c1c1c"
FONT = "-apple-system, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"


def load() -> dict:
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def main() -> int:
    data = load()
    gpus = data["gpus"]
    W, left, right, top = 960, 210, 330, 92
    row, gap = 34, 26
    xmax = 0.20
    width = W - left - right
    x = lambda ms: left + ms / xmax * width  # noqa: E731
    rows = len(gpus) * 3
    H = top + rows * row + (len(gpus) - 1) * gap + 66
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="{FONT}" role="img" aria-labelledby="t d">',
         '<title id="t">Table 6, reproduced</title>',
         f'<desc id="d">Milliseconds per logsumexp call at 512 x 128,256 float32: measured means against the paper, '
         f'for FuseLSE, torch.compile, and JAX/XLA on {", ".join(g["family"] for g in gpus)}.</desc>',
         f'<rect width="{W}" height="{H}" fill="#1c1c1c"/>',
         f'<text x="40" y="44" font-size="24" font-weight="700" fill="{INK}">Table 6, reproduced: milliseconds per call</text>',
         f'<text x="40" y="70" font-size="15" fill="{GRAPHITE}">512 × 128,256 float32. Filled dot: our mean, whisker ±1 std. '
         'Ring: the paper. Lower is faster.</text>']
    y = top
    for gi, g in enumerate(gpus):
        y0 = y
        for key in ("fuselse", "torch_compile", "xla"):
            m = g["methods"][key]
            cy = y + row / 2
            s.append(f'<text x="{left - 16}" y="{cy + 5}" font-size="16" text-anchor="end" fill="{INK}">{LABEL[key]}</text>')
            s.append(f'<line x1="{left}" x2="{left + width + 16}" y1="{cy}" y2="{cy}" stroke="{RULE}" stroke-dasharray="2 4"/>')
            lo, hi = x(m["meanMs"] - m["stdMs"]), x(m["meanMs"] + m["stdMs"])
            s.append(f'<line x1="{lo:.1f}" x2="{hi:.1f}" y1="{cy}" y2="{cy}" stroke="{COLOR[key]}" stroke-width="2"/>')
            if m.get("paperMs") is not None:
                s.append(f'<circle cx="{x(m["paperMs"]):.1f}" cy="{cy}" r="8" fill="none" stroke="{INK}" stroke-width="2"/>')
            s.append(f'<circle cx="{x(m["meanMs"]):.1f}" cy="{cy}" r="5.5" fill="{COLOR[key]}" stroke="{PAPER}" stroke-width="2"/>')
            delta = (m["meanMs"] / m["paperMs"] - 1) * 100 if m.get("paperMs") else None
            note = f'{m["meanMs"]:.4f} ms' + (f' (paper {m["paperMs"]:.4f}, {delta:+.1f}%)' if delta is not None else "")
            s.append(f'<text x="{left + width + 28}" y="{cy + 5}" font-size="14" fill="{GRAPHITE}">{note}</text>')
            y += row
        s.append(f'<text x="40" y="{(y0 + y) / 2 + 6}" font-size="18" font-weight="700" fill="{INK}">{g["family"]}</text>')
        if gi < len(gpus) - 1:
            y += gap
            s.append(f'<line x1="40" x2="{W - 40}" y1="{y - gap / 2}" y2="{y - gap / 2}" stroke="{RULE}"/>')
    axis = y + 10
    s.append(f'<line x1="{left}" x2="{left + width}" y1="{axis}" y2="{axis}" stroke="{GRAPHITE}"/>')
    for v in (0, 0.05, 0.10, 0.15, 0.20):
        s.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{axis}" y2="{axis + 5}" stroke="{GRAPHITE}"/>')
        s.append(f'<text x="{x(v):.1f}" y="{axis + 22}" font-size="14" text-anchor="middle" fill="{GRAPHITE}">{v:.2f} ms</text>')
    s.append(f'<text x="40" y="{axis + 48}" font-size="14" fill="{GRAPHITE}">Eager PyTorch is off this scale; Table 6 '
             'gives no milliseconds for it. Source: results/*.json; see REPORT.md.</text>')
    s.append("</svg>")
    OUT.write_text("\n".join(s) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(HERE.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
