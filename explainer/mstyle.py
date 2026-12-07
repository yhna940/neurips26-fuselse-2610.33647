"""Shared look for the Manim scenes (hero GIF and explainer figures).

The series colours are the page's (style.css), validated as a categorical
palette on the #1c1c1c surface with the dataviz validate_palette check, so a
method has the same colour in the GIF, the videos, and the charts.
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import Text

BG = "#1c1c1c"
PANEL = "#262626"
EAGER = "#d97706"
COMPILE = "#ec4899"
XLA = "#16a34a"
FUSELSE = "#3b82f6"
GREEN = "#22c55e"
GRAY = "#a3a3a3"
LABEL = "#ececec"
WHITE = "#ffffff"
MATH = "#fde047"
FONT = "DejaVu Sans"

HERE = Path(__file__).resolve().parent


def load() -> dict:
    """explainer/data.js, which build_data.py generates from results/."""
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def txt(s: str, size: float = 24, color: str = LABEL, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)
