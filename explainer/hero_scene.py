"""The scene behind explainer/hero.gif, drawn with Manim (Community Edition).

One row of eight logits is reduced by two kernels that read memory at the same
speed. torch.compile reads the row twice: once for the max m, once for the sum
of exp(x - m). FuseLSE reads it once and keeps a single running value, merging
each new x into it with

    lse(acc, x) = max(acc, x) + log(1 + exp(min(acc, x) - max(acc, x)))

as compute_lse_pair does in the authors' fused_fp32_kernel.cu. There is no
separate max and no sum. (The real kernel runs 256 threads per row and then
merges their results in a tree; the explainer page shows that part.) Every
number on screen is computed from the bars shown, and the closing line is the
measured H100 result from data.js.

Render with explainer/render_hero.sh, which runs Manim in Docker and converts
the video to hero.gif.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from manim import (DOWN, LEFT, RIGHT, UP, Create, FadeIn, FadeOut, FadeTransform, LaggedStartMap, Rectangle,
                   RoundedRectangle, Scene, SurroundingRectangle, Text, Transform, VGroup, Write)

BG = "#1c1c1c"
BLUE = "#3b82f6"     # FuseLSE
YELLOW = "#fbbf24"   # torch.compile
GREEN = "#22c55e"    # done
GRAY = "#9ca3af"     # labels, unread bars
LABEL = "#e5e5e5"
MATH = "#fde047"
FONT = "DejaVu Sans"

X = [1.2, 0.4, 2.1, -0.3, 3.0, 0.9, 3.6, 1.5]
STEP = 0.36  # seconds per element; both heads move at this speed

HERE = Path(__file__).resolve().parent


def measured() -> tuple[float, float]:
    text = (HERE / "data.js").read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return data["methods"]["fuselse"]["meanMs"], data["methods"]["torch_compile"]["meanMs"]


def lse(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    return hi + math.log(1 + math.exp(lo - hi))


def txt(s: str, size: float = 24, color: str = LABEL, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


class Hero(Scene):
    def construct(self):
        self.camera.background_color = BG
        fus_ms, cmp_ms = measured()

        title = txt("logsumexp of one row: two reads, or one?", 34, "#ffffff", "BOLD").to_edge(UP, buff=0.4)

        lanes = {}
        for key, name, color, y, passes in (("compile", "torch.compile", YELLOW, 1.15, 2),
                                            ("fuselse", "FuseLSE", BLUE, -1.75, 1)):
            bars = VGroup(*[
                Rectangle(width=0.42, height=0.25 + (v + 0.5) / 4.1 * 1.45, stroke_width=0,
                          fill_color=GRAY, fill_opacity=0.55)
                for v in X
            ]).arrange(RIGHT, buff=0.2, aligned_edge=DOWN).move_to([-1.3, y, 0], aligned_edge=DOWN).shift(DOWN * 0.8)
            values = VGroup(*[txt(f"{v:g}", 17, GRAY).next_to(b, DOWN, buff=0.12) for v, b in zip(X, bars)])
            label = txt(name, 28, color, "BOLD").move_to([-6.9, y + 0.35, 0], aligned_edge=LEFT)
            reads = txt(f"reads: 0 of {passes}", 20, GRAY).next_to(label, DOWN, buff=0.18, aligned_edge=LEFT)
            box = RoundedRectangle(width=4.3, height=1.75, corner_radius=0.12, stroke_color=color, stroke_width=2,
                                   fill_color="#262626", fill_opacity=1).move_to([4.65, y - 0.05, 0])
            head = SurroundingRectangle(bars[0], color=color, buff=0.07, stroke_width=4)
            lanes[key] = dict(bars=bars, values=values, label=label, reads=reads, box=box, head=head,
                              color=color, passes=passes, y=y)

        def line(key: str, row: int, s: str, size: float = 22, color: str = LABEL) -> Text:
            L = lanes[key]
            return txt(s, size, color).move_to(L["box"].get_left() + RIGHT * 0.25 + UP * (0.5 - row * 0.5),
                                               aligned_edge=LEFT)

        c, f = lanes["compile"], lanes["fuselse"]
        c_rows = [line("compile", 0, "max m = –"), line("compile", 1, "Σ exp(x − m) = –"),
                  line("compile", 2, "", 19, YELLOW)]
        f_rows = [line("fuselse", 0, "running lse = –"), line("fuselse", 1, "", 21, MATH),
                  line("fuselse", 2, "one value, no max needed first", 18, GRAY)]

        # 1. The problem: one row, two kernels.
        self.play(Write(title), run_time=1.0)
        self.play(*[LaggedStartMap(FadeIn, VGroup(*L["bars"]), lag_ratio=0.08) for L in (c, f)],
                  *[FadeIn(VGroup(L["values"], L["label"], L["reads"], L["box"])) for L in (c, f)],
                  *[FadeIn(r) for r in c_rows[:2] + f_rows[:1]], run_time=1.2)
        self.wait(0.4)

        # 2. The race. Same speed per element; torch.compile needs two sweeps.
        def swap(old: Text, new: Text) -> Transform:
            return Transform(old, new)

        m, s, acc = -math.inf, 0.0, None
        self.play(Create(c["head"]), Create(f["head"]),
                  swap(c["reads"], txt("reads: 1 of 2", 20, GRAY).move_to(c["reads"], aligned_edge=LEFT)),
                  swap(f["reads"], txt("reads: 1 of 1", 20, GRAY).move_to(f["reads"], aligned_edge=LEFT)),
                  FadeIn(c_rows[2].become(line("compile", 2, "pass 1: find the max", 19, YELLOW))),
                  FadeIn(f_rows[2]), run_time=0.4)
        for i, v in enumerate(X):
            m = max(m, v)
            prev, acc = acc, (v if acc is None else lse(acc, v))
            merge = "first value" if prev is None else f"lse({prev:.2f}, {v:g}) = {acc:.2f}"
            anims = [c["head"].animate.move_to(SurroundingRectangle(c["bars"][i], buff=0.07)),
                     f["head"].animate.move_to(SurroundingRectangle(f["bars"][i], buff=0.07)),
                     c["bars"][i].animate.set_fill(YELLOW, 0.45), f["bars"][i].animate.set_fill(BLUE, 0.9),
                     swap(c_rows[0], line("compile", 0, f"max m = {m:.2f}")),
                     swap(f_rows[0], line("fuselse", 0, f"running lse = {acc:.2f}")),
                     swap(f_rows[1], line("fuselse", 1, merge, 21, MATH))]
            self.play(*anims, run_time=STEP)
        fus_done = txt(f"done: {acc:.2f}", 22, GREEN, "BOLD").next_to(f["reads"], DOWN, buff=0.16, aligned_edge=LEFT)
        self.play(FadeOut(f["head"]), FadeIn(fus_done), f["box"].animate.set_stroke(GREEN),
                  c["head"].animate.move_to(SurroundingRectangle(c["bars"][0], buff=0.07)),
                  swap(c["reads"], txt("reads: 2 of 2", 20, GRAY).move_to(c["reads"], aligned_edge=LEFT)),
                  swap(c_rows[2], line("compile", 2, "pass 2: read it all again", 19, YELLOW)), run_time=STEP)
        for i, v in enumerate(X):
            s += math.exp(v - m)
            self.play(c["head"].animate.move_to(SurroundingRectangle(c["bars"][i], buff=0.07)),
                      c["bars"][i].animate.set_fill(YELLOW, 0.9),
                      swap(c_rows[1], line("compile", 1, f"Σ exp(x − m) = {s:.2f}")), run_time=STEP)
        cmp_done = txt(f"done: {m + math.log(s):.2f}", 22, GREEN, "BOLD").next_to(c["reads"], DOWN, buff=0.16,
                                                                                    aligned_edge=LEFT)
        self.play(FadeOut(c["head"]), FadeIn(cmp_done), c["box"].animate.set_stroke(GREEN), run_time=0.4)
        self.wait(0.8)

        # 3. From the concrete merge to the general rule.
        keep = f_rows[1]
        rest = VGroup(title, *[VGroup(L["bars"], L["values"], L["label"], L["reads"], L["box"]) for L in (c, f)],
                      *c_rows, f_rows[0], f_rows[2], fus_done, cmp_done)
        rule = txt("lse(a, b) = max(a, b) + log(1 + exp(min(a, b) − max(a, b)))", 30, MATH).move_to(UP * 1.9)
        self.play(FadeOut(rest), run_time=0.6)
        self.play(FadeTransform(keep, rule), run_time=0.8)
        why = VGroup(
            txt("Exact: factor e^max out of e^a + e^b.", 24),
            txt("Safe: min − max ≤ 0, so exp(·) ≤ 1. No max pass needed.", 24),
            txt("Any order gives the same sum, so one running value per thread works.", 24),
        ).arrange(DOWN, buff=0.32, aligned_edge=LEFT).next_to(rule, DOWN, buff=0.6)
        self.play(LaggedStartMap(FadeIn, why, lag_ratio=0.35), run_time=1.5)
        self.wait(1.2)

        # 4. What it buys on real hardware.
        result = VGroup(
            txt("Measured on an H100, 512 × 128,256 float32:", 24, GRAY),
            txt(f"FuseLSE {fus_ms:.3f} ms  vs  torch.compile {cmp_ms:.3f} ms:  {cmp_ms / fus_ms:.2f}× faster",
                28, "#ffffff", "BOLD"),
        ).arrange(DOWN, buff=0.2).to_edge(DOWN, buff=0.55)
        self.play(FadeIn(result, shift=UP * 0.2), run_time=0.8)
        self.wait(3)
