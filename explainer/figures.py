"""The explainer's figure videos, drawn with Manim (Community Edition).

Race    one logsumexp call on the H100, slowed down: each lane ends at the
        method's measured time and is split into its full-tensor transfers.
Fold    eight values merged pairwise the way the kernel does, with the
        arithmetic on screen, then the rule it follows.
IntLSE  how IntLSE replaces exp and log with integer steps: a shift for the
        whole part, Mitchell's straight lines, and the 64-entry table.

Every number is computed here or read from data.js. Render with
explainer/render_media.sh.
"""

from __future__ import annotations

import math

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Axes, Create, DashedLine, FadeIn, FadeOut, FadeTransform,
                   LaggedStartMap, Line, Rectangle, RoundedRectangle, Scene, Transform, ValueTracker, VGroup,
                   Write, always_redraw, linear)

from mstyle import (BG, COMPILE, EAGER, FUSELSE, GRAY, GREEN, LABEL, MATH, PANEL, WHITE, load, txt)

# Full B x N transfers per call, as counted in build_data.py (PyTorch 2.14.1).
TRANSFERS = {"eager": 6, "torch_compile": 2, "fuselse": 1}


class Race(Scene):
    """Each lane ends at its measured time; its bar fills once per full-tensor transfer."""

    def construct(self):
        self.camera.background_color = BG
        d = load()
        lanes = [("eager", "Eager PyTorch", "9 kernels, 6 transfers", EAGER),
                 ("torch_compile", "torch.compile", "1 kernel, 2 transfers", COMPILE),
                 ("fuselse", "FuseLSE", "1 kernel, 1 transfer", FUSELSE)]
        ms = {k: d["methods"][k]["meanMs"] for k, *_ in lanes}
        longest = max(ms.values())
        SECONDS_PER_MS = 10.0   # 0.581 ms of GPU time plays in about 6 s
        BAR_W, BAR_H, X0 = 7.2, 0.5, -2.6
        t = ValueTracker(0.0)  # GPU time in ms

        title = txt("One logsumexp call on an H100, slowed down 10,000 times", 28, WHITE, "BOLD").to_edge(UP, buff=0.4)
        clock = always_redraw(lambda: txt(f"GPU time  {t.get_value():.3f} ms", 24, LABEL)
                              .move_to([4.6, 2.55, 0], aligned_edge=RIGHT))
        groups = VGroup()
        for i, (key, name, note, color) in enumerate(lanes):
            y = 1.35 - i * 1.55
            frame = Rectangle(width=BAR_W, height=BAR_H, stroke_color=color, stroke_width=1.5,
                              fill_color=color, fill_opacity=0.12).move_to([X0 + BAR_W / 2, y, 0])
            label = VGroup(txt(name, 24, color, "BOLD"), txt(note, 17, GRAY)).arrange(DOWN, aligned_edge=LEFT, buff=0.1) \
                .move_to([-6.9, y, 0], aligned_edge=LEFT)
            n = TRANSFERS[key]

            def fill(key=key, n=n, frame=frame, color=color):
                done = min(t.get_value() / ms[key], 1.0) * n
                k = min(int(done), n - 1) if done < n else n - 1
                frac = 1.0 if done >= n else done - int(done)
                w = max(BAR_W * frac, 0.001)
                return Rectangle(width=w, height=BAR_H, stroke_width=0, fill_color=color,
                                 fill_opacity=0.85 if done < n else 0.45) \
                    .move_to(frame.get_left(), aligned_edge=LEFT)

            def counter(key=key, n=n, frame=frame, color=color):
                done = min(t.get_value() / ms[key], 1.0) * n
                if done >= n:
                    return txt(f"{ms[key]:.3f} ms", 22, WHITE, "BOLD").next_to(frame, RIGHT, buff=0.25)
                return txt(f"transfer {int(done) + 1} of {n}", 18, GRAY).next_to(frame, RIGHT, buff=0.25)

            groups.add(VGroup(frame, label))
            self.add(always_redraw(fill), always_redraw(counter))
        self.play(Write(title), FadeIn(groups), FadeIn(clock), run_time=1.0)
        self.wait(0.4)
        self.play(t.animate.set_value(longest), run_time=longest * SECONDS_PER_MS, rate_func=linear)
        note = txt("Same memory speed for all three: the time is set by how often the 263 MB tensor crosses memory.",
                   19, LABEL).to_edge(DOWN, buff=0.5)
        self.play(FadeIn(note), run_time=0.6)
        self.wait(2.5)


def lse(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


class Fold(Scene):
    """Concrete merges first, then the general rule."""

    def construct(self):
        self.camera.background_color = BG
        values = [-3.1, -0.4, -7.2, -1.5, -2.8, -0.9, -5.0, -1.1]
        levels = [values]
        while len(levels[-1]) > 1:
            prev = levels[-1]
            levels.append([lse(prev[i], prev[i + 1]) for i in range(0, len(prev), 2)])
        names = ["values in one row", "each thread folds its values", "threads merge in a warp",
                 "warps merge in the block"]
        ys = [2.35, 1.05, -0.25, -1.55]
        X_L, X_R = -2.4, 6.6

        title = txt("Merging a row the way the kernel does", 28, WHITE, "BOLD").to_edge(UP, buff=0.35)
        rows = []
        for li, vals in enumerate(levels):
            slot = (X_R - X_L) / len(vals)
            row = []
            for i, v in enumerate(vals):
                box = RoundedRectangle(width=0.95, height=0.5, corner_radius=0.08, stroke_color=GRAY, stroke_width=1.5,
                                       fill_color=PANEL, fill_opacity=1).move_to([X_L + slot * (i + 0.5), ys[li], 0])
                label = txt(f"{v:.1f}" if li == 0 else f"{v:.3f}", 18, LABEL).move_to(box)
                row.append(VGroup(box, label))
            rows.append(row)
        level_names = VGroup(*[txt(s, 18, GRAY).move_to([-6.9, y, 0], aligned_edge=LEFT) for s, y in zip(names, ys)])
        edges = []
        for li in range(1, len(rows)):
            for i, node in enumerate(rows[li]):
                for child in rows[li - 1][2 * i: 2 * i + 2]:
                    edges.append((li, i, Line(child[0].get_bottom(), node[0].get_top(), stroke_color="#404040",
                                              stroke_width=1.5)))
        step = txt(" ", 20, MATH).to_edge(DOWN, buff=0.9)

        self.play(Write(title), FadeIn(level_names),
                  LaggedStartMap(FadeIn, VGroup(*rows[0]), lag_ratio=0.1), run_time=1.2)
        self.add(*[e for *_, e in edges])
        for li in range(1, len(rows)):
            for i, node in enumerate(rows[li]):
                a, b = levels[li - 1][2 * i], levels[li - 1][2 * i + 1]
                hi, lo = max(a, b), min(a, b)
                fmt = (lambda v: f"{v:.1f}") if li == 1 else (lambda v: f"{v:.3f}")
                new = txt(f"lse({fmt(a)}, {fmt(b)}) = {fmt(hi)} + log(1 + exp({lo - hi:.3f})) = {levels[li][i]:.3f}",
                          20, MATH).to_edge(DOWN, buff=0.9)
                es = [e for l2, i2, e in edges if l2 == li and i2 == i]
                node[0].set_fill(FUSELSE, 1).set_stroke(FUSELSE)
                self.play(FadeTransform(step, new), *[e.animate.set_stroke(FUSELSE, 2.5) for e in es], FadeIn(node),
                          run_time=0.45 if li < 3 else 0.7)
                step = new
                self.wait(0.35 if li == 1 else 0.6)
        exact = math.log(sum(math.exp(v) for v in values))
        check = txt(f"Direct log Σ exp of the row: {exact:.4f}. Same answer, one read, no max pass.", 21, GREEN) \
            .to_edge(DOWN, buff=0.9)
        self.play(FadeTransform(step, check), run_time=0.6)
        self.wait(1.2)
        rule = VGroup(txt("lse(a, b) = max(a, b) + log(1 + exp(min − max))", 24, MATH),
                      txt("exact, never overflows (the exp is at most 1), and any grouping gives the same sum", 18, GRAY)) \
            .arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.25)
        self.play(check.animate.shift(UP * 0.35).set_opacity(0.0), FadeIn(rule), run_time=0.6)
        self.wait(3)


class IntLSE(Scene):
    """exp and log become a shift, two straight lines, and a small table."""

    def construct(self):
        self.camera.background_color = BG
        title = txt("IntLSE: the same merge with integers only", 28, WHITE, "BOLD").to_edge(UP, buff=0.35)
        lead = txt("In base 2 the merge is  max + log₂(1 + 2ᶻ),  with z = min − max ≤ 0", 22, MATH) \
            .next_to(title, DOWN, buff=0.3)
        self.play(Write(title), FadeIn(lead), run_time=1.0)
        self.wait(0.8)

        # 1. The whole part of z is a shift.
        z = -2.7
        k, f = math.ceil(-z), z + math.ceil(-z)
        s1 = VGroup(
            txt(f"z = {z}  =  −{k} + {f:.1f}", 24, LABEL),
            txt(f"2ᶻ = 2^{f:.1f} ÷ 2^{k}", 24, LABEL),
            txt(f"÷ 2^{k} on a fixed-point integer is a right shift by {k} bits", 22, FUSELSE),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, 0.3, 0])
        self.play(LaggedStartMap(FadeIn, s1, lag_ratio=0.4), run_time=1.6)
        b0 = txt(f"1 + f = 1.0100110 (binary)", 28, WHITE).next_to(s1, DOWN, buff=0.45)
        b1 = txt(f"M = 0.0010100110, about 2ᶻ", 28, FUSELSE).move_to(b0)
        self.play(FadeIn(b0), run_time=0.4)
        self.play(FadeTransform(b0, b1), run_time=0.9)
        self.wait(1.0)
        self.play(FadeOut(VGroup(s1, b1)), run_time=0.5)

        # 2. Two straight lines stand in for 2^f and log2(1 + u).
        def panel(x0: float, fn, line_fn, name: str, line_name: str, gap_note: str):
            ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 2, 1], x_length=4.6, y_length=3.0, tips=False,
                      axis_config={"color": GRAY, "stroke_width": 1.5}).move_to([x0, -0.75, 0])
            curve = ax.plot(fn, x_range=[0, 1], color=MATH, stroke_width=3)
            line = ax.plot(line_fn, x_range=[0, 1], color=FUSELSE, stroke_width=3)
            labels = VGroup(txt(name, 19, MATH), txt(line_name, 19, FUSELSE), txt(gap_note, 17, GRAY)) \
                .arrange(DOWN, aligned_edge=LEFT, buff=0.08).next_to(ax, UP, buff=0.15)
            ticks = VGroup(txt("0", 15, GRAY).next_to(ax.c2p(0, 0), DOWN, buff=0.1),
                           txt("1", 15, GRAY).next_to(ax.c2p(1, 0), DOWN, buff=0.1))
            return ax, curve, line, labels, ticks

        left = panel(-3.3, lambda x: 2 ** x, lambda x: 1 + x, "2^f, for f in 0..1", "the line 1 + f",
                     "equal at both ends")
        right = panel(3.3, lambda x: math.log2(1 + x), lambda x: x, "log₂(1 + u), for u in 0..1", "the line u",
                      "at most 0.086 apart")
        for ax, curve, line, labels, ticks in (left, right):
            self.play(Create(ax), FadeIn(ticks), FadeIn(labels), run_time=0.6)
            self.play(Create(curve), Create(line), run_time=1.0)
        self.wait(1.5)
        self.play(*[FadeOut(VGroup(*p)) for p in (left, right)], run_time=0.5)

        # 3. The 64-entry table adds back what the lines miss.
        lut = [0, 571, 907, 1282, 1634, 1745, 2054, 2592, 2900, 2859, 2895, 3015, 3222, 3522, 3922, 4426,
               4617, 4441, 4294, 4178, 4093, 4039, 4018, 4030, 4076, 4157, 4272, 4424, 4613, 4838, 5102, 5404,
               5399, 5068, 4746, 4435, 4134, 3843, 3562, 3291, 3031, 2781, 2541, 2312, 2094, 1886, 1689, 1502,
               1327, 1162, 1008, 865, 732, 611, 500, 401, 312, 235, 168, 113, 69, 35, 13, 2]  # LUT64, lse_kernel_simd.c
        ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 0.09, 0.03], x_length=9.0, y_length=3.0, tips=False,
                  axis_config={"color": GRAY, "stroke_width": 1.5}).move_to([0.3, -0.85, 0])
        bars = VGroup(*[
            Rectangle(width=9.0 / 64 * 0.86, height=max(v / 65536 / 0.09 * 3.0, 0.005), stroke_width=0,
                      fill_color=FUSELSE, fill_opacity=0.85).move_to(ax.c2p((i + 0.5) / 64, 0), aligned_edge=DOWN)
            for i, v in enumerate(lut)
        ])
        head = txt("The authors' 64-entry correction table, one bar per bin of M (in units of log₂)", 20, LABEL) \
            .next_to(ax, UP, buff=0.35)
        ylab = VGroup(txt("0", 15, GRAY).next_to(ax.c2p(0, 0), LEFT, buff=0.1),
                      txt("0.08", 15, GRAY).next_to(ax.c2p(0, 0.08), LEFT, buff=0.1),
                      txt("M = 0", 15, GRAY).next_to(ax.c2p(0, 0), DOWN, buff=0.1),
                      txt("1", 15, GRAY).next_to(ax.c2p(1, 0), DOWN, buff=0.1))
        self.play(Create(ax), FadeIn(head), FadeIn(ylab), run_time=0.6)
        self.play(LaggedStartMap(FadeIn, bars, lag_ratio=0.03), run_time=1.6)
        tail = VGroup(txt("merge = compare, subtract, shift, add, one lookup: no exp, no log", 21, GREEN),
                      txt("one constant per bin leaves some error: about 10⁻³ instead of 10⁻⁶", 18, GRAY)) \
            .arrange(DOWN, buff=0.1).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(tail), run_time=0.6)
        self.wait(3)
