"""The scene behind explainer/hero.gif, drawn with Manim (Community Edition).

One logsumexp over the paper's 512 x 128,256 float32 tensor (263 MB). Eager
torch.logsumexp runs the textbook formula as separate kernels; four of them
touch the whole tensor (max: read; subtract: read + write; exp: read + write;
sum: read), so the tensor crosses GPU memory six times. FuseLSE reads it once.
The kernel accounting is the one in build_data.py (torch.profiler and the
Inductor source, PyTorch 2.14.1).

Both lanes move data at the same speed, so each kernel's sweep takes time in
proportion to the bytes it moves: a read-and-write kernel takes twice as long
as a read. The closing numbers are the measured H100 means from data.js,
including torch.compile, which fuses the chain but still reads twice.

Render with explainer/render_hero.sh, which runs Manim in Docker and converts
the video to hero.gif.
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import (DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, FadeTransform, Rectangle, RoundedRectangle, Scene,
                   Text, Transform, VGroup, Write, linear)

BG = "#1c1c1c"
BLUE = "#3b82f6"     # FuseLSE
YELLOW = "#fbbf24"   # eager PyTorch
GREEN = "#22c55e"
GRAY = "#9ca3af"
LABEL = "#e5e5e5"
FONT = "DejaVu Sans"

UNIT = 0.95  # seconds per full-tensor transfer, the same for both lanes
HERE = Path(__file__).resolve().parent


def load() -> dict:
    text = (HERE / "data.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("{"): text.rindex("}") + 1])


def txt(s: str, size: float = 24, color: str = LABEL, weight: str = "NORMAL") -> Text:
    return Text(s, font=FONT, font_size=size, color=color, weight=weight)


class Hero(Scene):
    def construct(self):
        self.camera.background_color = BG
        d = load()
        ms = {k: v["meanMs"] for k, v in d["methods"].items()}

        title = txt("logsumexp over 512 × 128,256 floats: what sets the speed?", 30, "#ffffff", "BOLD") \
            .to_edge(UP, buff=0.35)
        sub = txt("The arithmetic is cheap. Moving the 263 MB tensor through GPU memory is not.", 21, GRAY) \
            .next_to(title, DOWN, buff=0.18)

        BAR_W, BAR_H, BX = 5.9, 0.42, -0.15

        def tensor(y: float, name: str, color: str, present: bool = True) -> VGroup:
            body = Rectangle(width=BAR_W, height=BAR_H, stroke_color=color, stroke_width=1.5,
                             fill_color=color, fill_opacity=0.28 if present else 0).move_to([BX, y, 0])
            label = txt(name, 18, color).next_to(body, LEFT, buff=0.15)
            return VGroup(body, label)

        # Eager lane: x, then the two full-size intermediates it writes.
        e_name = txt("eager PyTorch", 26, YELLOW, "BOLD").move_to([-6.85, 1.55, 0], aligned_edge=LEFT)
        e_note = txt("9 kernels", 18, GRAY).next_to(e_name, DOWN, buff=0.12, aligned_edge=LEFT)
        ex = tensor(1.55, "x", YELLOW)
        e_sub = tensor(0.95, "x − m", YELLOW, present=False)
        e_exp = tensor(0.35, "exp", YELLOW, present=False)
        e_panel = RoundedRectangle(width=3.2, height=1.75, corner_radius=0.12, stroke_color=YELLOW, stroke_width=2,
                                   fill_color="#262626", fill_opacity=1).move_to([5.25, 0.95, 0])

        # FuseLSE lane.
        f_name = txt("FuseLSE", 26, BLUE, "BOLD").move_to([-6.85, -1.25, 0], aligned_edge=LEFT)
        f_note = txt("1 kernel", 18, GRAY).next_to(f_name, DOWN, buff=0.12, aligned_edge=LEFT)
        fx = tensor(-1.25, "x", BLUE)
        f_how = txt("one pass: acc = lse(acc, x) for every element", 17, GRAY) \
            .next_to(fx[0], DOWN, buff=0.15, aligned_edge=LEFT)
        f_panel = RoundedRectangle(width=3.2, height=1.2, corner_radius=0.12, stroke_color=BLUE, stroke_width=2,
                                   fill_color="#262626", fill_opacity=1).move_to([5.25, -1.25, 0])

        def panel_text(panel, row, s, size=19, color=LABEL):
            return txt(s, size, color).move_to(panel.get_corner(UP + LEFT) + RIGHT * 0.2 + DOWN * (0.32 + row * 0.42),
                                               aligned_edge=LEFT)

        # The panel lines currently on screen, so each change replaces exactly one object.
        cur = {"e_step": panel_text(e_panel, 0, "ready", 19, GRAY),
               "e_count": panel_text(e_panel, 1, "tensor moved: 0×", 21),
               "e_kern": panel_text(e_panel, 2, " ", 17, GRAY),
               "f_step": panel_text(f_panel, 0, "ready", 19, GRAY),
               "f_count": panel_text(f_panel, 1, "tensor moved: 0×", 21)}
        where = {"e_step": (e_panel, 0, 18), "e_count": (e_panel, 1, 21), "e_kern": (e_panel, 2, 17),
                 "f_step": (f_panel, 0, 18), "f_count": (f_panel, 1, 21)}

        def say(key: str, s: str, color: str = LABEL) -> FadeTransform:
            panel, row, size = where[key]
            new = panel_text(panel, row, s or " ", size, color)
            anim = FadeTransform(cur[key], new)
            cur[key] = new
            return anim

        self.play(Write(title), run_time=0.9)
        self.play(FadeIn(sub), FadeIn(VGroup(e_name, e_note, ex, e_sub[1], e_exp[1], e_panel, f_name, f_note, fx,
                                             f_how, f_panel, *cur.values())), run_time=0.9)
        self.wait(0.6)

        def sweep(bar: VGroup, color: str) -> Rectangle:
            return Rectangle(width=BAR_W, height=BAR_H, stroke_width=0, fill_color=color, fill_opacity=0.85) \
                .move_to(bar[0])

        def write_bar(bar: VGroup, color: str) -> Rectangle:
            return Rectangle(width=BAR_W, height=BAR_H, stroke_color=color, stroke_width=1.5, fill_color=color,
                             fill_opacity=0.28).move_to(bar[0])

        def grow(full: Rectangle) -> Transform:
            """Fill `full` from its left edge at constant speed, like a kernel streaming through memory."""
            start = full.copy().stretch_to_fit_width(0.01).align_to(full, LEFT)
            self.add(start)
            return Transform(start, full, rate_func=linear)

        # (step label, bars read, bars written, transfers after this kernel)
        kernels = [("1  max: read x", [ex], [], 1),
                   ("2  x − m: read + write", [ex], [e_sub], 3),
                   ("3  exp: read + write", [e_sub], [e_exp], 5),
                   ("4  sum, log: read", [e_exp], [], 6)]
        for i, (label, reads, writes, count) in enumerate(kernels):
            labels = [say("e_step", label, YELLOW), say("e_kern", "writes a full-size copy" if writes else "", GRAY)]
            if i == 0:
                labels.append(say("f_step", "lse merge: read x", BLUE))
            self.play(*labels, run_time=0.25)
            r_ovl = [sweep(b, YELLOW) for b in reads]
            w_new = [write_bar(b, YELLOW) for b in writes]
            grows = [grow(o) for o in r_ovl + w_new]
            if i == 0:  # FuseLSE's single read runs alongside eager's first kernel
                f_grow = grow(sweep(fx, BLUE))
                grows.append(f_grow)
            self.play(*grows, run_time=UNIT * (len(reads) + len(writes)))
            outs = [FadeOut(g.mobject) for g in grows[:len(r_ovl)]] + [say("e_count", f"tensor moved: {count}×")]
            if i == 0:
                outs += [FadeOut(f_grow.mobject), say("f_count", "tensor moved: 1×"), say("f_step", "done", GREEN),
                         f_panel.animate.set_stroke(GREEN)]
            self.play(*outs, run_time=0.25)
        self.play(say("e_step", "done", GREEN), say("e_kern", ""), e_panel.animate.set_stroke(GREEN), run_time=0.3)
        self.wait(0.8)

        # The measured result.
        res = VGroup(
            txt(f"Measured on an H100: eager {ms['eager']:.3f} ms, FuseLSE {ms['fuselse']:.3f} ms: "
                f"{ms['eager'] / ms['fuselse']:.1f}× faster.", 23, "#ffffff", "BOLD"),
            txt(f"torch.compile fuses the chain but still reads x twice: {ms['torch_compile']:.3f} ms, "
                f"so FuseLSE is {ms['torch_compile'] / ms['fuselse']:.2f}× faster there too.", 19, LABEL),
        ).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.45)
        self.play(FadeIn(res, shift=UP * 0.15), run_time=0.8)
        self.wait(3)
