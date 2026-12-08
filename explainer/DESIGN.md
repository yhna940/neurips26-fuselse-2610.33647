# Explainer design notes

## Revision, 2026-12-07: dark theme and Manim figures

At the author's request the page moved to a 3Blue1Brown-style dark look, and the explanatory figures became Manim videos:

- Surface `#1c1c1c`, panels `#262626`, ink `#ececec`, graphite `#a3a3a3`, rules `#404040`.
- Methods: eager `#d97706`, compile `#ec4899`, xla `#16a34a`, fuselse `#3b82f6`. `validate_palette.py --mode dark --surface #1c1c1c --pairs all` passes; the xla/eager pair is a CVD WARN (ΔE 6.2), legal because every series is labelled.
- The race, the fold, and a new IntLSE figure are Manim scenes (`figures.py`), rendered to `media/` and shown as muted looping videos with controls. They play only while on screen, and never on their own under reduced motion. The data charts stay interactive SVG, recoloured.
- The race and fold notes below still describe what the videos show; the token values above them are superseded.

## Brief

- **Subject**: logsumexp over a vocabulary-sized row, and the GPU memory wall.
- **Audience**: ML engineers and hackathon judges.
- **Primary job**: show in ten seconds that the methods differ in how many times they move the tensor through memory, not in how fast they compute. Then show that the paper's H100 numbers reproduce.

## Plan (first pass)

- **Color**: shares the FlashBoB page's neutrals so the two read as siblings.
  - plate `#EEF1F4`, ink `#17202B`, graphite `#586473`.
  - Methods: compile `#C07A12`, eager `#9C3D7A`, xla `#3F8F5A`, fuselse `#2F5BD3`.
  - `validate_palette.js` passes every check except one: the compile/xla pair is a CVD WARN at ΔE 6.1. That is legal with secondary encoding, and every bar, lane, and point carries a text label.
- **Type**: same as FlashBoB. Schibsted Grotesk for headings, the UI, and numbers; Newsreader for prose; monospace only in code.
- **Layout**: same reading column and wide figures as FlashBoB.

```
FuseLSE, reproduced                               Paper  Code  Kernel
Log-sum-exp in a single read of memory.
lede

GPU time 0.000 ms  [Replay]
Eager PyTorch   [=====tensor=====]  sweep 2 of 4: subtract the max, read and write
torch.compile   [=====tensor=====]
FuseLSE         [=====tensor=====]

Why logsumexp is worth a kernel   (nine kernels, six transfers)
How one read is enough            (pairwise merge formula + tree animation with real values)
What the reproduction found       (bars with paper rings)
Why the speedup is about bytes    (bytes vs time, bandwidth line)
Verdict, Use it, Limits and credits
```

- **Principles**:
  - The race runs on one shared clock, scaled from measured time, so each lane ends exactly when the method does on the H100.
  - The read heads move at about the same speed in every lane. That is the point: the methods differ in trips, not speed.

## Review against the brief (second pass)

- The first idea for the hero was a speedup bar chart. That is the default, and it shows the result without the reason. **Changed** to the race, which shows both.
- An "arithmetic vs memory" roofline plot was considered. It is jargon for this audience. **Replaced** with a plain bytes-vs-time chart and one reference line.
- The fold animation uses real values and prints each merge. Its final value is checked against a direct log Σ exp, so the formula is shown working rather than asserted.

## Revision, 2026-12-08: interaction, math, and layout

- The Manim clips lost the browser's controls, which covered the captions burned into the bottom of each video; a click on the video, or the button under it, plays or pauses.
- Formulas are typeset with a local copy of KaTeX (`vendor/katex/`), so the page still loads nothing but fonts from the network.
- A verdict strip under the hero gives the verdict and its key numbers before the explanation starts.
- On wide screens a figure keeps the 52rem chart width and puts its caption in the column beside it, instead of leaving the right third of the page empty.
- The hero is now the authors' N sweep on our H100: drag N and the two bars show torch.logsumexp and FuseLSE at that size, with the speedup curve (and the paper's V100 rings) under them. It shows both regimes, launch-bound below N = 32,000 and memory-bound above, where the race video (now under "Why logsumexp is worth a kernel") shows only the one shape.
- New figures: a merge widget (edit eight values, shuffle them, or try values where exp overflows float32; the tree is computed in float32 like the kernel and checked against a float64 log-sum-exp), the error of one IntLSE merge computed bit for bit from the authors' integer steps and `LUT64`, the reduced-bit sweep, and the three applications as a dot plot.
