# Explainer design notes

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
