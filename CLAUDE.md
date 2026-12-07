# Agent rules for this repository

- Write everything in English: code, comments, docs, logs, and commit messages. This is the most important rule.
- This repository reproduces one paper (FuseLSE, arXiv 2610.33647, Table 6 at (512, 128256) float32) for the NeurIPS 2026 x ML Intern Repro Hackathon. Keep it self-contained and re-runnable with `./reproduce.sh`.
- Keep `third_party/fuselse` an exact upstream copy. Add behavior in this repo, never by editing vendored files.
- Committed evidence is the latest complete run per GPU: `results/nvidia_h100_80gb_hbm3.json` with `logs/h100/`, and `results/nvidia_h200.json` with `logs/h200/`. Never hand-edit them; re-run instead.
- Never commit tokens, e-mail addresses, home-folder paths, or Modal workspace names. Run `./reproduce.sh --check` before every commit.
- Do not commit while a Modal run is uploading or running.
- The verdict rule lives in `scripts/make_report.py`. Do not change it to fit a result.
