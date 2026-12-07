#!/usr/bin/env bash
# Render explainer/hero_scene.py with Manim in Docker and convert it to explainer/hero.gif.
#
# Manim needs cairo and pango headers, so it runs in a small image instead of
# the project environment. Usage, from the repository root:
#
#     explainer/render_hero.sh
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=fuselse-manim:0.22.1
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build -q -t "$IMAGE" - <<'EOF'
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential pkg-config libcairo2-dev libpango1.0-dev ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir manim==0.22.1
WORKDIR /work
EOF
fi
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" "$IMAGE" bash -c '
  set -e
  manim render -q h -r 960,540 --fps 15 --media_dir /tmp/media --disable_caching hero_scene.py Hero
  video=$(find /tmp/media -name Hero.mp4 | head -1)
  ffmpeg -loglevel error -y -i "$video" -vf "fps=15,split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none" hero.gif
'
ls -l hero.gif
