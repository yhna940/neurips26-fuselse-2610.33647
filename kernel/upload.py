#!/usr/bin/env python3
"""Upload the FuseLSE kernel build to its Hugging Face model repository.

The Kernel Hub needs publisher access this account does not have yet, so the
build goes to a plain model repository instead, and users load it with
kernels.get_local_kernel (see README.md). The repository is created private;
making it public is a separate, manual step.

    uv run --with huggingface_hub python kernel/upload.py

It uploads kernel/build/ (from the build in README.md) and CARD.md as the
repository's README.md, and removes build variants no longer present locally.
"""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
REPO_ID = "yhna/fuselse-kernel"


def main() -> int:
    build = HERE / "build"
    variants = sorted(p.name for p in build.glob("*") if (p / "metadata.json").is_file())
    if not variants:
        print(f"no build variants in {build}; build first (README.md)", file=sys.stderr)
        return 1
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=REPO_ID, folder_path=build, path_in_repo="build", delete_patterns=["*"],
                      ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
                      commit_message=f"Upload build: {', '.join(variants)}")
    api.upload_file(repo_id=REPO_ID, path_or_fileobj=HERE / "CARD.md", path_in_repo="README.md",
                    commit_message="Update model card")
    print(f"uploaded {', '.join(variants)} to https://huggingface.co/{REPO_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
