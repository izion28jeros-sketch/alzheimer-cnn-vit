"""
Download the trained CNN-ViT model (about 300 MB) from the project's GitHub release.

The model file is too large to store in the Git repository itself, so it is
attached to a GitHub release instead.

Usage:
  python scripts/download_model.py
  python scripts/download_model.py --repo OWNER/REPO --tag model-v1
"""

import argparse
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from config import MODEL_FILES, MODEL_RELEASE_REPO, MODEL_RELEASE_TAG, MODELS_DIR  # noqa: E402

def detect_repo():
    """OWNER/REPO from the git remote this copy was cloned from, if any."""
    import re
    import subprocess
    try:
        url = subprocess.run(["git", "config", "--get", "remote.origin.url"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?$", url)
    return f"{m.group(1)}/{m.group(2)}" if m else None


DEFAULT_REPO = MODEL_RELEASE_REPO or detect_repo() or "CaesarPrime/alzheimer-cnn-vit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub OWNER/REPO holding the release")
    ap.add_argument("--tag", default=MODEL_RELEASE_TAG)
    ap.add_argument("--model", default="cnn_vit", choices=list(MODEL_FILES))
    args = ap.parse_args()

    name = MODEL_FILES[args.model]
    url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{name}"
    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, name)
    print(f"Downloading {url}\n  -> {dest}")

    def progress(blocks, block_size, total):
        if total > 0:
            done = min(blocks * block_size, total)
            sys.stdout.write(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest + ".part", progress)
    os.replace(dest + ".part", dest)
    print("\nDone.")


if __name__ == "__main__":
    main()
