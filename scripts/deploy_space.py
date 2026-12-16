"""Upload the static site (site/) to the Hugging Face Space (creates a free Static Space on first use).

  python scripts/build_demo.py && python -m pytest tests/ && python scripts/build_static_site.py
  python scripts/deploy_space.py [--space owner/name]

Token: the HF_TOKEN environment variable (CI), otherwise the token saved by `hf auth login`.
The token is never printed. CI runs all of the steps above for you.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo_config", REPO / "demo" / "config.py")
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=os.environ.get("HF_SPACE_ID") or cfg.HF_SPACE_ID,
                    help="owner/name of the Space (default: demo/config.py HF_SPACE_ID)")
    args = ap.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    try:
        user = api.whoami()["name"]
    except Exception:
        sys.exit("Not logged in to Hugging Face: set HF_TOKEN or run `hf auth login`.")
    site = REPO / "site"
    for f in ("index.html", "README.md", "data/site.json"):
        if not (site / f).exists():
            sys.exit(f"Missing {site / f}: run scripts/build_static_site.py first.")
    print(f"Logged in as {user}; deploying site/ to Space {args.space}")

    api.create_repo(args.space, repo_type="space", space_sdk="static", exist_ok=True)
    commit = api.upload_folder(
        folder_path=str(site),
        repo_id=args.space,
        repo_type="space",
        # Mirror the site: files no longer produced by build_static_site.py are removed from the Space.
        delete_patterns=["assets/*", "data/*", "figures/*", "vendor/*", "*.html", "*.js", "*.css"],
        commit_message=f"Deploy demo from {os.environ.get('GITHUB_SHA', 'local build')[:12]}",
    )
    print(f"Uploaded: {commit.commit_url}")
    print(f"Space: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
