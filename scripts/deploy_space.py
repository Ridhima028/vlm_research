"""Upload demo/ to the Hugging Face Space (creates the Space on first use).

  python scripts/deploy_space.py [--space owner/name]

Token: the HF_TOKEN environment variable (CI), otherwise the token saved by `hf auth login`.
The token is never printed. Run scripts/build_demo.py and the tests first; CI does this for you.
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
    print(f"Logged in as {user}; deploying demo/ to Space {args.space}")

    api.create_repo(args.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    commit = api.upload_folder(
        folder_path=str(cfg.DEMO_DIR),
        repo_id=args.space,
        repo_type="space",
        ignore_patterns=["__pycache__/*", "**/__pycache__/*", "*.pyc", ".gradio/*"],
        # Mirror these folders: files no longer produced by build_demo.py are removed from the Space.
        delete_patterns=["assets/*", "data/*", "figures/*", "content/*"],
        commit_message=f"Deploy demo from {os.environ.get('GITHUB_SHA', 'local build')[:12]}",
    )
    print(f"Uploaded: {commit.commit_url}")
    print(f"Space: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
