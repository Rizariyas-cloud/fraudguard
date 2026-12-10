"""Deploy FraudGuard 2.0 to a free Hugging Face Space (Docker).

Run AFTER `make train` (the Space needs artifacts/ and results/):

    pip install huggingface_hub
    hf auth login                          # paste a token with WRITE access
    python deploy/deploy_to_hf.py --user YOUR_HF_USERNAME

It copies only what the container needs into a temporary folder, adds the Space README header,
creates the Space if it does not exist, and uploads everything (binary files are handled automatically).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["src", "dashboard", ".streamlit", "artifacts", "results", "data/demo",
           "start.sh", "Dockerfile", "requirements.txt"]

SPACE_README = """---
title: FraudGuard 2.0
emoji: 🛡️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Explainable, cost-aware card fraud risk scoring
---

# FraudGuard 2.0

Batch fraud risk scoring with SHAP explanations and a cost-based alert threshold.
FastAPI service + Streamlit dashboard in one Docker container.

Source code: {github}

Data: Kaggle Credit Card Fraud Detection (ULB Machine Learning Group), 2013 European cardholders.
V1-V28 are anonymised PCA components. This is a portfolio project, not a payment system.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="your Hugging Face username")
    parser.add_argument("--space", default="fraudguard", help="Space name (default: fraudguard)")
    parser.add_argument("--github", default="https://github.com/Rizariyas-cloud",
                        help="link to the source repository shown on the Space page")
    args = parser.parse_args()

    if not (ROOT / "artifacts" / "model_bundle.joblib").exists():
        sys.exit("No trained model found. Run `make train` first.")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    if metrics.get("quick_run"):
        sys.exit("results/ come from a --quick run. Run the full `make train` before deploying.")

    from huggingface_hub import HfApi

    api = HfApi()
    repo_id = f"{args.user}/{args.space}"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for item in INCLUDE:
            src = ROOT / item
            dst = stage / item
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        (stage / "README.md").write_text(SPACE_README.format(github=args.github))
        api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="space",
                          commit_message="Deploy FraudGuard 2.0")
    print(f"Uploaded. The Space builds in a few minutes: https://huggingface.co/spaces/{repo_id}")
    print(f"Direct app link once built:  https://{args.user.lower()}-{args.space}.hf.space")


if __name__ == "__main__":
    main()
