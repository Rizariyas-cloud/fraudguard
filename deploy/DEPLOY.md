# Deploy FraudGuard 2.0 (free, Docker, Hugging Face Spaces)

Hugging Face Spaces builds your `Dockerfile` and runs it for free on a public URL. The container runs both
the FastAPI service (port 8000, inside the container) and the Streamlit dashboard (port 7860, public).

## Before you start
1. `make test` passes.
2. `make train` has finished on the **real** dataset (not `--quick`), so `artifacts/` and `results/` exist.
3. Optional but recommended: `make docker && make docker-run` works on your Mac (open http://localhost:7860).

## Steps
1. Create a free account at https://huggingface.co (sign up, verify your email).
2. Create an access token: profile picture → **Settings** → **Access Tokens** → **Create new token** →
   type **Write** → copy it.
3. In the VS Code terminal, with the virtual environment active:
   ```bash
   pip install huggingface_hub
   hf auth login                     # paste the token; answer "n" to the git credential question
   python deploy/deploy_to_hf.py --user YOUR_HF_USERNAME --github https://github.com/Rizariyas-cloud/YOUR_REPO
   ```
4. Open https://huggingface.co/spaces/YOUR_HF_USERNAME/fraudguard and click the **Logs** tab. The first
   build takes about 5–10 minutes. When it shows "Running", the app is live at
   `https://YOUR_HF_USERNAME-fraudguard.hf.space` (lowercase).
5. Test it: open the Scoring view, click **Score batch**, then check the Evaluation view.

To update the Space later, run `make train` (if the model changed) and the same deploy command again.

## If the build fails
- **Logs say a file is missing:** check `artifacts/model_bundle.joblib`, `results/metrics.json` and
  `data/demo/demo_batch.csv` exist locally, then deploy again.
- **"API not reachable" in the sidebar for the first minute:** the API is still loading; refresh.
- **The Space sleeps:** free Spaces pause after about 48 hours without visitors and wake on the next visit
  (the first load then takes a minute). Mention this if you share the link before an interview.

## Then update your CV
Replace the FraudGuard GitHub-only link with the live demo link, and add the API, Docker and testing work
only once it runs.
