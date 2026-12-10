# Getting started on a Mac with VS Code

Follow the steps in order. Each step says what you should see, so you know it worked.

## 1. Install the tools (once)
1. **Python 3.12.** Download the macOS installer from https://www.python.org/downloads/ (Python 3.12.x),
   or run `brew install python@3.12` if you use Homebrew. Check in Terminal: `python3.12 --version`.
2. **VS Code** with the **Python** extension (Extensions panel → search "Python" by Microsoft → Install).
3. **Command-line tools** (gives you `make` and `git`): `xcode-select --install`.
4. **Docker Desktop** (only for the Docker steps): https://www.docker.com/products/docker-desktop/

## 2. Open the project
1. Unzip `FraudGuard_2.0.zip`, for example into `~/Projects/fraudguard`.
2. VS Code → **File → Open Folder…** → choose the `fraudguard` folder.
3. Open a terminal inside VS Code: **View → Terminal**.

## 3. Create the virtual environment and install
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # the prompt now starts with (.venv)
make setup                         # installs everything, takes a few minutes
```
Then press **Cmd+Shift+P → "Python: Select Interpreter" → choose `.venv`**.
Every new terminal needs `source .venv/bin/activate` again (VS Code usually does it for you).

## 4. Run the tests (no dataset needed)
```bash
make test
```
You should see `24 passed`. The tests use a small synthetic dataset, so they prove the leakage controls and
the API work before you touch the real data.

## 5. Add the real dataset
1. Sign in to Kaggle and open https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud → **Download**.
2. Unzip it and move `creditcard.csv` (about 150 MB) into `data/raw/` in this project.
   The file is ignored by git, so it will never be uploaded.

## 6. Train and evaluate
```bash
make train
```
This runs every phase (about 5–15 minutes on a laptop) and prints progress. When it finishes you get:
- `results/metrics.json`: every reported number
- `results/model_comparison.md`, `results/threshold_analysis.md`, `results/figures/`
- `artifacts/model_bundle.joblib`: the trained model, scaler and threshold
- `README.md` and `INTERVIEW_NOTES.md` updated with your real numbers

Read `results/model_comparison.md` and `results/threshold_analysis.md` carefully: these are your
interview answers.

## 7. Start the API
```bash
make serve
```
Open http://localhost:8000/docs. This is interactive documentation: open **POST /score/batch** →
**Try it out** → choose `data/demo/demo_batch.csv` → **Execute**. You get a risk-ranked list with explanations.

## 8. Start the dashboard (second terminal)
Click **+** in the terminal panel to open a new terminal, then:
```bash
source .venv/bin/activate
make dashboard
```
Open http://localhost:8501. Try the **Scoring view** (click *Score batch*) and the **Evaluation view**
(move the threshold slider and watch the cost change). Stop servers with **Ctrl+C**.

## 9. Run it in Docker
Start Docker Desktop, then:
```bash
make docker        # builds the image (first time: several minutes)
make docker-run    # open http://localhost:7860
```

## 10. Put it on GitHub
Create a new empty repository on GitHub called `fraudguard` (keep the old `fraud-detection-dashboard` repo,
you need it for `AUDIT.md`). Fill in `AUDIT.md` first. Then, ideally committing each phase after you have read
and understood it:
```bash
git init
git add src/constants.py src/data.py tests/conftest.py tests/test_data.py .gitignore pyproject.toml
git commit -m "Phase 1: data layer and leakage tests"
git add src/metrics.py src/models.py && git commit -m "Phase 2: model comparison on validation"
git add src/threshold.py && git commit -m "Phase 3: cost-sensitive threshold"
git add src/explain.py && git commit -m "Phase 4: SHAP explanations"
git add src/api tests/test_api.py Dockerfile docker-compose.yml start.sh .dockerignore Makefile requirements*.txt \
  && git commit -m "Phase 5: FastAPI service, tests and Docker"
git add dashboard .streamlit && git commit -m "Phase 6: dashboard with separate scoring and evaluation views"
git add src/drift.py && git commit -m "Phase 7: simulated drift and retraining trigger"
git add . && git commit -m "Phase 8: docs, results and model artifacts"
git branch -M main
git remote add origin https://github.com/Rizariyas-cloud/fraudguard.git
git push -u origin main
```

## 11. Deploy
Follow `deploy/DEPLOY.md` (Hugging Face Spaces, free).

## Troubleshooting
| Problem | Fix |
|---|---|
| `make: command not found` | Run `xcode-select --install`, then reopen VS Code |
| XGBoost error mentioning `libomp.dylib` | `brew install libomp` |
| `Dataset not found at data/raw/creditcard.csv` | Check the file name and folder (step 5) |
| Dashboard says "API not reachable" | Make sure `make serve` is running in the other terminal |
| `Address already in use` | Another server is running on that port; stop it with Ctrl+C or close that terminal |
| pip fails with "requires a different Python" | You are not on Python 3.12/3.13. Recreate `.venv` with `python3.12` |
