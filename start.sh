#!/bin/sh
# Runs the API and the dashboard in one container (used for Hugging Face Spaces).
set -e
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
exec streamlit run dashboard/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0
