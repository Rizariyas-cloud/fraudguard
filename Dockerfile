# FraudGuard 2.0: API + dashboard image. Build AFTER `make train` so artifacts/ and results/ exist.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is needed by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# non-root user (uid 1000 is also what Hugging Face Spaces expects)
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser dashboard/ dashboard/
COPY --chown=appuser:appuser .streamlit/ .streamlit/
COPY --chown=appuser:appuser artifacts/ artifacts/
COPY --chown=appuser:appuser results/ results/
COPY --chown=appuser:appuser data/demo/ data/demo/
COPY --chown=appuser:appuser start.sh .

USER appuser
ENV MPLCONFIGDIR=/tmp/matplotlib API_URL=http://localhost:8000
EXPOSE 8000 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

CMD ["./start.sh"]
