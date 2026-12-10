# FraudGuard 2.0 commands. Run from the project root with the virtual environment active.
.PHONY: setup train quick test serve dashboard report docker docker-run compose lint

setup:        ## install all dependencies
	pip install -r requirements-dev.txt

train:        ## full pipeline on data/raw/creditcard.csv (about 5-15 minutes on a laptop CPU)
	python -m src.train
	python -m src.report

quick:        ## fast smoke run (1 seed, fewer trees) - numbers NOT for the README
	python -m src.train --quick

test:         ## leakage, pipeline and API tests (synthetic data, no Kaggle file needed)
	python -m pytest -q

serve:        ## start the API on http://localhost:8000 (docs at /docs)
	uvicorn src.api.main:app --reload --port 8000

dashboard:    ## start the dashboard on http://localhost:8501 (run `make serve` in another terminal first)
	streamlit run dashboard/app.py

report:       ## fill README results table and interview numbers from results/metrics.json
	python -m src.report

docker:       ## build the image
	docker build -t fraudguard:2.0 .

docker-run:   ## run API + dashboard in one container: dashboard on http://localhost:7860
	docker run --rm -p 7860:7860 -p 8000:8000 fraudguard:2.0

compose:      ## run API and dashboard as two services: dashboard on http://localhost:8501
	docker compose up --build

lint:
	ruff check src tests dashboard
