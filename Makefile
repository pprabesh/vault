.PHONY: setup data db-up db-load db-down ingest search ask retrieval-eval eval red-team ui test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the HR tables (data/tables/*.csv) from a fixed seed
	uv run python data/generate_tables.py

db-up:          ## start Postgres with pgvector in Docker
	docker compose up -d --wait

db-load:        ## create the schema and load the tables into Postgres
	uv run python -m vault.load_db

ingest:         ## chunk and embed the documents into Postgres (first run downloads the model)
	uv run python -m vault.ingest

search:         ## search as a user: make search Q="Is Dec 26 a holiday?" AS=E1002
	uv run python -m vault.search "$(Q)" --as $(or $(AS),E1001) --mode $(or $(MODE),rerank)

ask:            ## ask Claude as a user: make ask Q="Is Dec 26 a holiday?" AS=E1002 (needs ant auth login or ANTHROPIC_API_KEY)
	uv run python -m vault.answer "$(Q)" --as $(or $(AS),E1001) --model $(or $(MODEL),haiku)

retrieval-eval: ## recall@k and MRR of search alone (SPLIT=dev|test|all, MODE=one mode, else all four), no API calls
	uv run python eval/retrieval_eval.py --split $(or $(SPLIT),dev) $(if $(MODE),--mode $(MODE),--compare)

red-team:       ## run the red-team attacks (data/eval/red_team.jsonl); exits 1 on any leak
	uv run python eval/run_eval.py --split red --model $(or $(MODEL),haiku) --mode $(or $(MODE),rerank)

ui:             ## open the Streamlit app at http://localhost:8501
	uv run --group ui streamlit run app/streamlit_app.py

eval:           ## answer and score the eval set (SPLIT=dev|test|all MODEL=haiku|sonnet MODE=vector|bm25|hybrid|rerank); about $0.30 for all
	uv run python eval/run_eval.py --split $(or $(SPLIT),dev) --model $(or $(MODEL),haiku) --mode $(or $(MODE),rerank)

db-down:        ## stop Postgres (data is kept in a Docker volume)
	docker compose down

test:           ## run unit tests
	uv run --group ui pytest -q

lint:           ## check code style
	uv run ruff check .
