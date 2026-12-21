.PHONY: setup data db-up db-load db-down test lint

setup:          ## install Python dependencies into .venv
	uv sync

data:           ## regenerate the HR tables (data/tables/*.csv) from a fixed seed
	uv run python data/generate_tables.py

db-up:          ## start Postgres with pgvector in Docker
	docker compose up -d --wait

db-load:        ## create the schema and load the tables into Postgres
	uv run python -m vault.load_db

db-down:        ## stop Postgres (data is kept in a Docker volume)
	docker compose down

test:           ## run unit tests
	uv run pytest -q

lint:           ## check code style
	uv run ruff check .
