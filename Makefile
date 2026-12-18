.PHONY: run test eval sweep lint

run:
	uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

test:
	uv run pytest -m "not gpu"

eval:
	uv run python -m eval.run

sweep:
	uv run python -m eval.sweep

lint:
	uv run ruff check .
