.DEFAULT_GOAL := help
.PHONY: help install up down db migrate dev test lint fmt demo eval eval-live logs

help: ## List available targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with locked dependencies
	uv sync --locked

up: ## Build and start DocVault, DocVault-RAG, the agent and Jaeger in Docker
	docker compose up --build -d --wait agent

down: ## Stop containers (add -v manually to also drop the volumes)
	docker compose down

logs: ## Tail agent logs
	docker compose logs -f agent

db: ## Start only the agent's Postgres (port 5434) for local development
	docker compose up -d --wait agent-db

migrate: ## Apply SQL migrations
	uv run docvault-agent migrate

dev: ## Run the API locally with auto-reload on :8100
	uv run uvicorn docvault_agent.api.app:app_factory --factory --reload --port 8100

test: ## Run the test suite (needs Postgres; see README)
	uv run pytest

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

demo: ## End-to-end walkthrough against the Docker stack (curl + jq)
	./scripts/demo.sh

eval: ## Trajectory evals, offline (scripted model): pins runtime behaviour
	uv run docvault-agent eval

eval-live: ## Trajectory evals against the configured LLM, 3 runs per scenario
	uv run docvault-agent eval --live --repeats 3
