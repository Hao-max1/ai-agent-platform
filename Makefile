.PHONY: help install dev-install setup test lint format clean build run

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install production dependencies
	pip install -e .

dev-install:  ## Install all development dependencies
	pip install -e ".[dev]"

gpu-install:  ## Install with GPU support
	pip install -e ".[dev,gpu]"

setup:  ## Full setup (install + pre-commit)
	dev-install
	pre-commit install
	cp .env.example .env

# ===== Development =====

run:  ## Run development server
	uvicorn src.gateway.main:app --reload --host 0.0.0.0 --port 8000

run-prod:  ## Run production server
	uvicorn src.gateway.main:app --host 0.0.0.0 --port 8000 --workers 4

worker:  ## Run Celery worker
	celery -A src.common.celery_app worker --loglevel=info --concurrency=4

beat:  ## Run Celery beat scheduler
	celery -A src.common.celery_app beat --loglevel=info

# ===== Docker =====

docker-up:  ## Start all services via docker-compose
	docker-compose up -d

docker-up-gpu:  ## Start with GPU services
	docker-compose --profile gpu up -d

docker-down:  ## Stop all services
	docker-compose down

docker-build:  ## Build Docker images
	docker-compose build

docker-logs:  ## Tail Docker logs
	docker-compose logs -f

# ===== Testing =====

test:  ## Run all tests
	pytest tests/ -v

test-unit:  ## Run unit tests only
	pytest tests/unit/ -v

test-integration:  ## Run integration tests only
	pytest tests/integration/ -v

test-cov:  ## Run tests with coverage report
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

test-performance:  ## Run performance tests
	locust -f tests/performance/locustfile.py --headless -u 100 -r 10 -t 60s

# ===== Code Quality =====

lint:  ## Run linters
	ruff check src/
	mypy src/

format:  ## Format code
	ruff format src/
	ruff check --fix src/

lint-ci:  ## Lint for CI (strict)
	ruff check src/ --output-format=github
	mypy src/ --no-error-summary

# ===== Database =====

migrate:  ## Run database migrations
	alembic upgrade head

migrate-down:  ## Rollback last migration
	alembic downgrade -1

migrate-new:  ## Create new migration (usage: make migrate-new msg="description")
	alembic revision --autogenerate -m "$(msg)"

seed:  ## Seed database with test data
	python scripts/seed.py

# ===== Knowledge Base =====

kb-index:  ## Index documents to knowledge base
	python -m src.knowledge.ingestion.pipeline

kb-eval:  ## Run knowledge base evaluation
	python scripts/evaluate.py

# ===== Deployment =====

deploy-dev:  ## Deploy to dev environment
	kubectl apply -k deploy/kubernetes/overlays/dev/

deploy-test:  ## Deploy to test environment
	kubectl apply -k deploy/kubernetes/overlays/test/

deploy-staging:  ## Deploy to staging environment
	kubectl apply -k deploy/kubernetes/overlays/staging/

# ===== Cleanup =====

clean:  ## Clean build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf dist/ build/ htmlcov/ .coverage

clean-all: clean  ## Clean everything including Docker volumes
	docker-compose down -v
	rm -rf .venv/
