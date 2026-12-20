# VoltSense AI — Makefile
# Windows (PowerShell) compatible via GNU Make or nmake
# If using PowerShell directly, see docs/windows_commands.md

PYTHON      := python
PIP         := pip
PYTEST      := pytest
RUFF        := ruff
BLACK       := black
ALEMBIC     := alembic
DVC         := dvc

.PHONY: help setup setup-dev install lint format test test-cov \
        db-up db-down migrate seed ingest eda clean

help:
	@echo "VoltSense AI — available targets:"
	@echo "  setup       Install production + ML dependencies"
	@echo "  setup-dev   Install all dependencies including dev tools"
	@echo "  lint        Run ruff linter"
	@echo "  format      Run black formatter"
	@echo "  test        Run pytest suite"
	@echo "  test-cov    Run pytest with coverage report"
	@echo "  db-up       Start PostgreSQL via Docker Compose"
	@echo "  db-down     Stop PostgreSQL"
	@echo "  migrate     Run Alembic migrations"
	@echo "  seed        Seed database with NASA cell records"
	@echo "  ingest      Run data ingestion pipeline"
	@echo "  eda         Generate EDA plots"
	@echo "  clean       Remove __pycache__ and .pytest_cache"

setup:
	$(PIP) install -r requirements.txt

setup-dev:
	$(PIP) install -r requirements-dev.txt

install:
	$(PIP) install -e ".[ml,dev]"

lint:
	$(RUFF) check ml/ backend/ scripts/

format:
	$(BLACK) ml/ backend/ scripts/

test:
	$(PYTEST) ml/tests/ backend/tests/ -v --tb=short

test-cov:
	$(PYTEST) ml/tests/ backend/tests/ --cov=ml --cov=backend \
	    --cov-report=term-missing --cov-report=html

db-up:
	docker compose -f infra/docker-compose.yml up -d postgres

db-down:
	docker compose -f infra/docker-compose.yml down

migrate:
	cd backend && $(ALEMBIC) upgrade head

seed:
	$(PYTHON) scripts/seed_db.py

ingest:
	$(PYTHON) -m ml.src.data.cli ingest

eda:
	$(PYTHON) ml/notebooks/01_eda_battery_degradation.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
