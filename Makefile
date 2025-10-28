# =============================================================================
# Airline Operations Research Platform - Makefile
# =============================================================================
# Professional shortcuts for common tasks
# =============================================================================

.PHONY: help build up down logs test clean install setup dev

# Default target
.DEFAULT_GOAL := help

##@ General

help: ## Display this help message
	@echo "Airline Optimization Platform - Available Commands"
	@echo ""
	@awk 'BEGIN {FS = ":.*##"; printf "Usage:\n  make <target>\n\nTargets:\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  %-20s %s\n", $$1, $$2 } /^##@/ { printf "\n%s\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Docker Operations

build: ## Build Docker image
	@echo "Building Docker image..."
	docker-compose build

up: ## Start the application
	@echo "Starting application..."
	docker-compose up

up-d: ## Start the application in background
	@echo "Starting application in detached mode..."
	docker-compose up -d
	@echo "Application running at http://localhost:8501"

down: ## Stop the application
	@echo "Stopping application..."
	docker-compose down

restart: down up-d ## Restart the application

logs: ## View application logs
	docker-compose logs -f app

logs-all: ## View all logs
	docker-compose logs -f

ps: ## Show running containers
	docker-compose ps

##@ Development

dev: ## Start development mode with Jupyter
	@echo "Starting development mode..."
	docker-compose --profile dev up dev
	@echo "Jupyter available at http://localhost:8888"

shell: ## Open shell in running container
	docker-compose exec app /bin/bash

shell-root: ## Open root shell in running container
	docker-compose exec -u root app /bin/bash

##@ Testing

test: ## Run tests in Docker
	@echo "Running tests..."
	docker-compose exec app pytest tests/ -v

test-cov: ## Run tests with coverage
	@echo "Running tests with coverage..."
	docker-compose exec app pytest tests/ -v --cov --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

test-fast: ## Run tests without coverage
	docker-compose exec app pytest tests/ -v --no-cov

lint: ## Run code linting
	@echo "Running linters..."
	docker-compose exec app black src/ tests/ --check
	docker-compose exec app flake8 src/ tests/

format: ## Format code
	@echo "Formatting code..."
	docker-compose exec app black src/ tests/
	@echo "Code formatted"

##@ Installation & Setup

setup: ## Initial setup (copy env file)
	@echo "Setting up environment..."
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "Created .env file"; \
		echo "Please edit .env with your credentials"; \
	else \
		echo ".env already exists"; \
	fi

install: ## Install dependencies locally (non-Docker)
	@echo "Installing dependencies..."
	pip install -r requirements.txt
	@echo "Dependencies installed"

install-dev: ## Install development dependencies
	@echo "Installing development dependencies..."
	pip install -r requirements-dev.txt
	@echo "Development dependencies installed"

##@ Data Management

data-dirs: ## Create data directories
	@echo "Creating data directories..."
	mkdir -p data/raw data/processed data/cache data/solutions
	@echo "Data directories created"

clean-cache: ## Clean cache files
	@echo "Cleaning cache..."
	rm -rf data/cache/*
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	@echo "Cache cleaned"

clean-data: ## Clean all data (WARNING: destructive)
	@echo "This will delete all data. Are you sure? [y/N]"
	@read -r response; \
	if [ "$$response" = "y" ] || [ "$$response" = "Y" ]; then \
		rm -rf data/raw/* data/processed/* data/cache/* data/solutions/*; \
		echo "Data cleaned"; \
	else \
		echo "Cancelled."; \
	fi

##@ Cleanup

clean: ## Clean build artifacts and cache
	@echo "Cleaning build artifacts..."
	rm -rf build/ dist/ *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleaned"

clean-docker: down ## Clean Docker containers and images
	@echo "Cleaning Docker resources..."
	docker-compose down -v
	docker system prune -f
	@echo "Docker cleaned"

clean-all: clean clean-docker clean-cache ## Clean everything
	@echo "Everything cleaned"

##@ Deployment

deploy-build: ## Build for deployment
	@echo "Building production image..."
	docker build -t airline-optimizer:latest .
	@echo "Production image built"

##@ Information

version: ## Show version information
	@echo "Airline Optimization Platform"
	@python --version 2>&1
	@docker --version 2>&1
	@docker-compose --version 2>&1

env-check: ## Check environment setup
	@echo "Checking environment..."
	@if [ -f .env ]; then \
		echo ".env file exists"; \
	else \
		echo ".env file missing"; \
	fi
	@if command -v docker > /dev/null; then \
		echo "Docker installed"; \
	else \
		echo "Docker not found"; \
	fi
	@if command -v docker-compose > /dev/null; then \
		echo "Docker Compose installed"; \
	else \
		echo "Docker Compose not found"; \
	fi

##@ Quick Actions

quick-start: setup build up-d ## Complete quick start (setup + build + run)
	@echo "Application is running at http://localhost:8501"

demo: ## Run in demo mode (no AWS required)
	@echo "Starting in demo mode..."
	@echo "DEMO_MODE=true" >> .env
	docker-compose up --build
