.PHONY: help install run test clean download-model webcam rtsp notebook format lint check list-models test-model test-all-models

help: ## Show this help message
	@echo "Dronzy - Drone Detection System"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-20s %s\n", $$1, $$2}'

install: ## Install dependencies
	uv sync

run: ## Run with default settings (webcam)
	uv run python main.py

webcam: ## Run with webcam
	uv run python main.py --source 0

rtsp: ## Run with RTSP stream (set RTSP_URL env var)
	uv run python main.py --source "$${RTSP_URL:-rtsp://localhost:8554/stream}"

download-model: ## Interactive model downloader
	uv run python scripts/download_test_model.py

download-all-models: ## Download all YOLO models
	uv run python scripts/download_test_model.py <<< "0"

list-models: ## List downloaded models
	@uv run python scripts/test_model.py --list

test-model: ## Test specific model (use MODEL=yolov8n.pt)
	uv run python scripts/test_model.py --model "$${MODEL:-yolov8n.pt}" --benchmark

test-webcam: ## Test model with webcam (use MODEL=yolov8n.pt)
	uv run python scripts/test_model.py --model "$${MODEL:-yolov8n.pt}" --webcam --duration 10

test-all-models: ## Benchmark all downloaded models
	uv run python scripts/test_model.py --all --benchmark

compare-models: ## Compare all models performance
	@echo "🚁 Comparing all drone detection models..."
	@uv run python scripts/test_model.py --all --benchmark

notebook: ## Start Jupyter notebook
	uv run jupyter lab notebooks/

test: ## Run quick test
	uv run python -c "from src.detector import DroneDetector; print('Import successful')"

format: ## Format code with black
	uv add --dev black
	uv run black src/ main.py scripts/

lint: ## Lint code with ruff
	uv add --dev ruff
	uv run ruff check src/ main.py scripts/

check: ## Run all checks (test, format, lint)
	@make test
	@make format
	@make lint

clean: ## Clean generated files
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf outputs/* 2>/dev/null || true
	rm -rf runs/* 2>/dev/null || true
	rm -rf .pytest_cache 2>/dev/null || true
	rm -rf .ruff_cache 2>/dev/null || true

demo: ## Run demo with reduced frames for testing
	uv run python main.py --skip-frames 5 --conf 0.3

benchmark: ## Run performance benchmark
	uv run python -c "import time; from src.detector import DroneDetector; from src.config import ModelConfig; \
		cfg = ModelConfig(); d = DroneDetector(cfg); d.load_model(); \
		import numpy as np; img = np.zeros((640,640,3), dtype=np.uint8); \
		start = time.time(); \
		for _ in range(10): d.detect(img); \
		print(f'FPS: {10/(time.time()-start):.2f}')"

dev: ## Run in development mode with live reload
	uv run python main.py --no-display --skip-frames 1