# Proje komutlari. `make help` tum hedefleri listeler.

UV ?= uv
RUN := $(UV) run loadforecast
MLRUNS := ./mlruns

.DEFAULT_GOAL := help
.PHONY: help setup data features backtest forecast evaluate report test lint format mlflow clean

help: ## Bu yardim metnini goster
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  [36m%-10s[0m %s
", $$1, $$2}'

setup: ## Sanal ortami kur ve tum bagimliliklari yukle (torch dahil)
	$(UV) sync --python 3.12 --all-groups --extra dl
	$(UV) run pre-commit install

data: ## EPIAS ve Open-Meteo verisini artimli olarak cek
	$(RUN) ingest

features: ## Sizintisiz feature setlerini (A ve B) uret
	$(RUN) build-features

backtest: ## Walk-forward backtest'i calistir ve metrikleri yaz
	$(RUN) backtest

forecast: ## Yarin icin P10/P50/P90 tahmini uret
	$(RUN) forecast

evaluate: ## Gerceklesen verisi gelmis gecmis tahminleri skorla
	$(RUN) evaluate-live

report: ## Grafikleri ve README tablolarini yeniden uret
	$(RUN) report

test: ## Tum testleri kapsama raporu ile calistir
	$(UV) run pytest --cov --cov-report=term-missing

lint: ## ruff check ve format dogrulamasi
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Kodu bicimlendir ve duzeltilebilir hatalari onar
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

mlflow: ## MLflow arayuzunu http://localhost:5000 adresinde ac
	$(UV) run mlflow ui --backend-store-uri $(MLRUNS) --port 5000

clean: ## Uretilen ara dosyalari sil (ham veri korunur)
	$(UV) run python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache', 'htmlcov', 'data/interim', 'data/processed')]; pathlib.Path('.coverage').unlink(missing_ok=True)"
