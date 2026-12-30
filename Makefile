# Serve GLM-5.2 like a company would — one-word targets for the whole loop.
# Every target reads its configuration from the environment (see .env.example);
# no secret is baked into a rule. Load your env first:  set -a; . ./.env; set +a

SHELL := /bin/bash
PY ?= python3
TARGET_BASE_URL ?= http://localhost:8080/v1
# Sweep shape for `make loadtest`. A laptop run against the mock engine can use a
# shorter sweep, e.g.  make loadtest LEVELS=1,2,4,8,16,32,64 REQUESTS=64
LEVELS ?= 1,2,4,8,16,32,64,128
REQUESTS ?= 200
# The harness spike: the baseline rate ("auto" reads the sweep's sustainable rate
# from loadtest/report/summary.json) and the length of each of its three phases.
BASE_RATE ?= auto
PHASE_SECONDS ?= 30

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'

# --- Install ------------------------------------------------------------------
.PHONY: install
install: ## Install the gateway + harness deps (laptop). Engine deps are GPU-only.
	$(PY) -m pip install -r requirements.txt

# --- Serve --------------------------------------------------------------------
.PHONY: serve
serve: ## Launch the vLLM engine with tensor parallelism (needs GPUs). Reads MODEL_ID, DTYPE, TENSOR_PARALLEL_SIZE.
	bash engine/serve_vllm.sh

.PHONY: mock-engine
mock-engine: ## Run an OpenAI-compatible streaming stub with a fixed capacity (MOCK_MAX_NUM_SEQS slots) on a laptop. Not a benchmark.
	$(PY) -m harness.mock_engine --port 8000

# --- Gateway ------------------------------------------------------------------
.PHONY: gateway
gateway: ## Run the FastAPI gateway (auth, rate limit, SSE, retries, fallback, shedding) on :8080.
	uvicorn gateway.app:app --host 0.0.0.0 --port 8080 --workers 1

# --- Load test ----------------------------------------------------------------
.PHONY: loadtest
loadtest: ## Sweep offered load and find the concurrency ceiling (pure-Python harness). Writes loadtest/report/.
	$(PY) -m harness.run_harness --base-url $(TARGET_BASE_URL) --profile sweep --levels $(LEVELS) --requests-per-level $(REQUESTS) --slo loadtest/slo.yaml --out loadtest/report

.PHONY: sweep
sweep: ## GuideLLM sweep variant (needs guidellm installed). Same output dir.
	bash loadtest/guidellm_sweep.sh

.PHONY: spike
spike: ## GuideLLM 3x spike variant (needs guidellm installed; one key, set SUSTAINABLE_RPS).
	bash loadtest/guidellm_spike.sh

.PHONY: spike-harness
spike-harness: ## The 3x spike, pure-Python and open loop: base rate, 3x, recovery. Writes spike.json + spike_timeline.png.
	$(PY) -m harness.run_harness --base-url $(TARGET_BASE_URL) --profile spike --base-rate $(BASE_RATE) --phase-seconds $(PHASE_SECONDS) --slo loadtest/slo.yaml --out loadtest/report
	$(PY) -m analysis.spike_timeline --report loadtest/report/spike.json --out loadtest/report/spike_timeline.png

# --- Analysis -----------------------------------------------------------------
.PHONY: curve
curve: ## Render the goodput-vs-throughput figure with the ceiling marked, from the last run.
	$(PY) -m analysis.goodput_curve --report loadtest/report/summary.json --out loadtest/report/goodput_curve.png

.PHONY: ceiling
ceiling: ## Print the concurrency ceiling (where goodput crosses the SLO target) from the last run.
	$(PY) -m analysis.ceiling --report loadtest/report/summary.json --slo loadtest/slo.yaml

.PHONY: cost
cost: ## Self-hosted cost per 1M good output tokens vs the hosted API price. Needs a real run + NODE_USD_PER_HOUR.
	$(PY) -m analysis.cost_per_goodput --report loadtest/report/summary.json

# --- Observability ------------------------------------------------------------
.PHONY: dashboards
dashboards: ## Print where the Grafana dashboards and alert rules live (make up loads them for you).
	@echo "make up provisions these; import them by hand into another Grafana / Prometheus:"
	@echo "  observability/dashboards/goodput.json"
	@echo "  observability/dashboards/engine.json"
	@echo "  observability/alerts.yaml"

# --- Local stack --------------------------------------------------------------
.PHONY: up
up: ## Bring up the local stack (gateway + mock engine + Prometheus + Grafana) with docker compose. Grafana: http://localhost:3000
	docker compose up --build

.PHONY: down
down: ## Tear the local stack down.
	docker compose down -v

# --- Tests --------------------------------------------------------------------
.PHONY: test
test: ## Run the unit tests (gateway auth/429/SSE/fallback, admission control, SLO + goodput math).
	$(PY) -m pytest -q
