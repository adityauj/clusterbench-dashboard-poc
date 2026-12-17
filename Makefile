VENV ?= $(HOME)/.venv
PY   := $(VENV)/bin/python
PORT ?= 8501

# Python has no compile step; `check` is the closest equivalent — it byte-compiles
# every source file so syntax errors surface without starting the app.
SOURCES := app.py auth.py config.py db.py charts.py export.py filters.py gate.py gpu.py health.py jobs.py metrics.py \
           pairs.py panels.py preflight.py source.py stats.py \
           views/histograms.py views/cluster.py views/node.py views/correlation.py \
           views/timeline.py views/powercap.py views/interconnect.py views/heatmap.py \
           views/health.py views/gpu.py views/users.py \
           scripts/make_fixture_db.py docker/healthcheck.py

SMOKE_PORT ?= 8599

.DEFAULT_GOAL := all
.PHONY: all test test-nodb serve smoke image check install clean help

all: check test ## Byte-compile the sources, then run the tests

test: ## Run the test suite
	$(PY) -m pytest -v

# The suites that need no results.db: what CI runs, since the real database is
# never committed. test_login_app.py goes first so that app.py, not a page
# script, is the first to import filters -- see README "Known gaps" on
# views/health.py shadowing health.py. The three deselected test_db.py tests
# read the real results.db; the rest of that file builds its own fixture.
NODB_TESTS := tests/test_login_app.py tests/test_datasource_app.py tests/test_users_app.py \
              tests/test_auth.py tests/test_source.py tests/test_preflight.py \
              tests/test_healthcheck.py tests/test_config.py tests/test_db.py \
              tests/test_stats.py tests/test_charts.py tests/test_timeline_chart.py \
              tests/test_pairs.py tests/test_metrics.py tests/test_filters.py \
              tests/test_filters_bounds.py tests/test_filters_error_handling.py \
              tests/test_health.py tests/test_export.py tests/test_gpu.py \
              tests/test_gpu_chart.py tests/test_jobs.py tests/test_panels.py
NODB_DESELECT := \
    --deselect tests/test_db.py::test_gpu_only_partitions_are_a_subset_of_all_partitions \
    --deselect tests/test_db.py::test_every_gpu_only_partition_actually_has_gpu_ids \
    --deselect tests/test_db.py::test_gpu_only_and_pairs_only_are_independent_flags

test-nodb: ## Run the suites that need no results.db (what CI runs)
	$(PY) -m pytest -v $(NODB_TESTS) $(NODB_DESELECT)

serve: ## Start the dashboard (override the port with PORT=8600)
	$(PY) -m streamlit run app.py --server.port $(PORT)

# Probes /_stcore/health WITH Accept-Encoding: gzip. Both halves matter:
#   - gzip header: the middleware only runs on gzip-accepting requests, and
#     curl omits the header by default.
#   - /_stcore/ path: SelectiveGZipMiddleware deliberately bypasses gzip for
#     `/` and `/static/*`, so those return 200 even when the app is broken.
# A starlette/streamlit gzip incompatibility shows up here as HTTP 500 while
# the front page still looks fine to a naive healthcheck.
# Kill by captured PID, not `pkill -f`: make's own recipe shell has the whole
# recipe (including this command line) in its argv, so a pattern kill matches
# and terminates the recipe itself.
smoke: ## Boot the server and verify it serves a browser-style request
	@$(PY) -m streamlit run app.py --server.port $(SMOKE_PORT) > /tmp/smoke-$(SMOKE_PORT).log 2>&1 & \
	    pid=$$!; \
	    echo "waiting for server (pid $$pid)..."; \
	    code=""; \
	    for i in $$(seq 1 30); do \
	        sleep 1; \
	        code=$$(curl -s -H 'Accept-Encoding: gzip' -o /dev/null -w '%{http_code}' \
	                http://localhost:$(SMOKE_PORT)/_stcore/health 2>/dev/null); \
	        case "$$code" in 200|5*) break;; esac; \
	    done; \
	    kill $$pid 2>/dev/null; wait $$pid 2>/dev/null; \
	    if [ "$$code" = "200" ]; then \
	        echo "smoke OK: HTTP 200 for a gzip-accepting request"; \
	    else \
	        echo "smoke FAILED: got HTTP '$$code'"; \
	        echo "--- server log ---"; cat /tmp/smoke-$(SMOKE_PORT).log; exit 1; \
	    fi

image: ## Build the container image locally (needs docker)
	docker build -t clusterbench-dashboard:dev .

check: ## Byte-compile every source file to catch syntax errors
	$(PY) -m py_compile $(SOURCES)

install: ## Install pinned runtime and test dependencies into $(VENV)
	$(PY) -m pip install -r requirements-dev.txt

clean: ## Remove __pycache__ and pytest caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache

help: ## List available targets
	@grep -hE '^[a-z][a-zA-Z_-]*:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-9s\033[0m %s\n", $$1, $$2}'
