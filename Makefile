VENV ?= $(HOME)/.venv
PY   := $(VENV)/bin/python
PORT ?= 8501

# Python has no compile step; `check` is the closest equivalent — it byte-compiles
# every source file so syntax errors surface without starting the app.
SOURCES := app.py config.py db.py charts.py filters.py views/distributions.py

.DEFAULT_GOAL := all
.PHONY: all test serve check install clean help

all: check test ## Byte-compile the sources, then run the tests

test: ## Run the test suite
	$(PY) -m pytest -v

serve: ## Start the dashboard (override the port with PORT=8600)
	$(PY) -m streamlit run app.py --server.port $(PORT)

check: ## Byte-compile every source file to catch syntax errors
	$(PY) -m py_compile $(SOURCES)

install: ## Install pinned dependencies into $(VENV)
	$(PY) -m pip install -r requirements.txt

clean: ## Remove __pycache__ and pytest caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache

help: ## List available targets
	@grep -hE '^[a-z][a-zA-Z_-]*:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-9s\033[0m %s\n", $$1, $$2}'
