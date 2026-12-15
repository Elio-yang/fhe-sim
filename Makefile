PYTHON ?= $(firstword $(wildcard .venv/bin/python) python3)
WORKERS ?= 2
RESULTS ?= results
.PHONY: smoke full test plots check lint
smoke:
	$(PYTHON) scripts/reproduce.py
full:
	$(PYTHON) scripts/reproduce.py --full --workers $(WORKERS)
test:
	$(PYTHON) -m pytest -q
plots:
	$(PYTHON) scripts/plot_results.py --results "$(RESULTS)"
check: smoke test plots
lint:
	$(PYTHON) -m ruff check simfhe experiments tests scripts

-include Makefile.local
