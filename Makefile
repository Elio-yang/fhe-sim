# Public project entry points. No operation copies text between manuscripts.
PYTHON ?= $(firstword $(wildcard .venv/bin/python) python3)
WORKERS ?= 2
RESULTS ?= results
.PHONY: smoke full test plots check course paper course-sources artifact
smoke:
	$(PYTHON) scripts/reproduce.py
full:
	$(PYTHON) scripts/reproduce.py --full --workers $(WORKERS)
test:
	$(PYTHON) -m pytest -q
plots:
	$(PYTHON) scripts/plot_results.py --results "$(RESULTS)"
check: smoke test plots
course paper:
	$(MAKE) -C acm-template main.pdf
course-sources: course
	$(PYTHON) scripts/package_artifact.py --paper-only
artifact: course
	$(PYTHON) scripts/package_artifact.py

# Local IEEE targets are available only in the research checkout.
-include Makefile.ieee
