# CS 6457 course report. All edit and export paths stay within this folder.
PYTHON ?= $(firstword $(wildcard .venv/bin/python ../.venv/bin/python) python3)
LATEX = pdflatex -halt-on-error -interaction=nonstopmode -output-directory=tmpf
TIKZ_ENGINE ?= $(if $(shell command -v xelatex),xelatex,pdflatex)
DOUBLECRT = figures/paper_doublecrt.pdf
SOURCES = $(wildcard text/*.tex text/*.bib tables/*.tex figures/paper_*.pdf)

.PHONY: all papers figures diagrams doublecrt powerpoint crop regenerate plots

all papers: main.pdf

main.pdf: main.tex acmart.cls ACM-Reference-Format-unsrt.bst $(SOURCES) $(DOUBLECRT) Makefile
	@mkdir -p tmpf
	$(LATEX) main.tex
	bibtex tmpf/main
	$(LATEX) main.tex
	$(LATEX) main.tex
	@if grep -q "Label(s) may have changed" tmpf/main.log; then $(LATEX) main.tex; fi
	cp tmpf/main.pdf main.pdf

doublecrt: $(DOUBLECRT)

$(DOUBLECRT): figures/paper_doublecrt.tex
	@mkdir -p tmpf
	$(TIKZ_ENGINE) -halt-on-error -interaction=nonstopmode -output-directory=tmpf $<
	cp tmpf/paper_doublecrt.pdf $@

figures diagrams: doublecrt
	$(PYTHON) scripts/powerpoint_figures.py

powerpoint: doublecrt
	$(PYTHON) scripts/powerpoint_figures.py --export

crop: doublecrt
	$(PYTHON) scripts/powerpoint_figures.py --crop-only

plots:
	@mkdir -p tmpf/plot-checks
	@for script in validation suite_bars system_plots trace_plot; do \
	  PLOT_CHECK_DIR="$(CURDIR)/tmpf/plot-checks" $(PYTHON) figures/gen/$$script.py || exit 1; \
	done

regenerate: figures
	$(MAKE) main.pdf
