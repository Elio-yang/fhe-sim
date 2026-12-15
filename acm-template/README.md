# CS 6457 final project report

[Read the report](main.pdf) · [Main LaTeX file](main.tex) · [Sections](text/) · [PowerPoint figures](slides/paper-figures.pptx) · [Figure 2 TikZ](figures/paper_doublecrt.tex)

This is the independent, named ACM course edition. The text, references, figure data, deck and compiled figures all live here. No target reads another paper directory or synchronizes manuscripts.

## Typeset

Run `make` here with pdfLaTeX and BibTeX. In Overleaf, use main.tex as the root file. Prebuilt figure PDFs are included. The main title and observation boxes are defined in text/common.tex. Course metadata is in main.tex. The bibliography in text/proposal.bib includes the project repository.

## Update figures

The [figure index](slides/README.md) maps slide numbers to output files. Figure 2 uses the standalone TikZ source. The other 17 figures come from this folder's own PowerPoint deck. Use `make doublecrt` to recompile the TikZ source after editing it, or `make regenerate` to refresh every figure and rebuild the report. XeLaTeX uses Trebuchet MS when installed. A pdfLaTeX fallback is available. PowerPoint export instructions and dependencies are in the figure index.

Table 3 is generated from switch_budget/controls.csv. From the simulator root, regenerate it with `python scripts/control_table.py --out acm-template/tables/controls.tex`. The local `make plots` target draws comparisons in tmpf/plot-checks from the saved inputs. These check plots require the packages in requirements.txt. The full simulator artifact includes the experiment drivers and an ARTIFACT.md guide.

Use `make course`, `make course-sources`, or `make artifact` from the simulator root for the course PDF, standalone LaTeX sources, or full evaluation bundle, respectively.
