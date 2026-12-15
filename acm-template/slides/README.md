# PowerPoint figure source

Edit [paper-figures.pptx](paper-figures.pptx). Each slide corresponds to one figure in the ACM course report. Keep the slides in their current order. The paper uses [TikZ for Figure 2](../figures/paper_doublecrt.tex). Slide 2 is an editable companion for the deck. Re-exporting the deck leaves the paper's TikZ figure intact. The deck uses a white canvas so the export can be cropped to the artwork.

| Slide | Topic | PDF stem |
|---:|---|---|
| 1 | Client and compute node with two GPUs and switch-assisted AllReduce | overview |
| 2 | Double CRT and limb parallelism across two GPUs (paper uses TikZ) | doublecrt |
| 3 | SimFHE-Net architecture | architecture |
| 4 | Cerium validation | validation |
| 5 | Bootstrap phases and latency | phases |
| 6 | Gather timeline | trace |
| 7 | Matrix product latency | scaling |
| 8 | Measured and modeled scaling | suite |
| 9 | Application and matrix phase breakdowns | applications |
| 10 | Four-GPU matrix grid | tiling |
| 11 | Matrix traffic by width | width |
| 12 | Process grid choices | grid |
| 13 | HBM and network traffic | moves |
| 14 | Distributed restoration sensitivity | restore |
| 15 | Double-buffered tiling | overlap |
| 16 | Memory and scale-out | capacity |
| 17 | Finite switch state | slots |
| 18 | Switch resource sweep | budget |

Use **Chart Design → Edit Data** to change the values in the 25 embedded Excel workbooks. On slides 2, 10, 14 and 18 the grids and heatmaps are native tables. Their fill colors are editable. Use black for all visible cell borders, box outlines, bar edges and legend keys. The diagrams and timeline use grouped objects. Figure 1 includes six individually replaceable [Font Awesome Free](https://fontawesome.com/license/free) icons reused from the original illustration. All slide text, including formulas, uses Trebuchet MS. Subscripts and superscripts use baseline shifts. The diagram arrows are native PowerPoint line connectors. Speaker notes include the experiment inputs for each figure.

The embedded workbooks are snapshots. If values change, also review any custom percentage labels, totals, shared legends, heatmap colors and budget markers. These annotations are not live formulas.

## Export

Save the PowerPoint file and run `make regenerate` in acm-template. If the deck is newer than [paper-figures.pdf](paper-figures.pdf), the build first uses headless LibreOffice. Use `make powerpoint` to force conversion and cropping. The SOFFICE environment variable can select a particular executable.

For an export made by Microsoft PowerPoint, save **all slides** as slides/paper-figures.pdf, then run `make crop && make papers` from acm-template. The script uses pdfcrop, Ghostscript and qpdf, with pdfTeX as a fallback for splitting. The resulting files are named figures/paper_STEM.pdf. Page 2 is skipped because its PDF is built from TikZ.
