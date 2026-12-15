"""Publish the PowerPoint figures, leaving the standalone TikZ Figure 2 intact."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile
from xml.etree import ElementTree
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "slides/paper-figures.pptx"
PDF = DECK.with_suffix(".pdf")
NAMES = (
    "overview",
    "doublecrt",
    "architecture",
    "validation",
    "phases",
    "trace",
    "scaling",
    "suite",
    "applications",
    "tiling",
    "width",
    "grid",
    "moves",
    "restore",
    "overlap",
    "capacity",
    "slots",
    "budget",
)


def run(args, tmp, env=None):
    result = subprocess.run(args, cwd=tmp, capture_output=True, text=True, env=env)
    if result.returncode:
        raise SystemExit((result.stdout + result.stderr)[-1800:])


def export(tmp):
    candidates = [
        os.environ.get("SOFFICE"),
        shutil.which("soffice"),
        shutil.which("libreoffice"),
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ]
    office = next(
        (Path(p).resolve() for p in candidates if p and Path(p).is_file()), None
    )
    if not office:
        raise SystemExit(
            "Export all 18 slides from PowerPoint to slides/paper-figures.pdf and run make crop, or set SOFFICE to a LibreOffice executable."
        )
    env = os.environ.copy()
    if Path("/System/Library/Fonts").is_dir() and "FONTCONFIG_FILE" not in env:
        # Some headless macOS builds cannot find the OS or Office fonts.
        dirs = [
            "/System/Library/Fonts/Supplemental",
            "/System/Library/Fonts",
            "/Library/Fonts",
            str(Path.home() / "Library/Fonts"),
            "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts",
        ]
        cfg = tmp / "fontconfig.xml"
        cfg.write_text(
            "<fontconfig>"
            + "".join(f"<dir>{escape(d)}</dir>" for d in dirs if Path(d).is_dir())
            + f"<cachedir>{escape(str(tmp))}/font-cache</cachedir></fontconfig>"
        )
        env["FONTCONFIG_FILE"] = str(cfg)
    run(
        [
            office,
            "-env:UserInstallation=" + (tmp / "office").as_uri(),
            "--headless",
            "--convert-to",
            "pdf:impress_pdf_Export",
            "--outdir",
            tmp,
            DECK,
        ],
        tmp,
        env,
    )
    path = tmp / PDF.name
    if not path.is_file():
        raise SystemExit("LibreOffice did not produce a deck PDF.")
    return path


def crop(source, tmp):
    run(["pdfcrop", "--hires", "--margins", "1", source, "crop.pdf"], tmp)
    if shutil.which("qpdf"):
        # Shared slide resources can multiply the paper size by an order
        # of magnitude. Keep only fonts and graphics used on each page.
        run(
            [
                "qpdf",
                "crop.pdf",
                "--remove-unreferenced-resources=yes",
                "--split-pages=1",
                "slide-%d.pdf",
            ],
            tmp,
        )
        pages = sorted(tmp.glob("slide-*.pdf"))
        if len(pages) != len(NAMES):
            raise SystemExit(f"Expected {len(NAMES)} slides, found {len(pages)}")
        for page, name in zip(pages, NAMES):
            page.rename(tmp / f"paper_{name}.pdf")
    else:
        for page, name in enumerate(NAMES, 1):
            tex = (
                r"\pdfminorversion=7\pdfhorigin=0pt\pdfvorigin=0pt"
                rf"\pdfximage page {page} {{crop.pdf}}"
                rf"\ifnum\pdflastximagepages={len(NAMES)}\relax\else\errmessage{{Expected {len(NAMES)} PDF pages}}\fi"
                r"\setbox0=\hbox{\pdfrefximage\pdflastximage}"
                r"\pdfpagewidth=\wd0\pdfpageheight=\ht0\shipout\box0\end"
            )
            run(
                [
                    "pdftex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    f"-jobname=paper_{name}",
                    tex,
                ],
                tmp,
            )
    # Publish only after every page passed the count and extraction checks.
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    # Slide 2 is an editable companion. The publication uses the TikZ source.
    published = [name for name in NAMES if name != "doublecrt"]
    for name in published:
        shutil.copyfile(tmp / f"paper_{name}.pdf", out / f"paper_{name}.pdf")
    if source != PDF:
        shutil.copyfile(source, PDF)
    print(f"Extracted {len(published)} figures from {PDF.name}. Figure 2 uses TikZ.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--export",
        action="store_true",
        help="Force LibreOffice PDF export before cropping.",
    )
    mode.add_argument(
        "--crop-only",
        action="store_true",
        help="Use an existing PowerPoint PDF export.",
    )
    args = parser.parse_args()
    with ZipFile(DECK) as deck:
        pres = ElementTree.fromstring(deck.read("ppt/presentation.xml"))
        if len(pres.findall("{*}sldIdLst/{*}sldId")) != len(NAMES):
            parser.error("Keep one slide per figure, in full-paper order.")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder).resolve()
        need_export = args.export or (
            not args.crop_only
            and (not PDF.exists() or DECK.stat().st_mtime_ns > PDF.stat().st_mtime_ns)
        )
        source = export(tmp) if need_export else PDF
        if not source.is_file():
            parser.error(f"Missing PDF export at {PDF}")
        crop(source, tmp)


if __name__ == "__main__":
    main()
