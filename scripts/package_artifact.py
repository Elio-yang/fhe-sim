"""Build the independent course paper ZIP and a clean source artifact."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "acm-template"
OUTPUT = ROOT / "output"
PAPER_FILES = (
    "main.tex",
    "README.md",
    "Makefile",
    "acmart.cls",
    "ACM-Reference-Format-unsrt.bst",
    "text/*.tex",
    "text/*.bib",
    "tables/*.tex",
    "scripts/*.py",
    "requirements.txt",
    "figures/paper_doublecrt.tex",
    "figures/gen/*.py",
    "figures/data/*/*.csv",
    "figures/data/bootstrap_timeline.json",
    "slides/README.md",
    "slides/paper-figures.pptx",
    "slides/paper-figures.pdf",
)
CODE_FILES = (
    "README.md",
    "ARTIFACT.md",
    "THIRD_PARTY.md",
    "LICENSE",
    "third_party/*.txt",
    ".gitattributes",
    "Makefile",
    "pyproject.toml",
    "requirements.txt",
    "constraints-tested.txt",
    "simfhe/**/*.py",
    "simfhe/workloads/inventories/*.json",
    "configs/*.yaml",
    "experiments/*.py",
    "tests/test_*.py",
    "run_test.sh",
    "scripts/reproduce.py",
    "scripts/plot_results.py",
    "scripts/control_table.py",
    "scripts/package_artifact.py",
    "scripts/gen_*.py",
    "scripts/key_sizes.py",
    "scripts/simplified/*.py",
    "scripts/switch_area/*.v",
    "scripts/switch_area/*.ys",
    "scripts/switch_area/*.sh",
    "scripts/switch_area/libraries.sha256",
    "docs/replay-summary.json",
    "results/e4_cerium_groundtruth/cerium_collectives.json",
    "results/switch_budget/area.txt",
)


def select(root, patterns):
    for pattern in patterns:
        paths = list(root.glob(pattern))
        if not paths:
            raise FileNotFoundError(root / pattern)
        yield from paths


def paper_files():
    # Include only figures cited by the course manuscript.
    text = "\n".join(p.read_text() for p in (PAPER / "text").glob("*.tex"))
    figures = set(re.findall(r"\{(figures/paper_\w+\.pdf)\}", text))
    if len(figures) != 18:
        raise ValueError("Update the figure index when the report's figures change")
    yield from select(PAPER, PAPER_FILES)
    yield from (PAPER / name for name in figures)


def artifact_files():
    yield from select(ROOT, CODE_FILES)
    yield from paper_files()
    yield PAPER / "main.pdf"
    # Include both the verified sweep outputs and the extra legacy regression
    # fixtures read by tests/test_talk.py. Omit old logs, plots and machine paths.
    tables = json.loads((ROOT / "docs/replay-summary.json").read_text())["tables"]
    yield from (ROOT / "results" / s for s in tables)
    talk = (ROOT / "experiments/talk.py").read_text()
    for key in re.findall(r'_(?:csv|json)\("([\w/.-]+)"\)', talk):
        yield ROOT / "results" / key


def write_zip(name, files, base, prefix=""):
    dest = OUTPUT / name
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".zip.tmp")
    checks = []
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for file in sorted(set(files)):
            if (
                not file.is_file()
                or file.is_symlink()
                or not file.resolve().is_relative_to(base)
            ):
                raise ValueError(f"Expected a local, regular file at {file}")
            key = file.relative_to(base).as_posix()
            data = file.read_bytes()
            if key.endswith(
                (".py", ".sh", ".md", ".tex", ".csv", ".json", ".yaml")
            ) and re.search(
                rb"/(?:Users/|private/tmp/|p/confidentialgpu/|home/[\w.-]+/)", data
            ):
                raise ValueError(f"Local path in {key}")
            info = ZipInfo(prefix + key)
            info.create_system = 3
            info.external_attr = (0o100755 if file.suffix == ".sh" else 0o100644) << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
            checks.append(f"{hashlib.sha256(data).hexdigest()}  {key}\n")
        if prefix:
            # Keep the distributable tree free of caches after a clean checkout.
            ignore = (ROOT / ".gitignore").read_text().split(
                "# Independent historical"
            )[0].rstrip() + "\n"
            info = ZipInfo(prefix + ".gitignore")
            info.external_attr = 0o100644 << 16
            z.writestr(info, ignore)
            checks.append(
                f"{hashlib.sha256(ignore.encode()).hexdigest()}  .gitignore\n"
            )
            info = ZipInfo(prefix + "SHA256SUMS")
            info.external_attr = 0o100644 << 16
            z.writestr(info, "".join(checks))
    tmp.replace(dest)
    print(f"{dest} ({len(checks)} files)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paper-only", action="store_true")
    opts = cli.parse_args()
    write_zip("course-report-sources.zip", paper_files(), PAPER)
    if not opts.paper_only:
        write_zip("simfhe-net-artifact.zip", artifact_files(), ROOT, "simfhe-net/")
