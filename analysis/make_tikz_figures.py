#!/usr/bin/env python3
"""
make_tikz_figures.py --- export the manuscript's TikZ figures as standalone,
cropped vector PDFs and EPS, plus a high-resolution TIFF, for upload.

WHY THIS EXISTS
---------------
Figures 1 and 2 are drawn in TikZ inside main.tex, so they are vector, they
inherit the document's fonts, and they cannot drift out of step with the text
that describes them. Journals, however, want each figure as its own file.

Copying the TikZ code into a second file to build those uploads would create
exactly the drift this project avoids everywhere else, so this script does not
copy it: it EXTRACTS each \\begin{tikzpicture}...\\end{tikzpicture} from
main.tex by its \\label, wraps it in a standalone preamble built from the same
\\usepackage and \\definecolor lines main.tex uses, and compiles it. Re-run it
after any edit to either figure; if main.tex changes, the exported file
changes with it or the script fails loudly.

It types no result and reads no macro layer: neither figure carries a number.

USAGE
    python make_tikz_figures.py --main ../manuscript/main.tex \\
        --out ../manuscript/figures
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# label -> output basename. A label not found is a hard failure: it means the
# figure was renamed or removed and this script is stale.
FIGURES = {
    "fig:pipeline": "pipeline",
    "fig:design": "study_design",
}

PREAMBLE_KEEP = (
    r"\usepackage[T1]{fontenc}",
    r"\usepackage[utf8]{inputenc}",
    r"\usepackage{amsmath,amssymb}",
    r"\usepackage{graphicx}",
    r"\usepackage{xcolor}",
    # Elsevier restricts fonts inside artwork to Arial, Courier, Symbol and
    # Times (elsevier.com/about/policies-and-standards/author/
    # artwork-and-media-instructions/artwork-overview). mathptmx sets both the
    # text and the maths in Times, so the stage symbols do not fall back to
    # Computer Modern.
    r"\usepackage{mathptmx}",
    r"\usepackage{tikz}",
)

# Elsevier artwork: "EPS (or PDF): Vector drawings" is the preferred form for
# line art, and a bitmapped line drawing needs "a minimum of 1000 dpi". Both
# figures here are vector, so PDF and EPS are the files to upload. A TIFF is
# written only on --tiff: at the 1000 dpi a bitmapped line drawing would need,
# these come to 33 MB and 53 MB, against Elsevier's recommendation of under
# 10 MB per file -- and it buys nothing over the vector forms.
# elsevier.com/about/policies-and-standards/author/artwork-and-media-instructions
RASTER_DPI = 1000


def die(msg: str) -> "NoReturn":  # type: ignore[valid-type]
    sys.exit(f"REFUSED  {msg}")


def read_main(path: Path) -> str:
    if not path.exists():
        die(f"main.tex not found at {path}")
    return path.read_text(encoding="utf-8")


def extract_preamble_bits(src: str) -> str:
    """The \\usetikzlibrary line and every \\definecolor, taken from main.tex."""
    bits = list(PREAMBLE_KEEP)
    lib = re.search(r"^\\usetikzlibrary\{[^}]*\}", src, re.M)
    if not lib:
        die("no \\usetikzlibrary line in main.tex")
    bits.append(lib.group(0))
    colours = re.findall(r"^\\definecolor\{[^}]*\}\{[^}]*\}\{[^}]*\}", src, re.M)
    if not colours:
        die("no \\definecolor lines in main.tex; the figure palette is missing")
    bits.extend(colours)
    return "\n".join(bits)


def extract_figure(src: str, label: str) -> str:
    """The tikzpicture belonging to \\label{<label>}, with its \\resizebox."""
    anchor = src.find("\\label{%s}" % label)
    if anchor < 0:
        die(f"\\label{{{label}}} not found in main.tex")
    start = src.rfind(r"\begin{figure}", 0, anchor)
    if start < 0:
        die(f"{label} is not inside a figure environment")
    block = src[start:anchor]
    m = re.search(r"(\\resizebox\{[^}]*\}\{[^}]*\}\{%?\s*)?"
                  r"(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})(\})?",
                  block, re.S)
    if not m:
        die(f"no tikzpicture found for {label}")
    body = m.group(2)
    # The \resizebox in the document scales to \linewidth. A standalone file has
    # no text block to scale to, so it is dropped and the figure exports at its
    # natural size; the journal scales it to the column on layout.
    return body


def build(tex: str, out_pdf: Path, keep_log: Path | None = None) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "f.tex").write_text(tex, encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "f"],
                           cwd=d, capture_output=True, text=True)
        pdf = d / "f.pdf"
        if not pdf.exists():
            if keep_log:
                keep_log.write_text(r.stdout, encoding="utf-8")
            die(f"pdflatex produced no output for {out_pdf.name}"
                + (f"; log kept at {keep_log}" if keep_log else ""))
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, out_pdf)


def companions(pdf: Path, dpi: int = RASTER_DPI, want_tiff: bool = False) -> str:
    """Write the EPS and TIFF forms beside the vector PDF."""
    out = []
    stem = pdf.with_suffix("")
    if shutil.which("pdftops"):
        r = subprocess.run(["pdftops", "-eps", str(pdf), str(stem) + ".eps"],
                           capture_output=True)
        out.append(f"{stem.name}.eps (vector)" if r.returncode == 0
                   else "EPS conversion failed")
    else:
        out.append("no pdftops; no EPS")
    if not want_tiff:
        out.append("TIFF not written (vector is preferred for line art; "
                   "pass --tiff if the journal asks for a raster)")
    elif shutil.which("pdftoppm"):
        r = subprocess.run(["pdftoppm", "-tiff", "-r", str(dpi), "-singlefile",
                            str(pdf), str(stem)], capture_output=True)
        if r.returncode == 0:
            tif = stem.with_suffix(".tif")
            try:
                from PIL import Image
                with Image.open(tif) as im:
                    w, h = im.size
                out.append(f"{tif.name} {w}x{h}px at {dpi} dpi")
            except Exception:
                out.append(f"{tif.name} at {dpi} dpi")
        else:
            out.append("TIFF conversion failed")
    else:
        out.append("no pdftoppm; no TIFF")
    return ";  ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="../manuscript/main.tex")
    ap.add_argument("--out", default="../manuscript/figures")
    ap.add_argument("--dpi", type=int, default=RASTER_DPI)
    ap.add_argument("--tiff", action="store_true",
                    help="also write a TIFF (large; vector is preferred)")
    a = ap.parse_args()

    src = read_main(Path(a.main))
    pre = extract_preamble_bits(src)
    outdir = Path(a.out)

    for label, name in FIGURES.items():
        body = extract_figure(src, label)
        tex = (
            "% generated by make_tikz_figures.py from main.tex. Do not edit.\n"
            "\\documentclass[11pt]{standalone}\n"
            f"{pre}\n"
            "\\begin{document}\n"
            f"{body}\n"
            "\\end{document}\n"
        )
        pdf = outdir / f"{name}.pdf"
        build(tex, pdf, keep_log=outdir / f"{name}.log")
        print(f"wrote {pdf.name} (vector, preferred)\n"
              f"      {companions(pdf, a.dpi, a.tiff)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
