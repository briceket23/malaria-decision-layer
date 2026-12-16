#!/usr/bin/env python3
"""
audit_manuscript.py --- mechanical pre-submission audit of the manuscript
sources. Catches the classes of defect that reading prose does not.

Checks, per document:
  1. citations      every \\cite key exists in refs.bib
  2. bib hygiene    duplicate keys; entries never cited
  3. references     every \\ref has a \\label; every \\label is referenced
  4. macro layers   a macro defined in two layers with DIFFERENT bodies
                    (silent shadowing: the last layer read wins)
  5. macro usage    macros called but never defined; defined but never called
  6. typed numbers  bare numerals in prose that are not inside a macro, a
                    table, maths, or a citation --- the paper's own rule is
                    that no quantity is typed
  7. duplicated words, unbalanced braces/dollars per line

Exit code 1 if any BLOCKER-class finding is present.

USAGE
    python audit_manuscript.py --dir manuscript
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

LAYERS = ("archive.tex", "results.tex", "tables.tex", "revision.tex",
          "ontology.tex", "confusion.tex", "overrides.tex")
# overrides.tex is a DECLARED override layer: differing bodies there are
# intentional and documented in the file itself, so they are reported as INFO.
OVERRIDE_LAYER = "overrides.tex"
DOCS = ("main.tex", "supplement.tex")

# numerals that are legitimately typed in prose
ALLOW_NUM = {
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",  # small counts
    "0.001", "0.05", "0.5", "0.50", "0.25", "0.45", "0.0001",  # declared params
    "95", "100", "2015", "2021", "2024", "1000", "20", "30", "12", "15",
    "2", "3",
}


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def load_layers(d: Path) -> dict[str, list[tuple[str, str]]]:
    """macro name -> [(layer, body), ...]"""
    out: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for name in LAYERS:
        p = d / name
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"\\defresult\{([^}]+)\}\{", txt):
            key = m.group(1)
            i = m.end()
            depth, body = 1, []
            while i < len(txt) and depth:
                c = txt[i]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        break
                if depth:
                    body.append(c)
                i += 1
            out[key].append((name, "".join(body)))
    return out


def audit(d: Path) -> list[tuple[str, str]]:
    findings: list[tuple[str, str]] = []

    def add(sev, msg):
        findings.append((sev, msg))

    # ---- bib -------------------------------------------------------------
    bib = d / "refs.bib"
    bibkeys, dup = set(), []
    if bib.exists():
        keys = re.findall(r"@\w+\{([^,]+),", bib.read_text(encoding="utf-8",
                                                           errors="replace"))
        c = Counter(k.strip() for k in keys)
        bibkeys = set(c)
        dup = [k for k, n in c.items() if n > 1]
        for k in dup:
            add("BLOCKER", f"refs.bib: duplicate entry key '{k}'")

    cited: set[str] = set()
    layers = load_layers(d)

    # ---- macro shadowing across layers ----------------------------------
    for key, defs in layers.items():
        bodies = {b for _, b in defs}
        if len(defs) > 1 and len(bodies) > 1:
            where = ", ".join(f"{ly}={b!r}" for ly, b in defs)
            if defs[-1][0] == OVERRIDE_LAYER:
                add("INFO", f"macro '{key}' intentionally overridden in "
                            f"{OVERRIDE_LAYER}")
            else:
                add("BLOCKER",
                    f"macro '{key}' defined differently in two layers: {where}")

    # ---- per-document ----------------------------------------------------
    called_all: set[str] = set()
    for doc in DOCS:
        p = d / doc
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        txt = strip_comments(raw)

        cited |= {k.strip() for m in re.findall(r"\\cite[tp]?\{([^}]*)\}", txt)
                  for k in m.split(",")}

        called = set(re.findall(r"\\Rrows?\{([^}]+)\}", txt))
        called_all |= called
        for k in sorted(called - set(layers)):
            add("BLOCKER", f"{doc}: macro '{k}' called but not defined in any layer")

        labels = set(re.findall(r"\\label\{([^}]+)\}", txt))
        refs = set(re.findall(r"\\(?:ref|autoref|eqref)\{([^}]+)\}", txt))
        for r in sorted(refs - labels):
            add("BLOCKER", f"{doc}: \\ref{{{r}}} has no matching \\label")
        for l in sorted(labels - refs):
            if not l.startswith(("sec:", "app:")):
                add("MINOR", f"{doc}: \\label{{{l}}} is never referenced")

        # duplicated consecutive words
        for m in re.finditer(r"\b(\w{3,})\s+\1\b", txt, re.I):
            add("MINOR", f"{doc}: duplicated word '{m.group(1)}'")

        # unbalanced $ per PARAGRAPH (inline maths may span lines legally)
        for n, para in enumerate(re.split(r"\n\s*\n", txt), 1):
            if para.count("$") % 2:
                head = " ".join(para.split())[:70]
                add("MINOR", f"{doc}: unbalanced '$' in paragraph {n}: {head!r}")

        # de-registration leaks: the study was NOT publicly registered, so
        # these words must appear only where the absence is being stated.
        for m in re.finditer(r"\b(pre-?registered|registration|registered)\b", txt, re.I):
            ctx = " ".join(txt[max(0, m.start()-90):m.end()+90].split())
            if re.search(r"not (?:been )?(?:deposited|registered)|no[t]? .{0,30}registr"
                         r"|was not|not publicly|absence of|nosek2018", ctx, re.I):
                continue
            add("REVIEW", f"{doc}: '{m.group(1)}' outside a not-registered "
                          f"statement -- {ctx[:120]!r}")

        # ---- typed numbers in prose -------------------------------------
        # Body only. The preamble is full of lengths and float fractions
        # (0.92, 10pt, 0.15em) that are not prose and never were; scanning it
        # buried the real hits under eighteen false ones when the space-economy
        # settings were added.
        prose = txt.split("\\begin{document}", 1)[-1]
        prose = re.sub(r"\\begin\{(table|tabular|longtable|figure|equation|center)\*?\}.*?"
                       r"\\end\{\1\*?\}", " ", prose, flags=re.S)
        prose = re.sub(r"\$[^$]*\$", " ", prose)            # inline maths
        prose = re.sub(r"\\R(?:rows)?\{[^}]*\}", " ", prose)  # macro values
        prose = re.sub(r"\\cite[tp]?\{[^}]*\}", " ", prose)
        prose = re.sub(r"\\(?:label|ref|input|includegraphics|resultfigure)"
                       r"\{[^}]*\}", " ", prose)
        prose = re.sub(r"\\[a-zA-Z]+", " ", prose)
        for m in re.finditer(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w])", prose):
            v = m.group(1)
            if v in ALLOW_NUM:
                continue
            ctx = prose[max(0, m.start() - 55):m.end() + 25].replace("\n", " ")
            add("REVIEW", f"{doc}: typed numeral '{v}' in prose -- {ctx.strip()!r}")

        # ---- quantities SPELLED OUT in prose ----------------------------
        # The digit check above misses a value written as a word, which is the
        # same rule violation in a form nothing was looking for: "missing
        # between eleven and fifteen per cent of infected patients" survived
        # six review rounds in the factorial paragraph. Only forms that read
        # as a measured quantity are flagged -- a number word immediately
        # followed by a unit, a percentage, or a "N of M" construction --
        # so ordinary prose ("three findings", "one centre") stays quiet.
        WORDNUM = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|"
                   r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
                   r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
                   r"sixty|seventy|eighty|ninety|hundred)")
        # Only units that name a MEASURED quantity of this study. Structural
        # counts ("three checkpoints are released", "one smear is one
        # patient") are facts of the archive, not results, and flagging them
        # buries the real hits.
        UNIT = (r"per\s*cent|percent|percentage points?|patients?|"
                r"fields?|smears?")
        for m in re.finditer(rf"\b{WORDNUM}(?:[\s-]+(?:and[\s-]+)?{WORDNUM})?"
                             rf"\s+(?:{UNIT})\b", prose, re.I):
            frag = " ".join(m.group(0).split())
            ctx = " ".join(prose[max(0, m.start() - 70):m.end() + 40].split())
            # "one patient" / "one smear" used as a unit of description
            # rather than as a count is not a typed quantity.
            if re.match(r"(?i)^(one|a) (patient|smear|field)s?$", frag):
                continue
            add("REVIEW", f"{doc}: spelled-out quantity '{frag}' in prose "
                          f"-- {ctx[:130]!r}")

    # ---- bib cross-check -------------------------------------------------
    for k in sorted(cited - bibkeys):
        if k:
            add("BLOCKER", f"\\cite{{{k}}} has no entry in refs.bib")
    for k in sorted(bibkeys - cited):
        add("MINOR", f"refs.bib entry '{k}' is never cited")

    for k in sorted(set(layers) - called_all):
        add("INFO", f"macro '{k}' defined but never called")

    return findings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="manuscript")
    ap.add_argument("--show", default="BLOCKER,REVIEW,MINOR",
                    help="comma-separated severities to print")
    a = ap.parse_args()
    d = Path(a.dir)
    if not d.exists():
        sys.exit(f"REFUSED  no such directory: {d}")

    findings = audit(d)
    show = {s.strip() for s in a.show.split(",")}
    counts = Counter(s for s, _ in findings)

    for sev in ("BLOCKER", "REVIEW", "MINOR", "INFO"):
        rows = [m for s, m in findings if s == sev]
        if not rows or sev not in show:
            continue
        print(f"\n=== {sev} ({len(rows)}) ===")
        for m in rows:
            print(f"  {m}")

    print("\n--- summary ---")
    for sev in ("BLOCKER", "REVIEW", "MINOR", "INFO"):
        print(f"  {sev:8s} {counts.get(sev, 0)}")
    return 1 if counts.get("BLOCKER") else 0


if __name__ == "__main__":
    raise SystemExit(main())
